# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator for the Inkling2 draft: stores the raw target features
(each draft layer mixes them itself) and runs its recurrent Markov head."""

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.sample.batch_shard import all_to_all_vocab_shards
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model
from .nvidia.ops.dspark import add_softcap


class Inkling2DSparkSpeculator(DSparkSpeculator):
    _speculator_name = "Inkling2 DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        config = self.draft_model_config.hf_config
        assert not self.sample_from_anchor
        assert self._draft_topk is None and not self.enable_adaptive_verification
        self.hidden_states = torch.zeros(
            self.max_num_tokens,
            len(config.target_layer_ids) * config.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        # combine_hidden_states is the identity: store features eagerly.
        self._aux_staging = None
        # Read by prepare_context_anchor inside the FULL draft graph.
        self._num_rejected = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.f_rnn = torch.zeros(
            self.max_num_reqs, config.hidden_size, dtype=self.dtype, device=device
        )

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # Draft base logits come from a bf16 GEMM, unlike the target's fp32 head.
        return self.dtype, 0.0

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        model.attach_target(target_model.get_language_model())
        return model

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        assert num_rejected is not None
        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        rows = self.hidden_states[(ends - 1).clamp_min(0).long()]
        self.f_rnn[:num_reqs] = self.model.compute_f_rnn(rows)

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_base_logits(hidden).view(num_reqs, n_spec, -1)
        context = self.model.model.markov_head.context(hidden, self.f_rnn[:num_reqs])
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        tp_group = get_tp_group()
        if (
            self.draft_logits is not None
            and self.draft_logits.row_mapping is not None
            and tp_group.world_size > 1
        ):
            # Batch-sharded Markov sampling: each TP rank owns req_idx % tp_size == tp_rank
            # (exact match with DraftLogitsCache._assign_rows_kernel), cutting per-step
            # vocab-shard exchange and Gumbel sampling in half. Shapes depend only on num_reqs.
            tp_size, tp_rank = tp_group.world_size, tp_group.rank_in_group
            cap = cdiv(num_reqs, tp_size)
            send_reqs = torch.arange(
                cap, device=self.device
            ) * tp_size + torch.arange(tp_size, device=self.device).unsqueeze(-1)
            send_reqs = torch.where(send_reqs < num_reqs, send_reqs, -1)
            flat_reqs = send_reqs.clamp(min=0).flatten()
            req_idxs = torch.arange(num_reqs, device=self.device)
            gathered_src_idxs = (req_idxs % tp_size) * cap + req_idxs // tp_size

            base_sorted = base_logits[flat_reqs]
            context_sorted = context[:, flat_reqs]
            local_reqs = send_reqs[tp_rank]
            local_idx_map = torch.where(
                local_reqs.view(-1, 1) >= 0,
                idx_map[local_reqs.clamp(min=0)],
                -1,
            )
            local_sample_pos = sample_pos[local_reqs.clamp(min=0)]
            state = hidden.new_zeros(tp_size * cap, self.model.config.markov_rank)
            prev = self.input_buffers.input_ids[self._anchor_idx[flat_reqs]]
            softcap = self.model.config.final_logit_softcapping
            vocab_size = self.model.config.vocab_size
            splits = [cap] * tp_size
            for i in range(n_spec):
                state, bias = self.model.markov_step(state, prev, context_sorted[i])
                local_logits = add_softcap(base_sorted[:, i], bias, softcap)
                my_logits = all_to_all_vocab_shards(local_logits, splits, cap)[
                    :, :vocab_size
                ]
                my_prev = self._sample_logits(
                    my_logits, local_idx_map[:, i], local_sample_pos[:, i], i
                )
                if cap & 1:
                    # Pad odd cap to 16-byte alignment so host_staged_ar handles the tiny token gather.
                    my_prev_pad = torch.cat((my_prev, my_prev[:1]), dim=0)
                    prev = tensor_model_parallel_all_gather(my_prev_pad, dim=0).view(
                        tp_size, cap + 1
                    )[:, :cap].reshape(-1)
                else:
                    prev = tensor_model_parallel_all_gather(my_prev, dim=0)
                self.draft_tokens[:num_reqs, i] = prev[gathered_src_idxs]
            return

        state = hidden.new_zeros(num_reqs, self.model.config.markov_rank)
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        for i in range(n_spec):
            state, bias = self.model.markov_step(state, prev, context[i])
            if self.draft_logits is None:
                prev = self.model.markov_argmax(base_logits[:, i], bias)
            else:
                logits = self.model.markov_logits(base_logits[:, i], bias)
                prev = self._sample_logits(logits, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = prev
