# SPDX-License-Identifier: Apache-2.0
"""Host-staged 2-rank all-reduce for GPUs without peer-to-peer access.

Both ranks write their partial into a pinned host buffer shared through a
/dev/shm file (mapped into both processes and registered with
cudaHostRegister), exchange per-chunk flags in the same shared memory and add
the peer's partial locally (fp32 add, round to bf16: the same math as NCCL).
The kernel is CUDA-graph capturable: the flag value (an epoch) lives in device
memory and is advanced by the kernel itself.
"""

import os
import uuid

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_SLOT_BYTES = 24 << 20  # max message size handled; larger falls back to NCCL
_MIN_BYTES = 1024
# L2 prefetch of the next GEMM's weights by extra blocks of the decode-size AR kernel (exact: cache
# hints only). VLLM_HOSTAR_L2PF=0 disables it.
_L2PF = os.environ.get("VLLM_HOSTAR_L2PF", "1") != "0"
_L2PF_BLOCKS = int(os.environ.get("VLLM_HOSTAR_L2PF_BLOCKS", "8"))
_L2PF_MAX_BYTES = int(float(os.environ.get("VLLM_HOSTAR_L2PF_MAX_MB", "88")) * (1 << 20))
_L2PF_STEP = max(1, int(os.environ.get("VLLM_HOSTAR_L2PF_STRIDE", "32")) // 16)  # bytes/prefetch
# VLLM_HOSTAR_L2PF_MODE: hint (default, the champion: prefetch hints, ~40% of the range lands) | ld (real
# ld.global.L2::cache_hint evict_last loads over the first LD_MB MB of each range: 100% resident, ~0.85 TB/s, the AR
# stretches by the HBM time beyond ~32 MB) | hybrid (loads for the first LD_MB, hints for the rest up to MAX_MB).
# Blocks for ld/hybrid: VLLM_HOSTAR_L2PF_LD_BLOCKS (default 16; fewer is much slower: loads are bandwidth-limited).
# VLLM_HOSTAR_L2PF2_MAX_MB caps prefetch2 (the AR#2 out_proj range) separately (default = MAX_MB).
_L2PF_MODE = os.environ.get("VLLM_HOSTAR_L2PF_MODE", "hint")
assert _L2PF_MODE in ("hint", "ld", "hybrid"), _L2PF_MODE
_L2PF_LD_MB = int(os.environ.get("VLLM_HOSTAR_L2PF_LD_MB", "32"))
_L2PF_LD_BLOCKS = int(os.environ.get("VLLM_HOSTAR_L2PF_LD_BLOCKS", "16"))
_L2PF2_MAX_BYTES = int(float(os.environ.get("VLLM_HOSTAR_L2PF2_MAX_MB", "-1")) * (1 << 20)) if float(os.environ.get("VLLM_HOSTAR_L2PF2_MAX_MB", "-1")) >= 0 else -1
# Gate L2 prefetch to decode/verify sizes (<=512 KiB); larger prefill chunks are
# compute-bound and lose ~3-4% when extra prefetch blocks compete for SMs/L2.
_L2PF_MSG_MAX = int(os.environ.get("VLLM_HOSTAR_L2PF_MSG_MAX", "524288"))
# Bitwise-lossless re-encoding of the AR payload on the PCIe hop (per 32 bf16 values: max-exponent
# byte + sign/7-bit mantissa + 4-bit exponent offset, raw fallback per block; ~0.77 of the bytes).
# The peer's decoded partial is bit-identical, so the reduction is unchanged. VLLM_HOSTAR_COMP=0
# disables it; messages below VLLM_HOSTAR_COMP_MIN_BYTES stay raw.
_COMP = os.environ.get("VLLM_HOSTAR_COMP", "1") != "0"
_COMP_MIN = int(os.environ.get("VLLM_HOSTAR_COMP_MIN_BYTES", "0"))
_mod = None


def _load_ext():
    global _mod
    if _mod is not None:
        return _mod
    from torch.utils.cpp_extension import load

    if "TORCH_EXTENSIONS_DIR" not in os.environ:
        os.environ["TORCH_EXTENSIONS_DIR"] = os.path.join(
            envs.VLLM_CACHE_ROOT, "torch_extensions"
        )
    import hashlib

    src = os.path.join(os.path.dirname(__file__), "host_staged_ar.cu")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:10]
    # One build per source version: copies with different sources sharing the
    # extensions dir don't rebuild over each other.
    name = f"vllm_host_staged_ar_{tag}"
    build_dir = os.path.join(os.environ["TORCH_EXTENSIONS_DIR"], name)
    os.makedirs(build_dir, exist_ok=True)
    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    _mod = load(name, [src], build_directory=build_dir, verbose=False)
    return _mod


def _config(nbytes: int) -> tuple[int, int]:
    """(grid, chunks per writer block) as a function of message size."""
    if nbytes <= 600 * 1024:
        return 8, 1
    if nbytes <= 8 << 20:
        return 16, 4
    return 32, 8


class HostStagedAllReduce:
    _instance_made = False

    def __init__(self, group: ProcessGroup, device: torch.device):
        self.disabled = True
        self._comp_logged = False
        if HostStagedAllReduce._instance_made:
            return
        self.world_size = dist.get_world_size(group=group)
        self.rank = dist.get_rank(group=group)
        if self.world_size != 2:
            return
        HostStagedAllReduce._instance_made = True
        self.device = device
        torch.cuda.set_device(device)
        # Compile/load on rank 0 first so a cold TORCH_EXTENSIONS_DIR never races.
        if self.rank == 0:
            mod = _load_ext()
        dist.barrier(group=group)
        if self.rank != 0:
            mod = _load_ext()
        # rank 0 creates the file; both map it; unlink once both have mapped.
        name = [f"/dev/shm/vllm_hostar_{os.getpid()}_{uuid.uuid4().hex}"]
        dist.broadcast_object_list(name, src=dist.get_process_group_ranks(group)[0],
                                   group=group)
        path = name[0]
        if self.rank == 0:
            mod.init(path, _SLOT_BYTES, 0, True)
        dist.barrier(group=group)
        if self.rank == 1:
            mod.init(path, _SLOT_BYTES, 1, False)
        dist.barrier(group=group)
        if self.rank == 0:
            os.unlink(path)
        self.mod = mod
        self.disabled = False
        trace = os.environ.get("VLLM_HOSTAR_TRACE")  # test-only: path prefix
        if trace:
            self._start_trace(trace)
        logger.info("Host-staged all-reduce (no-P2P, 2 ranks) enabled")

    def _start_trace(self, prefix: str):
        """Test-only: stamp every call into a device ring; dump it to
        <prefix>.rank<r>.npy once <prefix>.dump exists."""
        import threading
        import time

        import numpy as np

        self.mod.trace_enable(1 << 19)
        rank = self.rank

        def watch():
            while not os.path.exists(prefix + ".dump"):
                time.sleep(0.5)
            np.save(f"{prefix}.rank{rank}.npy", self.mod.trace_dump().numpy())
            logger.info("host AR trace dumped (rank %d)", rank)

        threading.Thread(target=watch, daemon=True).start()
        logger.warning("Host-staged AR TRACE enabled (test-only): %s", prefix)

    def should_use(self, inp: torch.Tensor) -> bool:
        if self.disabled or inp.dtype != torch.bfloat16 or not inp.is_cuda:
            return False
        nbytes = inp.numel() * inp.element_size()
        return (
            _MIN_BYTES <= nbytes <= _SLOT_BYTES
            and nbytes % 16 == 0
            and inp.is_contiguous()
        )

    def all_reduce(
        self,
        inp: torch.Tensor,
        prefetch: torch.Tensor | None = None,
        prefetch2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = torch.empty_like(inp)
        nbytes = inp.numel() * 2
        grid, k = _config(nbytes)
        mode = 20 if (_COMP and nbytes >= _COMP_MIN) else 4
        if mode == 20 and not self._comp_logged:
            self._comp_logged = True
            logger.info("Host-staged AR: lossless payload compression on (first message %d B)", nbytes)
        if (
            prefetch is not None
            and _L2PF
            and _L2PF_BLOCKS > 0
            and nbytes <= _L2PF_MSG_MAX
            and prefetch.is_cuda
            and prefetch.device == inp.device
        ):
            if _L2PF_MODE == "hint":
                blocks, pfb, ld_u, ld_mb = _L2PF_BLOCKS, _L2PF_MAX_BYTES, 0, 0
            else:
                blocks, ld_u, ld_mb = _L2PF_LD_BLOCKS, 8, _L2PF_LD_MB
                pfb = _L2PF_LD_MB << 20 if _L2PF_MODE == "ld" else _L2PF_MAX_BYTES
            pf2b = _L2PF2_MAX_BYTES
            if _L2PF_MODE == "ld" and (pf2b < 0 or pf2b > pfb):
                pf2b = pfb
            self.mod.allreduce_pf(
                inp, out, grid, k, 512, mode, prefetch, pfb, blocks, _L2PF_STEP,
                prefetch2 if prefetch2 is not None and prefetch2.is_cuda else None,
                pf2b, ld_u, ld_mb,
            )
        else:
            self.mod.allreduce(inp, out, grid, k, 512, mode)
        return out

    def should_use_all_gather(self, inp: torch.Tensor, dim: int) -> bool:
        if self.disabled or not inp.is_cuda or not inp.is_contiguous():
            return False
        nbytes = inp.numel() * inp.element_size()
        inner = 1
        for s in inp.shape[dim:]:
            inner *= s
        return (
            16 <= nbytes <= _SLOT_BYTES
            and nbytes % 16 == 0
            and (inner * inp.element_size()) % 16 == 0
        )

    def all_gather(self, inp: torch.Tensor, dim: int) -> torch.Tensor:
        """Exact copy-based all-gather of two shards along `dim` (dim >= 0)."""
        shape = list(inp.shape)
        inner = 1
        for s in shape[dim:]:
            inner *= s
        shape[dim] *= 2
        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
        grid, k = _config(inp.numel() * inp.element_size())
        self.mod.allgather(inp, out, grid, k, 512, inner * inp.element_size())
        return out

    def should_use_all_to_all2(
        self, logits_shard: torch.Tensor, send_splits: list[int], num_local_rows: int
    ) -> bool:
        if self.disabled or len(send_splits) != 2 or not logits_shard.is_cuda:
            return False
        if logits_shard.dim() != 2 or not logits_shard.is_contiguous():
            return False
        row_bytes = logits_shard.shape[1] * logits_shard.element_size()
        if row_bytes == 0 or row_bytes % 16 != 0:
            return False
        max_rows = max(send_splits[0], send_splits[1])
        return max_rows * row_bytes <= _SLOT_BYTES

    def all_to_all_vocab_shards(
        self, logits_shard: torch.Tensor, send_splits: list[int], num_local_rows: int
    ) -> torch.Tensor:
        """Exact 2-rank vocab-shard all-to-all returning [num_local_rows, 2 * shard_width]."""
        shard_width = logits_shard.shape[1]
        row_bytes = shard_width * logits_shard.element_size()
        s0 = send_splits[0]
        if self.rank == 0:
            keep_x = logits_shard[:s0]
            send_x = logits_shard[s0:]
        else:
            send_x = logits_shard[:s0]
            keep_x = logits_shard[s0:]
        out = logits_shard.new_empty(num_local_rows, 2 * shard_width)
        max_bytes = max(send_splits[0], send_splits[1]) * row_bytes
        grid, k = _config(max(max_bytes, 16))
        self.mod.alltoall2(send_x, keep_x, out, row_bytes, grid, k, 512)
        return out
