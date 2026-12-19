# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stateful no-recompute KV-cache span eviction for multi-turn agent sessions.

Maintains pinned PagedAttention block tables per `session_id` across turns,
projects exact character-level deletions onto cached token positions using
birth-time offset mappings, and plans alias-safe GPU slot compaction across
all KV cache groups (FullAttention, SWA-1024, and InklingConvState) while
enforcing the 1,024-token SWA horizon (`end <= L_reconciled - 1024`),
Copy-on-Write (CoW), and Automatic Prefix Caching (APC) hash safety.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Guaranteed SWA-1024 + relative-bias horizon: only spans ending at or before
# `L_reconciled - SWA_HORIZON` are physically evicted.
SWA_HORIZON = 1024
COMPACT_CHUNK_SIZE = 8192


@dataclass
class SessionMessageEntry:
    """Live surviving tokens and retained birth char spans for one message."""

    msg_idx: int
    role: str
    tokens: list[int]
    # For role == "tool": parallel to `tokens`, original birth (c0, c1) char
    # span in original messages[msg_idx]["content"], or None for framing tokens.
    char_spans: list[tuple[int, int] | None] | None = None

    def clone(self) -> "SessionMessageEntry":
        return SessionMessageEntry(
            msg_idx=self.msg_idx,
            role=self.role,
            tokens=list(self.tokens),
            char_spans=list(self.char_spans) if self.char_spans is not None else None,
        )


@dataclass
class SessionState:
    """Pinned KV state and telemetry for an active agent session."""

    session_id: str
    last_active_ts: float
    # Pinned blocks per kv_cache_group (null_block for skipped leading SWA slots)
    blocks: list[list[KVCacheBlock]]
    # Number of valid computed tokens in `blocks`
    num_cached_tokens: int
    # Prompt length P_{t-1} of the turn that produced `blocks`
    prefill_len: int
    # Computed generated tokens G_{t-1}[:L_cached - P_{t-1}]
    generated_tokens: list[int]
    # Uncomputed trailing generated tokens G_{t-1}[L_cached - P_{t-1}:]
    # (typically the final EOS / <|content_model_end_sampling|> token)
    trailing_generated_tokens: list[int] = field(default_factory=list)
    # Optional SWA/conv fallback checkpoint at P_{t-1} (groups 0..N-1)
    prefill_ckpt_blocks: list[list[KVCacheBlock]] | None = None
    # Leading tokens before messages[0] (e.g., tool_declare)
    prefix_tokens: list[int] = field(default_factory=list)
    # Per-message entries covering [len(prefix_tokens) .. P_{t-1})
    messages: list[SessionMessageEntry] = field(default_factory=list)
    # True once any span has been physically evicted in this session
    has_evicted: bool = False
    # Cumulative telemetry
    turns: int = 0
    peak_live_blocks_g11: int = 0
    sum_live_blocks_g11: int = 0
    total_evicted_tokens: int = 0
    total_reclaimed_blocks_g11: int = 0
    total_prefilled_tokens: int = 0
    total_suffix_reprefilled_tokens: int = 0
    total_compactions: int = 0
    session_resets: int = 0
    last_compaction_ms: float = 0.0

    def to_telemetry_dict(self) -> dict[str, Any]:
        mean_live = (
            self.sum_live_blocks_g11 / self.turns if self.turns > 0 else 0.0
        )
        return {
            "session_id": self.session_id,
            "turns": self.turns,
            "num_cached_tokens": self.num_cached_tokens,
            "peak_live_blocks_g11": self.peak_live_blocks_g11,
            "mean_live_blocks_g11": round(mean_live, 2),
            "total_evicted_tokens": self.total_evicted_tokens,
            "total_reclaimed_blocks_g11": self.total_reclaimed_blocks_g11,
            "total_prefilled_tokens": self.total_prefilled_tokens,
            "total_suffix_reprefilled_tokens": self.total_suffix_reprefilled_tokens,
            "total_compactions": self.total_compactions,
            "session_resets": self.session_resets,
            "has_evicted": self.has_evicted,
        }


def _token_is_deleted(
    span: tuple[int, int] | None, deleted_spans: list[tuple[int, int]]
) -> bool:
    if span is None:
        return False
    c0, c1 = span
    if c0 >= c1:
        return False
    for ds, de in deleted_spans:
        if ds <= c0 and c1 <= de:
            return True
    return False


def _get_sliding_window(mgr: SlidingWindowManager) -> int:
    sw = getattr(mgr, "sliding_window", None)
    if sw is not None:
        return int(sw)
    return int(mgr.manager_config.params.sliding_window)


def _lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _build_entries_from_meta(
    prompt_token_ids: list[int], meta: dict[str, Any]
) -> tuple[list[int], list[SessionMessageEntry]]:
    """Build (prefix_tokens, entries) from renderer-emitted message metadata."""
    msgs_meta = meta.get("messages") or []
    if not msgs_meta:
        return list(prompt_token_ids), []
    first_start = int(msgs_meta[0]["start"])
    prefix_tokens = list(prompt_token_ids[:first_start])
    entries: list[SessionMessageEntry] = []
    for m in msgs_meta:
        s = int(m["start"])
        e = int(m["end"])
        raw_spans = m.get("char_spans")
        spans: list[tuple[int, int] | None] | None = None
        if raw_spans is not None:
            spans = [
                (int(x[0]), int(x[1])) if x is not None else None
                for x in raw_spans
            ]
        entries.append(
            SessionMessageEntry(
                msg_idx=int(m["msg_idx"]),
                role=str(m["role"]),
                tokens=list(prompt_token_ids[s:e]),
                char_spans=spans,
            )
        )
    return prefix_tokens, entries


@dataclass
class PreparedSessionTurn:
    """Staged session turn awaiting `allocate_slots` success or rollback."""

    session: SessionState
    new_computed_blocks: KVCacheBlocks
    num_new_computed_tokens: int
    compact_op: dict[str, Any] | None
    reclaimed_blocks: list[KVCacheBlock]
    # Newly allocated blocks (CoW + fresh SWA/conv) to free if aborted
    newly_allocated_blocks: list[KVCacheBlock]
    # Blocks whose APC hash must be evicted before in-place GPU writes
    blocks_to_unhash: set[int]
    # Old session pinned blocks to release once request adopts them
    old_session_pins: list[KVCacheBlock]
    old_ckpt_pins: list[KVCacheBlock]
    # Updated message entries and metadata to store on commit
    new_prefix_tokens: list[int]
    new_messages: list[SessionMessageEntry]
    new_prompt_tokens: list[int]
    orig_prompt_tokens: list[int]
    evicted_tokens: int
    reclaimed_g11_blocks: int
    prefilled_tokens: int
    suffix_reprefilled_tokens: int
    disable_apc: bool

    def abort(self, block_pool: BlockPool, request: Request) -> None:
        if self.newly_allocated_blocks:
            block_pool.free_blocks(self.newly_allocated_blocks)
        request.replace_prompt_tokens(self.orig_prompt_tokens, disable_apc=False)

    def commit(
        self, block_pool: BlockPool, request: Request
    ) -> tuple[dict[str, Any] | None, list[KVCacheBlock]]:
        # Evict APC hashes on any in-place modified blocks BEFORE GPU writes.
        if self.blocks_to_unhash:
            block_pool.evict_blocks(self.blocks_to_unhash)

        # Release session's old pins on blocks that were kept (now touched by
        # add_local_computed_blocks) and on the old prefill checkpoint.
        if self.old_session_pins:
            block_pool.free_blocks(self.old_session_pins)
        if self.old_ckpt_pins:
            block_pool.free_blocks(self.old_ckpt_pins)

        # Clear session's pinned block lists until this turn finishes.
        self.session.blocks = []
        self.session.prefill_ckpt_blocks = None
        self.session.prefix_tokens = self.new_prefix_tokens
        self.session.messages = self.new_messages
        if self.evicted_tokens > 0:
            self.session.has_evicted = True
            self.session.total_compactions += 1
        self.session.total_evicted_tokens += self.evicted_tokens
        self.session.total_reclaimed_blocks_g11 += self.reclaimed_g11_blocks
        self.session.total_prefilled_tokens += self.prefilled_tokens
        self.session.total_suffix_reprefilled_tokens += (
            self.suffix_reprefilled_tokens
        )
        self.session.last_active_ts = time.monotonic()

        # Store updated entries on request so save_finished_request has them.
        request._kv_session_prefix_tokens = self.new_prefix_tokens
        request._kv_session_messages = self.new_messages
        request._kv_session_has_evicted = self.session.has_evicted
        return self.compact_op, self.reclaimed_blocks


@dataclass
class PreparedForkTurn:
    """Staged read-only KV fork awaiting `allocate_slots` success or rollback."""

    store: "SessionKVStore"
    new_computed_blocks: KVCacheBlocks
    num_new_computed_tokens: int
    prefill_tokens: int
    orig_prompt_tokens: list[int] | None
    orig_max_tokens: int | None
    orig_sp_max_tokens: int | None
    already_stitched: bool
    disable_apc: bool = True
    compact_op: dict[str, Any] | None = None
    newly_allocated_blocks: list[KVCacheBlock] = field(default_factory=list)

    def abort(self, block_pool: BlockPool, request: Request) -> None:
        if self.newly_allocated_blocks:
            block_pool.free_blocks(self.newly_allocated_blocks)
        if not self.already_stitched and self.orig_prompt_tokens is not None:
            request.replace_prompt_tokens(self.orig_prompt_tokens, disable_apc=False)
            if self.orig_max_tokens is not None:
                request.max_tokens = self.orig_max_tokens
            if (
                self.orig_sp_max_tokens is not None
                and request.sampling_params is not None
            ):
                request.sampling_params.max_tokens = self.orig_sp_max_tokens

    def commit(
        self, block_pool: BlockPool, request: Request
    ) -> tuple[dict[str, Any] | None, list[KVCacheBlock]]:
        # Never mutate the source SessionState.
        # Release extra allocation refs for any private Mamba CoW blocks
        # (add_local_computed_blocks already touched them for the fork req).
        if self.newly_allocated_blocks:
            block_pool.free_blocks(self.newly_allocated_blocks)
        if not self.already_stitched:
            request._kv_fork_stitched = True
            request._kv_fork_cached_len = self.num_new_computed_tokens
            self.store.total_forks += 1
            self.store.total_fork_cached_tokens += self.num_new_computed_tokens
            self.store.total_fork_prefill_tokens += self.prefill_tokens
        return self.compact_op, []


class SessionKVStore:
    """Manages pinned KV sessions and plans zero-recompute slot compaction."""

    def __init__(self, idle_ttl_s: float = 900.0) -> None:
        self.sessions: dict[str, SessionState] = {}
        self.completed_telemetry: dict[str, dict[str, Any]] = {}
        self._prior_telemetry: dict[str, dict[str, Any]] = {}
        self.idle_ttl_s = idle_ttl_s
        self._last_sweep_ts = time.monotonic()
        # Read-only KV fork telemetry
        self.total_forks: int = 0
        self.total_fork_cached_tokens: int = 0
        self.total_fork_prefill_tokens: int = 0
        self.total_fork_fallbacks: int = 0
        self.total_fork_defers: int = 0

    def _find_full_attn_group_id(
        self, kv_cache_manager: KVCacheManager
    ) -> int:
        managers = kv_cache_manager.coordinator.single_type_managers
        for gid in range(len(managers) - 1, -1, -1):
            if isinstance(managers[gid], FullAttentionManager):
                return gid
        for gid in range(len(managers) - 1, -1, -1):
            if not isinstance(managers[gid], (SlidingWindowManager, MambaManager)):
                return gid
        return len(managers) - 1

    def _collect_non_null(
        self, block_lists: list[list[KVCacheBlock]] | None
    ) -> list[KVCacheBlock]:
        if not block_lists:
            return []
        out: list[KVCacheBlock] = []
        for grp in block_lists:
            for b in grp:
                if not b.is_null:
                    out.append(b)
        return out

    def sweep_expired(self, block_pool: BlockPool) -> None:
        now = time.monotonic()
        if now - self._last_sweep_ts < 30.0:
            return
        self._last_sweep_ts = now
        expired = [
            sid
            for sid, st in self.sessions.items()
            if (now - st.last_active_ts) > self.idle_ttl_s
        ]
        for sid in expired:
            logger.info("Expiring idle KV session %s", sid)
            self.free_session(sid, block_pool)

    def free_session(
        self, session_id: str, block_pool: BlockPool, *, is_reset: bool = False
    ) -> dict[str, Any] | None:
        st = self.sessions.pop(session_id, None)
        if st is None:
            if not is_reset:
                prior = self._prior_telemetry.pop(session_id, None)
                if prior is not None:
                    mean_live = (
                        prior["sum_live_blocks_g11"] / prior["turns"]
                        if prior["turns"] > 0
                        else 0.0
                    )
                    telem = {
                        "session_id": session_id,
                        "turns": prior["turns"],
                        "num_cached_tokens": 0,
                        "peak_live_blocks_g11": prior["peak_live_blocks_g11"],
                        "mean_live_blocks_g11": round(mean_live, 2),
                        "total_evicted_tokens": prior["total_evicted_tokens"],
                        "total_reclaimed_blocks_g11": prior["total_reclaimed_blocks_g11"],
                        "total_prefilled_tokens": prior["total_prefilled_tokens"],
                        "total_suffix_reprefilled_tokens": prior[
                            "total_suffix_reprefilled_tokens"
                        ],
                        "total_compactions": prior["total_compactions"],
                        "session_resets": prior["session_resets"],
                        "has_evicted": prior["has_evicted"],
                    }
                    self.completed_telemetry[session_id] = telem
                    return telem
            return self.completed_telemetry.get(session_id)
        pins = self._collect_non_null(st.blocks) + self._collect_non_null(
            st.prefill_ckpt_blocks
        )
        if pins:
            block_pool.free_blocks(pins)
        st.blocks = []
        st.prefill_ckpt_blocks = None
        telem = st.to_telemetry_dict()
        if is_reset:
            saved_tool_spans: dict[
                int, tuple[list[int], list[tuple[int, int] | None]]
            ] = {}
            prev_prior = self._prior_telemetry.get(session_id)
            if prev_prior and prev_prior.get("saved_tool_spans"):
                saved_tool_spans.update(prev_prior["saved_tool_spans"])
            for m in st.messages:
                if m.role == "tool" and m.char_spans is not None:
                    saved_tool_spans[m.msg_idx] = (list(m.tokens), list(m.char_spans))
            self._prior_telemetry[session_id] = {
                "turns": st.turns,
                "peak_live_blocks_g11": st.peak_live_blocks_g11,
                "sum_live_blocks_g11": st.sum_live_blocks_g11,
                "total_evicted_tokens": st.total_evicted_tokens,
                "total_reclaimed_blocks_g11": st.total_reclaimed_blocks_g11,
                "total_prefilled_tokens": st.total_prefilled_tokens,
                "total_suffix_reprefilled_tokens": st.total_suffix_reprefilled_tokens,
                "total_compactions": st.total_compactions,
                "session_resets": st.session_resets + 1,
                "has_evicted": st.has_evicted,
                "saved_tool_spans": saved_tool_spans,
            }
        else:
            self._prior_telemetry.pop(session_id, None)
            self.completed_telemetry[session_id] = telem
        return telem

    def free_all_sessions(self, block_pool: BlockPool) -> dict[str, Any]:
        freed: dict[str, Any] = {}
        for sid in list(self.sessions.keys()):
            freed[sid] = self.free_session(sid, block_pool)
        return freed

    def get_stats(self, block_pool: BlockPool) -> dict[str, Any]:
        total_blocks = block_pool.num_gpu_blocks - 1  # exclude null_block
        free_blocks = block_pool.get_num_free_blocks()
        return {
            "total_blocks": total_blocks,
            "num_free_blocks": free_blocks,
            "num_used_blocks": total_blocks - free_blocks,
            "usage_pct": round(block_pool.get_usage() * 100.0, 4),
            "total_forks": self.total_forks,
            "total_fork_cached_tokens": self.total_fork_cached_tokens,
            "total_fork_prefill_tokens": self.total_fork_prefill_tokens,
            "total_fork_fallbacks": self.total_fork_fallbacks,
            "total_fork_defers": self.total_fork_defers,
            "active_sessions": {
                sid: st.to_telemetry_dict()
                for sid, st in self.sessions.items()
            },
            "completed_sessions": dict(self.completed_telemetry),
        }

    def shed_idle_prefill_ckpts(
        self,
        block_pool: BlockPool,
        exclude_sid: str | None = None,
        exclude_sids: set[str] | None = None,
    ) -> bool:
        """Tier-0 zero-reset OOM relief: shed idle `prefill_ckpt_blocks` only."""
        excluded = set(exclude_sids) if exclude_sids else set()
        if exclude_sid is not None:
            excluded.add(exclude_sid)
        ckpt_candidates = [
            (st.last_active_ts, sid)
            for sid, st in self.sessions.items()
            if sid not in excluded and st.prefill_ckpt_blocks
        ]
        if not ckpt_candidates:
            return False
        ckpt_candidates.sort()
        shed_any = False
        for _, victim_sid in ckpt_candidates:
            st = self.sessions[victim_sid]
            pins = self._collect_non_null(st.prefill_ckpt_blocks)
            st.prefill_ckpt_blocks = None
            if pins:
                block_pool.free_blocks(pins)
                shed_any = True
        if shed_any:
            logger.info(
                "KV pressure guard (Tier 0): shed prefill_ckpt_blocks from %d idle sessions",
                len(ckpt_candidates),
            )
        return shed_any

    def evict_oldest_idle_session(
        self,
        block_pool: BlockPool,
        exclude_sid: str | None = None,
        exclude_sids: set[str] | None = None,
    ) -> bool:
        """Emergency OOM valve: free idle KV blocks in 3 progressive tiers.

        Tier 0 (zero-reset): shed `prefill_ckpt_blocks` from idle sessions first
          (frees 40-85 SWA blocks/session on Gemma 4 without resetting any session!).
        Tier 1 (APC-preserving): evict un-evicted (`has_evicted=False`) idle
          sessions (their full prefix hashes remain in global APC LRU).
        Tier 2 (last resort): evict oldest compacted (`has_evicted=True`) idle session.
        """
        if self.shed_idle_prefill_ckpts(
            block_pool, exclude_sid=exclude_sid, exclude_sids=exclude_sids
        ):
            return True
        excluded = set(exclude_sids) if exclude_sids else set()
        if exclude_sid is not None:
            excluded.add(exclude_sid)

        candidates = [
            (1 if st.has_evicted else 0, st.last_active_ts, sid)
            for sid, st in self.sessions.items()
            if sid not in excluded and (st.blocks or st.prefill_ckpt_blocks)
        ]
        if not candidates:
            return False
        candidates.sort()
        victim_sid = candidates[0][2]
        logger.warning(
            "KV pressure guard: evicting idle pinned session %s (has_evicted=%s)",
            victim_sid,
            bool(candidates[0][0]),
        )
        self.free_session(victim_sid, block_pool, is_reset=True)
        return True

    @staticmethod
    def _trim_group_blocks(
        mgr: Any,
        grp: Sequence[KVCacheBlock],
        l_tokens: int,
        null_block: KVCacheBlock,
    ) -> list[KVCacheBlock]:
        """Keep only live blocks up to `l_tokens`, replacing pre-window SWA/conv/mamba blocks with null_block."""
        if isinstance(mgr, MambaManager):
            if not grp or l_tokens <= 0:
                return []
            if not getattr(mgr, "prefix_caching", False):
                return [grp[0]]
            live_idx = (l_tokens - 1) // mgr.block_size
            if live_idx >= len(grp):
                n_blks = min(cdiv(l_tokens, mgr.block_size), len(grp))
                return list(grp[:n_blks])
            return [null_block] * live_idx + [grp[live_idx]]
        n_blks = min(cdiv(l_tokens, mgr.block_size), len(grp))
        if isinstance(mgr, SlidingWindowManager):
            exact_skip = min(mgr.get_num_skipped_tokens(l_tokens) // mgr.block_size, n_blks)
            # Only keep 1 extra rollback cushion block for tiny conv windows (sw<=64);
            # large SWA windows (e.g. Gemma 4 sw=1024 across 5 groups) use exact_skip.
            if _get_sliding_window(mgr) > 64:
                skip_blks = exact_skip
            else:
                skip_blks = max(0, exact_skip - 1)
            return [null_block] * skip_blks + list(grp[skip_blks:n_blks])
        return list(grp[:n_blks])

    def save_prefill_checkpoint(
        self, request: Request, kv_cache_manager: KVCacheManager
    ) -> None:
        """Pin live in-window SWA/conv blocks at P_{t-1} unless KV pool is already under pressure.

        At low/medium load (<80% KV), keeping prefill_ckpt_blocks prevents costly
        FormatError rollback resets on Gemma 4. Under KV pressure (>=80% usage),
        skip pinning large SWA checkpoints (>32 blocks) and Tier-0 eviction sheds
        any existing idle prefill_ckpt_blocks before evicting sessions.
        """
        sid = request.kv_session_id
        if not sid or request._kv_session_ckpt_saved:
            return
        request._kv_session_ckpt_saved = True
        blocks = kv_cache_manager.get_blocks(request.request_id)
        if not blocks.blocks:
            return
        managers = kv_cache_manager.coordinator.single_type_managers
        null_blk = kv_cache_manager.block_pool.null_block
        ckpt: list[list[KVCacheBlock]] = []
        to_touch: list[KVCacheBlock] = []
        for gid, grp in enumerate(blocks.blocks):
            if isinstance(managers[gid], SlidingWindowManager):
                grp_copy = self._trim_group_blocks(
                    managers[gid], grp, request.num_prompt_tokens, null_blk
                )
                ckpt.append(grp_copy)
                for b in grp_copy:
                    if not b.is_null:
                        to_touch.append(b)
            else:
                ckpt.append([])
        if len(to_touch) > 32 and kv_cache_manager.block_pool.get_usage() >= 0.92:
            request._kv_session_ckpt_blocks = None
            return
        if to_touch:
            kv_cache_manager.block_pool.touch(to_touch)
        request._kv_session_ckpt_blocks = ckpt

    def save_finished_request(
        self, request: Request, kv_cache_manager: KVCacheManager
    ) -> None:
        """Snapshot live KV blocks of a finished session turn before free()."""
        sid = request.kv_session_id
        if not sid or request.num_computed_tokens <= 0:
            # Release any prefill checkpoint if request aborted early
            if request._kv_session_ckpt_blocks:
                pins = self._collect_non_null(request._kv_session_ckpt_blocks)
                if pins:
                    kv_cache_manager.block_pool.free_blocks(pins)
                request._kv_session_ckpt_blocks = None
            return

        blocks = kv_cache_manager.get_blocks(request.request_id)
        if not blocks.blocks:
            return

        managers = kv_cache_manager.coordinator.single_type_managers
        # Under async scheduling, `num_computed_tokens` includes in-flight
        # placeholder tokens not yet finalized; also exclude the final
        # uncomputed EOS/stop token which was never fed as model input.
        in_flight = getattr(request, "num_in_flight_tokens", 0)
        l_cached = max(0, request.num_computed_tokens - in_flight)
        if request.output_token_ids:
            max_finalized = request.num_prompt_tokens + len(request.output_token_ids) - 1
            l_cached = min(l_cached, max_finalized)
        if l_cached <= 0:
            return
        null_blk = kv_cache_manager.block_pool.null_block
        pinned_groups: list[list[KVCacheBlock]] = []
        to_touch: list[KVCacheBlock] = []
        for gid, grp in enumerate(blocks.blocks):
            grp_copy = self._trim_group_blocks(
                managers[gid], grp, l_cached, null_blk
            )
            pinned_groups.append(grp_copy)
            for b in grp_copy:
                if not b.is_null:
                    to_touch.append(b)
        if to_touch:
            kv_cache_manager.block_pool.touch(to_touch)

        full_gid = self._find_full_attn_group_id(kv_cache_manager)
        live_g11 = sum(1 for b in pinned_groups[full_gid] if not b.is_null)

        # Computed generated tokens (excluding the final uncomputed stop token)
        n_gen_computed = max(0, l_cached - request.num_prompt_tokens)
        gen_tokens = list(request.output_token_ids[:n_gen_computed])
        trailing_gen_tokens = list(request.output_token_ids[n_gen_computed:])

        # Prefix & message entries
        if request._kv_session_messages is not None:
            prefix_tokens = request._kv_session_prefix_tokens or []
            msg_entries = request._kv_session_messages
        elif request.kv_session_meta is not None:
            prompt_ids = list(request.prompt_token_ids or [])
            prefix_tokens, msg_entries = _build_entries_from_meta(
                prompt_ids, request.kv_session_meta
            )
        else:
            prefix_tokens = list(request.prompt_token_ids or [])
            msg_entries = []

        prev = self.sessions.get(sid)
        if prev is not None:
            # Free any lingering old pins
            old_pins = self._collect_non_null(prev.blocks) + self._collect_non_null(
                prev.prefill_ckpt_blocks
            )
            if old_pins:
                kv_cache_manager.block_pool.free_blocks(old_pins)
            prev.blocks = pinned_groups
            prev.num_cached_tokens = l_cached
            prev.prefill_len = request.num_prompt_tokens
            prev.generated_tokens = gen_tokens
            prev.trailing_generated_tokens = trailing_gen_tokens
            prev.prefill_ckpt_blocks = request._kv_session_ckpt_blocks
            prev.prefix_tokens = prefix_tokens
            prev.messages = msg_entries
            prev.last_active_ts = time.monotonic()
            prev.turns += 1
            prev.peak_live_blocks_g11 = max(prev.peak_live_blocks_g11, live_g11)
            prev.sum_live_blocks_g11 += live_g11
        else:
            prior = self._prior_telemetry.pop(sid, None)
            if prior is not None:
                saved_spans = prior.get("saved_tool_spans") or {}
                if saved_spans:
                    for entry in msg_entries:
                        if entry.role == "tool" and entry.char_spans is None:
                            saved = saved_spans.get(entry.msg_idx)
                            if saved is not None and saved[0] == entry.tokens:
                                entry.char_spans = list(saved[1])
                self.sessions[sid] = SessionState(
                    session_id=sid,
                    last_active_ts=time.monotonic(),
                    blocks=pinned_groups,
                    num_cached_tokens=l_cached,
                    prefill_len=request.num_prompt_tokens,
                    generated_tokens=gen_tokens,
                    trailing_generated_tokens=trailing_gen_tokens,
                    prefill_ckpt_blocks=request._kv_session_ckpt_blocks,
                    prefix_tokens=prefix_tokens,
                    messages=msg_entries,
                    has_evicted=bool(prior["has_evicted"] or request._kv_session_has_evicted),
                    turns=prior["turns"] + 1,
                    peak_live_blocks_g11=max(prior["peak_live_blocks_g11"], live_g11),
                    sum_live_blocks_g11=prior["sum_live_blocks_g11"] + live_g11,
                    total_evicted_tokens=prior["total_evicted_tokens"],
                    total_reclaimed_blocks_g11=prior["total_reclaimed_blocks_g11"],
                    total_prefilled_tokens=prior["total_prefilled_tokens"] + request.num_prompt_tokens,
                    total_suffix_reprefilled_tokens=prior["total_suffix_reprefilled_tokens"],
                    total_compactions=prior["total_compactions"],
                    session_resets=prior["session_resets"],
                )
            else:
                self.sessions[sid] = SessionState(
                    session_id=sid,
                    last_active_ts=time.monotonic(),
                    blocks=pinned_groups,
                    num_cached_tokens=l_cached,
                    prefill_len=request.num_prompt_tokens,
                    generated_tokens=gen_tokens,
                    trailing_generated_tokens=trailing_gen_tokens,
                    prefill_ckpt_blocks=request._kv_session_ckpt_blocks,
                    prefix_tokens=prefix_tokens,
                    messages=msg_entries,
                    has_evicted=bool(request._kv_session_has_evicted),
                    turns=1,
                    peak_live_blocks_g11=live_g11,
                    sum_live_blocks_g11=live_g11,
                    total_prefilled_tokens=request.num_prompt_tokens,
                )
        request._kv_session_ckpt_blocks = None

    def prepare_request(
        self,
        request: Request,
        kv_cache_manager: KVCacheManager,
    ) -> PreparedSessionTurn | str | None:
        """Prepare a waiting request belonging to an active session.

        Returns:
          - `None`: cold start (first turn of session) or incompatible shape ->
            fall back to stock vLLM path.
          - `"DEFER"`: temporarily not enough free blocks for compaction ->
            scheduler should defer this request to a later step.
          - `PreparedSessionTurn`: ready to pass to `allocate_slots`.
        """
        sid = request.kv_session_id
        if not sid:
            return None
        session = self.sessions.get(sid)
        if session is None or not session.blocks:
            # Cold start (Turn 0): track initial meta on request and use stock path
            return None
        meta = request.kv_session_meta
        if meta is None or request.prompt_token_ids is None:
            return None

        orig_prompt = list(request.prompt_token_ids)
        in_prefix, in_entries = _build_entries_from_meta(orig_prompt, meta)
        m_prev = len(session.messages)
        if len(in_entries) < m_prev or in_prefix != session.prefix_tokens:
            # Conversation was reset or incompatible -> free old session & cold start
            logger.warning(
                "kv_session %s reset (prefix/entries mismatch): len_in=%d m_prev=%d "
                "prefix_eq=%s len_in_prefix=%d len_sess_prefix=%d",
                sid,
                len(in_entries),
                m_prev,
                in_prefix == session.prefix_tokens,
                len(in_prefix),
                len(session.prefix_tokens),
            )
            self.free_session(sid, kv_cache_manager.block_pool, is_reset=True)
            return None

        # Verify roles match for existing messages
        for i in range(m_prev):
            if in_entries[i].role != session.messages[i].role:
                logger.warning(
                    "kv_session %s reset (role mismatch at idx=%d): in=%s sess=%s",
                    sid,
                    i,
                    in_entries[i].role,
                    session.messages[i].role,
                )
                self.free_session(sid, kv_cache_manager.block_pool, is_reset=True)
                return None

        # 1. Reconcile assistant message G_{t-1} at index m_prev (if present)
        managers = kv_cache_manager.coordinator.single_type_managers
        block_pool = kv_cache_manager.block_pool
        has_mamba = any(isinstance(m, MambaManager) for m in managers)
        has_swa = any(isinstance(m, SlidingWindowManager) for m in managers)
        use_ckpt = False
        if len(in_entries) > m_prev and in_entries[m_prev].role == "assistant":
            asst_in = in_entries[m_prev].tokens
            lcp = _lcp_len(asst_in, session.generated_tokens)
            l_reconciled = session.prefill_len + lcp
            tito_reconciled = False
            if (
                (has_mamba or (has_swa and session.prefill_ckpt_blocks is None))
                and l_reconciled < session.num_cached_tokens
                and session.generated_tokens
            ):
                # Mamba/GDN recurrent state (and uncheckpointed large-SWA windows)
                # cannot roll back past their window without reset. Chat-template
                # round-tripping (e.g., Qwen |trim or Gemma4 whitespace) can alter
                # 1-2 tokens inside asst_in even though the assistant message was
                # not modified. Preserve exact generated tokens (TITO) when lengths
                # closely match.
                g_full = list(session.generated_tokens) + list(
                    session.trailing_generated_tokens
                )
                if abs(len(asst_in) - len(g_full)) <= max(64, len(g_full) // 10):
                    stop_toks = list(session.trailing_generated_tokens)
                    post_stop_suffix: list[int] = []
                    if stop_toks:
                        search_start = max(0, len(asst_in) - 16)
                        stop_len = len(stop_toks)
                        for pos in range(len(asst_in) - stop_len, search_start - 1, -1):
                            if asst_in[pos : pos + stop_len] == stop_toks:
                                post_stop_suffix = list(asst_in[pos + stop_len :])
                                break
                    l_reconciled = session.num_cached_tokens
                    reconciled_asst = g_full + post_stop_suffix
                    tail_tokens = stop_toks + post_stop_suffix
                    for e in in_entries[m_prev + 1 :]:
                        tail_tokens.extend(e.tokens)
                    new_messages_tail = [e.clone() for e in in_entries[m_prev:]]
                    new_messages_tail[0].tokens = reconciled_asst
                    tito_reconciled = True
                    logger.debug(
                        "kv_session %s TITO assistant reconcile: "
                        "lcp=%d/%d len_in=%d len_g=%d post_stop=%d",
                        sid,
                        lcp,
                        len(session.generated_tokens),
                        len(asst_in),
                        len(g_full),
                        len(post_stop_suffix),
                    )
            if not tito_reconciled:
                if l_reconciled < session.num_cached_tokens:
                    # Check if rolling back breaks any SlidingWindow group
                    for gid, mgr in enumerate(managers):
                        if isinstance(mgr, SlidingWindowManager):
                            w_keep = min(_get_sliding_window(mgr) - 1, l_reconciled)
                            if w_keep > 0:
                                start_blk = (l_reconciled - w_keep) // mgr.block_size
                                if (
                                    start_blk >= len(session.blocks[gid])
                                    or session.blocks[gid][start_blk].is_null
                                ):
                                    use_ckpt = True
                                    break
                    if use_ckpt:
                        if session.prefill_ckpt_blocks is not None:
                            l_reconciled = session.prefill_len
                            lcp = 0
                        else:
                            # Cannot roll back safely; cold start
                            logger.warning(
                                "kv_session %s reset (SWA rollback without ckpt): "
                                "l_reconciled=%d num_cached=%d",
                                sid,
                                l_reconciled,
                                session.num_cached_tokens,
                            )
                            self.free_session(sid, block_pool, is_reset=True)
                            return None
                # Tail tokens to prefill: remainder of assistant message + all newer messages
                tail_tokens = list(asst_in[lcp:])
                for e in in_entries[m_prev + 1 :]:
                    tail_tokens.extend(e.tokens)
                new_messages_tail = [e.clone() for e in in_entries[m_prev:]]
        else:
            # No new assistant message (e.g. user appended directly)
            if session.generated_tokens:
                if session.prefill_ckpt_blocks is not None:
                    use_ckpt = True
                    l_reconciled = session.prefill_len
                else:
                    logger.warning(
                        "kv_session %s reset (no new assistant msg, no ckpt): "
                        "len_gen=%d",
                        sid,
                        len(session.generated_tokens),
                    )
                    self.free_session(sid, block_pool, is_reset=True)
                    return None
            else:
                l_reconciled = session.num_cached_tokens
            tail_tokens = []
            for e in in_entries[m_prev:]:
                tail_tokens.extend(e.tokens)
            new_messages_tail = [e.clone() for e in in_entries[m_prev:]]

        # Mamba/GDN recurrent states mutate in-place during decode and cannot be
        # rolled back to an earlier token position; fall back to cold APC prefill.
        if has_mamba and (use_ckpt or l_reconciled < session.num_cached_tokens):
            logger.warning(
                "kv_session %s reset (mamba rollback): use_ckpt=%s "
                "l_reconciled=%d num_cached=%d",
                sid,
                use_ckpt,
                l_reconciled,
                session.num_cached_tokens,
            )
            self.free_session(sid, block_pool, is_reset=True)
            return None

        # 2. Apply exact char-span deletions on past tool messages satisfying
        #    the SWA horizon (`msg_tok_end <= l_reconciled - swa_horizon`).
        kv_edits: dict[int, list[tuple[int, int]]] = request.kv_session_edits or {}
        swa_horizon = max(
            (
                _get_sliding_window(m)
                for m in managers
                if isinstance(m, SlidingWindowManager)
            ),
            default=SWA_HORIZON,
        )
        swa_horizon = max(SWA_HORIZON, swa_horizon)
        horizon_limit = l_reconciled - swa_horizon

        updated_prev_msgs: list[SessionMessageEntry] = []
        # Lazily construct surviving_positions only if at least 1 token is evicted
        surviving_positions: list[int] | None = None
        cur_pos = len(session.prefix_tokens)
        first_deleted_pos: int | None = None
        evicted_tokens = 0

        for entry in session.messages:
            n_tok = len(entry.tokens)
            msg_start = cur_pos
            msg_end = cur_pos + n_tok
            cur_pos = msg_end

            del_spans = kv_edits.get(entry.msg_idx)
            if (
                del_spans
                and entry.role == "tool"
                and entry.char_spans is not None
                and msg_end <= horizon_limit
            ):
                new_toks: list[int] = []
                new_spans: list[tuple[int, int] | None] = []
                kept_rel: list[int] = []
                msg_evicted = 0
                for k, (tid, cspan) in enumerate(
                    zip(entry.tokens, entry.char_spans)
                ):
                    if _token_is_deleted(cspan, del_spans):
                        if first_deleted_pos is None:
                            first_deleted_pos = msg_start + k
                        msg_evicted += 1
                    else:
                        new_toks.append(tid)
                        new_spans.append(cspan)
                        kept_rel.append(msg_start + k)
                if msg_evicted > 0:
                    if surviving_positions is None:
                        surviving_positions = list(range(msg_start))
                    surviving_positions.extend(kept_rel)
                    evicted_tokens += msg_evicted
                    updated_prev_msgs.append(
                        SessionMessageEntry(
                            msg_idx=entry.msg_idx,
                            role=entry.role,
                            tokens=new_toks,
                            char_spans=new_spans,
                        )
                    )
                else:
                    if surviving_positions is not None:
                        surviving_positions.extend(range(msg_start, msg_end))
                    updated_prev_msgs.append(entry)
            else:
                if surviving_positions is not None:
                    surviving_positions.extend(range(msg_start, msg_end))
                updated_prev_msgs.append(entry)

        # Keep all reconciled generated tokens [prefill_len .. l_reconciled) intact
        if surviving_positions is not None:
            if l_reconciled > cur_pos:
                surviving_positions.extend(range(cur_pos, l_reconciled))
            l_new = len(surviving_positions)
            assert l_new == l_reconciled - evicted_tokens
        else:
            l_new = l_reconciled
            assert evicted_tokens == 0

        # Build compacted prompt token sequence: S_compacted + tail_tokens
        compacted_prefix: list[int] = list(session.prefix_tokens)
        for e in updated_prev_msgs:
            compacted_prefix.extend(e.tokens)
        if l_reconciled > session.prefill_len:
            compacted_prefix.extend(
                session.generated_tokens[: l_reconciled - session.prefill_len]
            )
        assert len(compacted_prefix) == l_new

        # Ensure at least 1 token to prefill (vLLM invariant)
        if not tail_tokens:
            if l_new == 0 or has_mamba:
                logger.warning(
                    "kv_session %s reset (empty tail_tokens): l_new=%d has_mamba=%s",
                    sid,
                    l_new,
                    has_mamba,
                )
                self.free_session(sid, block_pool, is_reset=True)
                return None
            # Rewind 1 token into tail_tokens (only safe if no compaction & no Mamba)
            if evicted_tokens == 0:
                tail_tokens = [compacted_prefix[-1]]
                compacted_prefix = compacted_prefix[:-1]
                if surviving_positions is not None:
                    surviving_positions.pop()
                l_new -= 1
                l_reconciled -= 1
            else:
                logger.warning(
                    "kv_session %s reset (empty tail_tokens after eviction=%d)",
                    sid,
                    evicted_tokens,
                )
                self.free_session(sid, block_pool, is_reset=True)
                return None

        new_prompt_tokens = compacted_prefix + tail_tokens
        new_all_messages = updated_prev_msgs + new_messages_tail
        disable_apc = session.has_evicted or (evicted_tokens > 0)

        # Resolve source block tables (using prefill_ckpt_blocks for SWA/conv if rolled back)
        src_blocks_by_group: list[list[KVCacheBlock]] = []
        for gid, mgr in enumerate(managers):
            if use_ckpt and isinstance(mgr, SlidingWindowManager):
                assert session.prefill_ckpt_blocks is not None
                src_blocks_by_group.append(session.prefill_ckpt_blocks[gid])
            else:
                src_blocks_by_group.append(session.blocks[gid])

        old_session_pins = self._collect_non_null(session.blocks)
        old_ckpt_pins = self._collect_non_null(session.prefill_ckpt_blocks)

        # 3. Plan block tables, CoW, APC hash eviction, and GPU compact op
        full_gid = self._find_full_attn_group_id(kv_cache_manager)
        newly_allocated: list[KVCacheBlock] = []
        reclaimed_blocks: list[KVCacheBlock] = []
        blocks_to_unhash: set[int] = set()
        group_ops: list[dict[str, Any]] = []
        new_computed_groups: list[list[KVCacheBlock]] = []
        reclaimed_g11 = 0

        if evicted_tokens == 0:
            # Zero-eviction fast path: no GPU slot compaction needed!
            # For MambaManager, ensure the live recurrent-state block is private
            # and unhashed before in-place forward mutation.
            needed_mamba = 0
            for gid, mgr in enumerate(managers):
                if isinstance(mgr, MambaManager):
                    bs = mgr.block_size
                    grp_src = src_blocks_by_group[gid]
                    live_idx = (
                        (l_new - 1) // bs
                        if getattr(mgr, "prefix_caching", False)
                        else 0
                    )
                    if live_idx >= len(grp_src) or grp_src[live_idx].is_null:
                        logger.warning(
                            "kv_session %s reset (mamba live_idx missing, no-evict): "
                            "gid=%d live_idx=%d len_grp=%d l_new=%d",
                            sid,
                            gid,
                            live_idx,
                            len(grp_src),
                            l_new,
                        )
                        self.free_session(sid, block_pool, is_reset=True)
                        return None
                    if grp_src[live_idx].ref_cnt > 1:
                        needed_mamba += 1
            if needed_mamba > 0 and block_pool.get_num_free_blocks() < needed_mamba:
                return "DEFER"

            for gid, mgr in enumerate(managers):
                bs = mgr.block_size
                grp_src = src_blocks_by_group[gid]
                if isinstance(mgr, MambaManager):
                    live_idx = (
                        (l_new - 1) // bs
                        if getattr(mgr, "prefix_caching", False)
                        else 0
                    )
                    src_blk = grp_src[live_idx]
                    if src_blk.ref_cnt > 1:
                        dst_blk = block_pool.get_new_blocks(1)[0]
                        newly_allocated.append(dst_blk)
                        dst_grp = ([block_pool.null_block] * live_idx) + [dst_blk]
                        new_computed_groups.append(dst_grp)
                        group_ops.append(
                            {
                                "group_id": gid,
                                "block_size": bs,
                                "cow_copies": [(src_blk.block_id, dst_blk.block_id)],
                                "src_blocks": [],
                                "src_offsets": [],
                                "dst_blocks": [],
                                "dst_offsets": [],
                                "is_window_shift": False,
                                "is_mamba": True,
                            }
                        )
                    else:
                        if src_blk.block_hash is not None:
                            blocks_to_unhash.add(src_blk.block_id)
                        new_computed_groups.append(
                            ([block_pool.null_block] * live_idx) + [src_blk]
                        )
                else:
                    n_blks = cdiv(l_new, bs)
                    new_computed_groups.append(list(grp_src[:n_blks]))
            compact_op = {"group_ops": group_ops} if group_ops else None
            if compact_op is not None:
                reclaimed_blocks = old_session_pins + old_ckpt_pins
                old_session_pins = list(newly_allocated)
                old_ckpt_pins = []
        else:
            assert first_deleted_pos is not None
            # Pre-check how many fresh blocks we need before allocating any
            needed_fresh = 0
            for gid, mgr in enumerate(managers):
                bs = mgr.block_size
                if isinstance(mgr, MambaManager):
                    grp_src = src_blocks_by_group[gid]
                    src_idx = (
                        (l_reconciled - 1) // bs
                        if getattr(mgr, "prefix_caching", False)
                        else 0
                    )
                    if src_idx >= len(grp_src) or grp_src[src_idx].is_null:
                        logger.warning(
                            "kv_session %s reset (mamba src_idx missing, compact): "
                            "gid=%d src_idx=%d len_grp=%d l_reconciled=%d",
                            sid,
                            gid,
                            src_idx,
                            len(grp_src),
                            l_reconciled,
                        )
                        self.free_session(sid, block_pool, is_reset=True)
                        return None
                    if grp_src[src_idx].ref_cnt > 1:
                        needed_fresh += 1
                elif isinstance(mgr, SlidingWindowManager):
                    num_skipped = mgr.get_num_skipped_tokens(l_new)
                    dst_start_blk = num_skipped // bs
                    dst_end_blk = cdiv(l_new, bs)
                    needed_fresh += max(0, dst_end_blk - dst_start_blk)
                else:
                    first_edit_blk = first_deleted_pos // bs
                    dst_end_blk = cdiv(l_new, bs)
                    grp_src = src_blocks_by_group[gid]
                    for bi in range(first_edit_blk, dst_end_blk):
                        b = grp_src[bi]
                        if b.ref_cnt > 1:
                            needed_fresh += 1

            if block_pool.get_num_free_blocks() < needed_fresh:
                return "DEFER"

            # Build per-group compaction ops
            for gid, mgr in enumerate(managers):
                bs = mgr.block_size
                grp_src = src_blocks_by_group[gid]

                if isinstance(mgr, MambaManager):
                    # Move live recurrent state block to dst_idx = (l_new - 1) // bs.
                    # Reuse in-place (0 blocks allocated, 0 GPU copy) when sole-owner
                    # (ref_cnt == 1); CoW-copy only when shared (e.g., active fork).
                    src_idx = (
                        (l_reconciled - 1) // bs
                        if getattr(mgr, "prefix_caching", False)
                        else 0
                    )
                    dst_idx = (
                        (l_new - 1) // bs
                        if getattr(mgr, "prefix_caching", False)
                        else 0
                    )
                    src_blk = grp_src[src_idx]
                    if src_blk.ref_cnt > 1:
                        dst_blk = block_pool.get_new_blocks(1)[0]
                        newly_allocated.append(dst_blk)
                        dst_grp = ([block_pool.null_block] * dst_idx) + [dst_blk]
                        new_computed_groups.append(dst_grp)
                        group_ops.append(
                            {
                                "group_id": gid,
                                "block_size": bs,
                                "cow_copies": [(src_blk.block_id, dst_blk.block_id)],
                                "src_blocks": [],
                                "src_offsets": [],
                                "dst_blocks": [],
                                "dst_offsets": [],
                                "is_window_shift": False,
                                "is_mamba": True,
                            }
                        )
                    else:
                        if src_blk.block_hash is not None:
                            blocks_to_unhash.add(src_blk.block_id)
                        dst_grp = ([block_pool.null_block] * dst_idx) + [src_blk]
                        new_computed_groups.append(dst_grp)
                elif isinstance(mgr, SlidingWindowManager):
                    # Allocate fresh private blocks for the new SWA/conv window
                    num_skipped = mgr.get_num_skipped_tokens(l_new)
                    dst_start_blk = num_skipped // bs
                    dst_end_blk = cdiv(l_new, bs)
                    n_fresh = max(0, dst_end_blk - dst_start_blk)
                    fresh = block_pool.get_new_blocks(n_fresh) if n_fresh > 0 else []
                    newly_allocated.extend(fresh)

                    dst_grp: list[KVCacheBlock] = [block_pool.null_block] * dst_start_blk
                    dst_grp.extend(fresh)
                    new_computed_groups.append(dst_grp)

                    # Shift trailing W_keep = min(sliding_window - 1, l_new) slots
                    w_keep = min(_get_sliding_window(mgr) - 1, l_new)
                    src_b_ids: list[int] = []
                    src_offs: list[int] = []
                    dst_b_ids: list[int] = []
                    dst_offs: list[int] = []
                    for k in range(w_keep):
                        sp = l_reconciled - w_keep + k
                        dp = l_new - w_keep + k
                        sb = grp_src[sp // bs]
                        db = dst_grp[dp // bs]
                        assert not sb.is_null and not db.is_null, (
                            f"SWA/conv null block during shift: gid={gid}, "
                            f"sp={sp}, dp={dp}, l_rec={l_reconciled}, l_new={l_new}"
                        )
                        src_b_ids.append(sb.block_id)
                        src_offs.append(sp % bs)
                        dst_b_ids.append(db.block_id)
                        dst_offs.append(dp % bs)

                    if src_b_ids:
                        group_ops.append(
                            {
                                "group_id": gid,
                                "block_size": bs,
                                "cow_copies": [],
                                "src_blocks": src_b_ids,
                                "src_offsets": src_offs,
                                "dst_blocks": dst_b_ids,
                                "dst_offsets": dst_offs,
                                "is_window_shift": True,
                                "const_pos_delta": l_reconciled - l_new,
                            }
                        )
                else:
                    # FullAttention group (Group 11)
                    first_edit_blk = first_deleted_pos // bs
                    dst_end_blk = cdiv(l_new, bs)
                    dst_grp = list(grp_src[:first_edit_blk])
                    cow_copies: list[tuple[int, int]] = []

                    for bi in range(first_edit_blk, dst_end_blk):
                        b = grp_src[bi]
                        if b.ref_cnt > 1:
                            # Shared block: Copy-on-Write into a fresh block!
                            new_b = block_pool.get_new_blocks(1)[0]
                            newly_allocated.append(new_b)
                            if bi == first_edit_blk and (first_deleted_pos % bs) != 0:
                                cow_copies.append((b.block_id, new_b.block_id))
                            dst_grp.append(new_b)
                        else:
                            # Sole owner: unhash from APC before in-place write
                            if b.block_hash is not None:
                                blocks_to_unhash.add(b.block_id)
                            dst_grp.append(b)

                    new_computed_groups.append(dst_grp)

                    # Reclaimed tail blocks count (for telemetry)
                    if gid == full_gid:
                        old_live = sum(1 for b in grp_src if not b.is_null)
                        new_live = sum(1 for b in dst_grp if not b.is_null)
                        reclaimed_g11 = max(0, old_live - new_live)

                    # Build surviving slot map from first_deleted_pos onward
                    src_b_ids = []
                    src_offs = []
                    dst_b_ids = []
                    dst_offs = []
                    pos_deltas = []
                    for dp in range(first_deleted_pos, l_new):
                        sp = surviving_positions[dp]
                        sb = grp_src[sp // bs]
                        db = dst_grp[dp // bs]
                        src_b_ids.append(sb.block_id)
                        src_offs.append(sp % bs)
                        dst_b_ids.append(db.block_id)
                        dst_offs.append(dp % bs)
                        pos_deltas.append(sp - dp)

                    if cow_copies or src_b_ids:
                        group_ops.append(
                            {
                                "group_id": gid,
                                "block_size": bs,
                                "cow_copies": cow_copies,
                                "src_blocks": src_b_ids,
                                "src_offsets": src_offs,
                                "dst_blocks": dst_b_ids,
                                "dst_offsets": dst_offs,
                                "is_window_shift": False,
                                "pos_deltas": pos_deltas,
                            }
                        )

            compact_op = {"group_ops": group_ops} if group_ops else None

            # Note on ref_cnt accounting:
            # - `newly_allocated` blocks currently have ref_cnt == 1 (from get_new_blocks).
            #   When `add_local_computed_blocks` runs, it calls `touch()`, making ref_cnt == 2.
            #   So we ALSO add `newly_allocated` to `old_session_pins` so `commit()` decrements
            #   that extra allocation ref back to 1 (owned solely by the request!).
            # - `old_session_pins` (all old session blocks) and `old_ckpt_pins` are released in
            #   `commit()`, EXCEPT blocks that are being read as sources in `compact_op` must
            #   stay alive until the GPU step finishes!
            #   Putting ALL `old_session_pins` + `old_ckpt_pins` into `reclaimed_blocks`
            #   (freed via `_free_cow_retained_blocks(..., sched_step_seq + 1)`!) AND freeing
            #   only `newly_allocated`'s extra ref in `commit()` guarantees:
            #   1. Zero source blocks can ever be recycled before `execute_model` reads them!
            #   2. Every kept block has ref_cnt == 1 (request's touch) after the step!
            #   3. Every reclaimed block (tail Group-11 + old CoW + old SWA/conv) has ref_cnt == 0
            #      and is returned to `BlockPool.free_block_queue` immediately!
            reclaimed_blocks = old_session_pins + old_ckpt_pins
            old_session_pins = list(newly_allocated)
            old_ckpt_pins = []

        # Mutate request prompt tokens to match compacted prefix + new tail
        request.replace_prompt_tokens(new_prompt_tokens, disable_apc=disable_apc)

        return PreparedSessionTurn(
            session=session,
            new_computed_blocks=KVCacheBlocks(tuple(new_computed_groups)),
            num_new_computed_tokens=l_new,
            compact_op=compact_op,
            reclaimed_blocks=reclaimed_blocks,
            newly_allocated_blocks=newly_allocated,
            blocks_to_unhash=blocks_to_unhash,
            old_session_pins=old_session_pins,
            old_ckpt_pins=old_ckpt_pins,
            new_prefix_tokens=list(session.prefix_tokens),
            new_messages=new_all_messages,
            new_prompt_tokens=new_prompt_tokens,
            orig_prompt_tokens=orig_prompt,
            evicted_tokens=evicted_tokens,
            reclaimed_g11_blocks=reclaimed_g11,
            prefilled_tokens=len(tail_tokens),
            suffix_reprefilled_tokens=0,
            disable_apc=disable_apc,
        )

    @staticmethod
    def _build_session_live_tokens(session: SessionState) -> list[int]:
        s_live: list[int] = list(session.prefix_tokens)
        for m in session.messages:
            s_live.extend(m.tokens)
        s_live.extend(session.generated_tokens)
        return s_live

    @staticmethod
    def _slice_readonly_fork_blocks(
        session: SessionState,
        kv_cache_manager: KVCacheManager,
        l_cached: int,
    ) -> tuple[list[list[KVCacheBlock]], dict[str, Any] | None, list[KVCacheBlock]] | str | None:
        managers = kv_cache_manager.coordinator.single_type_managers
        block_pool = kv_cache_manager.block_pool
        if len(session.blocks) != len(managers):
            return None
        # Pre-check free blocks for MambaManager CoW clones (Mamba mutates its
        # recurrent state block in-place, so forks MUST clone into a private block).
        needed_mamba = 0
        for gid, mgr in enumerate(managers):
            if isinstance(mgr, MambaManager):
                bs = mgr.block_size
                grp_src = session.blocks[gid]
                live_idx = (
                    (l_cached - 1) // bs
                    if getattr(mgr, "prefix_caching", False)
                    else 0
                )
                if live_idx >= len(grp_src) or grp_src[live_idx].is_null:
                    return None
                needed_mamba += 1
        if needed_mamba > 0 and block_pool.get_num_free_blocks() < needed_mamba:
            return "DEFER"

        new_computed_groups: list[list[KVCacheBlock]] = []
        group_ops: list[dict[str, Any]] = []
        newly_allocated: list[KVCacheBlock] = []
        for gid, mgr in enumerate(managers):
            bs = mgr.block_size
            grp_src = session.blocks[gid]
            if isinstance(mgr, MambaManager):
                live_idx = (
                    (l_cached - 1) // bs
                    if getattr(mgr, "prefix_caching", False)
                    else 0
                )
                src_blk = grp_src[live_idx]
                dst_blk = block_pool.get_new_blocks(1)[0]
                newly_allocated.append(dst_blk)
                new_computed_groups.append(
                    ([block_pool.null_block] * live_idx) + [dst_blk]
                )
                group_ops.append(
                    {
                        "group_id": gid,
                        "block_size": bs,
                        "cow_copies": [(src_blk.block_id, dst_blk.block_id)],
                        "src_blocks": [],
                        "src_offsets": [],
                        "dst_blocks": [],
                        "dst_offsets": [],
                        "is_window_shift": False,
                        "is_mamba": True,
                    }
                )
            else:
                n_blks = cdiv(l_cached, bs)
                if len(grp_src) < n_blks:
                    if newly_allocated:
                        block_pool.free_blocks(newly_allocated)
                    return None
                sliced = list(grp_src[:n_blks])
                num_skipped = mgr.get_num_skipped_tokens(l_cached) // bs
                if any(b.is_null for b in sliced[num_skipped:]):
                    if newly_allocated:
                        block_pool.free_blocks(newly_allocated)
                    return None
                new_computed_groups.append(sliced)
        compact_op = {"group_ops": group_ops} if group_ops else None
        return new_computed_groups, compact_op, newly_allocated

    def prepare_fork_request(
        self,
        request: Request,
        kv_cache_manager: KVCacheManager,
        *,
        max_model_len: int,
        is_session_active: bool,
    ) -> PreparedForkTurn | str | None:
        """Prepare a read-only KV fork branching off an active session.

        NEVER mutates the source `SessionState`, NEVER pollutes global APC
        (`disable_apc=True`), and is idempotent across OOM aborts and
        preemptions.

        Returns:
          - `"DEFER"`: target session's main turn is currently in-flight.
          - `None`: target session unavailable or cannot fit -> graceful fallback.
          - `PreparedForkTurn`: ready to pass to `allocate_slots`.
        """
        fork_sid = request.kv_fork_from_session_id
        if not fork_sid or request.prompt_token_ids is None:
            return None

        session = self.sessions.get(fork_sid)

        # Case B: resumed after preemption — prompt_token_ids is already stitched
        # and _all_token_ids may include already-generated output tokens.
        if request._kv_fork_stitched:
            if session is None or not session.blocks:
                return None
            l_cached = session.num_cached_tokens
            if l_cached <= 0 or l_cached != request._kv_fork_cached_len:
                return None
            s_live = self._build_session_live_tokens(session)
            if len(s_live) != l_cached:
                return None
            if list(request.prompt_token_ids[:l_cached]) != s_live:
                return None
            sliced_res = self._slice_readonly_fork_blocks(
                session, kv_cache_manager, l_cached
            )
            if sliced_res == "DEFER":
                self.total_fork_defers += 1
                return "DEFER"
            if sliced_res is None:
                return None
            new_computed_groups, fork_compact_op, fork_newly_alloc = sliced_res
            return PreparedForkTurn(
                store=self,
                new_computed_blocks=KVCacheBlocks(tuple(new_computed_groups)),
                num_new_computed_tokens=l_cached,
                prefill_tokens=0,
                orig_prompt_tokens=None,
                orig_max_tokens=None,
                orig_sp_max_tokens=None,
                already_stitched=True,
                disable_apc=True,
                compact_op=fork_compact_op,
                newly_allocated_blocks=fork_newly_alloc,
            )

        # Case A: first-time admission of a fork request.
        if session is None:
            if is_session_active:
                self.total_fork_defers += 1
                return "DEFER"
            self.total_fork_fallbacks += 1
            return None

        if not session.blocks:
            if is_session_active:
                self.total_fork_defers += 1
                return "DEFER"
            self.total_fork_fallbacks += 1
            return None

        # Stash original suffix tokens once so retries/preemptions never double-prepend.
        if request._kv_fork_suffix_tokens is None:
            request._kv_fork_suffix_tokens = list(request.prompt_token_ids)
        suffix_tokens = list(request._kv_fork_suffix_tokens)

        l_cached = session.num_cached_tokens
        s_live = self._build_session_live_tokens(session)
        if l_cached <= 0 or len(s_live) != l_cached:
            logger.warning(
                "KV fork fallback for session %s: len(S_live)=%d != l_cached=%d",
                fork_sid,
                len(s_live),
                l_cached,
            )
            self.total_fork_fallbacks += 1
            return None

        fork_tail = list(session.trailing_generated_tokens) + suffix_tokens
        if not fork_tail:
            logger.warning(
                "KV fork fallback for session %s: empty fork_tail", fork_sid
            )
            self.total_fork_fallbacks += 1
            return None

        full_len = l_cached + len(fork_tail)
        if full_len >= max_model_len - 16:
            logger.warning(
                "KV fork fallback for session %s: full_len=%d >= max_model_len-16 (%d)",
                fork_sid,
                full_len,
                max_model_len - 16,
            )
            self.total_fork_fallbacks += 1
            return None

        sliced_res = self._slice_readonly_fork_blocks(
            session, kv_cache_manager, l_cached
        )
        if sliced_res == "DEFER":
            self.total_fork_defers += 1
            return "DEFER"
        if sliced_res is None:
            logger.warning(
                "KV fork fallback for session %s: incomplete or null blocks in live window",
                fork_sid,
            )
            self.total_fork_fallbacks += 1
            return None
        new_computed_groups, fork_compact_op, fork_newly_alloc = sliced_res

        orig_prompt = list(request.prompt_token_ids)
        orig_max_tokens = request.max_tokens
        orig_sp_max_tokens = (
            request.sampling_params.max_tokens
            if request.sampling_params is not None
            else None
        )

        full_fork_prompt = s_live + fork_tail
        clamped_max = max(1, min(request.max_tokens, max_model_len - full_len))
        request.max_tokens = clamped_max
        if (
            request.sampling_params is not None
            and request.sampling_params.max_tokens is not None
        ):
            request.sampling_params.max_tokens = min(
                request.sampling_params.max_tokens, clamped_max
            )

        # disable_apc=True is MANDATORY so forked blocks never pollute global APC.
        request.replace_prompt_tokens(full_fork_prompt, disable_apc=True)

        return PreparedForkTurn(
            store=self,
            new_computed_blocks=KVCacheBlocks(tuple(new_computed_groups)),
            num_new_computed_tokens=l_cached,
            prefill_tokens=len(fork_tail),
            orig_prompt_tokens=orig_prompt,
            orig_max_tokens=orig_max_tokens,
            orig_sp_max_tokens=orig_sp_max_tokens,
            already_stitched=False,
            disable_apc=True,
            compact_op=fork_compact_op,
            newly_allocated_blocks=fork_newly_alloc,
        )


_EXACT_INV_FREQ_ROPE_CLASSES = frozenset(
    (
        "RotaryEmbedding",
        "RotaryEmbeddingBase",
        "Gemma4RotaryEmbedding",
        "MRotaryEmbedding",
    )
)


def build_kv_rotary_emb_map(
    model: Any,
    kv_caches_by_layer: dict[str, torch.Tensor],
    extra_models: Sequence[Any] = (),
) -> dict[str, Any]:
    """Map each KV-cache attention layer name to its enclosing RotaryEmbedding.

    Walks `model.named_modules()` (and any `extra_models`, e.g. MTP draft
    speculator models) and matches each `layer_name` in `kv_caches_by_layer`
    to the deepest ancestor module owning a `rotary_emb` with `cos_sin_cache`,
    `rotary_dim`, and `head_size`. NoPE models (such as Inkling-2-Mini) have
    no `rotary_emb` and return `{}` (zero-op).
    """
    models = [m for m in (model, *extra_models) if m is not None and hasattr(m, "named_modules")]
    if not models:
        return {}
    rope_by_prefix: dict[str, Any] = {}
    for m in models:
        for mod_name, mod in m.named_modules():
            rope = getattr(mod, "rotary_emb", None)
            if (
                rope is not None
                and hasattr(rope, "cos_sin_cache")
                and hasattr(rope, "rotary_dim")
                and hasattr(rope, "head_size")
            ):
                rope_by_prefix[mod_name] = rope
    if not rope_by_prefix:
        return {}
    out: dict[str, Any] = {}
    for layer_name in kv_caches_by_layer:
        parts = layer_name.split(".")
        for depth in range(len(parts) - 1, -1, -1):
            prefix = ".".join(parts[:depth])
            if prefix in rope_by_prefix:
                out[layer_name] = rope_by_prefix[prefix]
                break
        if layer_name not in out and "." in layer_name:
            # Draft/speculator layer prefixes may include a top-level prefix
            # (e.g. "mtp.layers.0.self_attn.attn" vs "layers.0.self_attn").
            for depth in range(len(parts) - 1, 0, -1):
                for start in range(1, depth):
                    sub = ".".join(parts[start:depth])
                    if sub in rope_by_prefix:
                        out[layer_name] = rope_by_prefix[sub]
                        break
                if layer_name in out:
                    break
    if out:
        logger.info(
            "KV-session compaction RoPE shift-back enabled for %d/%d layers.",
            len(out),
            len(kv_caches_by_layer),
        )
    return out


def _get_rope_inv_freq(rope: Any, device: torch.device) -> torch.Tensor | None:
    """Return cached float32 inv_freq on `device` for exact-frequency RoPE modules."""
    if (
        type(rope).__name__ not in _EXACT_INV_FREQ_ROPE_CLASSES
        or getattr(rope, "scaling_factor", None) is not None
        or not hasattr(rope, "_compute_inv_freq")
        or not hasattr(rope, "base")
    ):
        return None
    cached = getattr(rope, "_kv_compact_inv_freq", None)
    if cached is None or cached.device != device:
        cached = rope._compute_inv_freq(rope.base).to(
            device=device, dtype=torch.float32
        )
        try:
            rope._kv_compact_inv_freq = cached
        except Exception:
            pass
    return cached


def _apply_inverse_rope_inplace(
    tmp: torch.Tensor,
    rope: Any,
    deltas: int | torch.Tensor,
) -> None:
    """Rotate moved cached Keys in `tmp[..., :rotary_dim]` by `-deltas`.

    `tmp` has shape `[M, H, C]` where dense K occupies `tmp[..., :head_size]`
    and V occupies `tmp[..., head_size:2*head_size]`. Because forward RoPE at
    position `sp` applied `R(+sp)`, rotating by `R(-delta)` with
    `delta = sp - dp >= 0` produces `R(dp) @ K_raw` without touching V.
    """
    head_size = int(getattr(rope, "head_size", 0))
    rotary_dim = int(getattr(rope, "rotary_dim", 0))
    if (
        head_size <= 0
        or rotary_dim <= 0
        or rotary_dim > head_size
        or tmp.shape[-1] < 2 * head_size
        or tmp.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return

    device = tmp.device
    inv_freq = _get_rope_inv_freq(rope, device)
    if isinstance(deltas, int):
        if deltas <= 0:
            return
        if inv_freq is not None:
            angles = float(deltas) * inv_freq
            cos = angles.cos().view(1, 1, -1)
            sin = angles.sin().view(1, 1, -1)
        else:
            cs_cache = rope.cos_sin_cache
            if cs_cache.device != device:
                cs_cache = cs_cache.to(device)
            cs = cs_cache[deltas].float()
            cos, sin = cs.chunk(2, dim=-1)
            inv_n = torch.rsqrt((cos * cos + sin * sin).clamp_min(1e-12))
            cos = (cos * inv_n).view(1, 1, -1)
            sin = (sin * inv_n).view(1, 1, -1)
    else:
        if deltas.numel() == 0:
            return
        if inv_freq is not None:
            angles = deltas.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
            cos = angles.cos().unsqueeze(1)
            sin = angles.sin().unsqueeze(1)
        else:
            cs_cache = rope.cos_sin_cache
            if cs_cache.device != device:
                cs_cache = cs_cache.to(device)
            cs = cs_cache[deltas].float()
            cos, sin = cs.chunk(2, dim=-1)
            inv_n = torch.rsqrt((cos * cos + sin * sin).clamp_min(1e-12))
            cos = (cos * inv_n).unsqueeze(1)
            sin = (sin * inv_n).unsqueeze(1)

    k = tmp[..., :rotary_dim].float()
    if bool(getattr(rope, "is_neox_style", True)):
        x1, x2 = k.chunk(2, dim=-1)
        out = torch.cat((x1 * cos + x2 * sin, x2 * cos - x1 * sin), dim=-1)
    else:
        x1, x2 = k[..., ::2], k[..., 1::2]
        out = torch.stack((x1 * cos + x2 * sin, x2 * cos - x1 * sin), dim=-1).flatten(-2)
    tmp[..., :rotary_dim] = out.to(tmp.dtype)


@torch.inference_mode()
def execute_kv_compact_ops(
    kv_caches_by_layer: dict[str, torch.Tensor],
    kv_cache_config: KVCacheConfig,
    kv_compact_ops: list[dict[str, Any]],
    rotary_emb_by_layer: dict[str, Any] | None = None,
) -> None:
    """Execute planned KV slot compactions & SWA/conv window shifts on GPU.

    Runs inside `GPUModelRunner.add_requests()` AFTER `zero_block_ids` and
    BEFORE `kv_cache_block_copies` and the model forward pass (outside CUDA
    graphs). Supports any canonical 4D `[num_kernel_blocks, H, kernel_bs, C]`
    KV cache view (including virtual block splitting where
    `scheduler_bs = ratio * kernel_bs`, K=V models like Gemma 4, cross-layer
    shared KV views, and RoPE key shift-back for RoPE models).
    """
    for op in kv_compact_ops:
        for gop in op["group_ops"]:
            group = kv_cache_config.kv_cache_groups[gop["group_id"]]
            # Deduplicate views in case cross-layer KV sharing aliases two
            # layer names to the exact same physical storage view.
            layers: list[tuple[str, torch.Tensor]] = []
            seen_views: set[tuple[Any, ...]] = set()
            for name in group.layer_names:
                kv = kv_caches_by_layer.get(name)
                if kv is None:
                    continue
                view_key = (
                    kv.device,
                    kv.data_ptr(),
                    tuple(kv.shape),
                    tuple(kv.stride()),
                )
                if view_key in seen_views:
                    continue
                seen_views.add(view_key)
                layers.append((name, kv))
            if not layers:
                continue
            device = layers[0][1].device
            sched_bs = int(gop["block_size"])

            # 1. Whole-block CoW copies (if any)
            cow_copies = gop["cow_copies"]
            is_mamba = bool(gop.get("is_mamba"))
            if cow_copies:
                for _, kv in layers:
                    assert kv.ndim == 4, (
                        f"Expected 4D KV cache view [B, H, N, C], got {tuple(kv.shape)}"
                    )
                    if is_mamba:
                        # Mamba/GDN stores 1 state slot per scheduler block ([num_blocks, 1, 1, C]).
                        for src_b, dst_b in cow_copies:
                            kv[dst_b].copy_(kv[src_b])
                    else:
                        kernel_bs = kv.shape[2]
                        assert sched_bs % kernel_bs == 0, (
                            f"scheduler block_size {sched_bs} not divisible by "
                            f"kernel_block_size {kernel_bs} (shape={tuple(kv.shape)})"
                        )
                        ratio = sched_bs // kernel_bs
                        if ratio == 1:
                            for src_b, dst_b in cow_copies:
                                kv[dst_b].copy_(kv[src_b])
                        else:
                            kv_sched = kv.unflatten(0, (-1, ratio))
                            for src_b, dst_b in cow_copies:
                                kv_sched[dst_b].copy_(kv_sched[src_b])

            # 2. Slot copies / window shifts
            src_blocks = gop["src_blocks"]
            if not src_blocks:
                continue
            src_b_t = torch.tensor(src_blocks, dtype=torch.int64, device=device)
            src_o_t = torch.tensor(
                gop["src_offsets"], dtype=torch.int64, device=device
            )
            dst_b_t = torch.tensor(
                gop["dst_blocks"], dtype=torch.int64, device=device
            )
            dst_o_t = torch.tensor(
                gop["dst_offsets"], dtype=torch.int64, device=device
            )
            const_pos_delta = int(gop.get("const_pos_delta") or 0)
            raw_pos_deltas = gop.get("pos_deltas")
            pos_deltas_t = (
                torch.tensor(raw_pos_deltas, dtype=torch.int64, device=device)
                if raw_pos_deltas is not None
                else None
            )

            # Group layers by kernel_bs so index conversion is done once per shape
            mapped_indices: dict[
                int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ] = {}
            n = src_b_t.numel()
            is_window_shift = bool(gop["is_window_shift"])
            for layer_name, kv in layers:
                assert kv.ndim == 4, (
                    f"Expected 4D KV cache view [B, H, N, C], got {tuple(kv.shape)}"
                )
                kernel_bs = kv.shape[2]
                assert sched_bs % kernel_bs == 0, (
                    f"scheduler block_size {sched_bs} not divisible by "
                    f"kernel_block_size {kernel_bs} (shape={tuple(kv.shape)})"
                )
                idx = mapped_indices.get(kernel_bs)
                if idx is None:
                    ratio = sched_bs // kernel_bs
                    if ratio == 1:
                        idx = (src_b_t, src_o_t, dst_b_t, dst_o_t)
                    else:
                        idx = (
                            src_b_t * ratio + torch.div(src_o_t, kernel_bs, rounding_mode="floor"),
                            src_o_t % kernel_bs,
                            dst_b_t * ratio + torch.div(dst_o_t, kernel_bs, rounding_mode="floor"),
                            dst_o_t % kernel_bs,
                        )
                    mapped_indices[kernel_bs] = idx
                kb_src, ko_src, kb_dst, ko_dst = idx
                rope = (
                    rotary_emb_by_layer.get(layer_name)
                    if rotary_emb_by_layer
                    else None
                )

                if is_window_shift:
                    tmp = kv[kb_src, :, ko_src, :].clone()
                    if rope is not None and const_pos_delta > 0:
                        _apply_inverse_rope_inplace(tmp, rope, const_pos_delta)
                    kv[kb_dst, :, ko_dst, :] = tmp
                else:
                    for s in range(0, n, COMPACT_CHUNK_SIZE):
                        e = min(s + COMPACT_CHUNK_SIZE, n)
                        tmp = kv[
                            kb_src[s:e], :, ko_src[s:e], :
                        ].clone()
                        if rope is not None and pos_deltas_t is not None:
                            _apply_inverse_rope_inplace(tmp, rope, pos_deltas_t[s:e])
                        kv[kb_dst[s:e], :, ko_dst[s:e], :] = tmp
