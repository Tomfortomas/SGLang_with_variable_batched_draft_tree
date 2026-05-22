"""
bounded_talon.py
----------------
Pure-Python interface that wraps the bounded_talon_cuda CUDA extension.

The public entry point is ``organize_draft_results_bounded_talon_cuda``,
which is a drop-in replacement for
``eagle_utils.organize_draft_results_bounded_talon`` with the
anchor-clamped-mask construction accelerated by CUDA kernels.

Build & install the CUDA extension first:
    cd bounded_talon
    mkdir -p build && cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release
    make -j$(nproc)
    make install          # installs bounded_talon_cuda.so to site-packages
"""

from __future__ import annotations

from typing import List, Tuple, Union

import torch

# ---------------------------------------------------------------------------
# Import CUDA extension
# ---------------------------------------------------------------------------
try:
    import bounded_talon_cuda as _C
except ImportError as e:
    raise ImportError(
        "bounded_talon_cuda is not installed.\n"
        "Build it with:\n"
        "  cd bounded_talon && mkdir -p build && cd build\n"
        "  cmake .. -DCMAKE_BUILD_TYPE=Release && make -j$(nproc) && make install"
    ) from e


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def organize_draft_results_bounded_talon_cuda(
    score_list: List[torch.Tensor],
    token_list: List[torch.Tensor],
    parents_list: List[torch.Tensor],
    num_draft_token: int,
    anchor_ratio: float = 0.04,
    fallback_fn=None,
):
    """CUDA-accelerated organize_draft_results_bounded_talon.

    Parameters
    ----------
    score_list      : per-step score tensors (same layout as eagle_utils version).
    token_list      : per-step token tensors.
    parents_list    : per-step parent-index tensors.
    num_draft_token : desired total draft tokens (including the root).
    anchor_ratio    : threshold fraction for the anchor-clamped filter (default 0.04).
    fallback_fn     : optional callable(score_list, token_list, parents_list,
                      num_draft_token) used for the bs==1 fast path.
                      If None, the function tries to import
                      ``sglang.srt.speculative.eagle_utils.organize_draft_results``.

    Returns
    -------
    Same 4-tuple as ``organize_draft_results_bounded_talon``:
        (parent_list, final_buf, draft_tokens_out, count_info)
    """
    bs = score_list[0].shape[0]

    # ------------------------------------------------------------------
    # bs == 1 fast path: single-sequence, no batching overhead needed.
    # Use the caller-supplied fallback, or try to import from sglang.
    # ------------------------------------------------------------------
    if bs == 1:
        fn = fallback_fn
        if fn is None:
            try:
                from sglang.srt.speculative.eagle_utils import (
                    organize_draft_results as fn,
                )
            except ImportError:
                fn = None  # fall through to the CUDA path

        if fn is not None:
            return fn(score_list, token_list, parents_list, num_draft_token)
        # else: fall through — CUDA path handles bs==1 correctly too

    spec_steps = len(score_list)
    device     = score_list[0].device
    topk_width = score_list[0].shape[-1]

    # (bs, total_cands) — concatenate and flatten all spec steps
    score_list_cat = torch.cat(score_list, dim=1).flatten(1)
    ss_token_list  = torch.cat(token_list,  dim=1)
    _, total_cands = score_list_cat.shape

    k = num_draft_token - 1  # target valid tokens per sequence

    # ------------------------------------------------------------------
    # Step 1 : build anchor_clamped mask via CUDA kernels
    # ------------------------------------------------------------------
    scores_cont  = score_list_cat.contiguous()
    parents_cont = [p.contiguous() for p in parents_list]
    anchor_clamped = _C.build_anchor_clamped(
        scores_cont,
        parents_cont,
        spec_steps,
        topk_width,
        anchor_ratio,
    )

    # ------------------------------------------------------------------
    # Step 2 : effective scores + per-seq top-k
    # ------------------------------------------------------------------
    effective_scores  = score_list_cat.masked_fill(anchor_clamped, float('-inf'))
    top_scores        = torch.topk(effective_scores, k, dim=-1)
    sort_result       = torch.sort(top_scores.indices)
    top_idx_sorted    = sort_result.values                       # (bs, k)
    top_scores_sorted = top_scores.values.gather(1, sort_result.indices)

    # ------------------------------------------------------------------
    # Step 3 : valid mask — entries with score == -inf are padding
    # ------------------------------------------------------------------
    valid_mask   = top_scores_sorted > float('-inf')             # (bs, k) bool
    valid_counts = valid_mask.sum(dim=1)                         # (bs,)

    # ------------------------------------------------------------------
    # Assemble parent_list (all steps except the last)
    # ------------------------------------------------------------------
    if len(parents_list) > 1:
        parent_list = torch.cat(parents_list[:-1], dim=1)
    else:
        parent_list = torch.empty(bs, 0, device=device)

    # ------------------------------------------------------------------
    # Fast path : no clamping occurred — return directly
    # ------------------------------------------------------------------
    if valid_mask.all():
        draft_tokens = torch.gather(ss_token_list, index=top_idx_sorted, dim=1)
        return parent_list, top_idx_sorted, draft_tokens, num_draft_token

    # ------------------------------------------------------------------
    # Step 5 : pack valid tokens into a ragged-padded output buffer
    # ------------------------------------------------------------------
    max_final = int(valid_counts.max().item())

    if max_final == 0:
        empty_buf = torch.full((bs, 1), -1, dtype=torch.long, device=device)
        empty_tok = torch.zeros(bs, 1, dtype=ss_token_list.dtype, device=device)
        return parent_list, empty_buf, empty_tok, (
            torch.ones(bs, dtype=torch.long, device=device), 2
        )

    valid_col = (valid_mask.long().cumsum(dim=1) - 1).clamp(min=0)  # (bs, k)
    row_idx   = torch.arange(bs, device=device).unsqueeze(1).expand(bs, k)
    v_rows    = row_idx[valid_mask]
    v_cols    = valid_col[valid_mask]
    v_vals    = top_idx_sorted[valid_mask]

    final_buf = torch.full(
        (bs, max_final), total_cands, dtype=torch.long, device=device
    )
    final_buf[v_rows, v_cols] = v_vals

    # ------------------------------------------------------------------
    # Step 6 : sort each row by local index (ascending)
    # ------------------------------------------------------------------
    final_order = torch.argsort(final_buf, dim=1, stable=True)
    final_buf   = final_buf.gather(1, final_order)

    # ------------------------------------------------------------------
    # Step 7 : fill padded positions
    # ------------------------------------------------------------------
    pad_mask         = final_buf >= total_cands           # (bs, max_final)
    safe_idx         = final_buf.clamp(max=total_cands - 1)
    draft_tokens_out = ss_token_list.gather(1, safe_idx)
    draft_tokens_out.masked_fill_(pad_mask, 0)
    final_buf.masked_fill_(pad_mask, -1)

    return parent_list, final_buf, draft_tokens_out, (
        torch.sum(~pad_mask, dim=1) + 1,
        max_final + 1,
    )
