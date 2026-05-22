import math
from enum import IntEnum
from typing import List, Optional

import torch

from sglang.srt.utils import is_cuda, is_hip

if is_cuda() or is_hip():
    from sgl_kernel import (
        build_tree_kernel_efficient as sgl_build_tree_kernel_efficient,
    )


def organize_draft_results(
    score_list: List[torch.Tensor],
    token_list: List[torch.Tensor],
    parents_list: List[torch.Tensor],
    num_draft_token: int,
):
    score_list = torch.cat(score_list, dim=1).flatten(1)
    ss_token_list = torch.cat(token_list, dim=1)
    top_scores = torch.topk(score_list, num_draft_token - 1, dim=-1)
    top_scores_index = top_scores.indices
    top_scores_index = torch.sort(top_scores_index).values
    draft_tokens = torch.gather(ss_token_list, index=top_scores_index, dim=1)

    if len(parents_list) > 1:
        parent_list = torch.cat(parents_list[:-1], dim=1)
    else:
        batch_size = parents_list[0].shape[0]
        parent_list = torch.empty(batch_size, 0, device=parents_list[0].device)

    return parent_list, top_scores_index, draft_tokens


class TreeMaskMode(IntEnum):
    FULL_MASK = 0
    QLEN_ONLY = 1
    QLEN_ONLY_BITPACKING = 2


def build_tree_kernel_efficient(
    verified_id: torch.Tensor,
    parent_list: List[torch.Tensor],
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
    tree_mask_buf: Optional[torch.Tensor] = None,
    position_buf: Optional[torch.Tensor] = None,
):
    draft_tokens = torch.cat((verified_id.unsqueeze(1), draft_tokens), dim=1).flatten()

    # seq_lens_sum == sum(seq_lens); seq_lens: sequence length without draft tokens
    bs = seq_lens.numel()
    device = seq_lens.device
    # e.g. for bs=1, tree_mask: num_draft_token, seq_lens_sum + num_draft_token (flattened)
    # where each row indicates the attending pattern of each draft token
    # if use_partial_packed_tree_mask is True, tree_mask: num_draft_token (flattened, packed)
    if tree_mask_buf is not None:
        tree_mask = tree_mask_buf
        if tree_mask_mode == TreeMaskMode.QLEN_ONLY:
            tree_mask.fill_(True)
        elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
            tree_mask.fill_(0)
        elif tree_mask_mode == TreeMaskMode.FULL_MASK:
            tree_mask.fill_(True)
        else:
            raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY:
        tree_mask = torch.full(
            (num_verify_tokens * bs * num_verify_tokens,),
            True,
            dtype=torch.bool,
            device=device,
        )
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        packed_dtypes = [torch.uint8, torch.uint16, torch.uint32]
        packed_dtype_idx = int(math.ceil(math.log2((num_verify_tokens + 7) // 8)))
        tree_mask = torch.zeros(
            (num_verify_tokens * bs,),
            dtype=packed_dtypes[packed_dtype_idx],
            device=device,
        )
    elif tree_mask_mode == TreeMaskMode.FULL_MASK:
        tree_mask = torch.full(
            (
                seq_lens_sum * num_verify_tokens
                + num_verify_tokens * num_verify_tokens * bs,
            ),
            True,
            device=device,
        )
    else:
        raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")

    # TODO: make them torch.empty and fuse them into `sgl_build_tree_kernel`
    retrive_buf = torch.full(
        (3, bs, num_verify_tokens), -1, device=device, dtype=torch.long
    )
    retrive_index, retrive_next_token, retrive_next_sibling = retrive_buf
    # position: where each token belongs to
    # e.g. if depth of each draft token is [0, 1, 1, 2] and the prompt length is 7
    # then, positions = [7, 8, 8, 9]
    if position_buf is not None:
        positions = position_buf
    else:
        positions = torch.empty(
            (bs * num_verify_tokens,), device=device, dtype=torch.long
        )

    sgl_build_tree_kernel_efficient(
        parent_list,
        top_scores_index,
        seq_lens,
        tree_mask,
        positions,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        topk,
        spec_steps,
        num_verify_tokens,
        tree_mask_mode,
    )
    return (
        tree_mask,
        positions,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        draft_tokens,
    )


def organize_draft_results_bounded_talon(
    score_list: List[torch.Tensor],
    token_list: List[torch.Tensor],
    parents_list: List[torch.Tensor],
    num_draft_token: int,
    anchor_ratio: float = 0.04,
):
    """
    Organize draft results with per-depth anchor pruning.
    Each layer's candidates whose score is below (anchor_ratio * layer_max_score)
    are removed, along with all their descendants.
    Unlike batch_organize_draft_results_clamp_final_N, no global supplement step
    is performed after pruning.

    Returns:
        parent_list, top_scores_index, draft_tokens_out,
        (per_seq_counts + 1, max_final + 1) or num_draft_token (if no pruning occurred)
    """
    bs = score_list[0].shape[0]
    if bs == 1:
        return organize_draft_results(score_list, token_list, parents_list, num_draft_token)

    spec_steps = len(score_list)
    device     = score_list[0].device
    topk_width = score_list[0].shape[-1]

    score_list_cat = torch.cat(score_list, dim=1).flatten(1)   # (bs, total_cands)
    ss_token_list  = torch.cat(token_list,  dim=1)             # (bs, total_cands)
    bs, total_cands = score_list_cat.shape

    k = num_draft_token - 1  # target token count per seq

    # Step 1: Build per-layer anchor_clamped mask with child propagation
    layer_size = [topk_width] + [topk_width * topk_width] * (spec_steps - 1)
    layer_off  = [0]
    for d in range(spec_steps - 1):
        layer_off.append(layer_off[-1] + layer_size[d])

    anchor_clamped = torch.zeros(bs, total_cands, dtype=torch.bool, device=device)
    for d in range(spec_steps):
        off_d = layer_off[d]
        n_d   = layer_size[d]
        layer_scores  = score_list_cat[:, off_d:off_d + n_d]           # (bs, n_d)
        max_scores_d  = layer_scores.max(dim=1, keepdim=True).values    # (bs, 1)
        anchor_thresh = anchor_ratio * max_scores_d                     # (bs, 1)
        below = layer_scores < anchor_thresh                            # (bs, n_d)
        if d == 0:
            layer_clamped = below
        else:
            local_ids        = torch.arange(n_d, device=device)
            parent_rank      = local_ids // topk_width
            if d == 1:
                parent_global = parents_list[0][:, 1:]   # (bs, topk_width)
            else:
                parent_global = parents_list[d - 1]       # (bs, topk_width*topk_width)
            parent_global_nd = parent_global[:, parent_rank]            # (bs, n_d)
            parent_clamped   = anchor_clamped.gather(1, parent_global_nd)  # (bs, n_d)
            layer_clamped    = below | parent_clamped
        anchor_clamped[:, off_d:off_d + n_d] = layer_clamped

    # Step 2: effective_scores + per-seq topk k
    effective_scores  = score_list_cat.masked_fill(anchor_clamped, float('-inf'))
    top_scores        = torch.topk(effective_scores, k, dim=-1)
    sort_result       = torch.sort(top_scores.indices)
    top_idx_sorted    = sort_result.values                           # (bs, k)
    top_scores_sorted = top_scores.values.gather(1, sort_result.indices)

    # Step 3: valid_mask
    valid_mask   = top_scores_sorted > float('-inf')                # (bs, k) bool
    valid_counts = valid_mask.sum(dim=1)                            # (bs,)

    # Build parent_list
    if len(parents_list) > 1:
        parent_list = torch.cat(parents_list[:-1], dim=1)
    else:
        parent_list = torch.empty(bs, 0, device=device)

    # Fast path: all tokens are valid (no pruning occurred)
    if valid_mask.all():
        draft_tokens = torch.gather(ss_token_list, index=top_idx_sorted, dim=1)
        return parent_list, top_idx_sorted, draft_tokens, num_draft_token

    # Step 4: No global supplement — build final buffer from valid tokens only
    max_final = int(valid_counts.max().item())

    if max_final == 0:
        empty_buf = torch.full((bs, 1), -1, dtype=torch.long, device=device)
        empty_tok = torch.zeros(bs, 1, dtype=ss_token_list.dtype, device=device)
        return parent_list, empty_buf, empty_tok, (
            torch.ones(bs, dtype=torch.long, device=device), 2
        )

    valid_col = (valid_mask.long().cumsum(dim=1) - 1).clamp(min=0)  # (bs, k)
    row_idx   = torch.arange(bs, device=device).unsqueeze(1).expand(bs, k)
    v_rows = row_idx[valid_mask]
    v_cols = valid_col[valid_mask]
    v_vals = top_idx_sorted[valid_mask]

    final_buf = torch.full((bs, max_final), total_cands, dtype=torch.long, device=device)
    final_buf[v_rows, v_cols] = v_vals

    # Step 5: Sort by local index
    final_order = torch.argsort(final_buf, dim=1, stable=True)
    final_buf   = final_buf.gather(1, final_order)

    # Step 6: Build padded output
    pad_mask         = final_buf >= total_cands
    safe_idx         = final_buf.clamp(max=total_cands - 1)
    draft_tokens_out = ss_token_list.gather(1, safe_idx)
    draft_tokens_out.masked_fill_(pad_mask, 0)
    final_buf.masked_fill_(pad_mask, -1)

    return parent_list, final_buf, draft_tokens_out, (torch.sum(~pad_mask, dim=1) + 1, max_final + 1)


def build_tree_kernel_efficient_variable(
    verified_id: torch.Tensor,
    parent_list: List[torch.Tensor],
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    num_verify_tokens_per_seq: torch.Tensor,
    tree_mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
    tree_mask_buf: Optional[torch.Tensor] = None,
    position_buf: Optional[torch.Tensor] = None,
):
    """
    Build the draft tree mask and retrieval indices for variable draft tree mode,
    where each sequence can have a different number of draft tokens.

    num_verify_tokens is the maximum (padded) number of verify tokens per seq.
    num_verify_tokens_per_seq is a (bs,) tensor with the actual count per seq.

    Returns a 7-tuple:
        (custom_mask, positions, retrive_index, retrive_next_token,
         retrive_next_sibling, draft_tokens_flat, num_verify_tokens_per_seq)
    """
    draft_tokens = torch.cat((verified_id.unsqueeze(1), draft_tokens), dim=1).flatten()
    bs = seq_lens.numel()
    device = seq_lens.device

    # Compute compact base offsets for each seq in custom_mask.
    # Layout: for seq i there are nv_i rows, each of width (seq_len_i + nv_i).
    row_sizes = num_verify_tokens_per_seq * (seq_lens + num_verify_tokens_per_seq)
    compact_base_offsets = torch.cat([
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.cumsum(row_sizes, dim=0)[:-1],
    ])
    custom_mask = torch.ones(int(row_sizes.sum()), dtype=torch.bool, device=device)

    retrive_buf = torch.full(
        (3, bs, num_verify_tokens), -1, device=device, dtype=torch.long
    )
    retrive_index, retrive_next_token, retrive_next_sibling = retrive_buf
    positions = torch.empty(
        (bs * num_verify_tokens,), device=device, dtype=torch.long
    )

    torch.ops.variable_dt_cuda.build_tree_kernel_efficient_variable_compact.default(
        parent_list,
        top_scores_index,
        seq_lens,
        custom_mask,
        positions,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        topk,
        spec_steps,
        num_verify_tokens,
        num_verify_tokens_per_seq,
        compact_base_offsets,
    )
    return (
        custom_mask,
        positions,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        draft_tokens,
        num_verify_tokens_per_seq,
    )
