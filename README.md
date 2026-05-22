# SGLang with Variable Draft Tree (based on v0.5.3.post3)

This repository is a fork of [SGLang v0.5.3.post3](https://github.com/sgl-project/sglang/releases/tag/v0.5.3.post3) with a single major feature addition: **variable draft tree size** (`--variable-dt`), which allows each sequence in a speculative decoding batch to use a different number of draft tokens.

---

## Feature Overview

Standard EAGLE speculative decoding assigns a fixed number of draft tokens (`--speculative-num-draft-tokens`) to every sequence in a batch. The `--variable-dt` feature relaxes this constraint: low-confidence branches are pruned per-sequence using a per-depth anchor ratio, so each sequence ends up verifying a different number of tokens. This can improve throughput when sequences have heterogeneous acceptance rates.

---

## Changes from v0.5.3.post3

### 1. New CUDA Extension: `variable_dt_cuda/`

A new directory `variable_dt_cuda/` has been added at the repository root. It contains a custom CUDA extension (a PyTorch operator library) compiled separately from `sgl-kernel`.

**Files:**

| File | Description |
|------|-------------|
| `variable_dt_cuda/variable_dt_cuda.cu` | CUDA kernels merged from two source files. Contains four kernels and their launchers: `build_tree_efficient`, `build_tree_efficient_variable`, `build_tree_efficient_partial_packed`, `build_tree_efficient_variable_compact`, and `verify_tree_greedy`. |
| `variable_dt_cuda/eagle_extension.cc` | Torch operator registration under namespace `variable_dt_cuda`. Registers all four ops so they are accessible as `torch.ops.variable_dt_cuda.*`. |
| `variable_dt_cuda/CMakeLists.txt` | CMake build file. Produces a shared library `variable_dt_cuda.so` loadable as a Python extension. |

**Registered ops (`torch.ops.variable_dt_cuda.*`):**

- `build_tree_kernel_efficient` — fixed-size tree mask (same semantics as `sgl_kernel.build_tree_kernel_efficient`)
- `build_tree_kernel_efficient_variable` — variable-size tree mask using `num_verify_tokens_per_seq` as a per-seq count
- `build_tree_kernel_efficient_variable_compact` — compact-layout variable tree mask; used internally by `build_tree_kernel_efficient_variable`
- `verify_tree_greedy` — greedy tree verification kernel

**Build:**
```bash
cd variable_dt_cuda
cmake -B build && cmake --build build -j$(nproc)
```
The resulting `.so` must be loaded before the speculative worker starts (e.g. via `torch.ops.load_library`).

---

### 2. `python/sglang/srt/server_args.py`

Two new fields added to `ServerArgs`:

```python
variable_dt: bool = False
anchor_ratio: float = 0.04
```

Two new CLI arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--variable-dt` | `False` | Enable variable draft tree mode. |
| `--anchor-ratio` | `0.04` | Per-depth anchor pruning ratio. Candidates whose score is below `anchor_ratio × layer_max_score` are pruned, along with all their descendants. |

---

### 3. `python/sglang/srt/speculative/eagle_utils.py`

Three new functions appended:

#### `organize_draft_results_bounded_talon`
Per-depth anchor pruning **without** a global supplement step. The pruning strategy is adapted (with modifications) from the [TALON paper (arXiv:2601.07353)](https://arxiv.org/pdf/2601.07353): for each draft tree layer, candidates whose score falls below `anchor_ratio × layer_max_score` are masked out, and the mask propagates to all descendant nodes. Only tokens that survive pruning are returned; the per-sequence token count may be less than `num_draft_token - 1`.

Returns: `(parent_list, top_scores_index, draft_tokens_out, (per_seq_counts+1, max_final+1))`

#### `batch_organize_draft_results_clamp_final_N`
Same per-depth anchor pruning as above, but **with** a global supplement step: after pruning, a pool of unselected candidates is used to fill remaining capacity up to `num_draft_token - 1` per sequence. The supplement is capped per-sequence so no sequence exceeds its budget.

Returns: same format as `organize_draft_results_bounded_talon`.

#### `build_tree_kernel_efficient_variable`
Builds the compact attention mask, positions, and retrieval indices for variable-length draft token counts. Calls `torch.ops.variable_dt_cuda.build_tree_kernel_efficient_variable_compact`.

Returns a 7-tuple: `(custom_mask, positions, retrive_index, retrive_next_token, retrive_next_sibling, draft_tokens_flat, num_verify_tokens_per_seq)`

---

### 4. `python/sglang/srt/speculative/eagle_worker.py`

- **Imports**: `organize_draft_results_bounded_talon`, `batch_organize_draft_results_clamp_final_N`, and `build_tree_kernel_efficient_variable` added to the `eagle_utils` import.
- **`__init__`**: `self.variable_dt` and `self.anchor_ratio` read from `server_args`.
- **`draft_forward`**: Now returns a **4-tuple** `(parent_list, top_scores_index, draft_tokens, num_verify_tokens_info)`.
  - When `variable_dt=True`: calls `organize_draft_results_bounded_talon` and returns the `(per_seq_counts+1, max_final+1)` tuple as the 4th element.
  - Otherwise: returns `self.speculative_num_draft_tokens` (int) as the 4th element.
- **Main decode step (formerly `prepare_input`)**: Branches on `isinstance(num_verify_tokens_info, tuple)`:
  - **Tuple path** (variable_dt): calls `build_tree_kernel_efficient_variable` and populates `EagleVerifyInput` with `num_verify_tokens_per_seq`.
  - **Int path** (standard): calls the original `build_tree_kernel_efficient` unchanged.

---

### 5. `python/sglang/srt/speculative/eagle_info.py`

Changes to `EagleVerifyInput`:

#### New field
```python
num_verify_tokens_per_seq: Optional[torch.Tensor] = None  # shape (bs,)
```

#### `prepare_for_verify` (refactored)
Now dispatches to one of two private methods:
- `_prepare_for_verify_variable`: allocates exactly `sum(num_verify_tokens_per_seq)` KV slots using `alloc_token_slots`.
- `_prepare_for_verify_original`: original fixed-size logic (unchanged).

#### New method: `_remove_padding_tokens`
After KV allocation, strips padding from `draft_token` and `positions`. Uses vectorized tensor operations (no Python loops). Builds:
- `self.index_mapping`: maps padded indices to compact indices (`-1` for padding positions).
- `self._valid_padded_indices`: cached for use in `verify()`.

Saves the original padded `draft_token` as `self.draft_token_with_padding` for use in the verify kernel (which expects padded input).

#### `generate_attn_arg_prefill` (updated)
Variable-length path builds `qo_indptr` from cumsum of `num_verify_tokens_per_seq` and passes a per-seq vector `kv_extra`. The fixed path is unchanged.

#### `verify` (updated)
- `candidates` uses `self.draft_token_with_padding` in variable mode.
- `predict` is allocated at padded size `(bs * draft_token_num,)` in variable mode.
- Precomputes `_row_idx` / `_col_idx` scatter indices for both greedy and non-greedy paths.
- **Greedy path**: scatters argmax results into padded `target_predict` tensor.
- **Non-greedy path**: uses `repeat_interleave` with actual per-seq counts, then pads softmax probabilities back to `(bs, draft_token_num, vocab)`.
- **Post-verification**: remaps `predict` and `accept_index` from padded space to compact space using `self._valid_padded_indices` and `self.index_mapping`.

---

## Usage

```bash
python -m sglang.launch_server \
    --model-path <target_model> \
    --speculative-algorithm EAGLE \
    --speculative-model-path <draft_model> \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 8 \
    --speculative-num-draft-tokens 64 \
    --variable-dt \
    --anchor-ratio 0.04
```

The `--variable-dt` flag is only meaningful when combined with EAGLE speculative decoding. The `--anchor-ratio` controls how aggressively low-scoring branches are pruned; lower values prune more aggressively.
