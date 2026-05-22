/*
 * Registers functions from variable_dt_cuda.cu as Torch custom operators,
 * making them callable from Python via torch.ops.variable_dt_cuda.<func>().
 */
#include <torch/library.h>
#include <ATen/ATen.h>

// Forward declarations, consistent with the function signatures in variable_dt_cuda.cu
void build_tree_kernel_efficient(
    at::Tensor parent_list,
    at::Tensor selected_index,
    at::Tensor verified_seq_len,
    at::Tensor tree_mask,
    at::Tensor positions,
    at::Tensor retrive_index,
    at::Tensor retrive_next_token,
    at::Tensor retrive_next_sibling,
    int64_t topk,
    int64_t depth,
    int64_t draft_token_num,
    int64_t tree_mask_mode);

void build_tree_kernel_efficient_variable(
    at::Tensor parent_list,
    at::Tensor selected_index,
    at::Tensor verified_seq_len,
    at::Tensor tree_mask,
    at::Tensor positions,
    at::Tensor retrive_index,
    at::Tensor retrive_next_token,
    at::Tensor retrive_next_sibling,
    int64_t topk,
    int64_t depth,
    int64_t draft_token_num,
    int64_t tree_mask_mode,
    at::Tensor num_verify_tokens_per_seq);

void build_tree_kernel_efficient_variable_compact(
    at::Tensor parent_list,
    at::Tensor selected_index,
    at::Tensor verified_seq_len,
    at::Tensor custom_mask,
    at::Tensor positions,
    at::Tensor retrive_index,
    at::Tensor retrive_next_token,
    at::Tensor retrive_next_sibling,
    int64_t    topk,
    int64_t    depth,
    int64_t    draft_token_num,
    at::Tensor num_verify_tokens_per_seq,
    at::Tensor compact_base_offsets);

void verify_tree_greedy(
    at::Tensor predicts,
    at::Tensor accept_index,
    at::Tensor accept_token_num,
    at::Tensor candidates,
    at::Tensor retrive_index,
    at::Tensor retrive_next_token,
    at::Tensor retrive_next_sibling,
    at::Tensor target_predict,
    int64_t cuda_stream);

// Register under the namespace "variable_dt_cuda" as Torch ops
TORCH_LIBRARY(variable_dt_cuda, m) {
  m.def(
    "build_tree_kernel_efficient("
      "Tensor parent_list, Tensor selected_index, Tensor verified_seq_len, "
      "Tensor tree_mask, Tensor positions, Tensor retrive_index, "
      "Tensor retrive_next_token, Tensor retrive_next_sibling, "
      "int topk, int depth, int draft_token_num, int tree_mask_mode) -> ()"
  );
  m.def(
    "build_tree_kernel_efficient_variable("
      "Tensor parent_list, Tensor selected_index, Tensor verified_seq_len, "
      "Tensor tree_mask, Tensor positions, Tensor retrive_index, "
      "Tensor retrive_next_token, Tensor retrive_next_sibling, "
      "int topk, int depth, int draft_token_num, int tree_mask_mode, "
      "Tensor num_verify_tokens_per_seq) -> ()"
  );
  m.def(
    "build_tree_kernel_efficient_variable_compact("
      "Tensor parent_list, Tensor selected_index, Tensor verified_seq_len, "
      "Tensor! custom_mask, Tensor positions, Tensor! retrive_index, "
      "Tensor! retrive_next_token, Tensor! retrive_next_sibling, "
      "int topk, int depth, int draft_token_num, "
      "Tensor num_verify_tokens_per_seq, Tensor compact_base_offsets) -> ()"
  );
  m.def(
    "verify_tree_greedy("
      "Tensor! predicts, Tensor! accept_index, Tensor! accept_token_num, "
      "Tensor candidates, Tensor retrive_index, Tensor retrive_next_token, "
      "Tensor retrive_next_sibling, Tensor target_predict, "
      "int cuda_stream) -> ()"
  );
}

TORCH_LIBRARY_IMPL(variable_dt_cuda, CUDA, m) {
  m.impl("build_tree_kernel_efficient",          &build_tree_kernel_efficient);
  m.impl("build_tree_kernel_efficient_variable", &build_tree_kernel_efficient_variable);
  m.impl("build_tree_kernel_efficient_variable_compact", &build_tree_kernel_efficient_variable_compact);
  m.impl("verify_tree_greedy",                   &verify_tree_greedy);
}
