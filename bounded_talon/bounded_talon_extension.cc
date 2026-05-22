/*
 * bounded_talon_extension.cc
 *
 * pybind11 module definition for bounded_talon_cuda.
 * Exposes build_anchor_clamped_impl (defined in bounded_talon_cuda.cu)
 * under the module name "bounded_talon_cuda".
 */

#include <torch/extension.h>
#include <pybind11/stl.h>   // std::vector<torch::Tensor> automatic conversion

// Forward declaration from bounded_talon_cuda.cu
torch::Tensor build_anchor_clamped_impl(
    torch::Tensor              scores,
    std::vector<torch::Tensor> parents_list,
    int64_t                    spec_steps,
    int64_t                    topk_width,
    double                     anchor_ratio);

PYBIND11_MODULE(bounded_talon_cuda, m) {
    m.doc() = "CUDA kernels for bounded-talon speculative decoding (anchor-clamped mask)";

    m.def(
        "build_anchor_clamped",
        &build_anchor_clamped_impl,
        R"doc(
build_anchor_clamped(scores, parents_list, spec_steps, topk_width, anchor_ratio=0.04) -> Tensor

For each (batch, candidate) pair, determine whether the candidate is
"anchor-clamped": its score is below  anchor_ratio * max_score_in_layer,
OR one of its ancestors is already clamped.

Args:
    scores       (Tensor[bs, total_cands], float32, CUDA, contiguous):
                     Concateanted and flattened scores from all spec steps.
                     total_cands = topk_width + topk_width^2 * (spec_steps-1).
    parents_list (List[Tensor], int64, CUDA, contiguous):
                     parents_list[0] shape (bs, topk_width+1) — global indices
                       of layer-0 nodes; column 0 unused, columns 1.. are the
                       topk_width root global indices (used for layer-1 parent lookup).
                     parents_list[d] for d>=1 shape (bs, >=topk_width) — global
                       indices of the selected parent nodes for layer d+1.
    spec_steps   (int): number of speculation steps.
    topk_width   (int): top-k fan-out per step.
    anchor_ratio (float, default 0.04): fraction of per-layer max score used
                     as the clamping threshold.

Returns:
    Tensor[bs, total_cands], dtype=bool, CUDA — True where candidate is clamped.
)doc",
        py::arg("scores"),
        py::arg("parents_list"),
        py::arg("spec_steps"),
        py::arg("topk_width"),
        py::arg("anchor_ratio") = 0.04);
}
