/*
 * bounded_talon_cuda.cu
 *
 * CUDA implementation of the anchor-clamped mask construction used in
 * organize_draft_results_bounded_talon.  The function build_anchor_clamped_impl
 * is the hot path: for each speculation depth d it marks every candidate whose
 * score is below  anchor_ratio * max_score_in_layer  as "clamped", and
 * additionally propagates the clamped flag down through the parent-child tree.
 *
 * Exposed to Python via pybind11 in bounded_talon_extension.cc.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <float.h>
#include <vector>

// ---------------------------------------------------------------------------
// Block size for all kernels (power-of-2 required for parallel reduction).
// ---------------------------------------------------------------------------
static constexpr int BLOCK_SIZE = 256;

// ---------------------------------------------------------------------------
// Kernel 1 : compute_layer_max_kernel
//
// For each (batch, layer) pair, compute the maximum score and store it in
// layer_max[bid * spec_steps + did].
//
// Grid : dim3(bs, spec_steps)
// Block: dim3(BLOCK_SIZE)
// Smem : BLOCK_SIZE * sizeof(float)
// ---------------------------------------------------------------------------
__global__ void compute_layer_max_kernel(
    const float* __restrict__ scores,      // (bs, total_cands)  float32
    float*       __restrict__ layer_max,   // (bs, spec_steps)   float32 out
    const int*   __restrict__ layer_offs,  // [spec_steps]       int32
    const int*   __restrict__ layer_szs,   // [spec_steps]       int32
    int total_cands)
{
    int bid = blockIdx.x;   // batch index
    int did = blockIdx.y;   // depth / layer index
    int ns  = gridDim.y;    // spec_steps  (used as stride for layer_max)

    int off = layer_offs[did];
    int sz  = layer_szs[did];
    const float* row = scores + (long long)bid * total_cands;

    extern __shared__ float sdata[];

    // Thread-local max over the assigned slice
    float lmax = -FLT_MAX;
    for (int i = threadIdx.x; i < sz; i += blockDim.x) {
        float v = row[off + i];
        if (v > lmax) lmax = v;
    }
    sdata[threadIdx.x] = lmax;
    __syncthreads();

    // Standard parallel-reduction tree
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x],
                                       sdata[threadIdx.x + stride]);
        __syncthreads();
    }

    if (threadIdx.x == 0)
        layer_max[bid * ns + did] = sdata[0];
}

// ---------------------------------------------------------------------------
// Kernel 2a : mark_clamped_layer0_kernel
//
// Mark layer-0 candidates (roots) as anchor-clamped when their score is
// below  anchor_ratio * layer_max.  No parent propagation needed.
//
// Grid : dim3(ceil(bs * layer_sz / BLOCK_SIZE))
// Block: dim3(BLOCK_SIZE)
// ---------------------------------------------------------------------------
__global__ void mark_clamped_layer0_kernel(
    const float* __restrict__ scores,          // (bs, total_cands)
    bool*        __restrict__ anchor_clamped,  // (bs, total_cands)  out
    const float* __restrict__ layer_max,       // (bs, spec_steps)
    int layer_off,
    int layer_sz,      // = topk_width
    int spec_steps,    // stride for layer_max along dim-1
    int total_cands,
    float anchor_ratio,
    int bs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bs * layer_sz) return;

    int bid = idx / layer_sz;
    int lid = idx % layer_sz;

    float thresh = anchor_ratio * layer_max[bid * spec_steps + 0];
    float s      = scores[(long long)bid * total_cands + layer_off + lid];

    anchor_clamped[(long long)bid * total_cands + layer_off + lid] = (s < thresh);
}

// ---------------------------------------------------------------------------
// Kernel 2b : mark_clamped_layerd_kernel
//
// Mark layer-d (d >= 1) candidates as anchor-clamped when their score is
// below the threshold OR their parent is already clamped.
//
// Parent look-up:
//   parent_rank  = lid / topk_width          (which parent group this lid belongs to)
//   parent_global = parent_data[bid * parent_cols + parent_off + parent_rank]
//                                             (global index in scores/anchor_clamped)
//
// For d == 1: parent_data = parents_list[0],  parent_off = 1  (skip the leading column)
// For d >= 2: parent_data = parents_list[d-1], parent_off = 0
//
// Grid : dim3(ceil(bs * layer_sz / BLOCK_SIZE))
// Block: dim3(BLOCK_SIZE)
// ---------------------------------------------------------------------------
__global__ void mark_clamped_layerd_kernel(
    const float*   __restrict__ scores,          // (bs, total_cands)
          bool*    __restrict__ anchor_clamped,  // (bs, total_cands)  read+write
    const float*   __restrict__ layer_max,       // (bs, spec_steps)
    const int64_t* __restrict__ parent_data,     // (bs, parent_cols)  int64
    int  parent_cols,   // stride of parent_data along dim-1
    int  parent_off,    // column offset: 1 for d==1, else 0
    int  layer_off,
    int  layer_sz,      // = topk_width * topk_width
    int  topk_width,
    int  spec_steps,
    int  depth,
    int  total_cands,
    float anchor_ratio,
    int  bs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bs * layer_sz) return;

    int bid = idx / layer_sz;
    int lid = idx % layer_sz;

    float thresh = anchor_ratio * layer_max[bid * spec_steps + depth];
    float s      = scores[(long long)bid * total_cands + layer_off + lid];
    bool below   = (s < thresh);

    // Propagate parent's clamped flag
    int     parent_rank   = lid / topk_width;
    int64_t parent_global = parent_data[(long long)bid * parent_cols
                                        + parent_off + parent_rank];
    bool parent_clamp = anchor_clamped[(long long)bid * total_cands + parent_global];

    anchor_clamped[(long long)bid * total_cands + layer_off + lid] =
        below || parent_clamp;
}

// ---------------------------------------------------------------------------
// Host entry point
//
// Inputs
//   scores       : (bs, total_cands)  float32  CUDA contiguous
//   parents_list : list of int64 CUDA tensors (see Python wrapper for layout)
//   spec_steps   : number of speculation steps
//   topk_width   : top-k width per step
//   anchor_ratio : threshold ratio  (default 0.04)
//
// Returns
//   anchor_clamped : (bs, total_cands) bool  CUDA
//                    true  → candidate is clamped (score too low or parent clamped)
// ---------------------------------------------------------------------------
torch::Tensor build_anchor_clamped_impl(
    torch::Tensor              scores,
    std::vector<torch::Tensor> parents_list,
    int64_t                    spec_steps,
    int64_t                    topk_width,
    double                     anchor_ratio)
{
    TORCH_CHECK(scores.is_cuda(),       "scores must be a CUDA tensor");
    TORCH_CHECK(scores.is_contiguous(), "scores must be contiguous");
    TORCH_CHECK(scores.scalar_type() == at::kFloat,
                "scores must be float32");

    const int bs          = (int)scores.size(0);
    const int total_cands = (int)scores.size(1);
    const int ns          = (int)spec_steps;
    const int tw          = (int)topk_width;
    auto device           = scores.device();
    auto stream           = at::cuda::getCurrentCUDAStream().stream();

    // ── Compute layer sizes & offsets on the host ─────────────────────────
    std::vector<int> h_szs(ns), h_offs(ns);
    h_szs[0]  = tw;
    h_offs[0] = 0;
    for (int d = 1; d < ns; d++) {
        h_szs[d]  = tw * tw;
        h_offs[d] = h_offs[d - 1] + h_szs[d - 1];
    }

    // Upload metadata to the GPU (clone ensures the GPU tensor owns the memory)
    auto d_szs  = torch::from_blob(h_szs.data(),  {ns}, torch::kInt32)
                      .clone().to(device);
    auto d_offs = torch::from_blob(h_offs.data(), {ns}, torch::kInt32)
                      .clone().to(device);

    // ── Allocate output tensors ───────────────────────────────────────────
    auto anchor_clamped = torch::zeros(
        {bs, total_cands},
        torch::TensorOptions().dtype(torch::kBool).device(device));
    auto layer_max = torch::empty(
        {bs, ns},
        torch::TensorOptions().dtype(torch::kFloat).device(device));

    // ── Kernel 1 : compute per-(batch, layer) maximum ────────────────────
    dim3 grid_max(bs, ns);
    compute_layer_max_kernel<<<grid_max, BLOCK_SIZE,
                               BLOCK_SIZE * sizeof(float), stream>>>(
        scores.data_ptr<float>(),
        layer_max.data_ptr<float>(),
        d_offs.data_ptr<int>(),
        d_szs.data_ptr<int>(),
        total_cands);

    // ── Kernel 2a : layer 0 ───────────────────────────────────────────────
    {
        int n  = bs * h_szs[0];
        int nb = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        mark_clamped_layer0_kernel<<<nb, BLOCK_SIZE, 0, stream>>>(
            scores.data_ptr<float>(),
            anchor_clamped.data_ptr<bool>(),
            layer_max.data_ptr<float>(),
            h_offs[0], h_szs[0], ns,
            total_cands, (float)anchor_ratio, bs);
    }

    // ── Kernel 2b : layers 1 .. spec_steps-1 (sequential per depth) ──────
    // Sequential kernel launches on the same stream guarantees that each
    // layer's results are visible to the next layer's parent-clamped reads.
    for (int d = 1; d < ns; d++) {
        // d == 1 → read parents_list[0], skip its leading column (offset = 1)
        // d >= 2 → read parents_list[d-1], no offset
        torch::Tensor& par = (d == 1) ? parents_list[0] : parents_list[d - 1];
        TORCH_CHECK(par.is_cuda(),
                    "parents_list[", (d == 1 ? 0 : d - 1), "] must be a CUDA tensor");
        TORCH_CHECK(par.is_contiguous(),
                    "parents_list tensors must be contiguous");

        int par_cols = (int)par.size(1);
        int par_off  = (d == 1) ? 1 : 0;

        int n  = bs * h_szs[d];
        int nb = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        mark_clamped_layerd_kernel<<<nb, BLOCK_SIZE, 0, stream>>>(
            scores.data_ptr<float>(),
            anchor_clamped.data_ptr<bool>(),
            layer_max.data_ptr<float>(),
            par.data_ptr<int64_t>(),
            par_cols, par_off,
            h_offs[d], h_szs[d],
            tw, ns, d,
            total_cands, (float)anchor_ratio, bs);
    }

    return anchor_clamped;
}
