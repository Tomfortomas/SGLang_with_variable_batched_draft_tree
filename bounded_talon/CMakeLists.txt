cmake_minimum_required(VERSION 3.18)
project(bounded_talon_cuda LANGUAGES CXX CUDA)

# ── Python ───────────────────────────────────────────────────────────────────
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# ── CUDA ─────────────────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)

# ── Torch ────────────────────────────────────────────────────────────────────
# Auto-detect cmake prefix path from the active Python environment
if(NOT DEFINED CMAKE_PREFIX_PATH OR CMAKE_PREFIX_PATH STREQUAL "")
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
      "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
endif()
find_package(Torch REQUIRED)

# ── Torch C++11 ABI flag ─────────────────────────────────────────────────────
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c
    "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
  OUTPUT_VARIABLE TORCH_CXX11_ABI
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(TORCH_CXX11_ABI STREQUAL "0")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
else()
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)
endif()

# ── Build target ─────────────────────────────────────────────────────────────
Python3_add_library(bounded_talon_cuda MODULE WITH_SOABI
  bounded_talon_cuda.cu
  bounded_talon_extension.cc
)

set_target_properties(bounded_talon_cuda PROPERTIES
  CUDA_STANDARD           17
  CXX_STANDARD            17
  POSITION_INDEPENDENT_CODE ON
)

# GPU architecture options — covers A100 (sm_80), Ada/L40 (sm_89), Hopper (sm_90)
# Add or remove gencode lines to match your target hardware.
target_compile_options(bounded_talon_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
    -O3
    -Xcompiler -fPIC
    --expt-relaxed-constexpr
    --expt-extended-lambda
    -gencode=arch=compute_80,code=sm_80
    -gencode=arch=compute_89,code=sm_89
    -gencode=arch=compute_90,code=sm_90
    -std=c++17
  >
)

# ── Find libtorch_python (pybind11 type-casters for at::Tensor)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c
    "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib', 'libtorch_python.so'))"
  OUTPUT_VARIABLE TORCH_PYTHON_LIB_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

# ── Link ─────────────────────────────────────────────────────────────────────
target_link_libraries(bounded_talon_cuda PRIVATE
  ${TORCH_LIBRARIES}
  "${TORCH_PYTHON_LIB_PATH}"
  c10
  CUDA::cudart
)

# ── Install to site-packages ──────────────────────────────────────────────────
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c
    "import site; print(site.getsitepackages()[0])"
  OUTPUT_VARIABLE Python3_SITE_PACKAGES
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
message(STATUS "Install target: ${Python3_SITE_PACKAGES}")
install(TARGETS bounded_talon_cuda DESTINATION "${Python3_SITE_PACKAGES}")
