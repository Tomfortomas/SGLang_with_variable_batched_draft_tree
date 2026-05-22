cmake_minimum_required(VERSION 3.18)
project(variable_dt_cuda LANGUAGES CXX CUDA)

# ── Python ──────────────────────────────────────────────────────────────────
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# ── CUDA ────────────────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)

# ── Torch ───────────────────────────────────────────────────────────────────
# If CMAKE_PREFIX_PATH is not set on the command line, query from the Python environment automatically
if(NOT DEFINED CMAKE_PREFIX_PATH OR CMAKE_PREFIX_PATH STREQUAL "")
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
endif()
find_package(Torch REQUIRED)

# ── Query Torch ABI flag ─────────────────────────────────────────────────────
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
  OUTPUT_VARIABLE TORCH_CXX11_ABI
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(TORCH_CXX11_ABI STREQUAL "0")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
else()
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)
endif()

# ── Source of pytorch_extension_utils.h ─────────────────────────────────────
# Prefer using the existing build/_deps cache; otherwise download via FetchContent
include(FetchContent)
set(FLASHINFER_TAG "v0.2.6")

# Check if the build cache directory for sgl-kernel already exists
set(FLASHINFER_CACHED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../sgl-kernel/build/_deps/repo-flashinfer-src")
if(EXISTS "${FLASHINFER_CACHED_DIR}/csrc/pytorch_extension_utils.h")
  message(STATUS "Using cached flashinfer: ${FLASHINFER_CACHED_DIR}")
  set(FLASHINFER_CSRC_DIR "${FLASHINFER_CACHED_DIR}/csrc")
else()
  message(STATUS "Cache not found, downloading flashinfer ${FLASHINFER_TAG} via FetchContent")
  FetchContent_Declare(
    flashinfer
    GIT_REPOSITORY https://github.com/flashinfer-ai/flashinfer.git
    GIT_TAG        ${FLASHINFER_TAG}
    GIT_SHALLOW    TRUE
  )
  FetchContent_MakeAvailable(flashinfer)
  set(FLASHINFER_CSRC_DIR "${flashinfer_SOURCE_DIR}/csrc")
endif()

# ── Build target ─────────────────────────────────────────────────────────────
# Using torch_extension style: compile as a shared library; filename must match the Python import name
Python3_add_library(variable_dt_cuda MODULE WITH_SOABI
  variable_dt_cuda.cu
  eagle_extension.cc
)

# ── Include paths ────────────────────────────────────────────────────────────
target_include_directories(variable_dt_cuda PRIVATE
  ${FLASHINFER_CSRC_DIR}                        # pytorch_extension_utils.h
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include     # sgl-kernel/include (pytorch_extension_utils_rocm.h, etc.)
)

# ── CUDA compilation options ─────────────────────────────────────────────────
set_target_properties(variable_dt_cuda PROPERTIES
  CUDA_STANDARD          17
  CXX_STANDARD           17
  POSITION_INDEPENDENT_CODE ON
)

target_compile_options(variable_dt_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
    -O3
    -Xcompiler -fPIC
    --expt-relaxed-constexpr
    --expt-extended-lambda
    -gencode=arch=compute_89,code=sm_89   # Ada Lovelace (RTX 40xx / L40)
    -gencode=arch=compute_90,code=sm_90   # Hopper (H100)
    -std=c++17
  >
)

# ── Linking ──────────────────────────────────────────────────────────────────
target_link_libraries(variable_dt_cuda PRIVATE
  ${TORCH_LIBRARIES}
  c10
  CUDA::cudart
)

# ── Installation ─────────────────────────────────────────────────────────────
# Query the site-packages path of the current Python environment; importable after installation
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c
    "import site; print(site.getsitepackages()[0])"
  OUTPUT_VARIABLE Python3_SITE_PACKAGES
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
message(STATUS "Installation target directory: ${Python3_SITE_PACKAGES}")

install(TARGETS variable_dt_cuda DESTINATION "${Python3_SITE_PACKAGES}")
