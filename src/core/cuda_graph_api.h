#pragma once

#include <cuda_runtime_api.h>

namespace ninfer::cuda_graph_api {

// CUDA 13 promoted the edge-aware graph APIs to their unversioned names.
#if CUDART_VERSION < 13000
inline constexpr auto capture_info        = cudaStreamGetCaptureInfo_v3;
inline constexpr auto get_dependent_nodes = cudaGraphNodeGetDependentNodes_v2;
inline constexpr auto update_capture_deps = cudaStreamUpdateCaptureDependencies_v2;
#else
inline constexpr auto capture_info        = cudaStreamGetCaptureInfo;
inline constexpr auto get_dependent_nodes = cudaGraphNodeGetDependentNodes;
inline constexpr auto update_capture_deps = cudaStreamUpdateCaptureDependencies;
#endif

} // namespace ninfer::cuda_graph_api
