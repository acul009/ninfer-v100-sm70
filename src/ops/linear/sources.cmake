if(NINFER_TARGET STREQUAL "v100")
  target_sources(ninfer_ops PRIVATE linear/projection/linear.cpp linear/split/linear_split.cpp
    linear/split/operands.cpp linear/split/bias.cpp linear/v100/projection.cu linear/v100/split.cpp linear/v100/fused.cpp
    linear/topk/linear_topk.cpp linear/topk/operands.cpp linear/topk/merge.cu
    linear/topk/keys/entry.cpp linear/v100/topk.cu)
  return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/kernels/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/projection/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/split/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/add/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/bias/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/swiglu/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/pair/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/topk/sources.cmake")
