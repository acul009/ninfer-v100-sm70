include("${CMAKE_CURRENT_LIST_DIR}/context_materialize/sources.cmake")

if(NOT NINFER_TARGET STREQUAL "v100")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/append/kv_cache_append.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/append/dispatch.cu"
    "${CMAKE_CURRENT_LIST_DIR}/kernels/write.cu"
  )
endif()
