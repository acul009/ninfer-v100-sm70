target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/context_kv_materialize.cpp")
if(NINFER_TARGET STREQUAL "v100")
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/v100/dispatch.cu")
else()
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/dispatch.cu"
    "${CMAKE_CURRENT_LIST_DIR}/bf16.cu")
endif()
