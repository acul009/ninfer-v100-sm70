ninfer_add_op_test(ninfer_qsa_tail_extract_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tail_extract.cpp"
  LIBRARIES ninfer_ops)

if(NINFER_TARGET STREQUAL "v100")
  set(qsa_prepare_formats bf16)
  set(qsa_attention_formats bf16)
else()
  set(qsa_prepare_formats "")
  set(qsa_attention_formats bf16 int8 fp8 nvfp4 k8v4)
endif()

ninfer_add_op_test(ninfer_qsa_prepare_test
  PROCESSORS 2 COST 90
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepare.cpp"
  LIBRARIES ninfer_ops
  FORMATS ${qsa_prepare_formats})

ninfer_add_op_test(ninfer_qsa_indexer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_indexer.cpp"
  LIBRARIES ninfer_ops CUDA::cuda_driver)

ninfer_add_op_test(ninfer_qsa_sparse_gqa_test
  PROCESSORS 2 COST 95
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_gqa.cpp"
  LIBRARIES ninfer_ops CUDA::cuda_driver
  FORMATS ${qsa_attention_formats})
