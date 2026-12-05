# This suite exercises native MXFP8, NVFP4_MUL, and CSF32 operations.
if(NINFER_TARGET STREQUAL "rtx5090" OR NINFER_TARGET STREQUAL "dgx_spark")
  ninfer_add_op_test(ninfer_native_weight_codec_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/native_formats.cu"
    LIBRARIES ninfer_core)
  target_compile_options(ninfer_native_weight_codec_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>)
endif()
