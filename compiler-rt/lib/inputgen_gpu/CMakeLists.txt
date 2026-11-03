add_compiler_rt_component(inputgen-gpu)

# The host codec owns the factory and input-file protocols.  It is a regular
# C++17 library and must never inherit the freestanding GPU runtime flags.
if(NOT COMPILER_RT_GPU_BUILD)
  add_library(inputgen_gpu_host STATIC
    host/InputGenGPUCodec.cpp)
  target_compile_features(inputgen_gpu_host PUBLIC cxx_std_17)
  target_include_directories(inputgen_gpu_host
    PUBLIC
      $<BUILD_INTERFACE:${COMPILER_RT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>)
  set_target_properties(inputgen_gpu_host PROPERTIES
    FOLDER "compiler-rt/Libraries"
    POSITION_INDEPENDENT_CODE ON)
  add_dependencies(inputgen-gpu inputgen_gpu_host)

  install(TARGETS inputgen_gpu_host
    ARCHIVE DESTINATION lib${LLVM_LIBDIR_SUFFIX}
    COMPONENT inputgen-gpu)
  install(FILES
      ${COMPILER_RT_SOURCE_DIR}/include/inputgen_gpu/InputGenGPUCodec.h
    DESTINATION include/inputgen_gpu
    COMPONENT inputgen-gpu)
  return()
endif()

# Build the device-only runtime for GPU compiler-rt configurations.  The
# instrumentation pass consumes the linked bitcode module, while the archive
# keeps the sources available to regular compiler-rt build machinery.

foreach(arch ${COMPILER_RT_SUPPORTED_ARCH})
  if(NOT "${arch}" MATCHES "^(amdgpu|amdgcn|nvptx64)$")
    continue()
  endif()

  add_compiler_rt_runtime(clang_rt.inputgen_gpu
    STATIC
    ARCHS ${arch}
    SOURCES inputgen_gpu_runtime_state.c
    CFLAGS
      -ffreestanding
      -nogpulib
      -nostdlibinc
      -fconvergent-functions
      -fvisibility=protected
      -flto
    ADDITIONAL_HEADERS inputgen_gpu_runtime_internal.h
    C_STANDARD 11
    PARENT_TARGET inputgen-gpu)

  get_compiler_rt_output_dir(${arch} INPUTGEN_GPU_OUTPUT_DIR)
  get_compiler_rt_install_dir(${arch} INPUTGEN_GPU_INSTALL_DIR)
  set_output_name(INPUTGEN_GPU_OUTPUT_NAME clang_rt.inputgen_gpu ${arch})
  set(INPUTGEN_GPU_BC_OUTPUT
      "${INPUTGEN_GPU_OUTPUT_DIR}/lib${INPUTGEN_GPU_OUTPUT_NAME}.bc")

  # Instrumentor parses a single IR module, so merge the archive's bitcode
  # members before publishing the pass-consumable runtime artifact.
  add_custom_command(
    OUTPUT "${INPUTGEN_GPU_BC_OUTPUT}"
    COMMAND "${LLVM_TOOLS_BINARY_DIR}/llvm-link"
            "$<TARGET_FILE:clang_rt.inputgen_gpu-${arch}>"
            -o "${INPUTGEN_GPU_BC_OUTPUT}"
    DEPENDS clang_rt.inputgen_gpu-${arch}
    COMMENT "Linking lib${INPUTGEN_GPU_OUTPUT_NAME}.bc"
    VERBATIM)
  add_custom_target(clang_rt.inputgen_gpu-${arch}-bc ALL
    DEPENDS "${INPUTGEN_GPU_BC_OUTPUT}")
  add_dependencies(inputgen-gpu clang_rt.inputgen_gpu-${arch}-bc)
  install(FILES "${INPUTGEN_GPU_BC_OUTPUT}"
    DESTINATION "${INPUTGEN_GPU_INSTALL_DIR}"
    COMPONENT inputgen-gpu)
endforeach()
