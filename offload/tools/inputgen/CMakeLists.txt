# Offload is routinely built without compiler-rt (see openmp/docs/Building.md), so
# skip the tool, before creating its target, rather than failing the configure.
if(NOT TARGET inputgen_gpu_host)
  message(STATUS "Skipping llvm-inputgen-gpu: compiler-rt's inputgen_gpu_host "
                 "target is not available")
  return()
endif()

add_offload_tool(llvm-inputgen-gpu llvm-inputgen-gpu.cpp)

llvm_update_compile_flags(llvm-inputgen-gpu)

target_include_directories(llvm-inputgen-gpu PRIVATE
  ${LIBOMPTARGET_INCLUDE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}/../../liboffload/API
)
target_link_libraries(llvm-inputgen-gpu PRIVATE
  inputgen_gpu_host
  LLVMSupport
  omp
  omptarget
)
