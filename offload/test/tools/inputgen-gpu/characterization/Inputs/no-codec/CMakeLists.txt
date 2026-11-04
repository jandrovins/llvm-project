cmake_minimum_required(VERSION 3.20)
project(InputGenGPUWithoutCodec NONE)

# Exercise the tool's configure behavior without defining inputgen_gpu_host.
add_subdirectory("${INPUTGEN_TOOL_DIR}" inputgen)
