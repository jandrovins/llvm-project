// Compile the device callbacks with AMD address spaces and hardware builtins.
// Emitting bitcode exercises the real target path without an AMD device.
// RUN: %inputgen-gpu-cc --target=amdgcn-amd-amdhsa -mcpu=gfx90a -std=gnu11 -O2 -ffreestanding -nogpulib -nostdlibinc -fconvergent-functions -emit-llvm -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.bc
