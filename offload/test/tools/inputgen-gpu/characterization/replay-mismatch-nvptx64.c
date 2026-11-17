// Replay must diagnose accesses absent from the recording and ABI mismatches.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.original.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=original %t.original.bc -o %t.original.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.original.linked.bc -o %t.original.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.original.ptx -o %t.original.image
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.unseen.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=unseen %t.unseen.bc -o %t.unseen.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.unseen.linked.bc -o %t.unseen.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.unseen.ptx -o %t.unseen.image
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.different.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=different %t.different.bc -o %t.different.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.different.linked.bc -o %t.different.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.different.ptx -o %t.different.image
// RUN: %inputgen-gpu generate --seed=0 %t.original.image --inputgen-data %t.record | FileCheck %s --check-prefix=GEN
// RUN: %not %inputgen-gpu replay-checked %t.unseen.image --inputgen-data %t.record 2>&1 | FileCheck %s --check-prefix=UNSEEN
// RUN: %not %inputgen-gpu replay-checked %t.different.image --inputgen-data %t.record 2>&1 | FileCheck %s --check-prefix=LAYOUT
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// GEN: result[0] = 12
// UNSEEN: device GPU thread 0 reported InputGen factory error 4
// LAYOUT: device GPU thread 0 reported InputGen factory error 1
int original(int *p) { return p[0]; }
int unseen(int *p) { return p[1]; }
int different(int *p, long long x) { return p[0] + x; }
