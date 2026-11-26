// --time-kernels on a CUDA program: with an input global, generate and
// replay-checked launch __ig_setup before __ig_entry, and each launch has a
// line, in every run of a generation that runs again: here the program's
// object does not fit a pool of one object. The entry function is C++, and its
// name prints demangled. A kernel
// that faults prints no line for its launch and fails as without the option;
// its setup kernel, which completed, has its line. This needs the CUDA plugin,
// which returns the fault (see launch-failures-nvptx64.c).
//
// RUN: %inputgen-gpu-build _Z6scaledPi '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t
// RUN: %inputgen-gpu-build fault '-O0 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.fault
//
// RUN: %inputgen-gpu generate %t.generate --num-teams=2 --num-threads=3 --inputgen-data=%t.record --time-kernels 2>&1 > /dev/null | FileCheck %s --check-prefix=SETUP --match-full-lines --implicit-check-not=llvm-inputgen-gpu
// RUN: %inputgen-gpu generate %t.generate --pool-bytes=1024 --max-pool-bytes=1024 --inputgen-data=%t.pool --time-kernels 2>&1 > /dev/null | FileCheck %s --check-prefix=POOL --match-full-lines --implicit-check-not=llvm-inputgen-gpu
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record --time-kernels 2>&1 > /dev/null | FileCheck %s --check-prefix=REPLAY --match-full-lines --implicit-check-not=llvm-inputgen-gpu
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record --time-kernels 2>&1 > /dev/null | FileCheck %s --check-prefix=SETUP --match-full-lines --implicit-check-not=llvm-inputgen-gpu
//
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.fault.generate --inputgen-data=%t.fault.record --time-kernels 2>&1 | FileCheck %s --check-prefix=FAULT --match-full-lines --implicit-check-not=llvm-inputgen-gpu
// RUN: not test -e %t.fault.record
//
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
//
// SETUP:      llvm-inputgen-gpu: kernel '__ig_setup' of 'scaled(int*)' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
// SETUP-NEXT: llvm-inputgen-gpu: kernel '__ig_entry' of 'scaled(int*)' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
//
// POOL:      llvm-inputgen-gpu: kernel '__ig_setup' of 'scaled(int*)' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
// POOL-NEXT: llvm-inputgen-gpu: kernel '__ig_entry' of 'scaled(int*)' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (out of memory: the pool ran out; relaunching)
// POOL-NEXT: llvm-inputgen-gpu: the pool of 1024 bytes ran out; generating again with objects of 64 bytes in a pool of 1024 bytes
// POOL-NEXT: llvm-inputgen-gpu: kernel '__ig_setup' of 'scaled(int*)' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (relaunch 1: the pool ran out)
// POOL-NEXT: llvm-inputgen-gpu: kernel '__ig_entry' of 'scaled(int*)' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (relaunch 1: the pool ran out)
//
// REPLAY:      llvm-inputgen-gpu: kernel '__ig_replay_setup' of 'scaled(int*)' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
// REPLAY-NEXT: llvm-inputgen-gpu: kernel '__ig_replay_entry' of 'scaled(int*)' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
//
// FAULT:      llvm-inputgen-gpu: kernel '__ig_setup' of 'fault' took {{[0-9]+[.][0-9][0-9][0-9]}} ms
// FAULT-NEXT: llvm-inputgen-gpu: error: failed to launch kernel '__ig_entry': {{.*}}illegal memory access{{.*}}

__device__ int Factor;

__device__ int scaled(int *P) { return *P * Factor; }

extern "C" __device__ int fault(int *P) { return *(volatile int *)0x10 + *P; }
