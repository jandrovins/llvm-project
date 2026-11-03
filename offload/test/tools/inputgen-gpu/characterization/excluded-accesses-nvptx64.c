// Atomic and volatile memory accesses execute directly. In particular their
// first reads see the zero-filled objects, rather than generated scalar input.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=excluded %t.bc -o %t.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.linked.bc -o %t.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.ptx -o %t.image
// RUN: %inputgen-gpu generate %t.image --num-teams=2 --num-threads=3 --inputgen-data %t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.image --num-teams=1 --num-threads=1 --object-bytes=7 --objects-per-thread=0 --inputgen-data %t.record | FileCheck %s --check-prefix=REP
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// GEN:      {{^}}result[0] = 48{{$}}
// GEN-NEXT: {{^}}result[1] = 48{{$}}
// GEN-NEXT: {{^}}result[2] = 48{{$}}
// GEN-NEXT: {{^}}result[3] = 48{{$}}
// GEN-NEXT: {{^}}result[4] = 48{{$}}
// GEN-NEXT: {{^}}result[5] = 48{{$}}
// GEN-NOT: result[6]
// REP:      {{^}}replay result[0] = 48{{$}}
// REP-NEXT: {{^}}replay result[1] = 48{{$}}
// REP-NEXT: {{^}}replay result[2] = 48{{$}}
// REP-NEXT: {{^}}replay result[3] = 48{{$}}
// REP-NEXT: {{^}}replay result[4] = 48{{$}}
// REP-NEXT: {{^}}replay result[5] = 48{{$}}
// REP-NOT: result[6]

int excluded(volatile int *V, _Atomic(int) *A) {
  int BeforeVolatile = *V;
  *V = 17;
  int AfterVolatile = *V;
  int BeforeAtomic = __c11_atomic_load(A, __ATOMIC_RELAXED);
  __c11_atomic_store(A, 31, __ATOMIC_RELAXED);
  int AfterAtomic = __c11_atomic_load(A, __ATOMIC_RELAXED);
  return BeforeVolatile + AfterVolatile + BeforeAtomic + AfterAtomic;
}
