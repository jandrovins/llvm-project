// Atomic and volatile memory accesses go through the callbacks like any other.
// In particular their first reads see generated scalar input: with seed 0,
// thread 0 reads 12 + 17 + 15 + 31 and each thread reads its own values.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=excluded %t.bc -o %t.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.linked.bc -o %t.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.ptx -o %t.image
// RUN: %inputgen-gpu generate --seed=0 %t.image --num-teams=2 --num-threads=3 --inputgen-data %t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.image --num-teams=1 --num-threads=1 --object-bytes=7 --objects-per-thread=0 --inputgen-data %t.record | FileCheck %s --check-prefix=REP
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// GEN:      {{^}}result[0] = 75{{$}}
// GEN-NEXT: {{^}}result[1] = 64{{$}}
// GEN-NEXT: {{^}}result[2] = 63{{$}}
// GEN-NEXT: {{^}}result[3] = 60{{$}}
// GEN-NEXT: {{^}}result[4] = 50{{$}}
// GEN-NEXT: {{^}}result[5] = 75{{$}}
// GEN-NOT: result[6]
// REP:      {{^}}replay result[0] = 75{{$}}
// REP-NEXT: {{^}}replay result[1] = 64{{$}}
// REP-NEXT: {{^}}replay result[2] = 63{{$}}
// REP-NEXT: {{^}}replay result[3] = 60{{$}}
// REP-NEXT: {{^}}replay result[4] = 50{{$}}
// REP-NEXT: {{^}}replay result[5] = 75{{$}}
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
