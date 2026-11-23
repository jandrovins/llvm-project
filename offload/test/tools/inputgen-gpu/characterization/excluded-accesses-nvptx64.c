// Atomic and volatile memory accesses go through the callbacks like any other.
// In particular their first reads see generated scalar input: with seed 0,
// thread 0 reads 55 in all, 17 and 31 of it written, and each thread reads its
// own elements.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=excluded %t.bc -o %t.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.linked.bc -o %t.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.ptx -o %t.image
// RUN: %inputgen-gpu generate --seed=0 %t.image --num-teams=2 --num-threads=3 --inputgen-data %t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.image --num-teams=1 --num-threads=1 --object-bytes=7 --max-objects=0 --inputgen-data %t.record | FileCheck %s --check-prefix=REP
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// GEN:      {{^}}result[0] = 55{{$}}
// GEN-NEXT: {{^}}result[1] = 79{{$}}
// GEN-NEXT: {{^}}result[2] = 53{{$}}
// GEN-NEXT: {{^}}result[3] = 56{{$}}
// GEN-NEXT: {{^}}result[4] = 60{{$}}
// GEN-NEXT: {{^}}result[5] = 59{{$}}
// GEN-NOT: result[6]
// REP:      {{^}}replay result[0] = 55{{$}}
// REP-NEXT: {{^}}replay result[1] = 79{{$}}
// REP-NEXT: {{^}}replay result[2] = 53{{$}}
// REP-NEXT: {{^}}replay result[3] = 56{{$}}
// REP-NEXT: {{^}}replay result[4] = 60{{$}}
// REP-NEXT: {{^}}replay result[5] = 59{{$}}
// REP-NOT: result[6]

// Every thread of the launch shares V and A, so each takes its own element.
int excluded(volatile int *V, _Atomic(int) *A) {
  unsigned Thread = __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() +
                    __nvvm_read_ptx_sreg_tid_x();
  V += Thread;
  A += Thread;
  int BeforeVolatile = *V;
  *V = 17;
  int AfterVolatile = *V;
  int BeforeAtomic = __c11_atomic_load(A, __ATOMIC_RELAXED);
  __c11_atomic_store(A, 31, __ATOMIC_RELAXED);
  int AfterAtomic = __c11_atomic_load(A, __ATOMIC_RELAXED);
  return BeforeVolatile + AfterVolatile + BeforeAtomic + AfterAtomic;
}
