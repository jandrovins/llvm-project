// Threads use different pointer depths and byte histories. Serialization must
// keep the variable object counts and each thread's input separate.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=thread_slices %t.bc -o %t.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.linked.bc -o %t.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.ptx -o %t.image
// RUN: %inputgen-gpu generate --seed=0 %t.image --num-teams=2 --num-threads=3 --objects-per-thread=4 --object-bytes=64 --inputgen-data=%t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.image --num-teams=1 --num-threads=1 --objects-per-thread=1 --object-bytes=8 --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
//
// Odd IDs read an input: seed 0 gives threads 1, 3 and 5 the values 15, 11 and 15.
// GEN:      {{^}}result[0] = 100{{$}}
// GEN-NEXT: {{^}}result[1] = 116{{$}}
// GEN-NEXT: {{^}}result[2] = 102{{$}}
// GEN-NEXT: {{^}}result[3] = 114{{$}}
// GEN-NEXT: {{^}}result[4] = 104{{$}}
// GEN-NEXT: {{^}}result[5] = 120{{$}}
// GEN-NOT: result[
// REP:      {{^}}replay result[0] = 100{{$}}
// REP-NEXT: {{^}}replay result[1] = 116{{$}}
// REP-NEXT: {{^}}replay result[2] = 102{{$}}
// REP-NEXT: {{^}}replay result[3] = 114{{$}}
// REP-NEXT: {{^}}replay result[4] = 104{{$}}
// REP-NEXT: {{^}}replay result[5] = 120{{$}}
// REP-NOT: result[

struct Node {
  struct Node *Next;
  int Value;
};

__attribute__((noinline)) static int visit(struct Node *P, unsigned Id) {
  unsigned Depth = Id % 3;
  for (unsigned I = 0; I < Depth; ++I)
    P = P->Next;
  int Input = 0;
  if (Id & 1)
    Input = P->Value; // Read as input, then overwritten.
  P->Value = 100 + Id; // Even IDs write before reading: this is not input.
  return Input + P->Value;
}

int thread_slices(struct Node *P) {
  unsigned Id = 3 * __nvvm_read_ptx_sreg_ctaid_x() +
                __nvvm_read_ptx_sreg_tid_x();
  return visit(P, Id);
}
