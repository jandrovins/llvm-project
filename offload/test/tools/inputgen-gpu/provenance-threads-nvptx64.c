// A token names one object of the launch: handed to another thread of the
// block through global memory, it reaches the same object there, in all three
// modes. __ldg, a global load through a cast, keeps the token's bits
// and reads the right object; an overrun through it grows the object, and a
// read before it is error 3.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O2 -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=handoff %t.bc -o %t.handoff.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.handoff.bc -o %t.handoff.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.handoff.ptx -o %t.handoff.image
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=handoff %t.bc -o %t.handoff.replay.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.handoff.replay.bc -o %t.handoff.replay.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.handoff.replay.ptx -o %t.handoff.replay
// RUN: %inputgen-gpu generate --seed=0 %t.handoff.image --num-threads=2 --inputgen-data=%t.handoff.record | FileCheck %s --check-prefix=HANDOFF
// RUN: %inputgen-gpu replay-checked %t.handoff.image --inputgen-data=%t.handoff.record | FileCheck %s --check-prefix=HANDOFF
// RUN: %inputgen-gpu replay %t.handoff.replay --inputgen-data=%t.handoff.record | FileCheck %s --check-prefix=HANDOFF
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=ldg %t.bc -o %t.ldg.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.ldg.bc -o %t.ldg.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.ldg.ptx -o %t.ldg.image
// RUN: %inputgen-gpu generate --seed=0 %t.ldg.image --inputgen-data=%t.ldg.record | FileCheck %s --check-prefix=LDG
// RUN: %inputgen-gpu replay-checked %t.ldg.image --inputgen-data=%t.ldg.record | FileCheck %s --check-prefix=LDG-REPLAY
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=ldg_overrun %t.bc -o %t.over.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.over.bc -o %t.over.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.over.ptx -o %t.over.image
// RUN: %inputgen-gpu generate --seed=0 %t.over.image --inputgen-data=%t.over.record | FileCheck %s --check-prefix=OVER
// RUN: %inputgen-gpu replay-checked %t.over.image --inputgen-data=%t.over.record | FileCheck %s --check-prefix=OVER-REPLAY
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=ldg_before %t.bc -o %t.before.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.before.bc -o %t.before.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.before.ptx -o %t.before.image
// RUN: %not %inputgen-gpu generate --seed=0 %t.before.image --inputgen-data=%t.before.record 2>&1 | FileCheck %s --check-prefix=ACCESS
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// HANDOFF: {{^(replay )?}}result[0] = 2{{$}}
// HANDOFF-NEXT: {{^(replay )?}}result[1] = 2{{$}}
// LDG: {{^}}result[0] = 18{{$}}
// LDG-REPLAY: {{^}}replay result[0] = 18{{$}}
// OVER: {{^}}result[0] = {{[0-9]+}}{{$}}
// OVER-REPLAY: {{^}}replay result[0] = {{[0-9]+}}{{$}}
// ACCESS: device GPU thread 0 reported InputGen factory error 3

int *volatile Mailbox;

int handoff(int *P) {
  if (__nvvm_read_ptx_sreg_tid_x() == 0)
    Mailbox = P;
  __nvvm_barrier_sync(0);
  return Mailbox[0];
}

__attribute__((noinline)) static void fill(int *P) { P[1] = 9; }

int ldg(int *P) {
  fill(P);
  return __nvvm_ldg_i(P + 1) + P[1];
}

int ldg_overrun(int *P) { return __nvvm_ldg_i(P + 300); }

int ldg_before(int *P) { return __nvvm_ldg_i(P - 1); }
