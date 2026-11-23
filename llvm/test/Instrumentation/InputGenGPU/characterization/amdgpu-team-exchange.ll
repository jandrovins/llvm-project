; One AMD workgroup exchanges the old values of global atomic additions
; through LDS. Both images must accept this entry. Native replay must retain
; the agent scope of the flat atomic and the workgroup fences around the
; barrier. This exercises the IR pass even in builds without the AMD backend.
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=exchange -S %s | FileCheck %s --check-prefix=GENERATE
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=exchange -inputgen-gpu-image=replay -S %s | FileCheck %s --check-prefix=REPLAY
;
; GENERATE: define amdgpu_kernel void @__ig_entry(
; REPLAY-LABEL: define i32 @exchange(
; REPLAY: atomicrmw add ptr %counter, i32 1 syncscope("agent") acq_rel
; REPLAY: store i32 %old, ptr addrspace(3) %mine
; REPLAY-NEXT: fence syncscope("workgroup") release
; REPLAY-NEXT: call void @llvm.amdgcn.s.barrier()
; REPLAY-NEXT: fence syncscope("workgroup") acquire
; REPLAY: load i32, ptr addrspace(3) %other
; REPLAY: define amdgpu_kernel void @__ig_replay_entry(

target triple = "amdgcn-amd-amdhsa"

@tile = internal addrspace(3) global [64 x i32] undef, align 4

declare i32 @llvm.amdgcn.workitem.id.x()
declare void @llvm.amdgcn.s.barrier()

define i32 @exchange(ptr %counter) {
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %mine = getelementptr [64 x i32], ptr addrspace(3) @tile, i32 0, i32 %lane
  %old = atomicrmw add ptr %counter, i32 1 syncscope("agent") acq_rel, align 4
  store i32 %old, ptr addrspace(3) %mine, align 4
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %peer = xor i32 %lane, 1
  %other = getelementptr [64 x i32], ptr addrspace(3) @tile, i32 0, i32 %peer
  %value = load i32, ptr addrspace(3) %other, align 4
  ret i32 %value
}
