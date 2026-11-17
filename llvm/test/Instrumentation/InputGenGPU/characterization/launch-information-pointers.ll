; All five AMDGPU launch-information sources remain usable as non-input
; memory. Vector loads make accidental classification as input a rejection.
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; GENERATE: define amdgpu_kernel void @__ig_entry(
; REPLAY: define amdgpu_kernel void @__ig_replay_entry(

target triple = "amdgcn-amd-amdhsa"
target datalayout = "e-p:64:64-p5:32:32-i64:64-n32:64-A5"
@fixed = internal addrspace(4) constant [4 x i32] [i32 3, i32 5, i32 7, i32 9]
declare ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
declare ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
declare ptr addrspace(4) @llvm.amdgcn.queue.ptr()
declare ptr addrspace(4) @llvm.amdgcn.implicit.buffer.ptr()

define i32 @entry(i1 %choose) {
  %a = call ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()
  %b = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
  %c = call ptr addrspace(4) @llvm.amdgcn.kernarg.segment.ptr()
  %d = call ptr addrspace(4) @llvm.amdgcn.queue.ptr()
  %e = call ptr addrspace(4) @llvm.amdgcn.implicit.buffer.ptr()
  %p = select i1 %choose, ptr addrspace(4) %e, ptr addrspace(4) @fixed
  %va = load volatile <4 x i32>, ptr addrspace(4) %a, align 4
  %vb = load volatile <4 x i32>, ptr addrspace(4) %b, align 4
  %vc = load volatile <4 x i32>, ptr addrspace(4) %c, align 4
  %vd = load volatile <4 x i32>, ptr addrspace(4) %d, align 4
  %ve = load volatile <4 x i32>, ptr addrspace(4) %p, align 4
  %ab = add <4 x i32> %va, %vb
  %cd = add <4 x i32> %vc, %vd
  %abcd = add <4 x i32> %ab, %cd
  %all = add <4 x i32> %abcd, %ve
  %r = extractelement <4 x i32> %all, i32 0
  ret i32 %r
}
