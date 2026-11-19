; llc runs IR passes after the instrumentation (NVPTXLowerArgs,
; InferAddressSpaces and others) that may add or fold address-space casts. In
; the IR they leave, each access on a path a pointer token can take still goes
; through its callback's result, and the callback still gets the select that
; keeps a token's bits: no pass casts a token itself. The program's __ldg cast,
; a global argument, and a pointer loaded from memory.
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry %s -o %t.bc
; RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_80 -stop-before=nvptx-isel %t.bc -o - | FileCheck %s
; REQUIRES: nvptx-registered-target

; CHECK-LABEL: define i32 @entry(
; CHECK: [[CTOKEN:%.*]] = inttoptr i64 {{%.*}} to ptr addrspace(1)
; CHECK: %c = select i1 {{%.*}}, ptr addrspace(1) [[CTOKEN]], ptr addrspace(1)
; CHECK: [[XTOKEN:%.*]] = inttoptr i64 {{%.*}} to ptr
; CHECK-NEXT: [[XREAL:%.*]] = addrspacecast ptr addrspace(1) %c to ptr
; CHECK-NEXT: [[XARG:%.*]] = select i1 {{%.*}}, ptr [[XTOKEN]], ptr [[XREAL]]
; CHECK-NEXT: [[X:%.*]] = call ptr @__ig_pre_load(ptr [[XARG]], i32 1,
; CHECK: %x = load i32, ptr [[X]], align 4
; CHECK: [[YTOKEN:%.*]] = inttoptr i64 {{%.*}} to ptr
; CHECK-NEXT: [[YREAL:%.*]] = addrspacecast ptr addrspace(1) %g to ptr
; CHECK-NEXT: [[YARG:%.*]] = select i1 {{%.*}}, ptr [[YTOKEN]], ptr [[YREAL]]
; CHECK-NEXT: [[Y:%.*]] = call ptr @__ig_pre_load(ptr [[YARG]], i32 1,
; CHECK: %y = load i32, ptr [[Y]], align 4
; CHECK: [[Q:%.*]] = call ptr @__ig_pre_load(ptr %q, i32 0, i64 8,
; CHECK: %ptr = load ptr, ptr [[Q]], align 8
; CHECK: [[Z:%.*]] = call ptr @__ig_pre_load(ptr %ptr, i32 0, i64 4,
; CHECK: %z = load i32, ptr [[Z]], align 4
; CHECK-NOT: addrspacecast ptr {{%inputgen[.]cast|%c}}
; CHECK-LABEL: define ptx_kernel void @__ig_entry(

target triple = "nvptx64-nvidia-cuda"

define i32 @entry(ptr %p, ptr addrspace(1) %g, ptr %q) {
  %c = addrspacecast ptr %p to ptr addrspace(1)
  %x = load i32, ptr addrspace(1) %c, align 4, !invariant.load !0
  %y = load i32, ptr addrspace(1) %g, align 4
  %ptr = load ptr, ptr %q, align 8
  %z = load i32, ptr %ptr, align 4
  %r = add i32 %x, %y
  %r2 = add i32 %r, %z
  ret i32 %r2
}

!0 = !{}
