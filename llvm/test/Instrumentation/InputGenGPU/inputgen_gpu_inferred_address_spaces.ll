; On AMDGPU, infer-address-spaces turns generic accesses into global (AS1) ones
; when it can see their pointer come from a global pointer, as after inlining a
; helper that takes one. Run before the pass, the accesses it made AS1 are
; still checked: each AS1 pointer is cast back to a generic one that keeps a
; token's bits, and the callback gets that. It needs the AMDGPU target to know
; which casts are free.
; REQUIRES: amdgpu-registered-target
; RUN: opt -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -passes='function(infer-address-spaces),inputgen-gpu' -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; CHECK-NOT: warning:
; CHECK-LABEL: define i32 @entry(
; CHECK: [[REAL:%.*]] = addrspacecast ptr %p to ptr addrspace(1)
; CHECK-NEXT: %g = select i1 {{%.*}}, ptr addrspace(1) {{%.*}}, ptr addrspace(1) [[REAL]]
; CHECK-NEXT: %e = getelementptr i32, ptr addrspace(1) %g, i64 %i
; CHECK: [[EREAL:%.*]] = addrspacecast ptr addrspace(1) %e to ptr
; CHECK-NEXT: [[E:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[EREAL]]
; CHECK-NEXT: [[ER:%.*]] = call ptr @__ig_pre_load(ptr [[E]], i32 1, i64 4, i64 4, i32 1,
; CHECK: %v = load i32, ptr [[ER]], align 4
; CHECK: [[GREAL:%.*]] = addrspacecast ptr addrspace(1) %g to ptr
; CHECK-NEXT: [[G:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[GREAL]]
; CHECK-NEXT: [[GR:%.*]] = call ptr @__ig_pre_store(ptr [[G]], i32 1, i64 4, i64 4, i32 1)
; CHECK: store i32 1, ptr [[GR]], align 4

target triple = "amdgcn-amd-amdhsa"

define i32 @entry(ptr %p, i64 %i) {
  %g = addrspacecast ptr %p to ptr addrspace(1)
  %back = addrspacecast ptr addrspace(1) %g to ptr
  %e = getelementptr inbounds i32, ptr %back, i64 %i
  %v = load i32, ptr %e, align 4
  store i32 1, ptr %back, align 4
  ret i32 %v
}
