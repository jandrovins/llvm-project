; Pointer arguments to declarations and indirect calls are accepted when they
; cannot point into the factory: a local, or null (edit approved by the user,
; who chose not to look at what such memory holds). An indirect call through
; an entry argument stays rejected, for its callee.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/external-local.ll 2>&1 | FileCheck %s --check-prefix=ACCEPTED --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/external-local.ll 2>&1 | FileCheck %s --check-prefix=ACCEPTED --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/indirect-local.ll 2>&1 | FileCheck %s --check-prefix=INDIRECT
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/indirect-local.ll 2>&1 | FileCheck %s --check-prefix=INDIRECT
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/prefetch.ll 2>&1 | FileCheck %s --check-prefix=ACCEPTED --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/prefetch.ll 2>&1 | FileCheck %s --check-prefix=ACCEPTED --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/helper-external.ll 2>&1 | FileCheck %s --check-prefix=ACCEPTED --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/helper-external.ll 2>&1 | FileCheck %s --check-prefix=ACCEPTED --implicit-check-not=warning:
; ACCEPTED: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_entry(
; INDIRECT: warning: InputGen GPU does not support calling a function pointer that may come from input in 'entry'
; INDIRECT-NOT: @__ig_entry

;--- external-local.ll
declare void @external(ptr)
define void @entry() {
  %storage = alloca i32, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %storage to ptr
  call void @external(ptr %local)
  ret void
}

;--- indirect-local.ll
define void @entry(ptr %callee) {
  %storage = alloca i32, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %storage to ptr
  call void %callee(ptr %local)
  ret void
}

;--- prefetch.ll
declare void @llvm.prefetch.p0(ptr, i32 immarg, i32 immarg, i32 immarg)
define void @entry() {
  %storage = alloca i32, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %storage to ptr
  call void @llvm.prefetch.p0(ptr %local, i32 0, i32 3, i32 1)
  ret void
}

;--- helper-external.ll
declare void @external(ptr)
define internal void @helper() {
  call void @external(ptr null)
  ret void
}
define void @entry() {
  call void @helper()
  ret void
}
