; Pointer arguments that may point into the factory stay rejected. A pointer
; to a local is accepted whatever the local holds: the user chose not to look
; at what such memory holds (edit approved by the user), so the local cases
; are now accepted, including a local holding an input pointer that the
; external function may read without callbacks. Do not constrain the wording
; of the diagnostic or where the conservative proof stops.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/input-select.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/input-select.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/input-select.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/input-select.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/input-phi.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/input-phi.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/input-phi.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/input-phi.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/byval-input.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/byval-input.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/byval-input.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/byval-input.ll 2>&1 | FileCheck %s --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-pointer.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-pointer.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-pointer.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-pointer.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-integer.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-integer.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-integer.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-integer.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-helper.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-helper.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-helper.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-helper.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-copy.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-copy.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-copy.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-copy.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-atomic.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-atomic.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-atomic.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-atomic.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-escape.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-escape.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-escape.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-escape.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-later-write.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-later-write.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-later-write.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-later-write.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; CHECK: warning: {{.*}}in 'entry'
; GENERATE: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_entry(
; REPLAY: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_replay_entry(

;--- input-select.ll
@global = global i64 0
declare void @external(ptr)
define void @entry(ptr %p, i1 %c) {
  %arg = select i1 %c, ptr %p, ptr @global
  call void @external(ptr %arg)
  ret void
}

;--- input-phi.ll
@global = global i64 0
declare void @external(ptr)
define void @entry(ptr %p, i1 %c) {
  br i1 %c, label %left, label %right
left:
  %offset = getelementptr i8, ptr %p, i64 4
  br label %join
right:
  br label %join
join:
  %arg = phi ptr [ %offset, %left ], [ @global, %right ]
  call void @external(ptr %arg)
  ret void
}

;--- local-pointer.ll
@global = global i64 0
declare void @external(ptr)
define void @entry(ptr %p, i1 %c) {
  %local.storage = alloca [2 x ptr], align 8, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %local.storage to ptr
  %field = getelementptr [2 x ptr], ptr %local, i64 0, i64 1
  %dest = select i1 %c, ptr %local, ptr %field
  store ptr %p, ptr %dest, align 8
  call void @external(ptr %local)
  ret void
}

;--- local-integer.ll
@global = global i64 0
declare void @external(ptr)
define void @entry(ptr %p) {
  %local.storage = alloca i64, align 8, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %local.storage to ptr
  %bits = ptrtoint ptr %p to i64
  store i64 %bits, ptr %local, align 8
  call void @external(ptr %local)
  ret void
}

;--- local-helper.ll
@global = global i64 0
declare void @external(ptr)
define internal void @fill(ptr %slot, ptr %p) {
  store ptr %p, ptr %slot, align 8
  ret void
}
define void @entry(ptr %p) {
  %local.storage = alloca ptr, align 8, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %local.storage to ptr
  call void @fill(ptr %local, ptr %p)
  call void @external(ptr %local)
  ret void
}

;--- local-copy.ll
@global = global i64 0
declare void @external(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
define void @entry(ptr %p) {
  %source.storage = alloca ptr, align 8, addrspace(5)
  %source = addrspacecast ptr addrspace(5) %source.storage to ptr
  %local.storage = alloca ptr, align 8, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %local.storage to ptr
  store ptr %p, ptr %source, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %local, ptr %source, i64 8, i1 false)
  call void @external(ptr %local)
  ret void
}

;--- local-atomic.ll
@global = global i64 0
declare void @external(ptr)
define void @entry(ptr %p) {
  %local.storage = alloca ptr, align 8, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %local.storage to ptr
  %old = cmpxchg ptr %local, ptr null, ptr %p monotonic monotonic, align 8
  call void @external(ptr %local)
  ret void
}

;--- local-escape.ll
@global = global i64 0
declare void @external(ptr)
define void @entry(ptr %p) {
  %local.storage = alloca i64, align 8, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %local.storage to ptr
  store i64 0, ptr %local, align 8
  store ptr %local, ptr %p, align 8
  call void @external(ptr %local)
  ret void
}

;--- local-later-write.ll
@global = global i64 0
declare void @external(ptr)
define void @entry(ptr %p) {
  %local.storage = alloca ptr, align 8, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %local.storage to ptr
  call void @external(ptr %local)
  store ptr %p, ptr %local, align 8
  call void @external(ptr %local)
  ret void
}

;--- byval-input.ll
@global = global i64 0
declare void @external(ptr)
declare void @byval_external(ptr byval(i64))
define void @entry(ptr %p) {
  call void @byval_external(ptr byval(i64) %p)
  ret void
}
