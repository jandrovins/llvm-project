; Pointer stores into memory that may be input are accepted and get the store
; callback with the pointer kind, so the runtime marks the field written; a
; later load of the field then reads the stored pointer. Stores of pointers of
; other address spaces, and into locals, get the callback too.
; RUN: opt < %s -passes=inputgen-gpu -inputgen-gpu-entry-function=vvv_foo -S 2>&1 | FileCheck %s

target datalayout = "e-p:64:64-p5:32:32"
target triple = "amdgcn-amd-amdhsa"

define hidden void @vvv_foo(ptr %field, ptr %value) {
entry:
  %local = alloca ptr, align 8, addrspace(5)
  store ptr %value, ptr %field, align 8
  %loaded = load ptr, ptr %field, align 8
  %narrow = getelementptr i8, ptr %field, i64 8
  store ptr addrspace(5) %local, ptr %narrow, align 4
  %local.flat = addrspacecast ptr addrspace(5) %local to ptr
  store ptr %loaded, ptr %local.flat, align 8
  ret void
}

; CHECK-NOT: warning:
; CHECK-LABEL: define hidden void @vvv_foo(
; CHECK: [[A:%.*]] = call ptr @__ig_pre_store(ptr %field, i32 0, i64 8, i64 8, i32 4)
; CHECK: store ptr %value, ptr [[A]], align 8
; CHECK: [[B:%.*]] = call ptr @__ig_pre_load(ptr %field, i32 0, i64 8, i64 8, i32 4,
; CHECK: [[C:%.*]] = call ptr @__ig_pre_store(ptr %narrow, i32 0, i64 4, i64 4, i32 4)
; CHECK: store ptr addrspace(5) %local, ptr [[C]], align 4
; CHECK: [[D:%.*]] = call ptr @__ig_pre_store(ptr %local.flat, i32 0, i64 8, i64 8, i32 4)
; CHECK: define amdgpu_kernel void @__ig_entry
