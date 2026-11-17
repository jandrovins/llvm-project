; A pointer field of a packed struct is loaded with alignment 1. The callback
; gets that alignment with the pointer kind, so the runtime checks the access
; as the program makes it and must not assume a pointer's alignment when it
; writes the field.
; RUN: opt < %s -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=vvv_foo -S 2>&1 | FileCheck %s
; RUN: opt < %s -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=vvv_foo -S 2>&1 | FileCheck %s

target datalayout = "e-p:64:64-i64:64"

%struct.Node = type <{ i8, ptr }>

define hidden i32 @vvv_foo(ptr %node) {
entry:
  %field = getelementptr inbounds %struct.Node, ptr %node, i64 0, i32 1
  %values = load ptr, ptr %field, align 1
  %value = load i32, ptr %values, align 4
  ret i32 %value
}

; CHECK-NOT: warning:
; CHECK-LABEL: define hidden i32 @vvv_foo(
; CHECK: [[A:%.*]] = call ptr @__ig_pre_load(ptr %field, i32 0, i64 8, i64 1, i32 4,
; CHECK: %values = load ptr, ptr [[A]], align 1
