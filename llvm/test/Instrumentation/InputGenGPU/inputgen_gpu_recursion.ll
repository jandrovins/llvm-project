; Recursive helpers are in the instrumented closure once each, and every call
; inside the closure is followed by an error check.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s

; CHECK-LABEL: define i32 @self(
; CHECK: call ptr @__ig_pre_load(
; CHECK: %r = call i32 @self(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
define i32 @self(ptr %p) {
  %x = load i32, ptr %p, align 4
  %r = call i32 @self(ptr %p)
  ret i32 %x
}

; CHECK-LABEL: define i32 @even(
; CHECK: call ptr @__ig_pre_load(
; CHECK: %r = call i32 @odd(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
define i32 @even(ptr %p) {
  %x = load i32, ptr %p, align 4
  %r = call i32 @odd(ptr %p)
  ret i32 %r
}

; CHECK-LABEL: define i32 @odd(
; CHECK: call ptr @__ig_pre_store(
; CHECK: %r = call i32 @even(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
define i32 @odd(ptr %p) {
  store i32 1, ptr %p, align 4
  %r = call i32 @even(ptr %p)
  ret i32 %r
}

; CHECK-LABEL: define i32 @entry(
; CHECK: %a = call i32 @self(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %b = call i32 @even(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
define i32 @entry(ptr %p) {
  %a = call i32 @self(ptr %p)
  %b = call i32 @even(ptr %p)
  %s = add i32 %a, %b
  ret i32 %s
}

; CHECK-LABEL: define ptx_kernel void @__ig_entry(
