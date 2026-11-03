; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
 target triple = "nvptx64-nvidia-cuda"
@global = global i32 7
@device = addrspace(1) global i32 11
; Atomic and volatile operations, AS1 memory, and functions outside the closure
; must remain direct accesses. Ordinary AS0 globals still go through callbacks.
define i32 @entry(ptr %p) {
; CHECK-LABEL: define i32 @entry(
; CHECK-NOT: call ptr @__ig_pre_
; CHECK: load atomic i32, ptr %p monotonic, align 4
; CHECK-NOT: call ptr @__ig_pre_
; CHECK: store atomic i32 3, ptr %p monotonic, align 4
; CHECK-NOT: call ptr @__ig_pre_
; CHECK: load volatile i32, ptr %p, align 4
; CHECK-NOT: call ptr @__ig_pre_
; CHECK: store volatile i32 4, ptr %p, align 4
; CHECK-NOT: call ptr @__ig_pre_
; CHECK: load i32, ptr addrspace(1) @device, align 4
; CHECK: call ptr @__ig_pre_load(ptr @global, i32 0, i64 4, i64 4, i32 1)
  %a = load atomic i32, ptr %p monotonic, align 4
  store atomic i32 3, ptr %p monotonic, align 4
  %v = load volatile i32, ptr %p, align 4
  store volatile i32 4, ptr %p, align 4
  %d = load i32, ptr addrspace(1) @device, align 4
  %g = load i32, ptr @global, align 4
  ret i32 %g
}
define i32 @unreachable_helper(ptr %p) {
; CHECK-LABEL: define i32 @unreachable_helper(
; CHECK-NOT: call
; CHECK: ret i32
  %x = load i32, ptr %p
  ret i32 %x
}
