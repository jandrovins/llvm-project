; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
 target triple = "nvptx64-nvidia-cuda"
@global = global i32 7
@device = addrspace(1) global i32 11
; AS1 memory and functions outside the closure must remain direct accesses.
; Atomic and volatile operations and ordinary AS0 globals go through callbacks,
; and the accesses keep their ordering.
define i32 @entry(ptr %p) {
; CHECK-LABEL: define i32 @entry(
; CHECK: [[A:%.*]] = call ptr @__ig_pre_load(ptr %p, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: load atomic i32, ptr [[A]] monotonic, align 4
; CHECK: [[B:%.*]] = call ptr @__ig_pre_store(ptr %p, i32 0, i64 4, i64 4, i32 1)
; CHECK: store atomic i32 3, ptr [[B]] monotonic, align 4
; CHECK: [[C:%.*]] = call ptr @__ig_pre_load(ptr %p, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: load volatile i32, ptr [[C]], align 4
; CHECK: [[D:%.*]] = call ptr @__ig_pre_store(ptr %p, i32 0, i64 4, i64 4, i32 1)
; CHECK: store volatile i32 4, ptr [[D]], align 4
; CHECK-NOT: call ptr @__ig_pre_
; CHECK: load i32, ptr addrspace(1) @device, align 4
; CHECK: call ptr @__ig_pre_load(ptr @global, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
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
