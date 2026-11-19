; A load whose value the program may only hold in an interval draws from it as
; an exact hint (kind 513): a !range of one interval, an i1, a byte whose TBAA
; type is clang's _Bool or bool, and a byte only truncated to i1 or compared
; with zero. A comparison's hint meets the interval; a byte read as a number
; keeps the integer kind and its whole range.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:

; CHECK-LABEL: define i32 @entry(
; CHECK: call ptr @__ig_pre_load(ptr %p, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %b, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %t, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %c, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %z, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %e, i32 0, i64 4, i64 4, i32 513, i64 2, i64 3,
; CHECK: call ptr @__ig_pre_load(ptr %n, i32 0, i64 1, i64 1, i32 1, i64 -9223372036854775808, i64 9223372036854775807,

define i32 @entry(ptr %p, ptr %b, ptr %t, ptr %c, ptr %z, ptr %e, ptr %n) {
  %ranged = load i8, ptr %p, align 1, !range !0
  %flag = load i1, ptr %b, align 1
  %typed = load i8, ptr %t, align 1, !tbaa !3
  %byte = load i8, ptr %c, align 1
  %truth = trunc i8 %byte to i1
  %zbyte = load i8, ptr %z, align 1
  %nonzero = icmp ne i8 %zbyte, 0
  %enum = load i32, ptr %e, align 4, !range !5
  %is2 = icmp eq i32 %enum, 2
  %number = load i8, ptr %n, align 1
  %r0 = zext i8 %ranged to i32
  %r1 = zext i1 %flag to i32
  %r2 = zext i8 %typed to i32
  %r3 = zext i1 %truth to i32
  %r4 = zext i1 %nonzero to i32
  %r5 = zext i1 %is2 to i32
  %r6 = zext i8 %number to i32
  %a = add i32 %r0, %r1
  %b2 = add i32 %a, %r2
  %c2 = add i32 %b2, %r3
  %d = add i32 %c2, %r4
  %e2 = add i32 %d, %r5
  %f = add i32 %e2, %r6
  ret i32 %f
}

!0 = !{i8 0, i8 2}
!1 = !{!"Simple C/C++ TBAA"}
!2 = !{!"omnipotent char", !1, i64 0}
!4 = !{!"_Bool", !2, i64 0}
!3 = !{!4, !4, i64 0}
!5 = !{i32 0, i32 4}
