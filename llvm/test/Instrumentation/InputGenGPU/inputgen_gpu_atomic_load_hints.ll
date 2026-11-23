; Another thread may store to an atomic load's bytes outside the runtime's
; lock, so the runtime does not read them to check the value: an atomic load
; whose values the program may only hold in an interval draws in it as an
; exact hint not marked legal (kind 513), and the generate image drops its
; !range, so that a value another thread stored outside it is not poison. A
; non-atomic load keeps its check (kind 1537) and its !range. A wider atomic
; load of adjacent bools draws 0 or 1 unchecked instead of checking each byte.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:

; CHECK-LABEL: define i32 @entry(
; CHECK: call ptr @__ig_pre_load(ptr %a, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: %flag = load atomic i8, ptr %{{[0-9]+}} monotonic, align 1, !tbaa !{{[0-9]+}}{{$}}
; CHECK: call ptr @__ig_pre_load(ptr %r, i32 0, i64 4, i64 4, i32 513, i64 0, i64 3,
; CHECK: %ranged = load atomic i32, ptr %{{[0-9]+}} acquire, align 4{{$}}
; CHECK: call ptr @__ig_pre_load(ptr %w, i32 0, i64 2, i64 2, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %p, i32 0, i64 1, i64 1, i32 1537, i64 0, i64 1,
; CHECK: load i8, ptr %{{.*}}, align 1, !range

define i32 @entry(ptr %a, ptr %r, ptr %w, ptr %p) {
  %flag = load atomic i8, ptr %a monotonic, align 1, !range !0, !tbaa !3
  %ranged = load atomic i32, ptr %r acquire, align 4, !range !5
  %pair = load atomic i16, ptr %w monotonic, align 2, !tbaa !3
  %plain = load i8, ptr %p, align 1, !range !0
  %f = zext i8 %flag to i32
  %s = add i32 %f, %ranged
  %pw = zext i16 %pair to i32
  %s2 = add i32 %s, %pw
  %pl = zext i8 %plain to i32
  %s3 = add i32 %s2, %pl
  ret i32 %s3
}

!0 = !{i8 0, i8 2}
!1 = !{!"omnipotent char", !2, i64 0}
!2 = !{!"Simple C/C++ TBAA"}
!3 = !{!4, !4, i64 0}
!4 = !{!"_Bool", !1, i64 0}
!5 = !{i32 0, i32 4}
