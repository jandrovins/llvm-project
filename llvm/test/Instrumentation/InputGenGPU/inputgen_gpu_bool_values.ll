; A load whose value the program may only hold in an interval is drawn and
; checked in it, as an exact hint marked legal (kind 1537): the runtime draws
; within it and checks bytes it did not draw against it. The interval is a
; !range piece (the one holding 0, else the lowest; read unsigned when it fits
; that way: an i1 that is only true is 1, a byte of 100 to 200 is 100 to 127,
; the most a signed byte holds), or 0 to 1 for an i1 and for a byte that
; clang's TBAA calls a bool. The bound is the whole interval, whatever the
; comparisons: a !range of 0 to 3 compared with 2 is still 0 to 3. Candidates
; outside it are dropped. A byte with no TBAA type that is only truncated to i1
; or compared with zero, as clang reads a C bool at -O0 but also a char, draws
; 0 or 1 unchecked (kind 513). A wider integer that TBAA calls a bool, a copy
; of adjacent bools, has every byte a bool (kind 2049). A byte that TBAA calls a
; char is not legal-bounded: tested against zero it gets only the comparison's
; hint (kind 513), as before; a byte read as a number keeps its whole range.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:

; CHECK-LABEL: define i32 @entry(
; CHECK: call ptr @__ig_pre_load(ptr %p, i32 0, i64 1, i64 1, i32 1537, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %b, i32 0, i64 1, i64 1, i32 1537, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %t, i32 0, i64 1, i64 1, i32 1537, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %c, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %z, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %e, i32 0, i64 4, i64 4, i32 1537, i64 0, i64 3,
; CHECK: call ptr @__ig_pre_load(ptr %n, i32 0, i64 1, i64 1, i32 1, i64 -9223372036854775808, i64 9223372036854775807,
; CHECK: call ptr @__ig_pre_load(ptr %u, i32 0, i64 1, i64 1, i32 1537, i64 100, i64 127,
; CHECK: call ptr @__ig_pre_load(ptr %one, i32 0, i64 1, i64 1, i32 1537, i64 1, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %pieces, i32 0, i64 4, i64 4, i32 1537, i64 5, i64 5,
; CHECK: call ptr @__ig_pre_load(ptr %ch, i32 0, i64 1, i64 1, i32 513, i64 0, i64 1,
; CHECK: call ptr @__ig_pre_load(ptr %pair, i32 0, i64 2, i64 1, i32 2049,
; CHECK: call ptr @__ig_pre_load(ptr %tag, i32 0, i64 4, i64 4, i32 1537, i64 0, i64 9999, ptr addrspacecast (ptr addrspace(1) @inputgen.candidates to ptr), i32 3)

define i32 @entry(ptr %p, ptr %b, ptr %t, ptr %c, ptr %z, ptr %e, ptr %n,
                  ptr %u, ptr %one, ptr %pieces, ptr %ch, ptr %pair, ptr %tag) {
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
  %unsigned = load i8, ptr %u, align 1, !range !6
  %true = load i1, ptr %one, align 1, !range !7
  %twopieces = load i32, ptr %pieces, align 4, !range !8
  %char = load i8, ptr %ch, align 1, !tbaa !10
  %chartest = icmp ne i8 %char, 0
  %bools = load i16, ptr %pair, align 1, !tbaa !3
  %tagged = load i32, ptr %tag, align 4, !range !11
  switch i32 %tagged, label %other [ i32 3, label %case
                                     i32 500, label %case
                                     i32 9000, label %case ]
case:
  br label %other
other:
  %r0 = zext i8 %ranged to i32
  %r1 = zext i1 %flag to i32
  %r2 = zext i8 %typed to i32
  %r3 = zext i1 %truth to i32
  %r4 = zext i1 %nonzero to i32
  %r5 = zext i1 %is2 to i32
  %r6 = zext i8 %number to i32
  %r7 = zext i8 %unsigned to i32
  %r8 = zext i1 %true to i32
  %r9 = zext i1 %chartest to i32
  %r10 = zext i16 %bools to i32
  %a = add i32 %r0, %r1
  %b2 = add i32 %a, %r2
  %c2 = add i32 %b2, %r3
  %d = add i32 %c2, %r4
  %e2 = add i32 %d, %r5
  %f = add i32 %e2, %r6
  %g = add i32 %f, %r7
  %h = add i32 %g, %r8
  %i = add i32 %h, %twopieces
  %j = add i32 %i, %r9
  %k = add i32 %j, %r10
  ret i32 %k
}

!0 = !{i8 0, i8 2}
!1 = !{!"Simple C/C++ TBAA"}
!2 = !{!"omnipotent char", !1, i64 0}
!4 = !{!"_Bool", !2, i64 0}
!3 = !{!4, !4, i64 0}
!5 = !{i32 0, i32 4}
!6 = !{i8 100, i8 201}
!7 = !{i1 true, i1 false}
!8 = !{i32 5, i32 6, i32 10, i32 20}
!10 = !{!2, !2, i64 0}
!11 = !{i32 0, i32 10000}
