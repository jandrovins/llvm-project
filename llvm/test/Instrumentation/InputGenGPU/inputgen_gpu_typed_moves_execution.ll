; A typed memmove gives the bytes C's memmove gives, whatever the overlap: the
; buffer {1, 2, 3, 4, 5, 6} moved by four ints one element forward gives
; {1, 1, 2, 3, 4, 6}, one element backward {2, 3, 4, 5, 5, 6}, and onto itself
; leaves it. A callback failing at the third field's read leaves the
; destination unwritten and stops the caller before its next call.
; Callbacks and the observer are linked after instrumentation.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/instrumented.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=observe %t/instrumented.bc -o %t/functions.bc
; RUN: llvm-link %t/functions.bc %t/harness.ll -o %t/linked.bc
; RUN: opt -mtriple=x86_64-unknown-linux-gnu --data-layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128" %t/linked.bc -o %t/host.bc
; RUN: %lli %t/host.bc
; REQUIRES: native, target-x86_64, system-linux, object-emission

;--- program.ll
target triple = "nvptx64-nvidia-cuda"
define void @observe() {
  ret void
}
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1 immarg)

define internal void @move(ptr %d, ptr %s) {
  call void @llvm.memmove.p0.p0.i64(ptr align 4 %d, ptr align 4 %s, i64 16, i1 false), !tbaa.struct !0
  ret void
}
; Moves four ints from element %from to element %to of %buffer.
define void @entry(ptr %buffer, i64 %from, i64 %to) {
  %s = getelementptr inbounds i32, ptr %buffer, i64 %from
  %d = getelementptr inbounds i32, ptr %buffer, i64 %to
  call void @move(ptr %d, ptr %s)
  call void @observe()
  ret void
}
!0 = !{i64 0, i64 4, !1, i64 4, i64 4, !1, i64 8, i64 4, !1, i64 12, i64 4, !1}
!1 = !{!2, !2, i64 0}
!2 = !{!"int", !3, i64 0}
!3 = !{!"omnipotent char", !4, i64 0}
!4 = !{!"Simple C/C++ TBAA"}

;--- harness.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@pending = internal global i32 0
@failAt = internal global ptr null
@observations = internal global i32 0
@buffer = internal global [6 x i32] zeroinitializer, align 8

declare void @entry(ptr, i64, i64)
define ptr @__ig_pre_load(ptr %p, i32 %as, i64 %size, i64 %align,
                          i32 %kind, i64 %min, i64 %max) {
  %failAt = load ptr, ptr @failAt
  %bad = icmp eq ptr %p, %failAt
  %error = zext i1 %bad to i32
  %old = load i32, ptr @pending
  %new = or i32 %old, %error
  store i32 %new, ptr @pending
  ret ptr %p
}
define ptr @__ig_pre_store(ptr %p, i32 %as, i64 %size, i64 %align, i32 %kind) {
  ret ptr %p
}
define i32 @__ig_error_pending() {
  %error = load i32, ptr @pending
  ret i32 %error
}
define void @observe() {
  %old = load i32, ptr @observations
  %new = add i32 %old, 1
  store i32 %new, ptr @observations
  ret void
}
; Fills the buffer with 1..6, moves, and compares it with %expected, packed one
; decimal digit per element, and the observations with %hits.
define i1 @check(i64 %from, i64 %to, ptr %failAt, i32 %expected, i32 %hits) {
  store i32 0, ptr @pending
  store i32 0, ptr @observations
  store ptr %failAt, ptr @failAt
  br label %fill
fill:
  %i = phi i64 [ 0, %0 ], [ %i.next, %fill ]
  %slot = getelementptr inbounds i32, ptr @buffer, i64 %i
  %i.next = add i64 %i, 1
  %v = trunc i64 %i.next to i32
  store i32 %v, ptr %slot
  %filled = icmp eq i64 %i.next, 6
  br i1 %filled, label %run, label %fill
run:
  call void @entry(ptr @buffer, i64 %from, i64 %to)
  br label %pack
pack:
  %j = phi i64 [ 0, %run ], [ %j.next, %pack ]
  %acc = phi i32 [ 0, %run ], [ %acc.next, %pack ]
  %at = getelementptr inbounds i32, ptr @buffer, i64 %j
  %e = load i32, ptr %at
  %scaled = mul i32 %acc, 10
  %acc.next = add i32 %scaled, %e
  %j.next = add i64 %j, 1
  %packed = icmp eq i64 %j.next, 6
  br i1 %packed, label %compare, label %pack
compare:
  %observed = load i32, ptr @observations
  %dataOK = icmp eq i32 %acc.next, %expected
  %hitsOK = icmp eq i32 %observed, %hits
  %ok = and i1 %dataOK, %hitsOK
  ret i1 %ok
}
define i32 @main() {
  %forward = call i1 @check(i64 0, i64 1, ptr null, i32 112346, i32 1)
  %backward = call i1 @check(i64 1, i64 0, ptr null, i32 234556, i32 1)
  %same = call i1 @check(i64 0, i64 0, ptr null, i32 123456, i32 1)
  ; The source's third field is element 2 when moving from element 0.
  %third = getelementptr inbounds i32, ptr @buffer, i64 2
  %failed = call i1 @check(i64 0, i64 1, ptr %third, i32 123456, i32 0)
  %a = and i1 %forward, %backward
  %b = and i1 %same, %failed
  %ok = and i1 %a, %b
  %bad = xor i1 %ok, true
  %status = zext i1 %bad to i32
  ret i32 %status
}
