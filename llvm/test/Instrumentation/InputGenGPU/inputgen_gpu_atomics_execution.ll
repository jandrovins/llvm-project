; A failing callback before an atomic stops the function before the atomic
; writes, and its caller before its next call; a successful one lets both run.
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
define internal i32 @bump(ptr %p, i1 %cas) {
  br i1 %cas, label %swap, label %add
swap:
  %pair = cmpxchg ptr %p, i32 7, i32 9 monotonic monotonic, align 4
  %old = extractvalue { i32, i1 } %pair, 0
  ret i32 %old
add:
  %prev = atomicrmw add ptr %p, i32 5 monotonic, align 4
  ret i32 %prev
}
define i32 @entry(ptr %p, i1 %cas) {
  %r = call i32 @bump(ptr %p, i1 %cas)
  call void @observe()
  ret i32 %r
}

;--- harness.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@pending = internal global i32 0
@fail = internal global i1 false
@observations = internal global i32 0
@cell = internal global i32 7, align 4

declare i32 @entry(ptr, i1)
define ptr @__ig_pre_load(ptr %p, i32 %as, i64 %size, i64 %align,
                          i32 %kind, i64 %min, i64 %max) {
  %fail = load i1, ptr @fail
  %error = zext i1 %fail to i32
  store i32 %error, ptr @pending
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
define i1 @check(i1 %cas, i1 %fail, i32 %expected) {
  store i32 0, ptr @pending
  store i32 0, ptr @observations
  store i1 %fail, ptr @fail
  store i32 7, ptr @cell
  %r = call i32 @entry(ptr @cell, i1 %cas)
  %cell = load i32, ptr @cell
  %hits = load i32, ptr @observations
  %wantHits = select i1 %fail, i32 0, i32 1
  %cellOK = icmp eq i32 %cell, %expected
  %hitsOK = icmp eq i32 %hits, %wantHits
  %ok = and i1 %cellOK, %hitsOK
  ret i1 %ok
}
define i32 @main() {
  %a = call i1 @check(i1 false, i1 true, i32 7)
  %b = call i1 @check(i1 true, i1 true, i32 7)
  %c = call i1 @check(i1 false, i1 false, i32 12)
  %d = call i1 @check(i1 true, i1 false, i32 9)
  %ab = and i1 %a, %b
  %cd = and i1 %c, %d
  %ok = and i1 %ab, %cd
  %bad = xor i1 %ok, true
  %status = zext i1 %bad to i32
  ret i32 %status
}
