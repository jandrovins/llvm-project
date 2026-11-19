; A failing helper reached by invoke stops its caller before the caller's next
; call; a successful one does not. Callbacks, the personality and the observer
; are linked after instrumentation; nothing throws.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/instrumented.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=observe %t/instrumented.bc -o %t/functions.bc
; RUN: llvm-link %t/functions.bc %t/harness.ll -o %t/linked.bc
; RUN: opt -mtriple=x86_64-unknown-linux-gnu --data-layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128" %t/linked.bc -o %t/host.bc
; RUN: %lli %t/host.bc
; REQUIRES: native, target-x86_64, system-linux, object-emission

;--- program.ll
target triple = "nvptx64-nvidia-cuda"
declare i32 @personality(...)
define void @observe() {
  ret void
}
define internal i32 @helper(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
define i32 @entry(ptr %p) personality ptr @personality {
  %v = invoke i32 @helper(ptr %p) to label %normal unwind label %lpad
normal:
  call void @observe()
  ret i32 %v
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}

;--- harness.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@pending = internal global i32 0
@fail = internal global i1 false
@observations = internal global i32 0
@cell = internal global i32 5, align 4

declare i32 @entry(ptr)
define i32 @personality(...) {
  ret i32 0
}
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
define i1 @check(i1 %fail) {
  store i32 0, ptr @pending
  store i32 0, ptr @observations
  store i1 %fail, ptr @fail
  %r = call i32 @entry(ptr @cell)
  %hits = load i32, ptr @observations
  %wantHits = select i1 %fail, i32 0, i32 1
  %wantResult = select i1 %fail, i32 0, i32 5
  %hitsOK = icmp eq i32 %hits, %wantHits
  %resultOK = icmp eq i32 %r, %wantResult
  %ok = and i1 %hitsOK, %resultOK
  ret i1 %ok
}
define i32 @main() {
  %a = call i1 @check(i1 true)
  %b = call i1 @check(i1 false)
  %ok = and i1 %a, %b
  %bad = xor i1 %ok, true
  %status = zext i1 %bad to i32
  ret i32 %status
}
