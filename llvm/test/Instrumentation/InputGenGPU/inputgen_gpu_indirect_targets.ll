; The functions an accepted indirect call may reach, through a constant table,
; run in the launch too, so they are instrumented like direct callees,
; transitively: their accesses get callbacks, and an error they raise stops the
; caller right after the indirect call. A declaration in the table stays as it
; is. Under lli, a failing access in a table target stops the entry before its
; next call, and a successful one does not, also when the instrumented module
; is optimized afterwards: an indirect call that may run instrumented code loses
; the memory effects and nosync its call site promised, so the optimizer keeps
; it.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --implicit-check-not=warning:
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/instrumented.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=observe %t/instrumented.bc -o %t/functions.bc
; RUN: llvm-link %t/functions.bc %t/harness.ll -o %t/linked.bc
; RUN: opt -mtriple=x86_64-unknown-linux-gnu --data-layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128" %t/linked.bc -o %t/host.bc
; RUN: %lli %t/host.bc
; RUN: opt -passes='default<O2>' %t/host.bc -o %t/host.o2.bc
; RUN: %lli %t/host.o2.bc
; REQUIRES: native, target-x86_64, system-linux, object-emission

; CHECK-LABEL: define internal i32 @helper(
; CHECK: call ptr @__ig_pre_load(ptr @cell
; CHECK-LABEL: define internal i32 @first(
; CHECK: call i32 @helper(
; CHECK: call i32 @__ig_error_pending()
; CHECK-LABEL: define internal i32 @second(
; CHECK: call ptr @__ig_pre_load(ptr @cell
; CHECK-LABEL: define i32 @entry(
; CHECK: %v = call i32 %fn(i32 %i)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: call void %touch()
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: call void @observe()

;--- program.ll
target triple = "nvptx64-nvidia-cuda"
@cell = global i32 5, align 4
@table = internal addrspace(1) constant [4 x ptr] [ptr @first, ptr @second, ptr @observe, ptr @quiet]
@touches = internal addrspace(1) constant [2 x ptr] [ptr @peek, ptr @peek.other]

define void @observe() {
  ret void
}
define internal i32 @helper(i32 %i) {
  %v = load i32, ptr @cell, align 4
  ret i32 %v
}
define internal i32 @first(i32 %i) {
  %v = call i32 @helper(i32 %i)
  ret i32 %v
}
; Reads nothing, so in entry only %touch can fail after it.
define internal i32 @quiet(i32 %i) {
  ret i32 5
}
define internal i32 @second(i32 %i) {
  %v = load i32, ptr @cell, align 4
  ret i32 %v
}
; It only reads, which its call site says, so after instrumentation it may
; fail; nothing uses its result.
; Two of them, so that the call stays indirect.
define internal void @peek() {
  %v = load volatile i32, ptr @cell, align 4
  ret void
}
define internal void @peek.other() {
  %v = load volatile i32, ptr @cell, align 4
  ret void
}
define i32 @entry(i32 %i) {
  ; Global (AS1) tables, whose loads get no callback, so only the targets'
  ; accesses can fail.
  %slot = getelementptr [4 x ptr], ptr addrspace(1) @table, i32 0, i32 %i
  %fn = load ptr, ptr addrspace(1) %slot
  %v = call i32 %fn(i32 %i) nounwind
  %which = and i32 %i, 1
  %touch.slot = getelementptr [2 x ptr], ptr addrspace(1) @touches, i32 0, i32 %which
  %touch = load ptr, ptr addrspace(1) %touch.slot
  call void %touch() nounwind willreturn memory(read)
  call void @observe()
  ret i32 %v
}

;--- harness.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@pending = internal global i32 0
@fail = internal global i1 false
@observations = internal global i32 0

declare i32 @entry(i32)
define ptr @__ig_pre_load(ptr %p, i32 %as, i64 %size, i64 %align,
                          i32 %kind, i64 %min, i64 %max, ptr %candidates,
                          i32 %count) {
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
; Calls the table's entry Index; a failing access in it stops the entry before
; observe, and a successful one returns the cell's 5.
define i1 @check(i32 %index, i1 %fail) {
  store i32 0, ptr @pending
  store i32 0, ptr @observations
  store i1 %fail, ptr @fail
  %r = call i32 @entry(i32 %index)
  %hits = load i32, ptr @observations
  %wantHits = select i1 %fail, i32 0, i32 1
  %wantResult = select i1 %fail, i32 0, i32 5
  %hitsOK = icmp eq i32 %hits, %wantHits
  %resultOK = icmp eq i32 %r, %wantResult
  %ok = and i1 %hitsOK, %resultOK
  ret i1 %ok
}
define i32 @main() {
  %a = call i1 @check(i32 0, i1 true)
  %b = call i1 @check(i32 0, i1 false)
  %c = call i1 @check(i32 1, i1 true)
  %d = call i1 @check(i32 1, i1 false)
  %e = call i1 @check(i32 3, i1 true)
  %f = call i1 @check(i32 3, i1 false)
  %ab = and i1 %a, %b
  %cd = and i1 %c, %d
  %ef = and i1 %e, %f
  %abcd = and i1 %ab, %cd
  %ok = and i1 %abcd, %ef
  %bad = xor i1 %ok, true
  %status = zext i1 %bad to i32
  ret i32 %status
}
