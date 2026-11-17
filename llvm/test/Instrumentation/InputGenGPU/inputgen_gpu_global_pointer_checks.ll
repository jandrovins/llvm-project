; A generated input global holds no pointer, so reading one of its bytes as a
; pointer is error 5, by every route the never-written analysis follows: an AS1,
; AS4 or generic load, through a helper parameter or a constant holder, an
; aggregate or vector load, and a copy into a local later read as a pointer
; (strict: any byte of the global). A copy read only as integers is checked
; against the global's pointer fields alone, so one without them passes. A
; select that reads an unmarked table instead passes, and so do scalar reads.
; The checks run before the instrumentation and stop the function like any
; callback error. The harness implements them as the runtime does, over the
; table the pass emits, made visible to it by renaming.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/program.ll 2>&1 | FileCheck %s --implicit-check-not=warning:
; RUN: opt -passes='default<O2>' %t/program.ll -S -o %t/program.o2.ll
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/instrumented.bc
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.o2.ll -o %t/instrumented.o2.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=__ig_setup %t/instrumented.bc -S -o - | sed -e 's/^@inputgen.input_globals = private /@inputgen.input_globals = /' > %t/functions.ll
; RUN: llvm-extract --delete --func=__ig_entry --func=__ig_setup %t/instrumented.o2.bc -S -o - | sed -e 's/^@inputgen.input_globals = private /@inputgen.input_globals = /' > %t/functions.o2.ll
; RUN: llvm-link %t/functions.ll %t/harness.ll -o %t/linked.bc
; RUN: llvm-link %t/functions.o2.ll %t/harness.ll -o %t/linked.o2.bc
; RUN: opt -mtriple=x86_64-unknown-linux-gnu --data-layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128" %t/linked.bc -o %t/host.bc
; RUN: opt -mtriple=x86_64-unknown-linux-gnu --data-layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128" %t/linked.o2.bc -o %t/host.o2.bc
; RUN: %lli %t/host.bc
; RUN: %lli %t/host.o2.bc
; REQUIRES: native, target-x86_64, system-linux, object-emission

; The table: each input global's generic address and size, and its pointer
; fields; set first thing in the entry kernel.
; CHECK: @inputgen.pointer_runs = private addrspace(1) constant [1 x { i64, i64, i32, i32 }] [{ i64, i64, i32, i32 } { i64 0, i64 0, i32 1, i32 8 }]
; CHECK: @inputgen.input_globals = private addrspace(1) constant [6 x { ptr, i64, ptr, i32, i32 }]
; CHECK-LABEL: define internal ptr @helper(
; CHECK: call void @__ig_check_global_pointer_load(
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK-LABEL: define i32 @entry(
; CHECK: call void @__ig_check_global_copy({{.*}}, i64 8, i32 1)
; CHECK: call void @__ig_check_global_copy({{.*}}, i64 8, i32 0)
; CHECK-LABEL: define {{.*}}void @__ig_entry(
; CHECK-NEXT: entry:
; CHECK-NEXT: call void @__ig_set_input_globals(ptr addrspacecast (ptr addrspace(1) @inputgen.input_globals to ptr), i32 6)

;--- program.ll
target triple = "nvptx64-nvidia-cuda"
@P = addrspace(1) externally_initialized global ptr null, align 8
@V = addrspace(1) externally_initialized global [2 x ptr] zeroinitializer, align 16
@C = addrspace(4) externally_initialized constant ptr null, align 8
@Bytes = addrspace(1) externally_initialized global [8 x i8] zeroinitializer, align 8
@Ints = addrspace(1) externally_initialized global [2 x i32] zeroinitializer, align 8
@HeldP = addrspace(1) externally_initialized global ptr null, align 8
@Holder = internal constant ptr addrspacecast (ptr addrspace(1) @HeldP to ptr)
@target = internal global i32 3
@Table = internal addrspace(1) global ptr @target, align 8
@sink = internal global ptr null

declare void @llvm.memcpy.p0.p1.i64(ptr, ptr addrspace(1), i64, i1)

define internal ptr @helper(ptr addrspace(1) %q) {
  %v = load ptr, ptr addrspace(1) %q, align 8
  ret ptr %v
}

; Each case keeps the pointer it read; a failing check returns first, with
; error 5 pending.
define i32 @entry(i32 %case) {
entry:
  %slot = alloca ptr, align 8
  %ints = alloca [2 x i32], align 8
  switch i32 %case, label %scalar [
    i32 0, label %direct
    i32 1, label %param
    i32 2, label %aggregate
    i32 3, label %vector
    i32 4, label %constant
    i32 5, label %select.input
    i32 6, label %select.table
    i32 7, label %copy.pointer
    i32 8, label %copy.bytes
    i32 9, label %copy.ints
    i32 10, label %holder
  ]
direct:
  %a = load ptr, ptr addrspace(1) @P, align 8
  store volatile ptr %a, ptr @sink
  ret i32 0
param:
  %b = call ptr @helper(ptr addrspace(1) @P)
  store volatile ptr %b, ptr @sink
  ret i32 0
aggregate:
  %c.agg = load { ptr }, ptr addrspace(1) @P, align 8
  %c = extractvalue { ptr } %c.agg, 0
  store volatile ptr %c, ptr @sink
  ret i32 0
vector:
  %d.vec = load <2 x ptr>, ptr addrspace(1) @V, align 16
  %d = extractelement <2 x ptr> %d.vec, i32 1
  store volatile ptr %d, ptr @sink
  ret i32 0
constant:
  %e = load ptr, ptr addrspace(4) @C, align 8
  store volatile ptr %e, ptr @sink
  ret i32 0
select.input:
  %f.p = select i1 true, ptr addrspace(1) @P, ptr addrspace(1) @Table
  %f = load ptr, ptr addrspace(1) %f.p, align 8
  store volatile ptr %f, ptr @sink
  ret i32 0
select.table:
  %g.p = select i1 false, ptr addrspace(1) @P, ptr addrspace(1) @Table
  %g = load ptr, ptr addrspace(1) %g.p, align 8
  store volatile ptr %g, ptr @sink
  ret i32 0
copy.pointer:
  call void @llvm.memcpy.p0.p1.i64(ptr %slot, ptr addrspace(1) @P, i64 8, i1 false)
  %h = load ptr, ptr %slot, align 8
  store volatile ptr %h, ptr @sink
  ret i32 0
copy.bytes:
  call void @llvm.memcpy.p0.p1.i64(ptr %slot, ptr addrspace(1) @Bytes, i64 8, i1 false)
  %k = load ptr, ptr %slot, align 8
  store volatile ptr %k, ptr @sink
  ret i32 0
copy.ints:
  call void @llvm.memcpy.p0.p1.i64(ptr %ints, ptr addrspace(1) @Ints, i64 8, i1 false)
  %l = load i32, ptr %ints, align 8
  %l.ptr = getelementptr i8, ptr @target, i32 %l
  store volatile ptr %l.ptr, ptr @sink
  ret i32 0
holder:
  %held = load ptr, ptr @Holder, align 8
  %m = load ptr, ptr %held, align 8
  store volatile ptr %m, ptr @sink
  ret i32 0
scalar:
  %n = load i32, ptr addrspace(1) @Ints, align 8
  %n.ptr = getelementptr i8, ptr @target, i32 %n
  store volatile ptr %n.ptr, ptr @sink
  ret i32 0
}

;--- harness.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
%global = type { ptr, i64, ptr, i32, i32 }
%run = type { i64, i64, i32, i32 }
@inputgen.input_globals = external addrspace(1) constant [6 x %global]
@target = external global i32
@table = internal global ptr null
@count = internal global i32 0
@pending = internal global i32 0

declare i32 @entry(i32)

define void @__ig_set_input_globals(ptr %t, i32 %n) {
  store ptr %t, ptr @table
  store i32 %n, ptr @count
  ret void
}
define i1 @overlaps(i64 %b, i64 %s, i64 %a, i64 %n) {
  %a.end = add i64 %a, %n
  %b.end = add i64 %b, %s
  %x = icmp ult i64 %b, %a.end
  %y = icmp ult i64 %a, %b.end
  %r = and i1 %x, %y
  ret i1 %r
}
; Whether %s bytes at %p overlap an input global, or with %fields one of its
; pointer fields.
define i1 @reads(ptr %p, i64 %s, i1 %fields) {
entry:
  %b = ptrtoint ptr %p to i64
  %t = load ptr, ptr @table
  %n = load i32, ptr @count
  br label %global
global:
  %g = phi i32 [ 0, %entry ], [ %g.next, %next ]
  %done = icmp eq i32 %g, %n
  br i1 %done, label %no, label %body
body:
  %e = getelementptr %global, ptr %t, i32 %g
  %addr.p = load ptr, ptr %e
  %addr = ptrtoint ptr %addr.p to i64
  %size.p = getelementptr %global, ptr %t, i32 %g, i32 1
  %size = load i64, ptr %size.p
  %hit = call i1 @overlaps(i64 %b, i64 %s, i64 %addr, i64 %size)
  br i1 %hit, label %hit.global, label %next
hit.global:
  br i1 %fields, label %runs, label %yes
runs:
  %runs.pp = getelementptr %global, ptr %t, i32 %g, i32 2
  %runs.p = load ptr, ptr %runs.pp
  %rc.p = getelementptr %global, ptr %t, i32 %g, i32 3
  %rc = load i32, ptr %rc.p
  br label %run
run:
  %r = phi i32 [ 0, %runs ], [ %r.next, %run.next ]
  %r.done = icmp eq i32 %r, %rc
  br i1 %r.done, label %next, label %run.body
run.body:
  %off.p = getelementptr %run, ptr %runs.p, i32 %r, i32 0
  %off = load i64, ptr %off.p
  %stride.p = getelementptr %run, ptr %runs.p, i32 %r, i32 1
  %stride = load i64, ptr %stride.p
  %cnt.p = getelementptr %run, ptr %runs.p, i32 %r, i32 2
  %cnt = load i32, ptr %cnt.p
  %rsz.p = getelementptr %run, ptr %runs.p, i32 %r, i32 3
  %rsz = load i32, ptr %rsz.p
  %rsz64 = zext i32 %rsz to i64
  br label %elem
elem:
  %k = phi i32 [ 0, %run.body ], [ %k.next, %elem.next ]
  %k.done = icmp eq i32 %k, %cnt
  br i1 %k.done, label %run.next, label %elem.body
elem.body:
  %k64 = zext i32 %k to i64
  %step = mul i64 %k64, %stride
  %at0 = add i64 %addr, %off
  %at = add i64 %at0, %step
  %ehit = call i1 @overlaps(i64 %b, i64 %s, i64 %at, i64 %rsz64)
  br i1 %ehit, label %yes, label %elem.next
elem.next:
  %k.next = add i32 %k, 1
  br label %elem
run.next:
  %r.next = add i32 %r, 1
  br label %run
next:
  %g.next = add i32 %g, 1
  br label %global
yes:
  ret i1 true
no:
  ret i1 false
}
define void @__ig_check_global_pointer_load(ptr %p, i64 %s) {
  %r = call i1 @reads(ptr %p, i64 %s, i1 false)
  br i1 %r, label %fail, label %ok
fail:
  store i32 5, ptr @pending
  ret void
ok:
  ret void
}
define void @__ig_check_global_copy(ptr %p, i64 %s, i32 %strict) {
  %fields = icmp eq i32 %strict, 0
  %r = call i1 @reads(ptr %p, i64 %s, i1 %fields)
  br i1 %r, label %fail, label %ok
fail:
  store i32 5, ptr @pending
  ret void
ok:
  ret void
}
define ptr @__ig_pre_load(ptr %p, i32 %as, i64 %size, i64 %align,
                          i32 %kind, i64 %min, i64 %max, ptr %candidates,
                          i32 %count) {
  ret ptr %p
}
define ptr @__ig_pre_store(ptr %p, i32 %as, i64 %size, i64 %align, i32 %kind) {
  ret ptr %p
}
define i32 @__ig_error_pending() {
  %error = load i32, ptr @pending
  ret i32 %error
}
; Runs a case and compares the pending error with %error.
define i1 @check(i32 %case, i32 %error) {
  store i32 0, ptr @pending
  %r = call i32 @entry(i32 %case)
  %got = load i32, ptr @pending
  %ok = icmp eq i32 %got, %error
  ret i1 %ok
}
define i32 @main() {
  call void @__ig_set_input_globals(ptr addrspacecast (ptr addrspace(1) @inputgen.input_globals to ptr), i32 6)
  %c0 = call i1 @check(i32 0, i32 5)
  %c1 = call i1 @check(i32 1, i32 5)
  %c2 = call i1 @check(i32 2, i32 5)
  %c3 = call i1 @check(i32 3, i32 5)
  %c4 = call i1 @check(i32 4, i32 5)
  %c5 = call i1 @check(i32 5, i32 5)
  %c6 = call i1 @check(i32 6, i32 0)
  %c7 = call i1 @check(i32 7, i32 5)
  %c8 = call i1 @check(i32 8, i32 5)
  %c9 = call i1 @check(i32 9, i32 0)
  %c10 = call i1 @check(i32 10, i32 5)
  %c11 = call i1 @check(i32 11, i32 0)
  %a0 = and i1 %c0, %c1
  %a1 = and i1 %a0, %c2
  %a2 = and i1 %a1, %c3
  %a3 = and i1 %a2, %c4
  %a4 = and i1 %a3, %c5
  %a5 = and i1 %a4, %c6
  %a6 = and i1 %a5, %c7
  %a7 = and i1 %a6, %c8
  %a8 = and i1 %a7, %c9
  %a9 = and i1 %a8, %c10
  %a10 = and i1 %a9, %c11
  %bad = xor i1 %a10, true
  %status = zext i1 %bad to i32
  ret i32 %status
}
