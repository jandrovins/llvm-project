; Execute preserved non-input memory paths, including indirect calls and an
; external consumer of an interior constant address. The harness is linked
; after instrumentation, just as an external library would be.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/nv.bc
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/amd.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=consume %t/nv.bc -o %t/nv.functions.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=consume %t/amd.bc -o %t/amd.functions.bc
; RUN: llvm-link %t/nv.functions.bc %t/harness.ll -o %t/nv.linked.bc
; RUN: llvm-link %t/amd.functions.bc %t/harness.ll -o %t/amd.linked.bc
; RUN: opt -mtriple=x86_64-unknown-linux-gnu -data-layout=e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128 -passes=verify %t/nv.linked.bc -o %t/nv.host.bc
; RUN: llvm-dis %t/amd.linked.bc -o - | sed -e '/^target datalayout =/d' -e 's/amdgcn-amd-amdhsa/x86_64-unknown-linux-gnu/' | opt -mtriple=x86_64-unknown-linux-gnu -data-layout=e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128 -passes=verify -o %t/amd.host.bc
; RUN: %lli %t/nv.host.bc
; RUN: %lli %t/amd.host.bc
; RUN: opt -passes='default<O2>' %t/nv.host.bc -o %t/nv.o2.bc
; RUN: opt -passes='default<O2>' %t/amd.host.bc -o %t/amd.o2.bc
; RUN: %lli %t/nv.o2.bc
; RUN: %lli %t/amd.o2.bc
; REQUIRES: native, target-x86_64, system-linux, object-emission

;--- program.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
@values = internal constant [2 x i32] [i32 31, i32 47]
@device = internal addrspace(1) constant i32 11
@bank = internal addrspace(4) constant i32 13
@shared = internal addrspace(3) global i32 0
@functions = internal constant [2 x ptr] [ptr @twice, ptr @thrice]

define i32 @consume(ptr %p) {
  ret i32 0
}

define internal i32 @twice(i32 %v) {
  %r = mul i32 %v, 2
  ret i32 %r
}
define internal i32 @thrice(i32 %v) {
  %r = mul i32 %v, 3
  ret i32 %r
}
define internal i32 @read_helper(ptr %p) noinline {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
define i32 @entry(i1 %choose) {
  %index = zext i1 %choose to i64
  %slot = getelementptr [2 x ptr], ptr @functions, i64 0, i64 %index
  %fn = load volatile ptr, ptr %slot, align 8
  %a = call i32 %fn(i32 7)
  %local.storage = alloca ptr, align 8, addrspace(5)
  %local = addrspacecast ptr addrspace(5) %local.storage to ptr
  store ptr @twice, ptr %local, align 8
  %localfn = load volatile ptr, ptr %local, align 8
  %b = call i32 %localfn(i32 5)
  %c = call i32 @read_helper(ptr getelementptr ([2 x i32], ptr @values, i64 0, i64 1))
  %d = call i32 @consume(ptr getelementptr ([2 x i32], ptr @values, i64 0, i64 1))
  %e = load volatile i32, ptr addrspace(1) @device, align 4
  %f = load volatile i32, ptr addrspace(4) @bank, align 4
  store volatile i32 17, ptr addrspace(3) @shared, align 4
  %g = load volatile i32, ptr addrspace(3) @shared, align 4
  %ab = add i32 %a, %b
  %cd = add i32 %c, %d
  %ef = add i32 %e, %f
  %abcd = add i32 %ab, %cd
  %efg = add i32 %ef, %g
  %r = add i32 %abcd, %efg
  ret i32 %r
}

;--- harness.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
declare i32 @entry(i1)
define ptr @__ig_pre_load(ptr %p, i32 %as, i64 %size, i64 %align, i32 %kind, i64 %min, i64 %max, ptr %candidates, i32 %count) {
  ret ptr %p
}
define ptr @__ig_pre_store(ptr %p, i32 %as, i64 %size, i64 %align, i32 %kind) {
  ret ptr %p
}
define i32 @__ig_error_pending() {
  ret i32 0
}
define i32 @consume(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
define i32 @main() {
  %a = call i32 @entry(i1 false)
  %b = call i32 @entry(i1 true)
  %ok1 = icmp eq i32 %a, 159
  %ok2 = icmp eq i32 %b, 166
  %ok = and i1 %ok1, %ok2
  %bad = xor i1 %ok, true
  %r = zext i1 %bad to i32
  ret i32 %r
}
