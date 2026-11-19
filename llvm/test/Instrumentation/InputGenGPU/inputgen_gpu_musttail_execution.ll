; Run instrumented musttail chains on the host, with musttail kept. An error
; raised in the leaf reached through one or two musttail calls must stop the
; entry right after its call: the entry returns 0, the observer after the call
; does not run, and the error stays pending. Success before and after returns
; the loaded value and runs the observer.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/nvptx.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=observe %t/nvptx.bc -o %t/nvptx.functions.bc
; RUN: llvm-link %t/nvptx.functions.bc %t/harness.ll -o %t/nvptx.linked.bc
; RUN: opt -mtriple=x86_64-unknown-linux-gnu --data-layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128" %t/nvptx.linked.bc -o %t/nvptx.host.bc
; RUN: llvm-dis %t/nvptx.host.bc -o - | FileCheck %s
; RUN: %lli %t/nvptx.host.bc
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/amdgpu.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=observe %t/amdgpu.bc -o %t/amdgpu.functions.bc
; RUN: llvm-link %t/amdgpu.functions.bc %t/harness.ll -o %t/amdgpu.linked.bc
; RUN: llvm-dis %t/amdgpu.linked.bc -o - | sed -e '/^target datalayout =/d' -e 's/amdgcn-amd-amdhsa/x86_64-unknown-linux-gnu/' | opt -mtriple=x86_64-unknown-linux-gnu --data-layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128" -o %t/amdgpu.host.bc
; RUN: llvm-dis %t/amdgpu.host.bc -o - | FileCheck %s
; RUN: %lli %t/amdgpu.host.bc
; REQUIRES: native, target-x86_64, system-linux, object-emission

; The host module still has the musttail calls.
; CHECK: musttail call i32 @leaf(
; CHECK: musttail call i32 @middle(

;--- program.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
define void @observe() {
  ret void
}

define internal i32 @leaf(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}

define internal i32 @middle(ptr %p) {
  %r = musttail call i32 @leaf(ptr %p)
  ret i32 %r
}

define internal i32 @outer(ptr %p) {
  %r = musttail call i32 @middle(ptr %p)
  ret i32 %r
}

; %depth 1 goes through one musttail call, 2 through two.
define i32 @entry(ptr %p, i32 %depth) {
  %two = icmp eq i32 %depth, 2
  br i1 %two, label %deep, label %shallow
deep:
  %d = call i32 @outer(ptr %p)
  br label %done
shallow:
  %s = call i32 @middle(ptr %p)
  br label %done
done:
  %v = phi i32 [ %d, %deep ], [ %s, %shallow ]
  call void @observe()
  ret i32 %v
}

;--- harness.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
@pending = internal global i32 0
@fail = internal global i1 false
@observations = internal global i32 0
@cell = internal global i32 37, align 4

declare i32 @entry(ptr, i32)

define ptr @__ig_pre_load(ptr %p, i32 %as, i64 %size, i64 %align,
                          i32 %kind, i64 %min, i64 %max) {
  %fail = load i1, ptr @fail
  %error = zext i1 %fail to i32
  store i32 %error, ptr @pending
  %result = select i1 %fail, ptr null, ptr %p
  ret ptr %result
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

define i1 @check(i1 %fail, i32 %depth) {
  store i32 0, ptr @pending
  store i32 0, ptr @observations
  store i1 %fail, ptr @fail
  %r = call i32 @entry(ptr @cell, i32 %depth)
  %hits = load i32, ptr @observations
  %pending = load i32, ptr @pending
  %wantHits = select i1 %fail, i32 0, i32 1
  %wantResult = select i1 %fail, i32 0, i32 37
  %wantPending = zext i1 %fail to i32
  %hitsOK = icmp eq i32 %hits, %wantHits
  %resultOK = icmp eq i32 %r, %wantResult
  %pendingOK = icmp eq i32 %pending, %wantPending
  %a = and i1 %hitsOK, %resultOK
  %ok = and i1 %a, %pendingOK
  ret i1 %ok
}

define i1 @depth(i32 %depth) {
  %success = call i1 @check(i1 false, i32 %depth)
  %failure = call i1 @check(i1 true, i32 %depth)
  %successAgain = call i1 @check(i1 false, i32 %depth)
  %a = and i1 %success, %failure
  %ok = and i1 %a, %successAgain
  ret i1 %ok
}

define i32 @main() {
  %one = call i1 @depth(i32 1)
  %two = call i1 @depth(i32 2)
  %ok = and i1 %one, %two
  %bad = xor i1 %ok, true
  %status = zext i1 %bad to i32
  ret i32 %status
}
