; Execute the instrumented functions on the host with callbacks that report an
; error and return an unusable address. Neither the access nor a side effect
; after the failing helper may execute. Link the observers after instrumentation
; so they can detect missing caller guards independently of access guards.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry %t/program.ll -o %t/instrumented.bc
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

define internal i32 @read_helper(ptr %p) {
  %value = load i32, ptr %p, align 4
  call void @observe()
  ret i32 %value
}

define internal void @write_helper(ptr %p) {
  store i32 99, ptr %p, align 4
  call void @observe()
  ret void
}

define i32 @entry(ptr %p, i1 %write) {
  br i1 %write, label %store, label %load
store:
  call void @write_helper(ptr %p)
  call void @observe()
  ret i32 1
load:
  %value = call i32 @read_helper(ptr %p)
  call void @observe()
  ret i32 %value
}

;--- harness.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@pending = internal global i32 0
@observations = internal global i32 0
@data = internal global i32 17

declare i32 @entry(ptr, i1)

define ptr @__ig_pre_load(ptr %p, i32 %as, i64 %size, i64 %align,
                          i32 %kind, i64 %min, i64 %max) {
  store i32 1, ptr @pending
  ret ptr null
}

define ptr @__ig_pre_store(ptr %p, i32 %as, i64 %size, i64 %align, i32 %kind) {
  store i32 1, ptr @pending
  ret ptr null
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

define i32 @main() {
  %read = call i32 @entry(ptr @data, i1 false)
  %read_failed = load i32, ptr @pending
  store i32 0, ptr @pending
  %write = call i32 @entry(ptr @data, i1 true)
  %write_failed = load i32, ptr @pending
  %hits = load i32, ptr @observations
  %value = load i32, ptr @data
  %read_ok = icmp eq i32 %read, 0
  %read_error_ok = icmp eq i32 %read_failed, 1
  %write_ok = icmp eq i32 %write, 0
  %write_error_ok = icmp eq i32 %write_failed, 1
  %hits_ok = icmp eq i32 %hits, 0
  %data_ok = icmp eq i32 %value, 17
  %a = and i1 %read_ok, %read_error_ok
  %b = and i1 %write_ok, %write_error_ok
  %c = and i1 %hits_ok, %data_ok
  %d = and i1 %a, %b
  %ok = and i1 %c, %d
  %failed = xor i1 %ok, true
  %status = zext i1 %failed to i32
  ret i32 %status
}
