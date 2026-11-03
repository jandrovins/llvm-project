; The whole closure loses pointer and memory attributes invalidated by runtime
; calls, while functions outside the closure keep theirs.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s

target datalayout = "e-p:64:64-i64:64-n32:64"

; CHECK-LABEL: define internal void @helper(ptr noundef %p) {
; CHECK: call ptr @__ig_pre_store(
define internal void @helper(ptr noalias noundef writeonly captures(none) %p) nosync memory(argmem: write) {
  store i32 17, ptr %p, align 4
  ret void
}

; CHECK-LABEL: define i32 @entry(ptr noundef %p, ptr %unused) {
; CHECK: call ptr @__ig_pre_load(
; CHECK: call void @helper(ptr %p)
define i32 @entry(ptr noalias noundef readonly captures(none) %p, ptr readnone %unused) nosync memory(argmem: readwrite) {
  %x = load i32, ptr %p, align 4
  call void @helper(ptr %p)
  ret i32 %x
}

; CHECK-LABEL: define i32 @unreachable_helper(
; CHECK-SAME: ptr noalias readonly captures(none) %p) #[[UNCHANGED:[0-9]+]]
define i32 @unreachable_helper(ptr noalias readonly captures(none) %p) nosync memory(argmem: read) {
  %x = load i32, ptr %p, align 4
  ret i32 %x
}

; CHECK: attributes #[[UNCHANGED]] = { nosync memory(argmem: read) }
