; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s
target triple = "nvptx64-nvidia-cuda"
define internal i32 @helper(ptr %p) {
; CHECK-LABEL: define internal i32 @helper(
; CHECK: [[ADDR:%.*]] = call ptr @__ig_pre_load(
; CHECK-NEXT: [[ERROR:%.*]] = call i32 @__ig_error_pending()
; CHECK-NEXT: [[BAD:%.*]] = icmp ne i32 [[ERROR]], 0
; CHECK-NEXT: br i1 [[BAD]], label %[[ABORT:.*]], label %[[OK:.*]]
; CHECK: [[OK]]:
; CHECK-NEXT: {{.*}}load i32, ptr [[ADDR]]
; CHECK: [[ABORT]]:
; CHECK-NEXT: ret i32 0
  %x = load i32, ptr %p, align 4
  ret i32 %x
}
define i32 @entry(ptr %p) {
; CHECK-LABEL: define i32 @entry(
; CHECK: call i32 @helper(ptr %p)
; CHECK-NEXT: [[ERROR:%.*]] = call i32 @__ig_error_pending()
; CHECK-NEXT: [[BAD:%.*]] = icmp ne i32 [[ERROR]], 0
; CHECK-NEXT: br i1 [[BAD]], label %[[ABORT:.*]], label %[[OK:.*]]
; CHECK: [[OK]]:
; CHECK: call ptr @__ig_pre_store(
; CHECK-NEXT: [[ERROR2:%.*]] = call i32 @__ig_error_pending()
; CHECK-NEXT: [[BAD2:%.*]] = icmp ne i32 [[ERROR2]], 0
; CHECK-NEXT: br i1 [[BAD2]], label %[[ABORT]], label %[[STORE:.*]]
; CHECK: [[STORE]]:
; CHECK-NEXT: store i32
; CHECK: [[ABORT]]:
; CHECK-NEXT: ret i32 0
  %x = call i32 @helper(ptr %p)
  store i32 17, ptr %p, align 4
  ret i32 %x
}
; CHECK-LABEL: define ptx_kernel void @__ig_entry(
; CHECK: call i32 @entry(
; CHECK-NEXT: [[ERROR:%.*]] = call i32 @__ig_error_pending()
; CHECK-NEXT: [[BAD:%.*]] = icmp ne i32 [[ERROR]], 0
; CHECK-NEXT: br i1 [[BAD]], label %[[ABORT:.*]], label %[[OK:.*]]
; CHECK: [[OK]]:
; CHECK: call void @__ig_store_result(
; CHECK: [[ABORT]]:
; CHECK-NEXT: ret void
