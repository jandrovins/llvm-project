; Pin ABI packing at the pass output, including padding before pointers and
; doubles and the final rounding of the argument object's capacity.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s --check-prefixes=CHECK,NVPTX
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s --check-prefixes=CHECK,AMDGPU

target datalayout = "e-p:64:64-i64:64-f64:64-n32:64"

define double @entry(i8 %a, ptr %p, i16 %b, float %c, double %d, i8 %e) {
  ret double %d
}

; NVPTX-LABEL: define ptx_kernel void @__ig_entry(
; AMDGPU-LABEL: define amdgpu_kernel void @__ig_entry(
; CHECK: [[ARGS:%.*]] = call ptr @__ig_prepare_thread(ptr %context, i64 40)
; CHECK: [[BAD:%.*]] = icmp eq ptr [[ARGS]], null
; CHECK-NEXT: br i1 [[BAD]], label %[[ABORT:[^, ]+]], label %{{.*}}
; CHECK: [[ABORT]]:
; CHECK-NEXT: ret void
; CHECK: [[A:%.*]] = getelementptr inbounds i8, ptr [[ARGS]], i64 0
; CHECK: call ptr @__ig_pre_load(ptr [[A]], i32 0, i64 1, i64 1, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: [[P:%.*]] = getelementptr inbounds i8, ptr [[ARGS]], i64 8
; CHECK: call ptr @__ig_pre_load(ptr [[P]], i32 0, i64 8, i64 8, i32 4, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: [[B:%.*]] = getelementptr inbounds i8, ptr [[ARGS]], i64 16
; CHECK: call ptr @__ig_pre_load(ptr [[B]], i32 0, i64 2, i64 2, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: [[C:%.*]] = getelementptr inbounds i8, ptr [[ARGS]], i64 20
; CHECK: call ptr @__ig_pre_load(ptr [[C]], i32 0, i64 4, i64 4, i32 2, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: [[D:%.*]] = getelementptr inbounds i8, ptr [[ARGS]], i64 24
; CHECK: call ptr @__ig_pre_load(ptr [[D]], i32 0, i64 8, i64 8, i32 3, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: [[E:%.*]] = getelementptr inbounds i8, ptr [[ARGS]], i64 32
; CHECK: call ptr @__ig_pre_load(ptr [[E]], i32 0, i64 1, i64 1, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; CHECK: call double @entry(i8 {{.*}}, ptr {{.*}}, i16 {{.*}}, float {{.*}}, double {{.*}}, i8 {{.*}})
; CHECK: call void @__ig_store_result(i64 {{.*}}, i32 3)
