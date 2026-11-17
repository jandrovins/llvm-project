; The value kinds the pass passes to the runtime are plain numbers, because LLVM
; cannot include the runtime's header. compiler-rt/test/inputgen_gpu/value-kinds.cpp
; pins the same numbers in INPUTGEN_GPU_VALUE_*: change both tests together or
; neither. Integer 1, float 2, double 3, pointer 4, global (AS1) pointer 5,
; half 6, 128-bit integer 7, the ascending flag 0x100 added to the integer kind
; (257), and the exact-hint flag 0x200 added to it (513).
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=access -S %s | FileCheck %s --check-prefix=ACCESS
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=ret_i32 -S %s | FileCheck %s --check-prefix=RET-I32
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=ret_float -S %s | FileCheck %s --check-prefix=RET-FLOAT
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=ascending -S %s | FileCheck %s --check-prefix=ASCENDING
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=wide -S %s | FileCheck %s --check-prefix=WIDE
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=exact -S %s | FileCheck %s --check-prefix=EXACT
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=exact -S %s | FileCheck %s --check-prefix=EXACT
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=wide -S %s | FileCheck %s --check-prefix=WIDE
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=narrow_float -S %s | FileCheck %s --check-prefix=HALF
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=narrow_float -S %s | FileCheck %s --check-prefix=HALF
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=access -S %s | FileCheck %s --check-prefix=ACCESS
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=ret_double -S %s | FileCheck %s --check-prefix=RET-DOUBLE
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=ascending -S %s | FileCheck %s --check-prefix=ASCENDING

; Each access passes its kind as the fifth callback argument.
; ACCESS-LABEL: define {{.*}} @access(
; ACCESS: call ptr @__ig_pre_load(ptr %i, i32 0, i64 4, i64 4, i32 1,
; ACCESS: call ptr @__ig_pre_store(ptr %i, i32 0, i64 4, i64 4, i32 1)
; ACCESS: call ptr @__ig_pre_load(ptr %f, i32 0, i64 4, i64 4, i32 2,
; ACCESS: call ptr @__ig_pre_store(ptr %f, i32 0, i64 4, i64 4, i32 2)
; ACCESS: call ptr @__ig_pre_load(ptr %d, i32 0, i64 8, i64 8, i32 3,
; ACCESS: call ptr @__ig_pre_store(ptr %d, i32 0, i64 8, i64 8, i32 3)
; ACCESS: call ptr @__ig_pre_load(ptr %p, i32 0, i64 8, i64 8, i32 4,
; ACCESS: call ptr @__ig_pre_store(ptr %p, i32 0, i64 8, i64 8, i32 4)
; ACCESS: call ptr @__ig_pre_load(ptr {{%.*}}, i32 1, i64 8, i64 8, i32 5,
; ACCESS: call ptr @__ig_pre_store(ptr {{%.*}}, i32 1, i64 8, i64 8, i32 5)
define void @access(ptr %i, ptr %f, ptr %d, ptr %p, ptr addrspace(1) %q) {
  %vi = load i32, ptr %i
  store i32 %vi, ptr %i
  %vf = load float, ptr %f
  store float %vf, ptr %f
  %vd = load double, ptr %d
  store double %vd, ptr %d
  %vp = load ptr, ptr %p
  store ptr %vp, ptr %p
  %vq = load ptr addrspace(1), ptr addrspace(1) %q
  store ptr addrspace(1) %vq, ptr addrspace(1) %q
  ret void
}

; The entry kernel passes the result's kind to __ig_store_result.
; RET-I32: call void @__ig_store_result(i64 {{%[0-9a-z.]+}}, i64 {{%[0-9a-z.]+}}, i32 1)
define i32 @ret_i32() {
  ret i32 0
}

; RET-FLOAT: call void @__ig_store_result(i64 {{%[0-9a-z.]+}}, i64 0, i32 2)
define float @ret_float() {
  ret float 0.0
}

; RET-DOUBLE: call void @__ig_store_result(i64 {{%[0-9a-z.]+}}, i64 0, i32 3)
define double @ret_double() {
  ret double 0.0
}

; A 128-bit integer has kind 7, as an access and as a result.
; WIDE-LABEL: define {{.*}} @wide(
; WIDE: call ptr @__ig_pre_load(ptr %w, i32 0, i64 16, i64 16, i32 7,
; WIDE: call ptr @__ig_pre_store(ptr %w, i32 0, i64 16, i64 16, i32 7)
; WIDE: call void @__ig_store_result(i64 {{%[0-9a-z.]+}}, i64 {{%[0-9a-z.]+}}, i32 7)
define i128 @wide(ptr %w) {
  %v = load i128, ptr %w, align 16
  store i128 %v, ptr %w, align 16
  ret i128 %v
}

; A load compared against a constant has an exact hint: the integer kind plus
; the exact-hint flag.
; EXACT-LABEL: define {{.*}} @exact(
; EXACT: call ptr @__ig_pre_load(ptr %e, i32 0, i64 4, i64 4, i32 513,
define i1 @exact(ptr %e) {
  %v = load i32, ptr %e, align 4
  %c = icmp eq i32 %v, 500
  ret i1 %c
}

; A half has kind 6, as an access and as a result.
; HALF-LABEL: define {{.*}} @narrow_float(
; HALF: call ptr @__ig_pre_load(ptr %h, i32 0, i64 2, i64 2, i32 6,
; HALF: call ptr @__ig_pre_store(ptr %h, i32 0, i64 2, i64 2, i32 6)
; HALF: call void @__ig_store_result(i64 {{%[0-9a-z.]+}}, i64 0, i32 6)
define half @narrow_float(ptr %h) {
  %v = load half, ptr %h, align 2
  store half %v, ptr %h, align 2
  ret half %v
}

; Two bounds read from consecutive elements of one array add the ascending flag
; to the integer kind.
; ASCENDING-LABEL: define {{.*}} @ascending(
; ASCENDING: call ptr @__ig_pre_load(ptr %start.addr, i32 0, i64 4, i64 4, i32 257,
; ASCENDING: call ptr @__ig_pre_load(ptr %end.addr, i32 0, i64 4, i64 4, i32 257,
define i32 @ascending(ptr %a, i64 %i) {
entry:
  %start.addr = getelementptr inbounds i32, ptr %a, i64 %i
  %start = load i32, ptr %start.addr, align 4
  %end.addr = getelementptr inbounds i8, ptr %start.addr, i64 4
  %end = load i32, ptr %end.addr, align 4
  br label %cond
cond:
  %j = phi i32 [ %start, %entry ], [ %inc, %body ]
  %c = icmp slt i32 %j, %end
  br i1 %c, label %body, label %exit
body:
  %inc = add nsw i32 %j, 1
  br label %cond
exit:
  ret i32 %j
}
