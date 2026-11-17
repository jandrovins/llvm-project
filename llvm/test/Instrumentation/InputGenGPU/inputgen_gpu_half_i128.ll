; Halves have kind 6 and 128-bit integers kind 7: loads and stores of memory
; that may be input, entry arguments and entry results, in both images. A
; result is passed to the runtime as two words: an i128 as its halves, a
; narrower integer as its value at 64 bits and that value's sign, a half as its
; bits and zero. Other wide integers, bfloat, and atomic accesses of a half or
; a 128-bit integer are rejected.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=access -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=ACCESS,ACCESS-NVPTX,NO-WARNING
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=access -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=ACCESS,ACCESS-AMDGPU,NO-WARNING
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=wide_result -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=WIDE-RESULT,NO-WARNING
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=wide_result -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=WIDE-RESULT,NO-WARNING
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=wide_result -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=WIDE-REPLAY,NO-WARNING
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=zext_result -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=ZEXT-RESULT,NO-WARNING
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=sext_result -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=SEXT-RESULT,NO-WARNING
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=half_access -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=HALF,NO-WARNING
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=half_access -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=HALF,NO-WARNING
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=half_access -S %t/accepted.ll 2>&1 | FileCheck %s --check-prefixes=HALF-REPLAY,NO-WARNING
;
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i127-load.ll 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i256-load.ll 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i127-argument.ll 2>&1 | FileCheck %s --check-prefix=ARGUMENT
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i256-result.ll 2>&1 | FileCheck %s --check-prefix=RESULT
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i128-xchg.ll 2>&1 | FileCheck %s --check-prefix=RMW
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i128-xchg.ll 2>&1 | FileCheck %s --check-prefix=RMW
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i128-cmpxchg.ll 2>&1 | FileCheck %s --check-prefix=CMPXCHG
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i128-cmpxchg.ll 2>&1 | FileCheck %s --check-prefix=CMPXCHG
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i128-atomic-store.ll 2>&1 | FileCheck %s --check-prefix=STORE
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/half-fadd.ll 2>&1 | FileCheck %s --check-prefix=RMW
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/half-fadd.ll 2>&1 | FileCheck %s --check-prefix=RMW
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/half-atomic-load.ll 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/bfloat-load.ll 2>&1 | FileCheck %s --check-prefix=LOAD
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/bfloat-argument.ll 2>&1 | FileCheck %s --check-prefix=ARGUMENT
;
; NO-WARNING-NOT: warning

; ACCESS-LABEL: define {{.*}} @access(
; ACCESS: call ptr @__ig_pre_load(ptr %p, i32 0, i64 16, i64 16, i32 7, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; ACCESS: call ptr @__ig_pre_store(ptr %p, i32 0, i64 16, i64 16, i32 7)
; The argument object holds the i128 at its ABI alignment: 16 on NVPTX, 8 in
; the AMDGPU layout opt uses here.
; ACCESS-LABEL: define {{.*}} @__ig_entry(
; ACCESS-NVPTX: call ptr @__ig_prepare_thread(ptr %context, i64 32)
; ACCESS-NVPTX: [[FIELD:%.*]] = getelementptr inbounds i8, ptr {{%.*}}, i64 16
; ACCESS-NVPTX: call ptr @__ig_pre_load(ptr [[FIELD]], i32 0, i64 16, i64 16, i32 7,
; ACCESS-AMDGPU: call ptr @__ig_prepare_thread(ptr %context, i64 24)
; ACCESS-AMDGPU: [[FIELD:%.*]] = getelementptr inbounds i8, ptr {{%.*}}, i64 8
; ACCESS-AMDGPU: call ptr @__ig_pre_load(ptr [[FIELD]], i32 0, i64 16, i64 8, i32 7,

; WIDE-RESULT-LABEL: define {{.*}} @__ig_entry(
; WIDE-RESULT: [[R:%.*]] = call i128 @wide_result(
; WIDE-RESULT: [[LOW:%.*]] = trunc i128 [[R]] to i64
; WIDE-RESULT: [[SHIFTED:%.*]] = lshr i128 [[R]], 64
; WIDE-RESULT: [[HIGH:%.*]] = trunc i128 [[SHIFTED]] to i64
; WIDE-RESULT: call void @__ig_store_result(i64 [[LOW]], i64 [[HIGH]], i32 7)

; WIDE-REPLAY-LABEL: define {{.*}} @__ig_replay_entry(
; WIDE-REPLAY: [[R:%.*]] = call i128 @wide_result(
; WIDE-REPLAY: [[LOW:%.*]] = trunc i128 [[R]] to i64
; WIDE-REPLAY: [[SHIFTED:%.*]] = lshr i128 [[R]], 64
; WIDE-REPLAY: [[HIGH:%.*]] = trunc i128 [[SHIFTED]] to i64
; WIDE-REPLAY: call void @__ig_store_replay_result(ptr {{%.*}}, i64 [[LOW]], i64 [[HIGH]], i32 7)

; A zeroext i64 keeps today's 64-bit value; its high word is that value's sign,
; so -1 prints as -1, as before.
; ZEXT-RESULT-LABEL: define {{.*}} @__ig_entry(
; ZEXT-RESULT: [[R:%.*]] = call {{.*}}i64 @zext_result(
; ZEXT-RESULT: [[HIGH:%.*]] = ashr i64 [[R]], 63
; ZEXT-RESULT: call void @__ig_store_result(i64 [[R]], i64 [[HIGH]], i32 1)

; SEXT-RESULT-LABEL: define {{.*}} @__ig_entry(
; SEXT-RESULT: [[R:%.*]] = call i32 @sext_result(
; SEXT-RESULT: [[LOW:%.*]] = sext i32 [[R]] to i64
; SEXT-RESULT: [[HIGH:%.*]] = ashr i64 [[LOW]], 63
; SEXT-RESULT: call void @__ig_store_result(i64 [[LOW]], i64 [[HIGH]], i32 1)

; HALF-LABEL: define {{.*}} @half_access(
; HALF: call ptr @__ig_pre_load(ptr %p, i32 0, i64 2, i64 2, i32 6, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; HALF: call ptr @__ig_pre_store(ptr %p, i32 0, i64 2, i64 2, i32 6)
; HALF-LABEL: define {{.*}} @__ig_entry(
; HALF: [[FIELD:%.*]] = getelementptr inbounds i8, ptr {{%.*}}, i64 8
; HALF: call ptr @__ig_pre_load(ptr [[FIELD]], i32 0, i64 2, i64 2, i32 6,
; HALF: [[R:%.*]] = call half @half_access(
; HALF: [[BITS:%.*]] = bitcast half [[R]] to i16
; HALF: [[LOW:%.*]] = zext i16 [[BITS]] to i64
; HALF: call void @__ig_store_result(i64 [[LOW]], i64 0, i32 6)

; HALF-REPLAY-LABEL: define {{.*}} @__ig_replay_entry(
; HALF-REPLAY: [[R:%.*]] = call half @half_access(
; HALF-REPLAY: [[BITS:%.*]] = bitcast half [[R]] to i16
; HALF-REPLAY: [[LOW:%.*]] = zext i16 [[BITS]] to i64
; HALF-REPLAY: call void @__ig_store_replay_result(ptr {{%.*}}, i64 [[LOW]], i64 0, i32 6)

; LOAD: warning: InputGen GPU does not support this load of memory that may be input in 'entry'
; LOAD-NOT: @__ig_entry
; STORE: warning: InputGen GPU does not support this store of memory that may be input in 'entry'
; STORE-NOT: @__ig_entry
; ARGUMENT: warning: InputGen GPU objects do not support argument type in 'entry'
; ARGUMENT-NOT: @__ig_entry
; RESULT: warning: InputGen GPU objects do not support the return type of 'entry'
; RESULT-NOT: @__ig_entry
; RMW: warning: InputGen GPU does not support this atomicrmw of memory that may be input in 'entry'
; RMW-NOT: @__ig_entry
; CMPXCHG: warning: InputGen GPU does not support this cmpxchg of memory that may be input in 'entry'
; CMPXCHG-NOT: @__ig_entry

;--- accepted.ll
define i128 @access(ptr %p, i128 %x) {
  %v = load i128, ptr %p, align 16
  %sum = add i128 %v, %x
  store i128 %sum, ptr %p, align 16
  ret i128 %sum
}

define i128 @wide_result(i128 %x) {
  %r = shl i128 %x, 70
  ret i128 %r
}

define zeroext i64 @zext_result() {
  ret i64 -1
}

define i32 @sext_result(i32 %x) {
  %r = sub i32 0, %x
  ret i32 %r
}

define half @half_access(ptr %p, half %x) {
  %v = load half, ptr %p, align 2
  %sum = fadd half %v, %x
  store half %sum, ptr %p, align 2
  ret half %sum
}

;--- i127-load.ll
define i64 @entry(ptr %p) {
  %v = load i127, ptr %p, align 16
  %x = trunc i127 %v to i64
  ret i64 %x
}

;--- i256-load.ll
define i64 @entry(ptr %p) {
  %v = load i256, ptr %p, align 16
  %x = trunc i256 %v to i64
  ret i64 %x
}

;--- i127-argument.ll
define i64 @entry(i127 %v) {
  %x = trunc i127 %v to i64
  ret i64 %x
}

;--- i256-result.ll
define i256 @entry(i64 %v) {
  %x = zext i64 %v to i256
  ret i256 %x
}

;--- i128-xchg.ll
define i128 @entry(ptr %p) {
  %old = atomicrmw xchg ptr %p, i128 1 monotonic, align 16
  ret i128 %old
}

;--- i128-cmpxchg.ll
define i128 @entry(ptr %p) {
  %pair = cmpxchg ptr %p, i128 0, i128 1 monotonic monotonic, align 16
  %old = extractvalue { i128, i1 } %pair, 0
  ret i128 %old
}

;--- i128-atomic-store.ll
define void @entry(ptr %p) {
  store atomic i128 1, ptr %p monotonic, align 16
  ret void
}

;--- half-fadd.ll
define half @entry(ptr %p) {
  %old = atomicrmw fadd ptr %p, half 1.0 monotonic, align 2
  ret half %old
}

;--- half-atomic-load.ll
define half @entry(ptr %p) {
  %v = load atomic half, ptr %p monotonic, align 2
  ret half %v
}

;--- bfloat-load.ll
define float @entry(ptr %p) {
  %v = load bfloat, ptr %p, align 2
  %x = fpext bfloat %v to float
  ret float %x
}

;--- bfloat-argument.ll
define float @entry(bfloat %v) {
  %x = fpext bfloat %v to float
  ret float %x
}
