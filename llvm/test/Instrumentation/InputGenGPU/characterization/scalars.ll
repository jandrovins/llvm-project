; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i8.ll | FileCheck %s --check-prefix=I8
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i16.ll | FileCheck %s --check-prefix=I16
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i32.ll | FileCheck %s --check-prefix=I32
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/i64.ll | FileCheck %s --check-prefix=I64
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/float.ll | FileCheck %s --check-prefix=FLOAT
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/double.ll | FileCheck %s --check-prefix=DOUBLE
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/void.ll | FileCheck %s --check-prefix=VOID
; I8-LABEL: define ptx_kernel void @__ig_entry(
; I8: call ptr @__ig_pre_load(ptr {{.*}}, i32 0, i64 1, i64 1, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; I8: call void @__ig_store_result(i64 {{.*}}, i32 1)
; I16-LABEL: define ptx_kernel void @__ig_entry(
; I16: call ptr @__ig_pre_load(ptr {{.*}}, i32 0, i64 2, i64 2, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; I16: call void @__ig_store_result(i64 {{.*}}, i32 1)
; I32-LABEL: define ptx_kernel void @__ig_entry(
; I32: call ptr @__ig_pre_load(ptr {{.*}}, i32 0, i64 4, i64 4, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; I32: call void @__ig_store_result(i64 {{.*}}, i32 1)
; I64-LABEL: define ptx_kernel void @__ig_entry(
; I64: call ptr @__ig_pre_load(ptr {{.*}}, i32 0, i64 8, i64 8, i32 1, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; I64: call void @__ig_store_result(i64 {{.*}}, i32 1)
; FLOAT-LABEL: define ptx_kernel void @__ig_entry(
; FLOAT: call ptr @__ig_pre_load(ptr {{.*}}, i32 0, i64 4, i64 4, i32 2, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; FLOAT: bitcast float {{.*}} to i32
; FLOAT: call void @__ig_store_result(i64 {{.*}}, i32 2)
; DOUBLE-LABEL: define ptx_kernel void @__ig_entry(
; DOUBLE: call ptr @__ig_pre_load(ptr {{.*}}, i32 0, i64 8, i64 8, i32 3, i64 -9223372036854775808, i64 9223372036854775807, ptr null, i32 0)
; DOUBLE: bitcast double {{.*}} to i64
; DOUBLE: call void @__ig_store_result(i64 {{.*}}, i32 3)
; VOID-LABEL: define ptx_kernel void @__ig_entry(
; VOID: call void @entry()
; VOID-NOT: @__ig_store_result
;--- i8.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
define i8 @entry(i8 %x) { ret i8 %x }
;--- i16.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
define i16 @entry(i16 %x) { ret i16 %x }
;--- i32.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
define i32 @entry(i32 %x) { ret i32 %x }
;--- i64.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
define i64 @entry(i64 %x) { ret i64 %x }
;--- float.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
define float @entry(float %x) { ret float %x }
;--- double.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
define double @entry(double %x) { ret double %x }
;--- void.ll
target datalayout = "e-p:64:64-i64:64-n32:64"
target triple = "nvptx64-nvidia-cuda"
define void @entry() { ret void }
