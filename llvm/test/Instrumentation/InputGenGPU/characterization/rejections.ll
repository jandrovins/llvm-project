; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/missing.ll 2>&1 | FileCheck %s --check-prefix=MISSING
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/external.ll 2>&1 | FileCheck %s --check-prefix=EXTERNAL
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/indirect.ll 2>&1 | FileCheck %s --check-prefix=INDIRECT
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/address-space.ll 2>&1 | FileCheck %s --check-prefix=ADDRESS-SPACE
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/aggregate.ll 2>&1 | FileCheck %s --check-prefix=AGGREGATE
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/return.ll 2>&1 | FileCheck %s --check-prefix=RETURN
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/target.ll 2>&1 | FileCheck %s --check-prefix=TARGET
; MISSING: warning: {{.*}}was not found or is only a declaration
; MISSING-NOT: @__ig_entry
; EXTERNAL: warning: {{.*}}does not support calling 'outside', which it cannot instrument
; EXTERNAL-NOT: @__ig_entry
; INDIRECT: warning: {{.*}}does not support calling a function pointer that may come from input
; INDIRECT-NOT: @__ig_entry
; ADDRESS-SPACE: warning: {{.*}}require generic or global pointer arguments
; ADDRESS-SPACE-NOT: @__ig_entry
; AGGREGATE: warning: {{.*}}do not support argument type
; AGGREGATE-NOT: @__ig_entry
; RETURN: warning: {{.*}}do not support the return type
; RETURN-NOT: @__ig_entry
; TARGET: warning: {{.*}}require AMDGPU or NVPTX
; TARGET-NOT: @__ig_entry
;--- missing.ll
target triple = "nvptx64-nvidia-cuda"

;--- external.ll
target triple = "nvptx64-nvidia-cuda"
declare void @outside(ptr)
define void @entry(ptr %p) { call void @outside(ptr %p)
 ret void }
;--- indirect.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %p, ptr %fn) { call void %fn(ptr %p)
 ret void }
;--- address-space.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr addrspace(4) %p) { ret void }
;--- aggregate.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry({i32,i32} %x) { ret void }
;--- return.ll
target triple = "nvptx64-nvidia-cuda"
define ptr @entry() { ret ptr null }
;--- target.ll
target triple = "x86_64-unknown-linux-gnu"
define void @entry() { ret void }
