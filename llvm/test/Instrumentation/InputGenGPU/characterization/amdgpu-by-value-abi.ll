; Native replay preserves the two AMDGPU argument forms and the program's
; calls to them. Selecting the scalar caller exercises an accepted replay
; image today. Selecting either callee directly checks the same native IR
; while allowing its admission to change.
; REQUIRES: amdgpu-registered-target
; DEFINE: %{replay} = opt -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -S %s
; RUN: %{replay} -inputgen-gpu-entry-function=call_both 2>&1 | FileCheck %s --check-prefixes=ABI,WRAPPER --implicit-check-not=warning:
; RUN: %{replay} -inputgen-gpu-entry-function=array_arg | FileCheck %s --check-prefix=ABI
; RUN: %{replay} -inputgen-gpu-entry-function=private_byref_arg | FileCheck %s --check-prefix=ABI
; RUN: %{replay} -inputgen-gpu-entry-function=private_pointer_arg 2>&1 | FileCheck %s --check-prefix=PRIVATE --implicit-check-not=@__ig_replay_entry

target datalayout = "e-p:64:64-p5:32:32-i64:64-n32:64-A5-G1"
target triple = "amdgcn-amd-amdhsa"

%struct.Large = type { [64 x i64] }

define i64 @array_arg([4 x i8] %bytes) {
; ABI-LABEL: define i64 @array_arg([4 x i8] %bytes) {
; ABI-NEXT: %byte = extractvalue [4 x i8] %bytes, 3
; ABI-NEXT: %value = zext i8 %byte to i64
; ABI-NEXT: ret i64 %value
  %byte = extractvalue [4 x i8] %bytes, 3
  %value = zext i8 %byte to i64
  ret i64 %value
}

define i64 @private_byref_arg(ptr addrspace(5) byref(%struct.Large) align 8 %object) {
; ABI-LABEL: define i64 @private_byref_arg(ptr addrspace(5) byref(%struct.Large) align 8 %object) {
; ABI-NEXT: %tail = getelementptr inbounds %struct.Large, ptr addrspace(5) %object, i32 0, i32 0, i32 63
; ABI-NEXT: %value = load i64, ptr addrspace(5) %tail, align 8
; ABI-NEXT: ret i64 %value
  %tail = getelementptr inbounds %struct.Large, ptr addrspace(5) %object, i32 0, i32 0, i32 63
  %value = load i64, ptr addrspace(5) %tail, align 8
  ret i64 %value
}

define i64 @call_both(i8 %byte, i64 %word) {
; WRAPPER-LABEL: define i64 @call_both(
; WRAPPER: %small = call i64 @array_arg([4 x i8] %array)
; WRAPPER-NEXT: %large = call i64 @private_byref_arg(ptr addrspace(5) byref(%struct.Large) align 8 %copy)
; WRAPPER: define amdgpu_kernel void @__ig_replay_entry(
  %array = insertvalue [4 x i8] zeroinitializer, i8 %byte, 3
  %copy = alloca %struct.Large, align 8, addrspace(5)
  %tail = getelementptr inbounds %struct.Large, ptr addrspace(5) %copy, i32 0, i32 0, i32 63
  store i64 %word, ptr addrspace(5) %tail, align 8
  %small = call i64 @array_arg([4 x i8] %array)
  %large = call i64 @private_byref_arg(ptr addrspace(5) byref(%struct.Large) align 8 %copy)
  %result = add i64 %small, %large
  ret i64 %result
}

; A private pointer without byref is still outside the entry ABI.
; PRIVATE: warning: InputGen GPU objects require generic or global pointer arguments in 'private_pointer_arg'
define void @private_pointer_arg(ptr addrspace(5) %object) {
  ret void
}
