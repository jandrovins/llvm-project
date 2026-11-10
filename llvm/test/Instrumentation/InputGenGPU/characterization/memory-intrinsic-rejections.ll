; Lifetime exceptions must not admit intrinsics that read or write memory.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/memset.ll 2>&1 | FileCheck %s
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/memcpy.ll 2>&1 | FileCheck %s
; CHECK: warning: InputGen GPU does not support passing pointer arguments to indirect or external calls in 'entry'
; CHECK-NOT: @__ig_entry

;--- memset.ll
target triple = "nvptx64-nvidia-cuda"
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
define void @entry(ptr %p) {
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 8, i1 false)
  ret void
}

;--- memcpy.ll
target triple = "nvptx64-nvidia-cuda"
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
define void @entry(ptr %p, ptr %q) {
  call void @llvm.memcpy.p0.p0.i64(ptr %p, ptr %q, i64 8, i1 false)
  ret void
}
