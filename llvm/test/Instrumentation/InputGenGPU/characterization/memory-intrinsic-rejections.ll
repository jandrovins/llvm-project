; Lifetime exceptions must not admit intrinsics that read or write memory
; unchecked. A memset of memory that may be input is checked by
; __ig_pre_memset before it runs; a memcpy of it without the type of each field
; is rejected.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/memset.ll 2>&1 | FileCheck %s --check-prefix=MEMSET
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/memcpy.ll 2>&1 | FileCheck %s --check-prefix=MEMCPY
; MEMSET-NOT: warning:
; MEMSET: [[CHECKED:%.*]] = call ptr @__ig_pre_memset(ptr %p, i32 0, i64 8, i64 {{[0-9]+}})
; MEMSET: call void @llvm.memset.p0.i64(ptr [[CHECKED]], i8 0, i64 8, i1 false)
; MEMSET: @__ig_entry
; MEMCPY: warning: InputGen GPU cannot copy memory that may be input without the type of each field (a memcpy with !tbaa.struct of scalar fields, from -O1 and above) in 'entry'
; MEMCPY-NOT: @__ig_entry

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
