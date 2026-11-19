; A memset of generic memory gets __ig_pre_memset with its length as i64 and
; its alignment, then the error check, then the memset through the address the
; callback returns, claiming at most 16 bytes of alignment; a memset of another
; address space is used directly. A length wider than 64 bits, memset.pattern and element-wise atomic
; copies are rejected.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/accepted.ll 2>&1 | FileCheck %s
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/wide.ll 2>&1 | FileCheck %s --check-prefix=WIDE
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/pattern.ll 2>&1 | FileCheck %s --check-prefix=CALL
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/atomic.ll 2>&1 | FileCheck %s --check-prefix=CALL
; CHECK-NOT: warning:
; CHECK-LABEL: define void @entry(
; CHECK: [[P:%.*]] = call ptr @__ig_pre_memset(ptr %p, i32 0, i64 %n, i64 1)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: call void @llvm.memset.p0.i64(ptr [[P]], i8 1, i64 %n, i1 false)
; CHECK: [[N32:%.*]] = zext i32 %m to i64
; CHECK-NEXT: [[Q:%.*]] = call ptr @__ig_pre_memset(ptr %q, i32 0, i64 [[N32]], i64 1)
; CHECK: call void @llvm.memset.p0.i32(ptr [[Q]], i8 0, i32 %m, i1 true)
; CHECK: [[P4:%.*]] = call ptr @__ig_pre_memset(ptr %p, i32 0, i64 4, i64 1)
; CHECK: call void @llvm.memset.inline.p0.i64(ptr [[P4]], i8 0, i64 4, i1 false)
; CHECK: [[L:%.*]] = call ptr @__ig_pre_memset(ptr %local, i32 0, i64 8, i64 1)
; CHECK: call void @llvm.memset.p0.i64(ptr [[L]], i8 0, i64 8, i1 false)
; CHECK: [[A:%.*]] = call ptr @__ig_pre_memset(ptr %p, i32 0, i64 64, i64 32)
; CHECK: call void @llvm.memset.p0.i64(ptr align 16 [[A]], i8 0, i64 64, i1 false)
; CHECK-NOT: call ptr @__ig_pre_memset
; CHECK: call void @llvm.memset.p3.i64(ptr addrspace(3) @shared, i8 0, i64 8, i1 false)
; CHECK: define {{.*}} @__ig_entry
; WIDE: warning: InputGen GPU does not support a memset length wider than 64 bits in 'entry'
; WIDE-NOT: @__ig_entry
; CALL: warning: InputGen GPU does not support passing a pointer that may be input to the intrinsic '{{.*}}' in 'entry'
; CALL-NOT: @__ig_entry

;--- accepted.ll
target triple = "nvptx64-nvidia-cuda"
@shared = addrspace(3) global [8 x i8] poison
define void @entry(ptr %p, ptr %q, i64 %n, i32 %m) {
  %local = alloca [8 x i8], align 8
  call void @llvm.memset.p0.i64(ptr %p, i8 1, i64 %n, i1 false)
  call void @llvm.memset.p0.i32(ptr %q, i8 0, i32 %m, i1 true)
  call void @llvm.memset.inline.p0.i64(ptr %p, i8 0, i64 4, i1 false)
  call void @llvm.memset.p0.i64(ptr %local, i8 0, i64 8, i1 false)
  call void @llvm.memset.p0.i64(ptr align 32 %p, i8 0, i64 64, i1 false)
  call void @llvm.memset.p3.i64(ptr addrspace(3) @shared, i8 0, i64 8, i1 false)
  ret void
}

;--- wide.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %p) {
  call void @llvm.memset.p0.i128(ptr %p, i8 0, i128 18446744073709551616, i1 false)
  ret void
}

;--- pattern.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %p) {
  call void @llvm.experimental.memset.pattern.p0.i32.i64(ptr %p, i32 7, i64 2, i1 false)
  ret void
}

;--- atomic.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %p, ptr %q) {
  call void @llvm.memcpy.element.unordered.atomic.p0.p0.i64(ptr align 4 %p, ptr align 4 %q, i64 8, i32 4)
  ret void
}
