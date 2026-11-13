; A copy of memory that may be input needs the type of each field, from a
; !tbaa.struct of supported scalar fields wholly inside the copy, else the pass
; rejects the program: a copy without one, volatile, of variable length, a union
; or array region (omnipotent char wider than a byte), _Float16, a type of an
; unexpected size, a field outside the copy or overlapping the one before, a
; null tag, a tag in the struct-path format, an unknown type even of size 0, a
; !tbaa.struct with no field, and every memmove. A copy between
; locals, or in another address space, is used directly.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/untyped.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/volatile.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/variable.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/union.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/float16.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/size.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/outside.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/overlap.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/null.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/path.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/move.ll 2>&1 | FileCheck %s --check-prefix=MOVE
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/unknown.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/empty.ll 2>&1 | FileCheck %s --check-prefix=COPY
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/direct.ll 2>&1 | FileCheck %s --check-prefix=DIRECT
; COPY: warning: InputGen GPU cannot copy memory that may be input without the type of each field (a memcpy with !tbaa.struct of scalar fields, from -O1 and above) in 'entry'
; COPY-NOT: @__ig_entry
; MOVE: warning: InputGen GPU cannot move memory that may be input without the type of each field (a memcpy with !tbaa.struct of scalar fields, from -O1 and above) in 'entry'
; MOVE-NOT: @__ig_entry
; DIRECT-NOT: warning:
; DIRECT: call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %b, i64 8, i1 false)
; DIRECT: call void @llvm.memmove.p3.p3.i64(ptr addrspace(3) @shared, ptr addrspace(3) %t, i64 4, i1 false)
; DIRECT: @__ig_entry

;--- untyped.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false)
  ret void
}

;--- volatile.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 4, i1 true), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 4, !6}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- variable.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 %n, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 4, !6}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- union.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 8, !7}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- float16.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 2, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 2, !9}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- size.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 8, !6}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- outside.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 64, i64 4, !6}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- overlap.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 4, !6, i64 2, i64 4, !6}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- null.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 4, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 4, null}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- path.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 4, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 4, !10}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- move.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s, i64 %n) {
  call void @llvm.memmove.p0.p0.i64(ptr %d, ptr %s, i64 4, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 4, !6}
!4 = !{!"Simple C/C++ TBAA"}
!3 = !{!"omnipotent char", !4, i64 0}
!5 = !{!"int", !3, i64 0}
!6 = !{!5, !5, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!"_Float16", !3, i64 0}
!9 = !{!8, !8, i64 0}
!10 = !{!11, !11, i64 0, i64 4}
!11 = !{!4, i64 4, !"int"}

;--- direct.ll
target triple = "nvptx64-nvidia-cuda"
@shared = addrspace(3) global [8 x i8] poison
define void @entry(ptr %p) {
  %a = alloca [8 x i8], align 8
  %b = alloca [8 x i8], align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %b, i64 8, i1 false)
  %t = getelementptr i8, ptr addrspace(3) @shared, i64 4
  call void @llvm.memmove.p3.p3.i64(ptr addrspace(3) @shared, ptr addrspace(3) %t, i64 4, i1 false)
  ret void
}

;--- unknown.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{i64 0, i64 0, !1}
!1 = !{!2, !2, i64 0}
!2 = !{!"unrecognized", !3, i64 0}
!3 = !{!"omnipotent char", !4, i64 0}
!4 = !{!"Simple C/C++ TBAA"}

;--- empty.ll
target triple = "nvptx64-nvidia-cuda"
define void @entry(ptr %d, ptr %s) {
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 8, i1 false), !tbaa.struct !0
  ret void
}
!0 = !{}
