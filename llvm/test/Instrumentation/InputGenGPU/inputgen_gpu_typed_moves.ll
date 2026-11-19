; A memmove of memory that may be input, with a !tbaa.struct of scalar fields,
; is lowered like a memcpy: one load per field from the source, all before the
; first store to the destination, which is correct for any overlap. Each access
; gets its callback, with its own address space: here the source is global and
; holds a pointer field (kind 4) and an int.
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s

target triple = "nvptx64-nvidia-cuda"

define void @entry(ptr %d, ptr addrspace(1) %s) {
; CHECK-LABEL: define void @entry(
; CHECK-NOT: call void @llvm.memmove
; CHECK: [[S_REAL:%.*]] = addrspacecast ptr addrspace(1) %s to ptr
; CHECK-NEXT: [[S:%.*]] = select i1 {{%.*}}, ptr {{%.*}}, ptr [[S_REAL]]
; CHECK-NEXT: call ptr @__ig_pre_load(ptr [[S]], i32 1, i64 8, i64 8, i32 4,
; CHECK: [[P:%.*]] = load ptr, ptr {{%.*}}, align 8, !tbaa
; CHECK: call ptr @__ig_pre_load(ptr {{%.*}}, i32 1, i64 4, i64 8, i32 1,
; CHECK: [[I:%.*]] = load i32, ptr {{%.*}}, align 8, !tbaa
; CHECK: call ptr @__ig_pre_store(ptr %d, i32 0, i64 8, i64 8, i32 4)
; CHECK: store ptr [[P]], ptr {{%.*}}, align 8, !tbaa
; CHECK: call ptr @__ig_pre_store(ptr {{%.*}}, i32 0, i64 4, i64 8, i32 1)
; CHECK: store i32 [[I]], ptr {{%.*}}, align 8, !tbaa
; CHECK-NOT: call void @llvm.memmove
; CHECK: ret void
  call void @llvm.memmove.p0.p1.i64(ptr align 8 %d, ptr addrspace(1) align 8 %s, i64 16, i1 false), !tbaa.struct !0
  ret void
}

declare void @llvm.memmove.p0.p1.i64(ptr, ptr addrspace(1), i64, i1)

!0 = !{i64 0, i64 8, !1, i64 8, i64 4, !5}
!1 = !{!2, !2, i64 0}
!2 = !{!"any pointer", !3, i64 0}
!3 = !{!"omnipotent char", !4, i64 0}
!4 = !{!"Simple C/C++ TBAA"}
!5 = !{!6, !6, i64 0}
!6 = !{!"int", !3, i64 0}
