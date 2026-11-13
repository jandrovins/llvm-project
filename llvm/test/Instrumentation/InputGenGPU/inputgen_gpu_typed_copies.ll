; A memcpy of memory that may be input, with a !tbaa.struct of scalar fields,
; becomes one load per field from the source, then one store per field to the
; destination, each with the field's type, alignment and tag, and each with its
; callback: a pointer field is loaded with the pointer kind (4). Padding is not
; copied. A copy of length 0 is left alone.
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s

target triple = "nvptx64-nvidia-cuda"

define void @entry(ptr %d, ptr %s) {
; CHECK-LABEL: define void @entry(
; CHECK-NOT: call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 32
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 4,
; CHECK: load ptr, ptr {{%.*}}, align 8, !tbaa [[POINTER:![0-9]+]]
; CHECK: [[INT:%.*]] = getelementptr inbounds i8, ptr %s, i64 8
; CHECK: call ptr @__ig_pre_load(ptr [[INT]], i32 0, i64 4, i64 8, i32 1,
; CHECK: load i32, ptr {{%.*}}, align 8, !tbaa [[INTTAG:![0-9]+]]
; CHECK: call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 2,
; CHECK: load float, ptr {{%.*}}, align 4
; CHECK: call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 8, i64 8, i32 3,
; CHECK: load double, ptr {{%.*}}, align 8
; CHECK: call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 1, i64 8, i32 1,
; CHECK: load i8, ptr {{%.*}}, align 8
; CHECK: call ptr @__ig_pre_load(ptr {{%.*}}, i32 0, i64 2, i64 2, i32 1,
; CHECK: load i16, ptr {{%.*}}, align 2
; CHECK: call ptr @__ig_pre_store(ptr %d, i32 0, i64 8, i64 8, i32 4)
; CHECK: store ptr {{%.*}}, ptr {{%.*}}, align 8, !tbaa [[POINTER]]
; CHECK: call ptr @__ig_pre_store(ptr {{%.*}}, i32 0, i64 4, i64 8, i32 1)
; CHECK: call ptr @__ig_pre_store(ptr {{%.*}}, i32 0, i64 4, i64 4, i32 2)
; CHECK: call ptr @__ig_pre_store(ptr {{%.*}}, i32 0, i64 8, i64 8, i32 3)
; CHECK: call ptr @__ig_pre_store(ptr {{%.*}}, i32 0, i64 1, i64 8, i32 1)
; CHECK: [[SHORT:%.*]] = getelementptr inbounds i8, ptr %d, i64 26
; CHECK: call ptr @__ig_pre_store(ptr [[SHORT]], i32 0, i64 2, i64 2, i32 1)
; CHECK-NOT: call ptr @__ig_pre_
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 0, i1 false)
; CHECK: ret void
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %d, ptr align 8 %s, i64 32, i1 false), !tbaa.struct !0
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 0, i1 false), !tbaa.struct !0
  ret void
}

; Fields: a pointer at 0, int at 8, float at 12, double at 16, char at 24,
; short at 26; 25 and 28 to 32 are padding.
!0 = !{i64 0, i64 8, !1, i64 8, i64 4, !6, i64 12, i64 4, !8, i64 16, i64 8, !10, i64 24, i64 1, !12, i64 26, i64 2, !13}
!1 = !{!2, !2, i64 0}
!2 = !{!"p1 _ZTS4Node", !3, i64 0}
!3 = !{!"any pointer", !4, i64 0}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C/C++ TBAA"}
!6 = !{!7, !7, i64 0}
!7 = !{!"int", !4, i64 0}
!8 = !{!9, !9, i64 0}
!9 = !{!"float", !4, i64 0}
!10 = !{!11, !11, i64 0}
!11 = !{!"double", !4, i64 0}
!12 = !{!4, !4, i64 0}
!13 = !{!14, !14, i64 0}
!14 = !{!"short", !4, i64 0}
; CHECK-DAG: [[POINTER]] = !{![[P1:[0-9]+]], ![[P1]], i64 0}
; CHECK-DAG: [[INTTAG]] = !{![[I:[0-9]+]], ![[I]], i64 0}
