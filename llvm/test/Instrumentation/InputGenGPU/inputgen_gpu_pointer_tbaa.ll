; A 64-bit integer load tagged with one of clang's pointer types copies a
; pointer, as InstCombine makes of a small struct copy, so its callback gets the
; pointer kind (4). So does an untagged one whose value is stored under a
; pointer tag, since merging loads drops the load's tag. A load tagged as
; another type keeps the integer kind whatever its users do, and inttoptr alone
; is no evidence: at -O0 nothing is tagged. Other integer loads keep the integer kind (1): a load tagged
; long or omnipotent char (a union), a pointer-tagged load narrower than 64
; bits, and a tag in the struct-path format, whose names are not read.
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s | FileCheck %s

target triple = "nvptx64-nvidia-cuda"

define void @entry(ptr %d, ptr %s) {
; CHECK-LABEL: define void @entry(
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 4,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 4,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 1,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 1,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 4, i64 4, i32 1,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 1,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 1,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 1,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 4,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 1,
; CHECK: call ptr @__ig_pre_load(ptr %s, i32 0, i64 8, i64 8, i32 1,
  %node = load i64, ptr %s, align 8, !tbaa !0
  store i64 %node, ptr %d, align 8, !tbaa !0
  %any = load i64, ptr %s, align 8, !tbaa !10
  %long = load i64, ptr %s, align 8, !tbaa !5
  %union = load i64, ptr %s, align 8, !tbaa !7
  %narrow = load i32, ptr %s, align 4, !tbaa !0
  %path = load i64, ptr %s, align 8, !tbaa !8
  %untagged = load i64, ptr %s, align 8
  %converted = load i64, ptr %s, align 8
  %as.pointer = inttoptr i64 %converted to ptr
  %stored = load i64, ptr %s, align 8
  store i64 %stored, ptr %d, align 8, !tbaa !0
  %stored.long = load i64, ptr %s, align 8
  store i64 %stored.long, ptr %d, align 8, !tbaa !5
  %long.converted = load i64, ptr %s, align 8, !tbaa !5
  %long.pointer = inttoptr i64 %long.converted to ptr
  store i64 %long.converted, ptr %d, align 8, !tbaa !0
  ret void
}

!0 = !{!1, !1, i64 0}
!1 = !{!"p1 _ZTS4Node", !2, i64 0}
!2 = !{!"any pointer", !3, i64 0}
!3 = !{!"omnipotent char", !4, i64 0}
!4 = !{!"Simple C/C++ TBAA"}
!5 = !{!6, !6, i64 0}
!6 = !{!"long", !3, i64 0}
!7 = !{!3, !3, i64 0}
!8 = !{!9, !9, i64 0, i64 8}
!9 = !{!4, i64 8, !"any pointer"}
!10 = !{!2, !2, i64 0}
