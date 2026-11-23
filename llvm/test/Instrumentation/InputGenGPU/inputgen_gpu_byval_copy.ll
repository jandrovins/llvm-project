; The generate image gives each thread a private copy of a by-value argument,
; whose struct is an object every thread shares. The copy is made of the
; program's own loads of the argument at constant offsets, in offset order,
; each keeping its metadata (the bool keeps its !range and draws 0 or 1, kind
; 1537), then of the struct's scalar and pointer leaves that no such load
; covers (the array's other elements), through a nested struct and an array.
; A member the program never reads that has no callback, the <4 x i32>, is
; left out of the copy rather than rejected. The entry function gets the copy.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:

; CHECK-LABEL: define ptx_kernel void @__ig_entry(
; CHECK: %s.copy = alloca %struct, align 16
; CHECK: getelementptr i8, ptr %s.copy, i64 0
; CHECK-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 1, i64 16, i32 1537, i64 0, i64 1,
; CHECK: load i8, ptr %{{[0-9]+}}, align 16, !tbaa !{{[0-9]+}}, !range !{{[0-9]+}}
; CHECK: getelementptr i8, ptr %s.copy, i64 8
; CHECK-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 4, i64 8, i32 1,
; CHECK: getelementptr i8, ptr %s.copy, i64 16
; CHECK-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 8, i64 16, i32 4,
; CHECK: store ptr %{{[0-9]+}}, ptr %{{[0-9]+}}, align 16
; CHECK: getelementptr i8, ptr %s.copy, i64 28
; CHECK-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 4, i64 4, i32 1,
; CHECK: getelementptr i8, ptr %s.copy, i64 24
; CHECK-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 4, i64 8, i32 1,
; CHECK: getelementptr i8, ptr %s.copy, i64 32
; CHECK-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 4, i64 16, i32 1,
; CHECK-NOT: getelementptr i8, ptr %s.copy
; CHECK: call i32 @entry(ptr %s.copy)

%inner = type { i32, ptr }
%struct = type { i8, %inner, [3 x i32], <4 x i32> }

define i32 @entry(ptr byval(%struct) align 16 %s) {
  %flag = load i8, ptr %s, align 1, !range !0, !tbaa !3
  %pp = getelementptr inbounds i8, ptr %s, i64 16
  %p = load ptr, ptr %pp, align 8
  store i32 7, ptr %p, align 4
  %ap = getelementptr inbounds i8, ptr %s, i64 28
  %a = load i32, ptr %ap, align 4
  %ip = getelementptr inbounds i8, ptr %s, i64 8
  store i32 3, ptr %ip, align 8
  %i = load i32, ptr %ip, align 8
  %f = zext i8 %flag to i32
  %s1 = add i32 %f, %a
  %s2 = add i32 %s1, %i
  ret i32 %s2
}

!0 = !{i8 0, i8 2}
!1 = !{!"omnipotent char", !2, i64 0}
!2 = !{!"Simple C/C++ TBAA"}
!3 = !{!4, !4, i64 0}
!4 = !{!"_Bool", !1, i64 0}
