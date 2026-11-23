; The generate image gives each thread a private copy of a by-value argument,
; whose struct is an object every thread shares. The copy is made of the
; program's own loads of the argument at constant offsets, in offset order,
; each keeping its metadata (the bool keeps its !range and draws 0 or 1, kind
; 1537), then of the struct's scalar and pointer leaves that no such load
; covers (the array's other elements), through a nested struct and an array.
; A member the program never reads that has no callback, the <4 x i32>, is
; left out of the copy rather than rejected. The entry function gets the copy.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --implicit-check-not=warning:
;
; A member the program reads only through a variable index takes the metadata
; and hint of that load: each bool of an array read as s.flags[i] draws 0 or 1,
; and each element of s.lim[j] < 10 draws around 10. Of two loads at the same
; offset, the one with !range gives the piece its metadata, whichever comes
; first in the use list.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=indexed -S %s 2>&1 | FileCheck %s --check-prefix=INDEXED --implicit-check-not=warning:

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

; INDEXED-LABEL: define ptx_kernel void @__ig_entry(
; INDEXED: %s.copy = alloca %flags, align 4
; INDEXED: getelementptr i8, ptr %s.copy, i64 0
; INDEXED-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 1, i64 4, i32 1537, i64 0, i64 1,
; INDEXED: load i8, ptr %{{[0-9]+}}, align 4, !tbaa !{{[0-9]+}}, !range !{{[0-9]+}}
; INDEXED-COUNT-3: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 1, i64 {{[12]}}, i32 1537, i64 0, i64 1,
; INDEXED: getelementptr i8, ptr %s.copy, i64 4
; INDEXED-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 4, i64 4, i32 513, i64 9, i64 11,
; INDEXED: getelementptr i8, ptr %s.copy, i64 8
; INDEXED-NEXT: call ptr @__ig_pre_load(ptr %{{[0-9]+}}, i32 0, i64 4, i64 4, i32 513, i64 9, i64 11,
; INDEXED: call i32 @indexed(ptr %s.copy, i64 %i, i64 %j)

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

%flags = type { [4 x i8], [2 x i32] }

define i32 @indexed(ptr byval(%flags) align 4 %s, i64 %i, i64 %j) {
  %raw = load i8, ptr %s, align 1
  %b0 = load i8, ptr %s, align 1, !range !0, !tbaa !3
  %fp = getelementptr inbounds [4 x i8], ptr %s, i64 0, i64 %i
  %f = load i8, ptr %fp, align 1, !range !0, !tbaa !3
  %lp = getelementptr inbounds %flags, ptr %s, i64 0, i32 1, i64 %j
  %l = load i32, ptr %lp, align 4
  %small = icmp slt i32 %l, 10
  %fz = zext i8 %f to i32
  %rz = zext i8 %raw to i32
  %bz = zext i8 %b0 to i32
  %sz = zext i1 %small to i32
  %s1 = add i32 %fz, %rz
  %s2 = add i32 %s1, %bz
  %s3 = add i32 %s2, %sz
  ret i32 %s3
}

!0 = !{i8 0, i8 2}
!1 = !{!"omnipotent char", !2, i64 0}
!2 = !{!"Simple C/C++ TBAA"}
!3 = !{!4, !4, i64 0}
!4 = !{!"_Bool", !1, i64 0}
