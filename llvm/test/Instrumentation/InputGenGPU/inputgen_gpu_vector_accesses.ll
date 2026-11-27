; A plain load or store of a fixed vector of memory that may be input, whose
; whole-byte elements the callbacks support, aligned at most 16 and with only
; metadata every element keeps, is split by the generate image into one access
; per element at byte I times the element's store size, each with its scalar or
; pointer callback. The replay image keeps the program's vector access. Vector
; accesses of locals stay whole and get no callback, also through a helper whose
; returned attribute the generate image drops. Everything else stays rejected
; in both images.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/types.ll 2>&1 | FileCheck %s --check-prefix=TYPES
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/types.ll 2>&1 | FileCheck %s --check-prefix=TYPES
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/pointers.ll 2>&1 | FileCheck %s --check-prefix=POINTERS
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/pointers.ll 2>&1 | FileCheck %s --check-prefix=POINTERS
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/store.ll 2>&1 | FileCheck %s --check-prefix=STORE
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/local.ll 2>&1 | FileCheck %s --check-prefix=LOCAL
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/types.ll 2>&1 | FileCheck %s --check-prefix=REPLAY
;
; Rejected in both images, on both targets.
; DEFINE: %{reject} = opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/atomic.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/atomic.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/atomic.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/atomic.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/volatile.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/volatile.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/volatile.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/volatile.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/bits.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/bits.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/bits.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/bits.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/bfloat.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/bfloat.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/bfloat.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/bfloat.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/align32.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/align32.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/align32.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/align32.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/range.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/range.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/range.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/range.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/range-wrapped.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/range-wrapped.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/range-wrapped.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/range-wrapped.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/nofpclass.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/nofpclass.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/nofpclass.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/nofpclass.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=generate %t/i128-range.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=nvptx64-nvidia-cuda -inputgen-gpu-image=replay %t/i128-range.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=generate %t/i128-range.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: %{reject} -mtriple=amdgcn-amd-amdhsa -inputgen-gpu-image=replay %t/i128-range.ll 2>&1 | FileCheck %s --check-prefix=REJECTED
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/align32.ll 2>&1 | FileCheck %s --check-prefix=ALIGN32
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/scalable.ll 2>&1 | FileCheck %s --check-prefix=REJECTED

; TYPES-NOT: warning:
; TYPES-LABEL: define void @entry(
; <2 x i32>: two i32 loads at 0 and 4, the !tbaa and !noundef kept per element.
; TYPES: [[I0:%.*]] = load i32, ptr %{{.*}}, align 8, !tbaa [[TAG:![0-9]+]], !noundef
; TYPES: getelementptr i8, ptr %p, i64 4
; TYPES: load i32, ptr %{{.*}}, align 4, !tbaa [[TAG]], !noundef
; <4 x float> aligned 16: offsets 4, 8, 12 with alignments 4, 8, 4.
; TYPES: getelementptr i8, ptr %f, i64 4
; TYPES: load float, ptr %{{.*}}, align 4
; TYPES: getelementptr i8, ptr %f, i64 8
; TYPES: load float, ptr %{{.*}}, align 8
; TYPES: getelementptr i8, ptr %f, i64 12
; TYPES: load float, ptr %{{.*}}, align 4
; <2 x double>, <3 x float> (three elements, not four), <2 x half>, <2 x i128>.
; TYPES: getelementptr i8, ptr %d, i64 8
; TYPES: load double, ptr
; TYPES: getelementptr i8, ptr %t, i64 8
; TYPES: load float, ptr
; TYPES-NOT: getelementptr i8, ptr %t, i64 12
; TYPES: getelementptr i8, ptr %h, i64 2
; TYPES: load half, ptr
; TYPES: getelementptr i8, ptr %w, i64 16
; TYPES: load i128, ptr
; TYPES-NOT: load <
; TYPES: define {{.*}}void @__ig_entry(

; Pointer elements are pointer loads, generic and global, and an element
; reached through a pointer loaded from input is an ordinary checked access.
; POINTERS-NOT: warning:
; POINTERS-LABEL: define i64 @entry(
; POINTERS: load ptr, ptr
; POINTERS: getelementptr i8, ptr %p, i64 8
; POINTERS: load ptr, ptr
; POINTERS: load ptr addrspace(1), ptr
; POINTERS: load ptr addrspace(1), ptr
; POINTERS: load i64, ptr
; POINTERS: load i64, ptr
; POINTERS-NOT: load <
; POINTERS: define {{.*}}void @__ig_entry(

; A store takes each element, a constant one too, in order.
; STORE-NOT: warning:
; STORE-LABEL: define void @entry(
; STORE: store i32 9, ptr %{{.*}}, align 4
; STORE: getelementptr i8, ptr %p, i64 4
; STORE: store i32 11, ptr %{{.*}}, align 4
; STORE: extractelement <2 x float> %v, i64 0
; STORE: extractelement <2 x float> %v, i64 1
; STORE-NOT: store <
; STORE: define {{.*}}void @__ig_entry(

; A local's vector accesses stay whole and get no callback, also when its
; address comes back from a helper through `returned`.
; LOCAL-NOT: warning:
; LOCAL-LABEL: define i32 @entry(
; LOCAL: store <2 x i32> <i32 1, i32 2>, ptr %back, align 8
; LOCAL-NEXT: %v = load <2 x i32>, ptr %back, align 8
; LOCAL: define {{.*}}void @__ig_entry(

; REPLAY-NOT: warning:
; REPLAY-LABEL: define void @entry(
; REPLAY: load <2 x i32>, ptr %p, align 8, !tbaa
; REPLAY: load <4 x float>, ptr %f, align 16
; REPLAY: define {{.*}}void @__ig_replay_entry(

; REJECTED: warning: InputGen GPU does not support this {{load|store}} of {{memory that may be input|a vector aligned to 32 bytes, more than objects are,}} in 'entry'
; REJECTED-NOT: @__ig_entry
; REJECTED-NOT: @__ig_replay_entry
; ALIGN32: warning: InputGen GPU does not support this load of a vector aligned to 32 bytes, more than objects are, in 'entry'

;--- types.ll
define void @entry(ptr %p, ptr %f, ptr %d, ptr %t, ptr %h, ptr %w, ptr %out) {
  %a = load <2 x i32>, ptr %p, align 8, !tbaa !0, !noundef !4
  %b = load <4 x float>, ptr %f, align 16
  %c = load <2 x double>, ptr %d, align 16
  %e = load <3 x float>, ptr %t, align 4
  %g = load <2 x half>, ptr %h, align 4
  %i = load <2 x i128>, ptr %w, align 16
  %x0 = extractelement <2 x i32> %a, i32 1
  %x1 = extractelement <4 x float> %b, i32 3
  %x2 = extractelement <2 x double> %c, i32 1
  %x3 = extractelement <3 x float> %e, i32 2
  %x4 = extractelement <2 x half> %g, i32 1
  %x5 = extractelement <2 x i128> %i, i32 1
  %y1 = fptosi float %x1 to i32
  %y2 = fptosi double %x2 to i32
  %y3 = fptosi float %x3 to i32
  %y4 = fptosi half %x4 to i32
  %y5 = trunc i128 %x5 to i32
  %s0 = add i32 %x0, %y1
  %s1 = add i32 %s0, %y2
  %s2 = add i32 %s1, %y3
  %s3 = add i32 %s2, %y4
  %s4 = add i32 %s3, %y5
  store i32 %s4, ptr %out, align 4
  ret void
}
!0 = !{!1, !1, i64 0}
!1 = !{!"int", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C/C++ TBAA"}
!4 = !{}

;--- pointers.ll
define i64 @entry(ptr %p, ptr addrspace(1) %q) {
  %v = load <2 x ptr>, ptr %p, align 16
  %g = load <2 x ptr addrspace(1)>, ptr addrspace(1) %q, align 16
  %first = extractelement <2 x ptr> %v, i32 1
  %w = load <2 x i64>, ptr %first, align 16
  %x = extractelement <2 x i64> %w, i32 0
  %gp = extractelement <2 x ptr addrspace(1)> %g, i32 0
  %gi = ptrtoint ptr addrspace(1) %gp to i64
  %r = add i64 %x, %gi
  ret i64 %r
}

;--- store.ll
define void @entry(ptr %p, ptr %q, float %a, float %b) {
  %v0 = insertelement <2 x float> poison, float %a, i32 0
  %v = insertelement <2 x float> %v0, float %b, i32 1
  store <2 x i32> <i32 9, i32 11>, ptr %p, align 4
  store <2 x float> %v, ptr %q, align 8
  ret void
}

;--- local.ll
define internal ptr @same(ptr returned %p) noinline {
  ret ptr %p
}
define i32 @entry() {
  %slot = alloca <2 x i32>, align 8, addrspace(5)
  %generic = addrspacecast ptr addrspace(5) %slot to ptr
  %back = call ptr @same(ptr returned %generic)
  store <2 x i32> <i32 1, i32 2>, ptr %back, align 8
  %v = load <2 x i32>, ptr %back, align 8
  %x = extractelement <2 x i32> %v, i32 1
  ret i32 %x
}

;--- atomic.ll
define void @entry(ptr %p) {
  store atomic <2 x i32> zeroinitializer, ptr %p monotonic, align 8
  ret void
}

;--- volatile.ll
define i32 @entry(ptr %p) {
  %v = load volatile <2 x i32>, ptr %p, align 8
  %x = extractelement <2 x i32> %v, i32 0
  ret i32 %x
}

;--- bits.ll
define i1 @entry(ptr %p) {
  %v = load <8 x i1>, ptr %p, align 1
  %x = extractelement <8 x i1> %v, i32 3
  ret i1 %x
}

;--- bfloat.ll
define i1 @entry(ptr %p) {
  %v = load <2 x bfloat>, ptr %p, align 4
  %x = extractelement <2 x bfloat> %v, i32 1
  %r = fcmp une bfloat %x, 0.0
  ret i1 %r
}

;--- align32.ll
define i32 @entry(ptr %p) {
  %v = load <8 x i32>, ptr %p, align 32
  %x = extractelement <8 x i32> %v, i32 0
  ret i32 %x
}

;--- range.ll
define i8 @entry(ptr %p) {
  %v = load <2 x i8>, ptr %p, align 2, !range !0, !noundef !1
  %x = extractelement <2 x i8> %v, i32 0
  ret i8 %x
}
!0 = !{i8 100, i8 -56}
!1 = !{}

;--- range-wrapped.ll
define i8 @entry(ptr %p) {
  %v = load <2 x i8>, ptr %p, align 2, !range !0, !noundef !1
  %x = extractelement <2 x i8> %v, i32 0
  ret i8 %x
}
!0 = !{i8 2, i8 1}
!1 = !{}

;--- i128-range.ll
define i128 @entry(ptr %p) {
  %v = load <2 x i128>, ptr %p, align 16, !range !0, !noundef !1
  %x = extractelement <2 x i128> %v, i32 0
  ret i128 %x
}
!0 = !{i128 0, i128 1}
!1 = !{}

;--- nofpclass.ll
define float @entry(ptr %p) {
  %v = load <2 x float>, ptr %p, align 8, !nofpclass !0
  %x = extractelement <2 x float> %v, i32 0
  ret float %x
}
!0 = !{i32 96}

;--- scalable.ll
define i32 @entry(ptr %p) {
  %v = load <vscale x 2 x i32>, ptr %p, align 8
  %x = extractelement <vscale x 2 x i32> %v, i32 0
  ret i32 %x
}
