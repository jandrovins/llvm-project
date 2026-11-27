; Structs an AMDGPU entry function receives by value, as clang passes them: a
; `ptr addrspace(5) byref(T)` (read in place at -O2, copied whole into a local
; at -O0) or flattened into argument values the function stores back into a
; private local of the struct's type. The generate image calls a lowered copy
; of the function that takes the struct as a by-value object (kind 8, a slot per
; thread), read through the program's own loads; the replay image calls the
; program's function with the arguments rebuilt from the recorded object. What
; the lowering cannot move, or replay could not rebuild, is rejected in both
; images, and ordinary scalar spills are left alone.
; REQUIRES: amdgpu-registered-target
; RUN: split-file %s %t
; DEFINE: %{generate} = opt -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -S
; DEFINE: %{replay} = opt -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -S
;
; RUN: %{generate} -inputgen-gpu-entry-function=hints %t/flattened-o0.ll 2>&1 | FileCheck %s --check-prefix=FLAT-GEN
; RUN: %{replay} -inputgen-gpu-entry-function=hints %t/flattened-o0.ll 2>&1 | FileCheck %s --check-prefix=FLAT-REPLAY
; RUN: %{generate} -inputgen-gpu-entry-function=share %t/sparse-o2.ll 2>&1 | FileCheck %s --check-prefix=SPARSE-GEN
; RUN: %{replay} -inputgen-gpu-entry-function=share %t/sparse-o2.ll 2>&1 | FileCheck %s --check-prefix=SPARSE-REPLAY
; RUN: %{generate} -inputgen-gpu-entry-function=big %t/byref-o0.ll 2>&1 | FileCheck %s --check-prefix=BYREF-O0
; RUN: %{generate} -inputgen-gpu-entry-function=big %t/byref-o2.ll 2>&1 | FileCheck %s --check-prefix=BYREF-O2
; RUN: %{replay} -inputgen-gpu-entry-function=big %t/byref-o2.ll 2>&1 | FileCheck %s --check-prefix=BYREF-REPLAY
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/wrap.ll 2>&1 | FileCheck %s --check-prefix=WRAP
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/input-global.ll 2>&1 | FileCheck %s --check-prefix=GLOBAL
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/input-global.ll 2>&1 | FileCheck %s --check-prefix=GLOBAL
;
; Scalars stored into locals stay scalar arguments, in object 0.
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/scalar-spill.ll 2>&1 | FileCheck %s --check-prefix=SCALAR
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/two-scalars.ll 2>&1 | FileCheck %s --check-prefix=TWO-SCALARS
;
; Rejected in both images, the module left as it was.
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/stored-pointer.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/stored-pointer.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/ptrtoint.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/ptrtoint.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/select.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/select.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/private-call.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/private-call.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/musttail.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/musttail.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/hole.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/hole.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,BYVALUE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/bits.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,ARGTYPE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/bits.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,ARGTYPE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/volatile-init.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,ARGTYPE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/volatile-init.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,ARGTYPE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/range-arg.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,ARGTYPE
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/range-arg.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,ARGTYPE
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/partial-copy.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,COPY
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/partial-copy.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,COPY
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/untyped-copy.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,COPY
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/untyped-copy.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,COPY
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/bfloat-read.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,ACCESS
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/bfloat-read.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,ACCESS
; RUN: %{generate} -inputgen-gpu-entry-function=entry %t/avail-extern.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,DECL
; RUN: %{replay} -inputgen-gpu-entry-function=entry %t/avail-extern.ll 2>&1 | FileCheck %s --check-prefixes=REJECTED,DECL

; REJECTED-NOT: define internal {{.*}}.inputgen.byvalue
; REJECTED-NOT: @__ig_byval_slots
; BYVALUE: warning: InputGen GPU does not support how 'entry' uses its by-value argument
; ARGTYPE: warning: InputGen GPU objects do not support argument type in 'entry'
; COPY: warning: InputGen GPU cannot copy memory that may be input without the type of each field
; ACCESS: warning: InputGen GPU does not support this load of memory that may be input in 'entry'
; DECL: warning: inputgen entry function 'entry' was not found or is only a declaration
; REJECTED-NOT: @__ig_entry(
; REJECTED-NOT: @__ig_replay_entry(

; The -O0 flattened struct: the program's loads of it, the helper's too, draw
; from the region object with their own kinds (a bool, kind 1537 with the hint
; [0, 1]); the lowered copy has no local and no stores of the arguments.
; FLAT-GEN-NOT: warning:
; FLAT-GEN: @__ig_byval_slots = protected addrspace(1) constant [1 x { i64, i64, i64 }] [{ i64, i64, i64 } { i64 8, i64 0, i64 9 }]
; The program's function stays as it was.
; FLAT-GEN: define i32 @hints([4 x i8] %F.coerce0, [4 x i8] %F.coerce1, i8 %F.coerce2, i32 %k)
; FLAT-GEN-NEXT: entry:
; FLAT-GEN-NEXT: %F = alloca %struct.Flags, align 1, addrspace(5)
; FLAT-GEN: define internal i32 @hints.inputgen.byvalue(i32 %k, ptr %inputgen.byvalue1)
; FLAT-GEN-NOT: alloca %struct.Flags
; FLAT-GEN-NOT: store [4 x i8]
; FLAT-GEN: %A = getelementptr %struct.Flags, ptr %inputgen.byvalue1, i32 0, i32 0
; FLAT-GEN: call ptr @__ig_pre_load(ptr %a, i32 0, i64 1, i64 1, i32 1537, i64 0, i64 1,
; FLAT-GEN: call i32 @helper(ptr %inputgen.byvalue1)
; FLAT-GEN: define {{.*}}void @__ig_entry(
; FLAT-GEN: %inputgen.byvalue1 = load ptr, ptr %{{.*}}, align 8, !inputgen.byval_argument
; FLAT-GEN: call i32 @hints.inputgen.byvalue(i32 %k, ptr %inputgen.byvalue1)

; FLAT-REPLAY-NOT: warning:
; FLAT-REPLAY: @__ig_byval_slots = protected addrspace(1) constant [1 x { i64, i64, i64 }] [{ i64, i64, i64 } { i64 8, i64 0, i64 9 }]
; FLAT-REPLAY-NOT: inputgen.byvalue(
; FLAT-REPLAY: define {{.*}}void @__ig_replay_entry(
; FLAT-REPLAY: [[OBJECT:%.*]] = load ptr, ptr %{{.*}}, align 8, !inputgen.byval_argument
; FLAT-REPLAY: [[C0P:%.*]] = getelementptr inbounds i8, ptr [[OBJECT]], i64 0
; FLAT-REPLAY-NEXT: [[C0:%.*]] = load [4 x i8], ptr [[C0P]], align 16
; FLAT-REPLAY-NEXT: [[C1P:%.*]] = getelementptr inbounds i8, ptr [[OBJECT]], i64 4
; FLAT-REPLAY-NEXT: [[C1:%.*]] = load [4 x i8], ptr [[C1P]], align 4
; FLAT-REPLAY-NEXT: [[C2P:%.*]] = getelementptr inbounds i8, ptr [[OBJECT]], i64 8
; FLAT-REPLAY-NEXT: [[C2:%.*]] = load i8, ptr [[C2P]], align 8
; FLAT-REPLAY: call i32 @hints([4 x i8] [[C0]], [4 x i8] [[C1]], i8 [[C2]], i32 %k)

; The -O2 sparse form: only the array is in the struct's local; the scalars it
; uses directly stay arguments in object 0, before the region's pointer.
; SPARSE-GEN-NOT: warning:
; SPARSE-GEN: @__ig_byval_slots = protected addrspace(1) constant [1 x { i64, i64, i64 }] [{ i64, i64, i64 } { i64 24, i64 0, i64 24 }]
; SPARSE-GEN: define internal i32 @share.inputgen.byvalue(i8 %c0, i32 %c1, ptr %c2, i32 %k, ptr %inputgen.byvalue1)
; SPARSE-GEN: call ptr @__ig_pre_load(ptr %{{.*}}, i32 0, i64 1, i64 1, i32 1537, i64 0, i64 1,
; SPARSE-GEN: %f = and i8 %c0, 1
; SPARSE-GEN: define {{.*}}void @__ig_entry(
; SPARSE-GEN: call ptr @__ig_prepare_thread(ptr %context, i64 32)
; SPARSE-GEN: call i32 @share.inputgen.byvalue(i8 %c0, i32 %c1, ptr %c2, i32 %k, ptr %inputgen.byvalue1)

; SPARSE-REPLAY-NOT: warning:
; SPARSE-REPLAY: define {{.*}}void @__ig_replay_entry(
; SPARSE-REPLAY: [[E0:%.*]] = load i8, ptr %{{.*}}, align 16
; SPARSE-REPLAY-NEXT: [[A0:%.*]] = insertvalue [4 x i8] zeroinitializer, i8 [[E0]], 0
; SPARSE-REPLAY: insertvalue [4 x i8] %{{.*}}, i8 %{{.*}}, 1
; SPARSE-REPLAY: insertvalue [4 x i8] %{{.*}}, i8 %{{.*}}, 2
; SPARSE-REPLAY: [[A3:%.*]] = insertvalue [4 x i8] %{{.*}}, i8 %{{.*}}, 3
; SPARSE-REPLAY: call i32 @share(i8 %c0, i32 %c1, ptr %c2, [4 x i8] [[A3]], i32 %k)

; BYREF-O0-NOT: warning:
; BYREF-O0: @__ig_byval_slots = protected addrspace(1) constant [1 x { i64, i64, i64 }] [{ i64, i64, i64 } { i64 0, i64 0, i64 2048 }]
; BYREF-O0: define internal i32 @big.inputgen.byvalue(ptr %inputgen.byvalue1)
; BYREF-O0-NOT: alloca
; BYREF-O0-NOT: memcpy
; BYREF-O0: %x = getelementptr %struct.Big, ptr %inputgen.byvalue1, i32 0, i32 2
; BYREF-O0: call ptr @__ig_pre_load(ptr %x,
; BYREF-O0: call ptr @__ig_pre_store(ptr %x,

; BYREF-O2-NOT: warning:
; BYREF-O2: define internal i32 @big.inputgen.byvalue(ptr %inputgen.byvalue1)
; BYREF-O2: getelementptr i8, ptr %inputgen.byvalue1, i64 1024
; BYREF-O2-NOT: noalias.addrspace
; BYREF-O2: define {{.*}}void @__ig_entry(

; BYREF-REPLAY-NOT: warning:
; BYREF-REPLAY: noalias.addrspace
; BYREF-REPLAY: define {{.*}}void @__ig_replay_entry(
; BYREF-REPLAY: [[PRIVATE:%.*]] = alloca %struct.Big, align 8, addrspace(5)
; BYREF-REPLAY: call void @llvm.memcpy.p5.p0.i64(ptr addrspace(5) align 8 [[PRIVATE]], ptr align 16 %inputgen.byvalue, i64 2048, i1 false)
; BYREF-REPLAY: call i32 @big(ptr addrspace(5) byref(%struct.Big) align 8 [[PRIVATE]])

; GEPs wrap in the private address space's 32 bits as they did there: both
; loads read the struct's first word.
; WRAP-NOT: warning:
; WRAP: define internal i32 @entry.inputgen.byvalue(ptr %inputgen.byvalue1)
; WRAP: getelementptr i8, ptr %inputgen.byvalue1, i64 0
; WRAP: getelementptr i8, ptr %inputgen.byvalue1, i64 0
; WRAP-NOT: 4294967296

; GLOBAL-NOT: warning:
; GLOBAL: store ptr addrspacecast (ptr addrspace(1) @g to ptr)
; GLOBAL: call void @__ig_setup_globals(

; SCALAR-NOT: warning:
; SCALAR-NOT: inputgen.byvalue
; SCALAR-NOT: @__ig_byval_slots
; SCALAR: call ptr @__ig_prepare_thread(ptr %context, i64 8)
; SCALAR: %x = load i32, ptr

; TWO-SCALARS-NOT: warning:
; TWO-SCALARS-NOT: inputgen.byvalue
; TWO-SCALARS-NOT: @__ig_byval_slots
; TWO-SCALARS: call ptr @__ig_prepare_thread(ptr %context, i64 8)
; TWO-SCALARS: %a = load i32, ptr
; TWO-SCALARS: %b = load i32, ptr

;--- flattened-o0.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
%struct.Flags = type { [4 x i8], [4 x i8], i8 }

define internal i32 @helper(ptr %f) noinline {
  %p = getelementptr inbounds nuw %struct.Flags, ptr %f, i32 0, i32 2
  %b = load i8, ptr %p, align 1, !range !0, !noundef !1
  %r = zext i8 %b to i32
  ret i32 %r
}

define i32 @hints([4 x i8] %F.coerce0, [4 x i8] %F.coerce1, i8 %F.coerce2, i32 %k) {
entry:
  %F = alloca %struct.Flags, align 1, addrspace(5)
  %c0 = getelementptr inbounds nuw %struct.Flags, ptr addrspace(5) %F, i32 0, i32 0
  store [4 x i8] %F.coerce0, ptr addrspace(5) %c0, align 1
  %c1 = getelementptr inbounds nuw %struct.Flags, ptr addrspace(5) %F, i32 0, i32 1
  store [4 x i8] %F.coerce1, ptr addrspace(5) %c1, align 1
  %c2 = getelementptr inbounds nuw %struct.Flags, ptr addrspace(5) %F, i32 0, i32 2
  store i8 %F.coerce2, ptr addrspace(5) %c2, align 1
  %F.ascast = addrspacecast ptr addrspace(5) %F to ptr
  %A = getelementptr inbounds nuw %struct.Flags, ptr %F.ascast, i32 0, i32 0
  %idx = sext i32 %k to i64
  %a = getelementptr inbounds [4 x i8], ptr %A, i64 0, i64 %idx
  %bit = load i8, ptr %a, align 1, !range !0, !noundef !1
  %t = icmp ne i8 %bit, 0
  %h = call i32 @helper(ptr %F.ascast)
  %tz = zext i1 %t to i32
  %r = add i32 %tz, %h
  ret i32 %r
}
!0 = !{i8 0, i8 2}
!1 = !{}

;--- sparse-o2.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
%struct.S = type { i8, i32, ptr, [4 x i8] }

define i32 @share(i8 %c0, i32 %c1, ptr %c2, [4 x i8] %c3, i32 %k) {
entry:
  %Value = alloca %struct.S, align 8, addrspace(5)
  %p16 = getelementptr inbounds nuw i8, ptr addrspace(5) %Value, i32 16
  %e0 = extractvalue [4 x i8] %c3, 0
  store i8 %e0, ptr addrspace(5) %p16, align 8
  %e1 = extractvalue [4 x i8] %c3, 1
  %p17 = getelementptr inbounds nuw i8, ptr addrspace(5) %Value, i32 17
  store i8 %e1, ptr addrspace(5) %p17, align 1
  %e2 = extractvalue [4 x i8] %c3, 2
  %p18 = getelementptr inbounds nuw i8, ptr addrspace(5) %Value, i32 18
  store i8 %e2, ptr addrspace(5) %p18, align 2
  %e3 = extractvalue [4 x i8] %c3, 3
  %p19 = getelementptr inbounds nuw i8, ptr addrspace(5) %Value, i32 19
  store i8 %e3, ptr addrspace(5) %p19, align 1
  store i32 42, ptr %c2, align 4
  %rem = and i32 %k, 3
  %ai = getelementptr inbounds nuw i8, ptr addrspace(5) %p16, i32 %rem
  %b = load i8, ptr addrspace(5) %ai, align 1, !range !0, !noundef !1
  %bz = zext i8 %b to i32
  %f = and i8 %c0, 1
  %fz = zext i8 %f to i32
  %r = add i32 %bz, %fz
  ret i32 %r
}
!0 = !{i8 0, i8 2}
!1 = !{}

;--- byref-o0.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
%struct.Big = type { ptr, [1016 x i8], i32, [1020 x i8] }

define i32 @big(ptr addrspace(5) noundef byref(%struct.Big) align 8 %0) {
entry:
  %F = alloca %struct.Big, align 8, addrspace(5)
  call void @llvm.memcpy.p5.p5.i64(ptr addrspace(5) align 8 %F, ptr addrspace(5) align 8 %0, i64 2048, i1 false)
  %F.ascast = addrspacecast ptr addrspace(5) %F to ptr
  %x = getelementptr inbounds nuw %struct.Big, ptr %F.ascast, i32 0, i32 2
  %v = load i32, ptr %x, align 8
  store i32 7, ptr %x, align 8
  ret i32 %v
}

;--- byref-o2.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
%struct.Big = type { ptr, [1016 x i8], i32, [1020 x i8] }

define i32 @big(ptr addrspace(5) nofree noundef readonly byref(%struct.Big) align 8 captures(none) %0) {
entry:
  %p = load ptr, ptr addrspace(5) %0, align 8
  %xp = getelementptr inbounds nuw i8, ptr addrspace(5) %0, i32 1024
  %x = load i32, ptr addrspace(5) %xp, align 8, !noalias.addrspace !0
  %y = load i32, ptr %p, align 4
  %r = add i32 %x, %y
  ret i32 %r
}
!0 = !{i32 1, i32 2}

;--- wrap.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(ptr addrspace(5) byref(i32) align 4 %p) {
  %one = getelementptr i32, ptr addrspace(5) %p, i32 1073741824
  %v = load i32, ptr addrspace(5) %one, align 4
  %a = getelementptr i8, ptr addrspace(5) %p, i32 -2147483648
  %b = getelementptr i8, ptr addrspace(5) %a, i32 -2147483648
  %w = load i32, ptr addrspace(5) %b, align 4
  %r = add i32 %v, %w
  ret i32 %r
}

;--- input-global.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
@g = addrspace(1) externally_initialized global i32 0, align 4
define i32 @entry(ptr addrspace(5) byref(i32) align 4 %p) {
  %v = load i32, ptr addrspace(5) %p, align 4
  %w = load i32, ptr addrspace(1) @g, align 4
  %r = add i32 %v, %w
  ret i32 %r
}

;--- scalar-spill.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(i32 %x) {
  %slot = alloca i32, align 4, addrspace(5)
  store i32 %x, ptr addrspace(5) %slot, align 4
  %v = load i32, ptr addrspace(5) %slot, align 4
  ret i32 %v
}

;--- two-scalars.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(i32 %a, i32 %b) {
  %local = alloca { i32, i32 }, align 4, addrspace(5)
  store i32 %a, ptr addrspace(5) %local, align 4
  %p1 = getelementptr inbounds i8, ptr addrspace(5) %local, i32 4
  store i32 %b, ptr addrspace(5) %p1, align 4
  %v = load i32, ptr addrspace(5) %p1, align 4
  ret i32 %v
}

;--- stored-pointer.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define void @entry(ptr addrspace(5) byref(i32) align 4 %p, ptr %out) {
  store ptr addrspace(5) %p, ptr %out, align 8
  ret void
}

;--- ptrtoint.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(ptr addrspace(5) byref(i32) align 4 %p) {
  %i = ptrtoint ptr addrspace(5) %p to i32
  ret i32 %i
}

;--- select.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(ptr addrspace(5) byref(i32) align 4 %p, i1 %c) {
  %local = alloca i32, align 4, addrspace(5)
  %s = select i1 %c, ptr addrspace(5) %p, ptr addrspace(5) %local
  %v = load i32, ptr addrspace(5) %s, align 4
  ret i32 %v
}

;--- private-call.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
declare i32 @take(ptr addrspace(5))
define i32 @entry(ptr addrspace(5) byref(i32) align 4 %p) {
  %v = call i32 @take(ptr addrspace(5) %p)
  ret i32 %v
}

;--- musttail.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define internal i8 @next([4 x i8] %a) {
  %e = extractvalue [4 x i8] %a, 0
  ret i8 %e
}
define i8 @entry([4 x i8] %a) {
  %local = alloca [4 x i8], align 1, addrspace(5)
  store [4 x i8] %a, ptr addrspace(5) %local, align 1
  %b = load i8, ptr addrspace(5) %local, align 1
  %r = musttail call i8 @next([4 x i8] zeroinitializer)
  ret i8 %r
}

;--- hole.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i8 @entry([1 x i8] %a) {
  %local = alloca { [1 x i8], i8 }, align 1, addrspace(5)
  store [1 x i8] %a, ptr addrspace(5) %local, align 1
  %p1 = getelementptr inbounds i8, ptr addrspace(5) %local, i32 1
  %b = load i8, ptr addrspace(5) %p1, align 1
  %f = freeze i8 %b
  ret i8 %f
}

;--- bits.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i8 @entry([2 x i1] %a) {
  %local = alloca [2 x i8], align 1, addrspace(5)
  %e = extractvalue [2 x i1] %a, 0
  store i1 %e, ptr addrspace(5) %local, align 1
  %b = load i8, ptr addrspace(5) %local, align 1
  ret i8 %b
}

;--- volatile-init.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i8 @entry([4 x i8] %a) {
  %local = alloca [4 x i8], align 1, addrspace(5)
  store volatile [4 x i8] %a, ptr addrspace(5) %local, align 1
  %b = load i8, ptr addrspace(5) %local, align 1
  ret i8 %b
}

;--- range-arg.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i8 @entry([1 x i8] %array, i8 noundef range(i8 5, 10) %v) {
  %local = alloca { [1 x i8], i8 }, align 1, addrspace(5)
  store [1 x i8] %array, ptr addrspace(5) %local, align 1
  %p1 = getelementptr inbounds i8, ptr addrspace(5) %local, i32 1
  store i8 %v, ptr addrspace(5) %p1, align 1
  %b = load i8, ptr addrspace(5) %p1, align 1
  ret i8 %b
}

;--- partial-copy.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
%struct.Packed = type <{ i32, i8 }>
define i32 @entry([2 x i32] %coerce) {
  %tmp = alloca [2 x i32], align 4, addrspace(5)
  %local = alloca %struct.Packed, align 1, addrspace(5)
  store [2 x i32] %coerce, ptr addrspace(5) %tmp, align 4
  call void @llvm.memcpy.p5.p5.i64(ptr addrspace(5) align 1 %local, ptr addrspace(5) align 4 %tmp, i64 5, i1 false)
  %v = load i32, ptr addrspace(5) %local, align 1
  ret i32 %v
}
declare void @llvm.memcpy.p5.p5.i64(ptr addrspace(5), ptr addrspace(5), i64, i1)

;--- untyped-copy.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i32 @entry(ptr addrspace(5) byref([4 x i32]) align 4 %p) {
  %local = alloca [4 x i32], align 4, addrspace(5)
  call void @llvm.memcpy.p5.p5.i64(ptr addrspace(5) align 4 %local, ptr addrspace(5) align 4 %p, i64 12, i1 false)
  %v = load i32, ptr addrspace(5) %local, align 4
  ret i32 %v
}
declare void @llvm.memcpy.p5.p5.i64(ptr addrspace(5), ptr addrspace(5), i64, i1)

;--- bfloat-read.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define i1 @entry(ptr addrspace(5) byref(bfloat) align 2 %p) {
  %v = load bfloat, ptr addrspace(5) %p, align 2
  %r = fcmp une bfloat %v, 0.0
  ret i1 %r
}

;--- avail-extern.ll
target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-p10:32:32-p11:32:32-p12:32:32-p13:32:32-p14:32:32-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"
define available_externally i8 @entry(ptr addrspace(5) byref(i8) align 1 %p) {
  %v = load i8, ptr addrspace(5) %p, align 1
  ret i8 %v
}
