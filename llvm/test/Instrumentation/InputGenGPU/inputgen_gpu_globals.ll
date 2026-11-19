; Input globals: a global the host may set before a launch and the program only
; reads. One is defined, marked externally_initialized (as clang marks CUDA's
; __device__ and __constant__ variables), has an all-zero initializer, is in AS0,
; AS1 or AS4, and no code the entry reaches may write it. The analysis follows
; the address through constant expressions, GEPs, casts, PHIs, selects, helper
; parameters, an -O0 spill to a local and a constant holder; anything else it
; meets counts as a write, and the global keeps its initializer. Both images find
; the same input globals. The generate image describes them in the external
; constant __ig_global_layout, whose format compiler-rt's
; inputgen_gpu_runtime_internal.h defines and global-generation.cpp pins: change
; both together.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -inputgen-gpu-list-input-globals -disable-output %t/classify.ll 2>&1 | FileCheck %s --check-prefix=CLASSIFY --implicit-check-not=InputGen
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -inputgen-gpu-list-input-globals -disable-output %t/classify.ll 2>&1 | FileCheck %s --check-prefix=CLASSIFY --implicit-check-not=InputGen
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes='default<O2>' %t/classify.ll | opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -inputgen-gpu-list-input-globals -disable-output 2>&1 | FileCheck %s --check-prefixes=CLASSIFY,CLASSIFY-O2 --implicit-check-not=InputGen
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -inputgen-gpu-list-input-globals -disable-output %t/classify-amdgpu.ll 2>&1 | FileCheck %s --check-prefix=CLASSIFY-AMDGPU --implicit-check-not=InputGen
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -inputgen-gpu-list-input-globals -disable-output %t/classify-amdgpu.ll 2>&1 | FileCheck %s --check-prefix=CLASSIFY-AMDGPU --implicit-check-not=InputGen
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/layout.ll 2>&1 | FileCheck %s --check-prefix=LAYOUT --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/layout.ll 2>&1 | FileCheck %s --check-prefix=LAYOUT-AMDGPU --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/layout.ll 2>&1 | FileCheck %s --check-prefix=NO-LAYOUT --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/none.ll 2>&1 | FileCheck %s --check-prefix=EMPTY --implicit-check-not=warning: --implicit-check-not=__ig_global_layout --implicit-check-not=__ig_setup --implicit-check-not=__ig_set_input_globals
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/ranges.ll 2>&1 | FileCheck %s --check-prefix=RANGES --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/ranges-split.ll 2>&1 | FileCheck %s --check-prefix=SPLIT --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/ranges-common.ll 2>&1 | FileCheck %s --check-prefix=COMMON --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/ranges-conflict.ll 2>&1 | FileCheck %s --check-prefix=CONFLICT --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/unsupported.ll 2>&1 | FileCheck %s --check-prefix=BAD-TYPE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/unsupported.ll 2>&1 | FileCheck %s --check-prefix=BAD-TYPE --implicit-check-not=define{{.*}}@__ig_

; In module order. The CUDA shape: AS1, read through a generic address cast,
; and listed in llvm.compiler.used.
; CLASSIFY: InputGen GPU input global 'in_read'
; CLASSIFY: InputGen GPU input global 'in_index'
; CLASSIFY: InputGen GPU input global 'in_select'
; CLASSIFY: InputGen GPU input global 'in_phi'
; CLASSIFY: InputGen GPU input global 'in_param'
; CLASSIFY: InputGen GPU input global 'in_spill'
; CLASSIFY: InputGen GPU input global 'in_holder'
; CLASSIFY: InputGen GPU input global 'in_copy_source'
; CLASSIFY: InputGen GPU input global 'in_other_kernel'
; CLASSIFY: InputGen GPU input global 'in_constant'
; CLASSIFY: InputGen GPU input global 'in_constant_as1'
; CLASSIFY: InputGen GPU input global 'in_explicit_zero'
; CLASSIFY: InputGen GPU input global 'in_unused'
; After -O2, three uses that counted as writes are gone: the dead ptrtoint, the
; returned address nobody uses once the helper is inlined, and the internal
; holder GlobalOpt proved never stored. Every write stays a write.
; CLASSIFY-O2: InputGen GPU input global 'out_ptrtoint'
; CLASSIFY-O2: InputGen GPU input global 'out_returned'
; CLASSIFY-O2: InputGen GPU input global 'out_mutable_holder'

;--- classify.ll
@llvm.compiler.used = appending global [1 x ptr] [ptr addrspacecast (ptr addrspace(1) @in_read to ptr)], section "llvm.metadata"

@in_read = addrspace(1) externally_initialized global i32 0
@in_index = addrspace(1) externally_initialized global [8 x i32] zeroinitializer
@in_select = addrspace(1) externally_initialized global i32 0
@in_phi = addrspace(1) externally_initialized global i32 0
@in_param = addrspace(1) externally_initialized global i32 0
@in_spill = addrspace(1) externally_initialized global [4 x i32] zeroinitializer
@in_holder = addrspace(1) externally_initialized global i32 0
@holder = internal constant ptr addrspacecast (ptr addrspace(1) @in_holder to ptr)
@in_copy_source = addrspace(1) externally_initialized global { i32, i32 } zeroinitializer
@in_other_kernel = addrspace(1) externally_initialized global i32 0
@in_constant = addrspace(4) externally_initialized constant i32 0
@in_constant_as1 = addrspace(1) externally_initialized constant i32 0
@in_explicit_zero = externally_initialized global i32 0
@in_unused = addrspace(1) externally_initialized global i32 0

@out_store = addrspace(1) externally_initialized global i32 0
@out_atomic = addrspace(1) externally_initialized global i32 0
@out_memset = addrspace(1) externally_initialized global [4 x i8] zeroinitializer
@out_copy_dest = addrspace(1) externally_initialized global { i32, i32 } zeroinitializer
@out_external = addrspace(1) externally_initialized global i32 0
@out_ptrtoint = addrspace(1) externally_initialized global i32 0
@out_returned = addrspace(1) externally_initialized global i32 0
@out_stored = addrspace(1) externally_initialized global i32 0
@out_helper_writes = addrspace(1) externally_initialized global i32 0
@out_holder_write = addrspace(1) externally_initialized global i32 0
@holder_write = internal constant ptr addrspacecast (ptr addrspace(1) @out_holder_write to ptr)
@out_holder_copy = addrspace(1) externally_initialized global i32 0
@holder_copy = internal constant ptr addrspacecast (ptr addrspace(1) @out_holder_copy to ptr)
@out_mutable_holder = addrspace(1) externally_initialized global i32 0
@mutable_holder = internal global ptr addrspacecast (ptr addrspace(1) @out_mutable_holder to ptr)
@out_spill_escape = addrspace(1) externally_initialized global i32 0
@out_initialized = addrspace(1) externally_initialized global i32 7
@out_unmarked = addrspace(1) global i32 0
@out_shared = addrspace(3) externally_initialized global i32 undef
@out_declared = external addrspace(1) externally_initialized global i32

; A function that lets what it is given, and what that holds, escape, kept out
; of line, so that optimization keeps both; a declaration would be rejected
; (virtual-pointers-simple, the Judge's M1).
@sink = global ptr null
@held_sink = global ptr null
define void @external(ptr %p) noinline {
  store ptr %p, ptr @sink
  %held = load ptr, ptr %p
  store ptr %held, ptr @held_sink
  ret void
}
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)

define internal i32 @read(ptr %p) {
  %v = load i32, ptr %p
  ret i32 %v
}

define internal void @write(ptr %p) {
  store i32 1, ptr %p
  ret void
}

define internal ptr @give() {
  ret ptr addrspacecast (ptr addrspace(1) @out_returned to ptr)
}

; Only another kernel writes it: this launch never runs that code.
define void @other_kernel() {
  store i32 1, ptr addrspace(1) @in_other_kernel
  ret void
}

define i32 @entry(i32 %i, i1 %c, ptr %out) {
entry:
  %a = load i32, ptr addrspacecast (ptr addrspace(1) @in_read to ptr)
  %p.idx = getelementptr [8 x i32], ptr addrspace(1) @in_index, i32 0, i32 %i
  %b = load i32, ptr addrspace(1) %p.idx
  %sel = select i1 %c, ptr addrspace(1) @in_select, ptr addrspace(1) @in_read
  %s = load i32, ptr addrspace(1) %sel
  br i1 %c, label %then, label %join
then:
  br label %join
join:
  %phi = phi ptr addrspace(1) [ @in_phi, %then ], [ @in_read, %entry ]
  %d = load i32, ptr addrspace(1) %phi
  %e = call i32 @read(ptr addrspacecast (ptr addrspace(1) @in_param to ptr))
  %slot = alloca ptr
  store ptr addrspacecast (ptr addrspace(1) @in_spill to ptr), ptr %slot
  %spilled = load ptr, ptr %slot
  %f.p = getelementptr i32, ptr %spilled, i32 2
  %f = load i32, ptr %f.p
  %held = load ptr, ptr @holder
  %g = load i32, ptr %held
  %local = alloca { i32, i32 }
  call void @llvm.memcpy.p0.p0.i64(ptr %local, ptr addrspacecast (ptr addrspace(1) @in_copy_source to ptr), i64 8, i1 false)
  %h = load i32, ptr addrspace(1) @in_other_kernel
  %k = load i32, ptr addrspace(4) @in_constant
  %l = load i32, ptr addrspace(1) @in_constant_as1
  %m = load i32, ptr @in_explicit_zero

  store i32 1, ptr addrspace(1) @out_store
  %n = atomicrmw add ptr addrspace(1) @out_atomic, i32 1 monotonic
  call void @llvm.memset.p1.i64(ptr addrspace(1) @out_memset, i8 0, i64 4, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr addrspacecast (ptr addrspace(1) @out_copy_dest to ptr), ptr %local, i64 8, i1 false)
  call void @external(ptr addrspacecast (ptr addrspace(1) @out_external to ptr))
  %int = ptrtoint ptr addrspace(1) @out_ptrtoint to i64
  %r = call ptr @give()
  store ptr addrspacecast (ptr addrspace(1) @out_stored to ptr), ptr %out
  call void @write(ptr addrspacecast (ptr addrspace(1) @out_helper_writes to ptr))
  %held.w = load ptr, ptr @holder_write
  store i32 2, ptr %held.w
  ; Finding F13: the holder copied, then the copy's pointer written through.
  %copy.slot = alloca ptr
  call void @llvm.memcpy.p0.p0.i64(ptr %copy.slot, ptr @holder_copy, i64 8, i1 false)
  %held.c = load ptr, ptr %copy.slot
  store i32 3, ptr %held.c
  %mutable = load ptr, ptr @mutable_holder
  %o = load i32, ptr %mutable
  ; A spill slot whose address escapes is no plain slot.
  %escape.slot = alloca ptr
  store ptr addrspacecast (ptr addrspace(1) @out_spill_escape to ptr), ptr %escape.slot
  call void @external(ptr %escape.slot)
  %q = load i32, ptr addrspace(1) @out_initialized
  %t = load i32, ptr addrspace(1) @out_unmarked
  %u = load i32, ptr addrspace(3) @out_shared
  %w = load i32, ptr addrspace(1) @out_declared
  ret i32 %a
}

; AMDGPU: locals in AS5, and an AS4 global.
; CLASSIFY-AMDGPU: InputGen GPU input global 'in_read'
; CLASSIFY-AMDGPU: InputGen GPU input global 'in_spill'
; CLASSIFY-AMDGPU: InputGen GPU input global 'in_constant'

;--- classify-amdgpu.ll
@in_read = addrspace(1) externally_initialized global i32 0
@in_spill = addrspace(1) externally_initialized global [4 x i32] zeroinitializer
@in_constant = addrspace(4) externally_initialized constant i32 0
@out_store = addrspace(1) externally_initialized global i32 0
@out_spill_written = addrspace(1) externally_initialized global i32 0

define i32 @entry() {
  %a = load i32, ptr addrspacecast (ptr addrspace(1) @in_read to ptr)
  %slot = alloca ptr, addrspace(5)
  store ptr addrspacecast (ptr addrspace(1) @in_spill to ptr), ptr addrspace(5) %slot
  %spilled = load ptr, ptr addrspace(5) %slot
  %b = load i32, ptr %spilled
  %c = load i32, ptr addrspace(4) @in_constant
  store i32 1, ptr addrspace(1) @out_store
  %slot2 = alloca ptr, addrspace(5)
  store ptr addrspacecast (ptr addrspace(1) @out_spill_written to ptr), ptr addrspace(5) %slot2
  %spilled2 = load ptr, ptr addrspace(5) %slot2
  store i32 2, ptr %spilled2
  ret i32 %a
}

; LAYOUT: @__ig_global_layout = protected constant [{{[0-9]+}} x i8] c"LGGL\01\00\00\00\02\00\00\00\00\00\00\00
; One global: 48 bytes, name of 6 bytes, AS1, 6 runs.
; LAYOUT-SAME: 0\00\00\00\00\00\00\00\06\00\00\00\01\00\00\00\06\00\00\00\00\00\00\00Struct\00\00
; An i8 at 0 (kind 1), a double at 8 (kind 3), a pointer at 16 (kind 4).
; LAYOUT-SAME: \00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F
; LAYOUT-SAME: \08\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\03\00\00\00\08\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F
; LAYOUT-SAME: \10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\04\00\00\00\08\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F
; Two i16 at 24 with stride 2, a half at 28 (kind 6), an i128 at 32 (kind 7).
; LAYOUT-SAME: \18\00\00\00\00\00\00\00\02\00\00\00\00\00\00\00\02\00\00\00\01\00\00\00\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F
; LAYOUT-SAME: \1C\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\06\00\00\00\02\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F
; LAYOUT-SAME: {{ }}\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\07\00\00\00\10\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F
; The second: an array of 3 structs {float, i8} holding 3 floats with stride 8
; and 3 bytes, in AS4.
; LAYOUT-SAME: \18\00\00\00\00\00\00\00\05\00\00\00\04\00\00\00\02\00\00\00\00\00\00\00Pairs\00\00\00
; LAYOUT-SAME: \00\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\03\00\00\00\02\00\00\00\04\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F
; LAYOUT-SAME: \04\00\00\00\00\00\00\00\08\00\00\00\00\00\00\00\03\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F", align 8
; LAYOUT-AMDGPU: @__ig_global_layout = protected addrspace(1) constant [{{[0-9]+}} x i8] c"LGGL\01\00\00\00\02\00\00\00\00\00\00\00
; NO-LAYOUT-NOT: __ig_global_layout

;--- layout.ll
@Struct = addrspace(1) externally_initialized global { i8, double, ptr, [2 x i16], half, i128 } zeroinitializer
@Pairs = addrspace(4) externally_initialized constant [3 x { float, i8 }] zeroinitializer

define i8 @entry() {
  %a = load i8, ptr addrspace(1) @Struct
  %b = load float, ptr addrspace(4) @Pairs
  ret i8 %a
}

; Without input globals, no layout, setup kernel or table: the host reads a
; missing layout as no input globals.
; EMPTY: define ptx_kernel void @__ig_entry(

;--- none.ll
define i32 @entry(ptr %p) {
  %v = load i32, ptr %p
  ret i32 %v
}

; A field's loads with !range keep it to the range: a bool at a known offset,
; and the elements of a bool array read at a variable index. A byte read only
; through trunc keeps the full range.
; RANGES: @__ig_global_layout = {{.*}}c"LGGL\01\00\00\00\02\00\00\00
; RANGES-SAME: Flags\00\00\00
; The bool at 0, kept to 0 to 1.
; RANGES-SAME: \00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00
; The char at 1, a full range.
; RANGES-SAME: \01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\80\FF\FF\FF\FF\FF\FF\FF\7F
; RANGES-SAME: Bools\00\00\00
; RANGES-SAME: \00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\08\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00"

;--- ranges.ll
@Flags = addrspace(1) externally_initialized global { i8, i8 } zeroinitializer
@Bools = addrspace(1) externally_initialized global [8 x i8] zeroinitializer

define i32 @entry(i32 %i) {
  %f = load i8, ptr addrspace(1) @Flags, !range !0
  %c.p = getelementptr { i8, i8 }, ptr addrspace(1) @Flags, i32 0, i32 1
  %c = load i8, ptr addrspace(1) %c.p
  %c.bit = trunc i8 %c to i1
  %b.p = getelementptr [8 x i8], ptr addrspace(1) @Bools, i32 0, i32 %i
  %b = load i8, ptr addrspace(1) %b.p, !range !0
  %fz = zext i8 %f to i32
  %cz = zext i1 %c.bit to i32
  %bz = zext i8 %b to i32
  %s1 = add i32 %fz, %cz
  %s2 = add i32 %s1, %bz
  ret i32 %s2
}

!0 = !{i8 0, i8 2}

; BAD-TYPE: warning: InputGen GPU cannot generate input global 'Brain', read by 'entry': its type has a field it cannot generate, or it is too large

;--- unsupported.ll
@Brain = addrspace(1) externally_initialized global bfloat 0.0

define i16 @entry() {
  %v = load i16, ptr addrspace(1) @Brain
  ret i16 %v
}

; Ranges per element, and one interval of a !range with several pieces: the
; elements of A keep to 0 to 1 and 4 to 5, each its own run, and B to the
; piece holding 0, never the gap between the pieces.
; SPLIT: @__ig_global_layout = {{.*}}c"LGGL\01\00\00\00\02\00\00\00\00\00\00\00
; SPLIT-SAME: \02\00\00\00\00\00\00\00\01\00\00\00\01\00\00\00\02\00\00\00\00\00\00\00A\00\00\00\00\00\00\00
; SPLIT-SAME: \00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\01\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00
; SPLIT-SAME: \01\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00\01\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00\05\00\00\00\00\00\00\00
; SPLIT-SAME: B\00\00\00\00\00\00\00
; SPLIT-SAME: \00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\00\00\00\00"

;--- ranges-split.ll
@A = addrspace(1) externally_initialized global [2 x i8] zeroinitializer
@B = addrspace(1) externally_initialized global i8 0

define i32 @entry() {
  %a0 = load i8, ptr addrspace(1) @A, !range !0
  %a1.p = getelementptr [2 x i8], ptr addrspace(1) @A, i32 0, i32 1
  %a1 = load i8, ptr addrspace(1) %a1.p, !range !1
  %b = load i8, ptr addrspace(1) @B, !range !2
  %x = add i8 %a0, %a1
  %y = add i8 %x, %b
  %r = zext i8 %y to i32
  ret i32 %r
}
!0 = !{i8 0, i8 2}
!1 = !{i8 4, i8 6}
!2 = !{i8 0, i8 2, i8 4, i8 6}

; Two loads of one field whose !range share only a piece of one of them: the
; field keeps to what both allow, 4 to 5, though the first's piece holding 0 is
; 0 to 1. The sets meet before a piece is chosen.
; COMMON: @__ig_global_layout = {{.*}}D\00\00\00\00\00\00\00
; COMMON-SAME: \00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\01\00\00\00\01\00\00\00\01\00\00\00\00\00\00\00\04\00\00\00\00\00\00\00\05\00\00\00\00\00\00\00"

;--- ranges-common.ll
@D = addrspace(1) externally_initialized global i8 0

define i32 @entry() {
  %a = load i8, ptr addrspace(1) @D, !range !0
  %b = load volatile i8, ptr addrspace(1) @D, !range !1
  %x = add i8 %a, %b
  %r = zext i8 %x to i32
  ret i32 %r
}
!0 = !{i8 0, i8 2, i8 4, i8 6}
!1 = !{i8 4, i8 6}

; Two loads of one field whose !range do not meet: no value satisfies both.
; CONFLICT: warning: InputGen GPU cannot generate input global 'C', read by 'entry': loads of one of its fields give it !range metadata that do not meet

;--- ranges-conflict.ll
@C = addrspace(1) externally_initialized global i8 0

define i32 @entry() {
  %a = load i8, ptr addrspace(1) @C, !range !0
  %b = load volatile i8, ptr addrspace(1) @C, !range !1
  %x = add i8 %a, %b
  %r = zext i8 %x to i32
  ret i32 %r
}
!0 = !{i8 0, i8 2}
!1 = !{i8 4, i8 6}
