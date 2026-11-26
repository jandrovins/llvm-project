; The replay image is the program's own code. In that kind the pass adds two
; kernels and the runtime functions they call, and changes nothing the module
; has: with what it added deleted again, the module prints exactly as the input
; does, every function, declaration, global, attribute group and metadata node.
; The program below has what the generate kind does change, which the last RUN
; lines show: parameter and function attributes, an invariant load, a typed
; memcpy, a memset, an atomicrmw, and helpers reached by a call and an invoke.
; The runtime fixture is awkward on purpose: conflicting module flags (one
; makes the module linker fail), an appending flag whose tuple the program
; shares, debug info, a helper named as a function of the program, and the
; definition of a callback the program merely declares.
;
; Both sides of each comparison go through the same llvm-extract, which also
; makes internal symbols hidden; the REPLAY lines check their linkage. The
; input gets a function for it to delete. The global holding the entry
; function's name, which the pass also adds, is deleted with sed.
; RUN: sed -e '$a define void @__ig_replay_setup() { ret void }' %s > %t.input.ll
; RUN: opt -mtriple=amdgcn-amd-amdhsa -data-layout=e-p:64:64-p5:32:32-i64:64-n32:64-A5 -S %t.input.ll | llvm-extract --delete --rfunc='^(__ig_(replay_setup|replay_entry|write_pointer_fields|prepare_replay|store_replay_result)|find_slice[.]?1)$' -S | opt -passes=strip-dead-prototypes -S -o %t.amdgpu.original.ll
; RUN: opt -mtriple=nvptx64-nvidia-cuda -S %t.input.ll | llvm-extract --delete --rfunc='^(__ig_(replay_setup|replay_entry|write_pointer_fields|prepare_replay|store_replay_result)|find_slice[.]?1)$' -S | opt -passes=strip-dead-prototypes -S -o %t.nvptx.original.ll
;
; RUN: opt -mtriple=amdgcn-amd-amdhsa -data-layout=e-p:64:64-p5:32:32-i64:64-n32:64-A5 -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=vvv_foo -S %s -o %t.amdgpu.ll 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
; RUN: FileCheck %s --check-prefixes=REPLAY,REPLAY-AMDGPU < %t.amdgpu.ll
; RUN: llvm-extract --delete --rfunc='^(__ig_(replay_setup|replay_entry|write_pointer_fields|prepare_replay|store_replay_result)|find_slice[.]?1)$' -S %t.amdgpu.ll | opt -passes=strip-dead-prototypes -S -o %t.amdgpu.stripped.ll
; RUN: sed -e '/^; ModuleID/d' -e '/^source_filename/d' %t.amdgpu.original.ll > %t.amdgpu.expected
; RUN: sed -e '/^; ModuleID/d' -e '/^source_filename/d' -e '/^@__ig_entry_name = /d' -e '/^@__ig_byval_count = /d' -e '/^@__ig_byval_slots = /d' %t.amdgpu.stripped.ll | diff %t.amdgpu.expected -
;
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=vvv_foo -S %s -o %t.nvptx.ll 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
; RUN: FileCheck %s --check-prefixes=REPLAY,REPLAY-NVPTX < %t.nvptx.ll
; RUN: llvm-extract --delete --rfunc='^(__ig_(replay_setup|replay_entry|write_pointer_fields|prepare_replay|store_replay_result)|find_slice[.]?1)$' -S %t.nvptx.ll | opt -passes=strip-dead-prototypes -S -o %t.nvptx.stripped.ll
; RUN: sed -e '/^; ModuleID/d' -e '/^source_filename/d' %t.nvptx.original.ll > %t.nvptx.expected
; RUN: sed -e '/^; ModuleID/d' -e '/^source_filename/d' -e '/^@__ig_entry_name = /d' -e '/^@__ig_byval_count = /d' -e '/^@__ig_byval_slots = /d' %t.nvptx.stripped.ll | diff %t.nvptx.expected -
;
; Without a runtime the kernels' functions stay declared, and the rest holds.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=vvv_foo -S %s | llvm-extract --delete --rfunc='^(__ig_(replay_setup|replay_entry|write_pointer_fields|prepare_replay|store_replay_result)|find_slice[.]?1)$' -S | opt -passes=strip-dead-prototypes -S | sed -e '/^; ModuleID/d' -e '/^source_filename/d' -e '/^@__ig_entry_name = /d' -e '/^@__ig_byval_count = /d' -e '/^@__ig_byval_slots = /d' | diff %t.nvptx.expected -
;
; The comparison would notice a change: one dropped parameter attribute.
; RUN: sed -e 's/ptr noalias readonly captures(none) %in/ptr readonly captures(none) %in/' %t.nvptx.stripped.ll | sed -e '/^; ModuleID/d' -e '/^source_filename/d' -e '/^@__ig_entry_name = /d' -e '/^@__ig_byval_count = /d' -e '/^@__ig_byval_slots = /d' | not diff %t.nvptx.expected -
;
; The generate kind changes each of these constructs.
; RUN: opt -mtriple=amdgcn-amd-amdhsa -data-layout=e-p:64:64-p5:32:32-i64:64-n32:64-A5 -passes=inputgen-gpu -inputgen-gpu-entry-function=vvv_foo -S %s 2>&1 | FileCheck %s --check-prefix=GENERATE

target datalayout = "e-p:64:64-i64:64-n32:64"

@table = internal constant [2 x i32] [i32 3, i32 4]
@keep = global ptr @__ig_error_pending

declare i32 @__ig_error_pending()
declare void @unused_external(ptr noundef) #2
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare i32 @__gxx_personality_v0(...)

; The fixture's helper has this name as well.
define internal i32 @find_slice(ptr noundef readonly captures(none) %p) #1 {
entry:
  %v = load i32, ptr %p, align 4, !tbaa !9, !invariant.load !3
  ret i32 %v
}

define i32 @program_helper(ptr readonly %p) #1 {
entry:
  %q = getelementptr inbounds i8, ptr %p, i64 4
  %v = load i32, ptr %q, align 4
  ret i32 %v
}

define i32 @unrelated(i32 %x) {
entry:
  %t = load i32, ptr @table, align 4
  %r = add i32 %x, %t
  ret i32 %r
}

define hidden i32 @vvv_foo(ptr noalias readonly captures(none) %in, ptr %out, float %scale) #0 personality ptr @__gxx_personality_v0 {
entry:
  %a = load i32, ptr %in, align 4, !invariant.load !3
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %in, i64 16, i1 false), !tbaa.struct !4
  %tail = getelementptr inbounds i8, ptr %out, i64 16
  call void @llvm.memset.p0.i64(ptr %tail, i8 0, i64 8, i1 false)
  %old = atomicrmw add ptr %out, i32 1 seq_cst
  %b = call i32 @find_slice(ptr %in)
  %c = invoke i32 @program_helper(ptr %in)
          to label %done unwind label %lpad

done:
  %ab = add i32 %a, %b
  %abc = add i32 %ab, %c
  %r = add i32 %abc, %old
  ret i32 %r

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  resume { ptr, i32 } %lp
}

attributes #0 = { nosync memory(argmem: readwrite) "amdgpu-no-workitem-id-x" "amdgpu-no-workgroup-id-x" }
attributes #1 = { nosync memory(argmem: read) "amdgpu-no-workitem-id-x" }
attributes #2 = { "frame-pointer"="none" }

!llvm.module.flags = !{!0, !1}
!user = !{!2}
!llvm.ident = !{!12}

!0 = !{i32 1, !"frame-pointer", i32 0}
!1 = !{i32 5, !"shared", !2}
!2 = distinct !{i32 1}
!3 = !{}
; A pointer at 0 and an int at 8.
!4 = !{i64 0, i64 8, !5, i64 8, i64 4, !9}
!5 = !{!6, !6, i64 0}
!6 = !{!"any pointer", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"int", !7, i64 0}
!12 = !{!"program compiler"}

; QUIET-NOT: warning:
; QUIET-NOT: error:

; REPLAY-NOT: __ig_pre_
; REPLAY-NOT: FactoryContextBits
; REPLAY-NOT: generatedBits
; REPLAY-NOT: "instrument"
; REPLAY-NOT: !dbg
; REPLAY: @table = internal constant [2 x i32] [i32 3, i32 4]
; REPLAY: @keep = global ptr @__ig_error_pending
; REPLAY: declare i32 @__ig_error_pending()
; REPLAY: declare void @unused_external(ptr noundef)
; The program's functions call nothing of the runtime.
; REPLAY: define internal i32 @find_slice(ptr noundef readonly captures(none) %p)
; REPLAY-NOT: @__ig_
; REPLAY: define hidden i32 @vvv_foo(ptr noalias readonly captures(none) %in, ptr %out, float %scale)
; REPLAY-NOT: @__ig_
; REPLAY-AMDGPU: define amdgpu_kernel void @__ig_replay_setup(ptr %context) {
; REPLAY-NVPTX: define ptx_kernel void @__ig_replay_setup(ptr %context) {
; REPLAY-NEXT: entry:
; REPLAY-NEXT: call void @__ig_write_pointer_fields(ptr %context)
; REPLAY-NEXT: ret void
; REPLAY: define protected void @__ig_write_pointer_fields(ptr %context) {
; REPLAY: call ptr @find_slice{{[.]?}}1(ptr %context)
; REPLAY-AMDGPU: define amdgpu_kernel void @__ig_replay_entry(ptr %context) {
; REPLAY-NVPTX: define ptx_kernel void @__ig_replay_entry(ptr %context) {
; REPLAY-NEXT: entry:
; A local of an AMDGPU kernel is private memory, which the runtime takes as a
; generic pointer.
; REPLAY-AMDGPU-NEXT: %inputgen.slice = alloca ptr, align 8, addrspace(5)
; REPLAY-AMDGPU-NEXT: [[SLOT:%.*]] = addrspacecast ptr addrspace(5) %inputgen.slice to ptr
; REPLAY-AMDGPU-NEXT: %inputgen.arguments = call ptr @__ig_prepare_replay(ptr %context, i64 24, ptr [[SLOT]])
; REPLAY-NVPTX-NEXT: %inputgen.slice = alloca ptr, align 8
; REPLAY-NVPTX-NEXT: %inputgen.arguments = call ptr @__ig_prepare_replay(ptr %context, i64 24, ptr %inputgen.slice)
; REPLAY-NEXT: [[NULL:%.*]] = icmp eq ptr %inputgen.arguments, null
; REPLAY-NEXT: br i1 [[NULL]], label %inputgen.abort, label %inputgen.continue
; REPLAY: inputgen.abort:
; REPLAY-NEXT: ret void
; REPLAY: inputgen.continue:
; REPLAY-NEXT: [[A0:%.*]] = getelementptr inbounds i8, ptr %inputgen.arguments, i64 0
; REPLAY-NEXT: %in = load ptr, ptr [[A0]], align 8
; REPLAY-NEXT: [[A1:%.*]] = getelementptr inbounds i8, ptr %inputgen.arguments, i64 8
; REPLAY-NEXT: %out = load ptr, ptr [[A1]], align 8
; REPLAY-NEXT: [[A2:%.*]] = getelementptr inbounds i8, ptr %inputgen.arguments, i64 16
; REPLAY-NEXT: %scale = load float, ptr [[A2]], align 4
; REPLAY-NEXT: [[R:%.*]] = call i32 @vvv_foo(ptr %in, ptr %out, float %scale) [[NOINLINE:#[0-9]+]]
; REPLAY-NEXT: [[BITS:%.*]] = sext i32 [[R]] to i64
; REPLAY-NEXT: [[HIGH:%.*]] = ashr i64 [[BITS]], 63
; REPLAY-NEXT: [[SLICE:%.*]] = load ptr, ptr{{.*}} %inputgen.slice, align 8
; REPLAY-NEXT: call void @__ig_store_replay_result(ptr [[SLICE]], i64 [[BITS]], i64 [[HIGH]], i32 1)
; REPLAY-NEXT: ret void
; A name the module does not use; NVPTX names have no dot.
; REPLAY: define internal ptr @find_slice{{[.]?}}1(ptr %context) {
; REPLAY: attributes [[NOINLINE]] = { noinline }
; The program's flags and named metadata, and nothing of the runtime's.
; REPLAY: !llvm.module.flags = !{!0, !1}
; REPLAY: !user = !{!2}
; REPLAY: !llvm.ident = !{[[IDENT:![0-9]+]]}
; REPLAY-NOT: !runtime.only
; REPLAY-NOT: !llvm.dbg.cu
; REPLAY: !0 = !{i32 1, !"frame-pointer", i32 0}
; REPLAY: !2 = distinct !{i32 1}
; REPLAY: [[IDENT]] = !{!"program compiler"}

; GENERATE-NOT: warning:
; GENERATE-NOT: !invariant.load
; GENERATE-NOT: amdgpu-no-
; GENERATE: define internal i32 @find_slice(ptr noundef %p) {
; GENERATE: call ptr @__ig_pre_load(ptr %p,
; GENERATE: define hidden i32 @vvv_foo(ptr %in, ptr %out, float %scale) personality
; GENERATE-NOT: call void @llvm.memcpy
; GENERATE: call ptr @__ig_pre_store(ptr %out, i32 0, i64 8, i64 8, i32 4)
; GENERATE: call void @__ig_memset(ptr %tail, i32 0, i32 0, i64 8, i64 {{[0-9]+}}, i32 0)
; GENERATE: [[CHECKED:%.*]] = call ptr @__ig_pre_load(ptr %out, i32 0, i64 4, i64 4, i32 1,
; GENERATE: %old = atomicrmw add ptr [[CHECKED]], i32 1 seq_cst
; GENERATE: %c = invoke i32 @program_helper(ptr %in)
; GENERATE: call i32 @__ig_error_pending()
; GENERATE: define amdgpu_kernel void @__ig_entry(ptr %context)
