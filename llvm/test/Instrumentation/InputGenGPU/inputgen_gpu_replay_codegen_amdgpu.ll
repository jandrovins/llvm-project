; The replay image runs the code the program compiles to without InputGen: the
; assembly of each of the program's functions is the same from the module alone
; and from its replay image, where the pass added the kernels and the runtime
; functions. The generate image's is not. Comments are removed, since they name
; IR values. inputgen_gpu_replay_codegen_nvptx.ll is the same test for NVPTX.
; REQUIRES: amdgpu-registered-target
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -filetype=asm %s -o %t.original.s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=walk %s | llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -filetype=asm -o %t.replay.s
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu -inputgen-gpu-entry-function=walk %s | llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx90a -filetype=asm -o %t.generate.s
; RUN: grep -q '^__ig_replay_entry:' %t.replay.s
;
; RUN: sed -n -e '/^sum:/,/^\.Lfunc_end/p' %t.original.s | sed -e 's|[[:space:]]*;.*||' > %t.sum.original
; RUN: sed -n -e '/^sum:/,/^\.Lfunc_end/p' %t.replay.s | sed -e 's|[[:space:]]*;.*||' > %t.sum.replay
; RUN: sed -n -e '/^sum:/,/^\.Lfunc_end/p' %t.generate.s | sed -e 's|[[:space:]]*;.*||' > %t.sum.generate
; RUN: grep -q 's_setpc_b64' %t.sum.original
; RUN: diff %t.sum.original %t.sum.replay
; RUN: not diff %t.sum.original %t.sum.generate
;
; RUN: sed -n -e '/^walk:/,/^\.Lfunc_end/p' %t.original.s | sed -e 's|[[:space:]]*;.*||' > %t.walk.original
; RUN: sed -n -e '/^walk:/,/^\.Lfunc_end/p' %t.replay.s | sed -e 's|[[:space:]]*;.*||' > %t.walk.replay
; RUN: sed -n -e '/^walk:/,/^\.Lfunc_end/p' %t.generate.s | sed -e 's|[[:space:]]*;.*||' > %t.walk.generate
; RUN: grep -q 's_setpc_b64' %t.walk.original
; RUN: diff %t.walk.original %t.walk.replay
; RUN: not diff %t.walk.original %t.walk.generate

target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

%struct.Node = type { i32, ptr, ptr }

@Scale = internal constant [4 x i32] [i32 1, i32 2, i32 3, i32 5]

define internal i32 @sum(ptr noundef readonly captures(none) %values, i32 noundef %count) #0 {
entry:
  %empty = icmp slt i32 %count, 1
  br i1 %empty, label %done, label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %s = phi i32 [ 0, %entry ], [ %add, %loop ]
  %index = zext i32 %i to i64
  %slot = getelementptr inbounds i32, ptr %values, i64 %index
  %value = load i32, ptr %slot, align 4, !invariant.load !0
  %scale.slot = getelementptr inbounds [4 x i32], ptr @Scale, i64 0, i64 %index
  %scale = load i32, ptr %scale.slot, align 4
  %scaled = mul i32 %value, %scale
  %add = add i32 %s, %scaled
  %next = add i32 %i, 1
  %more = icmp slt i32 %next, %count
  br i1 %more, label %loop, label %done

done:
  %r = phi i32 [ 0, %entry ], [ %add, %loop ]
  ret i32 %r
}

define i32 @walk(ptr noundef readonly captures(none) %node, ptr noalias noundef %out) #0 {
entry:
  %null = icmp eq ptr %node, null
  br i1 %null, label %done, label %loop

loop:
  %n = phi ptr [ %node, %entry ], [ %next, %loop ]
  %s = phi i32 [ 0, %entry ], [ %add, %loop ]
  %count = load i32, ptr %n, align 8
  %values.slot = getelementptr inbounds %struct.Node, ptr %n, i64 0, i32 1
  %values = load ptr, ptr %values.slot, align 8
  %part = call i32 @sum(ptr %values, i32 %count)
  %add = add i32 %s, %part
  store i32 %add, ptr %out, align 4
  %next.slot = getelementptr inbounds %struct.Node, ptr %n, i64 0, i32 2
  %next = load ptr, ptr %next.slot, align 8
  %end = icmp eq ptr %next, null
  br i1 %end, label %done, label %loop

done:
  %r = phi i32 [ 0, %entry ], [ %add, %loop ]
  ret i32 %r
}

attributes #0 = { nounwind }

!0 = !{}
