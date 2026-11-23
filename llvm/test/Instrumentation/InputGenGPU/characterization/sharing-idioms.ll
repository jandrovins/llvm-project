; Each idiom can serve as the entry of an instrumented image. In native
; replay the program retains its atomic orderings, fences and warp operations.
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=counter_slot -S %s | FileCheck %s --check-prefix=ACCEPT
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=warp_agg -S %s | FileCheck %s --check-prefix=ACCEPT
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=last_team -S %s | FileCheck %s --check-prefix=ACCEPT
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=cas_claim -S %s | FileCheck %s --check-prefix=ACCEPT
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=fence_seq -S %s | FileCheck %s --check-prefix=ACCEPT
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=last_team -S %s | FileCheck %s
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=warp_agg -S %s | FileCheck %s
;
; ACCEPT: define ptx_kernel void @__ig_entry(
;
; CHECK-LABEL: define i32 @counter_slot(
; CHECK: atomicrmw add ptr %Count, i32 1 monotonic
; CHECK: store i32 %V, ptr %arrayidx
; CHECK-LABEL: define i32 @warp_agg(
; CHECK: call i32 @llvm.nvvm.vote.ballot.sync(i32 -1, i1 true)
; CHECK: atomicrmw add ptr %Count, i32 {{%.*}} monotonic
; CHECK: call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 %Base.0, i32 0, i32 31)
; CHECK-LABEL: define i32 @last_team(
; CHECK: store i32 1, ptr %arrayidx
; CHECK-NEXT: tail call void @llvm.nvvm.membar.gl()
; CHECK-NEXT: {{%.*}} = atomicrmw add ptr %Done, i32 1 acq_rel
; CHECK-NEXT: tail call void @llvm.nvvm.barrier.cta.sync.all(i32 0)
; CHECK: load i32, ptr %Partials
; CHECK-LABEL: define i32 @cas_claim(
; CHECK: cmpxchg ptr %arrayidx, i32 0, i32 1 monotonic monotonic
; CHECK-LABEL: define i32 @fence_seq(
; CHECK: fence seq_cst
; CHECK-NEXT: {{%.*}} = load atomic i32, ptr %Flag acquire
; CHECK: define ptx_kernel void @__ig_replay_entry(

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define i32 @counter_slot(ptr noundef %Out, ptr noundef %Count, i32 noundef %V) {
entry:
  %0 = atomicrmw add ptr %Count, i32 1 monotonic, align 4
  %idxprom = sext i32 %0 to i64
  %arrayidx = getelementptr inbounds [4 x i8], ptr %Out, i64 %idxprom
  store i32 %V, ptr %arrayidx, align 4
  ret i32 %0
}

define i32 @warp_agg(ptr noundef %Count) #0 {
entry:
  %0 = tail call i32 @llvm.nvvm.vote.ballot.sync(i32 -1, i1 true)
  %1 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %and = and i32 %1, 31
  %cmp = icmp eq i32 %and, 0
  br i1 %cmp, label %if.then, label %if.end

if.then:
  %2 = tail call i32 @llvm.ctpop.i32(i32 %0)
  %3 = atomicrmw add ptr %Count, i32 %2 monotonic, align 4
  br label %if.end

if.end:
  %Base.0 = phi i32 [ %3, %if.then ], [ 0, %entry ]
  %4 = tail call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 %Base.0, i32 0, i32 31)
  ret i32 %4
}

define i32 @last_team(ptr noundef %Partials, ptr noundef %Done) #0 {
entry:
  %0 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %idxprom = zext nneg i32 %0 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %Partials, i64 %idxprom
  store i32 1, ptr %arrayidx, align 4
  tail call void @llvm.nvvm.membar.gl()
  %1 = atomicrmw add ptr %Done, i32 1 acq_rel, align 4
  tail call void @llvm.nvvm.barrier.cta.sync.all(i32 0)
  %2 = tail call i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()
  %sub = add nsw i32 %2, -1
  %cmp = icmp eq i32 %1, %sub
  br i1 %cmp, label %cond.true, label %cond.end

cond.true:
  %3 = load i32, ptr %Partials, align 4
  br label %cond.end

cond.end:
  %cond = phi i32 [ %3, %cond.true ], [ 0, %entry ]
  ret i32 %cond
}

define i32 @cas_claim(ptr noundef %Visited, i32 noundef %V) {
entry:
  %idxprom = sext i32 %V to i64
  %arrayidx = getelementptr inbounds [4 x i8], ptr %Visited, i64 %idxprom
  %0 = cmpxchg ptr %arrayidx, i32 0, i32 1 monotonic monotonic, align 4
  %1 = extractvalue { i32, i1 } %0, 1
  %conv = zext i1 %1 to i32
  ret i32 %conv
}

define i32 @fence_seq(ptr noundef %Flag) {
entry:
  fence seq_cst
  %0 = load atomic i32, ptr %Flag acquire, align 4
  ret i32 %0
}

declare i32 @llvm.nvvm.vote.ballot.sync(i32, i1) #1
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.ctpop.i32(i32)
declare i32 @llvm.nvvm.shfl.sync.idx.i32(i32, i32, i32, i32) #1
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare void @llvm.nvvm.membar.gl()
declare void @llvm.nvvm.barrier.cta.sync.all(i32) #1
declare i32 @llvm.nvvm.read.ptx.sreg.nctaid.x()

attributes #0 = { convergent }
attributes #1 = { convergent nocallback nounwind }
