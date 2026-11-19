; The program's own address-space conversions of a pointer that may be in the
; factory, in the generate image. Between generic (AS0) and global (AS1) memory
; a pointer token keeps its bits: the cast becomes a select between the bits
; as they are, for a value with tag 01 in bits 63:62, and the original cast,
; for anything else, since PTX defines cvta only for real addresses. Into any
; other address space (shared, cluster shared, constant), by addrspacecast or
; by inttoptr of a 64-bit integer, the pass first calls
; __ig_check_segment_cast, error 7 for a token, then checks the error. A cast
; of a local or a global variable, and CUDA's __cvta_generic_to_shared of a
; __shared__ variable, are left alone. The replay image keeps every cast.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; AMDGPU keeps locals in AS5, so its copy of the program makes the local there.
; RUN: sed -e 's/^  %local = alloca i32$/%local5 = alloca i32, addrspace(5)\n  %local = addrspacecast ptr addrspace(5) %local5 to ptr/' %s > %t.amdgpu.ll
; RUN: opt -mtriple=amdgcn-amd-amdhsa -data-layout=e-p:64:64-p5:32:32-i64:64-n32:64-A5 -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t.amdgpu.ll 2>&1 | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY

; CHECK-NOT: warning:
; CHECK-LABEL: define i32 @entry(
; Generic to global.
; CHECK: [[BITS:%.*]] = ptrtoint ptr %p to i64
; CHECK-NEXT: [[TOP:%.*]] = lshr i64 [[BITS]], 62
; CHECK-NEXT: [[TAGGED:%.*]] = icmp eq i64 [[TOP]], 1
; CHECK-NEXT: [[TOKEN:%.*]] = inttoptr i64 [[BITS]] to ptr addrspace(1)
; CHECK-NEXT: [[REAL:%.*]] = addrspacecast ptr %p to ptr addrspace(1)
; CHECK-NEXT: %toglobal = select i1 [[TAGGED]], ptr addrspace(1) [[TOKEN]], ptr addrspace(1) [[REAL]]
; CHECK: %x = load i32, ptr
; Global to generic, the mirror image.
; CHECK: [[GBITS:%.*]] = ptrtoint ptr addrspace(1) %g to i64
; CHECK: [[GTOKEN:%.*]] = inttoptr i64 [[GBITS]] to ptr
; CHECK-NEXT: [[GREAL:%.*]] = addrspacecast ptr addrspace(1) %g to ptr
; CHECK-NEXT: %togeneric = select i1 {{%.*}}, ptr [[GTOKEN]], ptr [[GREAL]]
; CHECK-NEXT: call ptr @__ig_pre_load(ptr %togeneric, i32 0,
; A global variable mixed with a pointer that may be input.
; CHECK: %devgen = addrspacecast ptr addrspace(1) @dev to ptr
; CHECK-NEXT: %mixed = select i1 %c, ptr %p, ptr %devgen
; CHECK: [[MREAL:%.*]] = addrspacecast ptr %mixed to ptr addrspace(1)
; CHECK-NEXT: %mixedg = select i1 {{%.*}}, ptr addrspace(1) {{%.*}}, ptr addrspace(1) [[MREAL]]
; The same back to generic.
; CHECK: [[MBREAL:%.*]] = addrspacecast ptr addrspace(1) %mixedg2 to ptr
; CHECK-NEXT: %mixedback = select i1 {{%.*}}, ptr {{%.*}}, ptr [[MBREAL]]
; A local is never in the factory.
; CHECK: %localg = addrspacecast ptr %local to ptr addrspace(1)
; CHECK-NEXT: %w = load i32, ptr addrspace(1) %localg
; Shared, cluster shared and constant: checked first.
; CHECK: call void @__ig_check_segment_cast(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %shared = addrspacecast ptr %p to ptr addrspace(3)
; CHECK: call void @__ig_check_segment_cast(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %cluster = addrspacecast ptr %p to ptr addrspace(7)
; CHECK: call void @__ig_check_segment_cast(ptr %p)
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %const = addrspacecast ptr %p to ptr addrspace(4)
; An integer made into a shared pointer.
; CHECK: [[RAW:%.*]] = inttoptr i64 %bits to ptr
; CHECK-NEXT: call void @__ig_check_segment_cast(ptr [[RAW]])
; CHECK-NEXT: call i32 @__ig_error_pending()
; CHECK: %rebuilt = inttoptr i64 %bits to ptr addrspace(3)
; __cvta_generic_to_shared of a __shared__ variable.
; CHECK-NOT: __ig_check_segment_cast
; CHECK: %smemgen = addrspacecast ptr addrspace(3) @smem to ptr
; CHECK-NEXT: %cvta = addrspacecast ptr %smemgen to ptr addrspace(3)
; CHECK-LABEL: define {{.*}} @__ig_entry(

; REPLAY-NOT: warning:
; REPLAY-LABEL: define i32 @entry(
; REPLAY-NOT: __ig_
; REPLAY: %toglobal = addrspacecast ptr %p to ptr addrspace(1)
; REPLAY: %togeneric = addrspacecast ptr addrspace(1) %g to ptr
; REPLAY: %mixedg = addrspacecast ptr %mixed to ptr addrspace(1)
; REPLAY: %shared = addrspacecast ptr %p to ptr addrspace(3)
; REPLAY: %rebuilt = inttoptr i64 %bits to ptr addrspace(3)
; REPLAY: ret i32

@dev = addrspace(1) global i32 0
@smem = addrspace(3) global [4 x i32] poison

define i32 @entry(ptr %p, ptr addrspace(1) %g, i1 %c) {
  %local = alloca i32
  %toglobal = addrspacecast ptr %p to ptr addrspace(1)
  %x = load i32, ptr addrspace(1) %toglobal
  %togeneric = addrspacecast ptr addrspace(1) %g to ptr
  %y = load i32, ptr %togeneric
  %devgen = addrspacecast ptr addrspace(1) @dev to ptr
  %mixed = select i1 %c, ptr %p, ptr %devgen
  %mixedg = addrspacecast ptr %mixed to ptr addrspace(1)
  %z = load i32, ptr addrspace(1) %mixedg
  %mixedg2 = select i1 %c, ptr addrspace(1) %g, ptr addrspace(1) @dev
  %mixedback = addrspacecast ptr addrspace(1) %mixedg2 to ptr
  %v = load i32, ptr %mixedback
  %localg = addrspacecast ptr %local to ptr addrspace(1)
  %w = load i32, ptr addrspace(1) %localg
  %shared = addrspacecast ptr %p to ptr addrspace(3)
  %s = load i32, ptr addrspace(3) %shared
  %cluster = addrspacecast ptr %p to ptr addrspace(7)
  %tbits = ptrtoint ptr addrspace(7) %cluster to i64
  %t = trunc i64 %tbits to i32
  %const = addrspacecast ptr %p to ptr addrspace(4)
  %kbits = ptrtoint ptr addrspace(4) %const to i64
  %k = trunc i64 %kbits to i32
  %bits = ptrtoint ptr %p to i64
  %rebuilt = inttoptr i64 %bits to ptr addrspace(3)
  %b = load i32, ptr addrspace(3) %rebuilt
  %smemgen = addrspacecast ptr addrspace(3) @smem to ptr
  %cvta = addrspacecast ptr %smemgen to ptr addrspace(3)
  %u = load i32, ptr addrspace(3) %cvta
  %r1 = add i32 %x, %y
  %r2 = add i32 %r1, %z
  %r3 = add i32 %r2, %v
  %r4 = add i32 %r3, %w
  %r5 = add i32 %r4, %u
  %r6 = add i32 %r5, %s
  %r7 = add i32 %r6, %t
  %r8 = add i32 %r7, %k
  %r9 = add i32 %r8, %b
  ret i32 %r9
}
