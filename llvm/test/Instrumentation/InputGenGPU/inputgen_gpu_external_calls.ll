; Code the pass cannot instrument is rejected, in both images and whatever its
; operands, since in the generate image it could use any value as an address,
; read a pointer token from memory or a global it names, or get one split into
; halves: a call to a declaration (with a pointer, a local, an integer or no
; argument), an available_externally body (replaced at link time), as a
; callee or as the entry function, device
; printf, assert and heap functions by name even when a library defines them,
; inline asm and callbr, and an indirect call that may reach a declaration. An
; indirect call whose targets are all defined is a call of instrumented code,
; and may take a pointer that may be input. The other forms rejected at the
; boundary are here too: memory intrinsics that access memory other than
; through a scalar pointer (masked and vector-predicated accesses, a vector of
; pointers as in a histogram update, an AMDGPU buffer descriptor), va_arg, an
; intrinsic given a pointer that may be input, a vector address-space cast out
; of generic memory, a shared pointer read from memory that may be input, a
; vector or an integer wider than 64 bits converted into a shared pointer, a
; vector of shared pointers read from generic memory,
; memory that may be input passed by value, a call back into an entry function
; that takes arguments by value, a by-value argument's address cast into
; private memory, and a datalayout whose generic or global
; pointers are not 64-bit little-endian. An entry function's by-value argument
; is passed by reference in the generate image, so that its reads get
; callbacks; the replay image keeps the copy.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/declared-pointer.ll 2>&1 | FileCheck %s --check-prefix=DECLARED_POINTER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/declared-pointer.ll 2>&1 | FileCheck %s --check-prefix=DECLARED_POINTER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/declared-local.ll 2>&1 | FileCheck %s --check-prefix=DECLARED_LOCAL --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/declared-local.ll 2>&1 | FileCheck %s --check-prefix=DECLARED_LOCAL --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/declared-integer.ll 2>&1 | FileCheck %s --check-prefix=DECLARED_INTEGER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/declared-integer.ll 2>&1 | FileCheck %s --check-prefix=DECLARED_INTEGER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/declared-none.ll 2>&1 | FileCheck %s --check-prefix=DECLARED_NONE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/declared-none.ll 2>&1 | FileCheck %s --check-prefix=DECLARED_NONE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/available-externally.ll 2>&1 | FileCheck %s --check-prefix=AVAILABLE_EXTERNALLY --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/available-externally.ll 2>&1 | FileCheck %s --check-prefix=AVAILABLE_EXTERNALLY --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/assert.ll 2>&1 | FileCheck %s --check-prefix=ASSERT --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/assert.ll 2>&1 | FileCheck %s --check-prefix=ASSERT --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/vprintf.ll 2>&1 | FileCheck %s --check-prefix=VPRINTF --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/vprintf.ll 2>&1 | FileCheck %s --check-prefix=VPRINTF --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/defined-printf.ll 2>&1 | FileCheck %s --check-prefix=DEFINED_PRINTF --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/defined-printf.ll 2>&1 | FileCheck %s --check-prefix=DEFINED_PRINTF --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/defined-malloc.ll 2>&1 | FileCheck %s --check-prefix=DEFINED_MALLOC --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/defined-malloc.ll 2>&1 | FileCheck %s --check-prefix=DEFINED_MALLOC --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/inline-asm.ll 2>&1 | FileCheck %s --check-prefix=INLINE_ASM --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/inline-asm.ll 2>&1 | FileCheck %s --check-prefix=INLINE_ASM --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/callbr.ll 2>&1 | FileCheck %s --check-prefix=CALLBR --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/callbr.ll 2>&1 | FileCheck %s --check-prefix=CALLBR --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/indirect-declared.ll 2>&1 | FileCheck %s --check-prefix=INDIRECT_DECLARED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/indirect-declared.ll 2>&1 | FileCheck %s --check-prefix=INDIRECT_DECLARED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/masked-gather.ll 2>&1 | FileCheck %s --check-prefix=MASKED_GATHER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/masked-gather.ll 2>&1 | FileCheck %s --check-prefix=MASKED_GATHER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/vp-load.ll 2>&1 | FileCheck %s --check-prefix=VP_LOAD --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/vp-load.ll 2>&1 | FileCheck %s --check-prefix=VP_LOAD --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/intrinsic-pointer.ll 2>&1 | FileCheck %s --check-prefix=INTRINSIC_POINTER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/intrinsic-pointer.ll 2>&1 | FileCheck %s --check-prefix=INTRINSIC_POINTER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/vector-cast.ll 2>&1 | FileCheck %s --check-prefix=VECTOR_CAST --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/vector-cast.ll 2>&1 | FileCheck %s --check-prefix=VECTOR_CAST --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/shared-field.ll 2>&1 | FileCheck %s --check-prefix=SHARED_FIELD --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/shared-field.ll 2>&1 | FileCheck %s --check-prefix=SHARED_FIELD --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/byval-helper.ll 2>&1 | FileCheck %s --check-prefix=BYVAL_HELPER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/byval-helper.ll 2>&1 | FileCheck %s --check-prefix=BYVAL_HELPER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/big-endian.ll 2>&1 | FileCheck %s --check-prefix=BIG_ENDIAN --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/big-endian.ll 2>&1 | FileCheck %s --check-prefix=BIG_ENDIAN --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/vp-load-ff.ll 2>&1 | FileCheck %s --check-prefix=VP_LOAD_FF --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/vp-load-ff.ll 2>&1 | FileCheck %s --check-prefix=VP_LOAD_FF --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/histogram.ll 2>&1 | FileCheck %s --check-prefix=HISTOGRAM --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/histogram.ll 2>&1 | FileCheck %s --check-prefix=HISTOGRAM --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/buffer.ll 2>&1 | FileCheck %s --check-prefix=BUFFER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/buffer.ll 2>&1 | FileCheck %s --check-prefix=BUFFER --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/va-arg.ll 2>&1 | FileCheck %s --check-prefix=VA_ARG --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/va-arg.ll 2>&1 | FileCheck %s --check-prefix=VA_ARG --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/vector-inttoptr.ll 2>&1 | FileCheck %s --check-prefix=VECTOR_INTTOPTR --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/vector-inttoptr.ll 2>&1 | FileCheck %s --check-prefix=VECTOR_INTTOPTR --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/vector-reload.ll 2>&1 | FileCheck %s --check-prefix=VECTOR_RELOAD --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/vector-reload.ll 2>&1 | FileCheck %s --check-prefix=VECTOR_RELOAD --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/wide-inttoptr.ll 2>&1 | FileCheck %s --check-prefix=WIDE_INTTOPTR --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/wide-inttoptr.ll 2>&1 | FileCheck %s --check-prefix=WIDE_INTTOPTR --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/byval-private.ll 2>&1 | FileCheck %s --check-prefix=BYVAL_PRIVATE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/byval-private.ll 2>&1 | FileCheck %s --check-prefix=BYVAL_PRIVATE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/available-entry.ll 2>&1 | FileCheck %s --check-prefix=AVAILABLE_ENTRY --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/available-entry.ll 2>&1 | FileCheck %s --check-prefix=AVAILABLE_ENTRY --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=malloc -S %t/defined-malloc.ll 2>&1 | FileCheck %s --check-prefix=MALLOC_ENTRY --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %t/byval-recursion.ll 2>&1 | FileCheck %s --check-prefix=BYVAL_RECURSION --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/byval-recursion.ll 2>&1 | FileCheck %s --check-prefix=BYVAL_RECURSION --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/byval-entry.ll 2>&1 | FileCheck %s --check-prefix=BYVAL_ENTRY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %t/byval-entry.ll 2>&1 | FileCheck %s --check-prefix=BYVAL_REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %t/indirect-defined.ll 2>&1 | FileCheck %s --check-prefix=INDIRECT_DEFINED --implicit-check-not=warning:

; DECLARED_POINTER: warning: InputGen GPU does not support calling 'external', which it cannot instrument, in 'entry'
; DECLARED_LOCAL: warning: InputGen GPU does not support calling 'external', which it cannot instrument, in 'entry'
; DECLARED_INTEGER: warning: InputGen GPU does not support calling 'scalar', which it cannot instrument, in 'entry'
; DECLARED_NONE: warning: InputGen GPU does not support calling 'nothing', which it cannot instrument, in 'entry'
; AVAILABLE_EXTERNALLY: warning: InputGen GPU does not support calling 'inlined', which it cannot instrument, in 'entry'
; ASSERT: warning: InputGen GPU does not support calling '__assertfail', which it cannot instrument, in 'entry'
; VPRINTF: warning: InputGen GPU does not support calling 'vprintf', which it cannot instrument, in 'entry'
; DEFINED_PRINTF: warning: InputGen GPU does not support calling '__ockl_printf_begin', which it cannot instrument, in 'entry'
; DEFINED_MALLOC: warning: InputGen GPU does not support calling 'malloc', which it cannot instrument, in 'entry'
; INLINE_ASM: warning: InputGen GPU does not support inline assembly in 'entry'
; CALLBR: warning: InputGen GPU does not support inline assembly in 'entry'
; INDIRECT_DECLARED: warning: InputGen GPU does not support calling 'declared', which it cannot instrument, in 'entry'
; MASKED_GATHER: warning: InputGen GPU does not support the memory intrinsic 'llvm.masked.gather.v2i32.v2p0' in 'entry'
; VP_LOAD: warning: InputGen GPU does not support the memory intrinsic 'llvm.vp.load.v2i32.p0' in 'entry'
; VP_LOAD_FF: warning: InputGen GPU does not support the memory intrinsic 'llvm.vp.load.ff.v2i32.p0' in 'entry'
; HISTOGRAM: warning: InputGen GPU does not support the memory intrinsic 'llvm.experimental.vector.histogram.add.v2p0.i32' in 'entry'
; BUFFER: warning: InputGen GPU does not support the memory intrinsic 'llvm.amdgcn.raw.buffer.load.i32' in 'entry'
; VA_ARG: warning: InputGen GPU does not support va_arg in 'entry'
; VECTOR_INTTOPTR: warning: InputGen GPU does not support converting a vector or an integer wider than 64 bits into a pointer outside the generic and global address spaces in 'entry'
; VECTOR_RELOAD: warning: InputGen GPU does not support reading a vector or aggregate of pointers outside the generic and global address spaces from generic or global memory in 'entry'
; WIDE_INTTOPTR: warning: InputGen GPU does not support converting a vector or an integer wider than 64 bits into a pointer outside the generic and global address spaces in 'entry'
; INTRINSIC_POINTER: warning: InputGen GPU does not support passing a pointer that may be input to the intrinsic 'llvm.prefetch.p0' in 'entry'
; VECTOR_CAST: warning: InputGen GPU does not support a vector address-space cast of generic or global pointers in 'entry'
; SHARED_FIELD: warning: InputGen GPU does not support reading a pointer outside the generic and global address spaces from memory that may be input in 'entry'
; BYVAL_HELPER: warning: InputGen GPU does not support passing memory that may be input by value in 'entry'
; BIG_ENDIAN: warning: InputGen GPU requires 64-bit little-endian generic and global pointers
; AVAILABLE_ENTRY: warning: inputgen entry function 'entry' was not found or is only a declaration
; MALLOC_ENTRY: warning: InputGen GPU does not support 'malloc' as the entry function
; BYVAL_PRIVATE: warning: InputGen GPU does not support converting the address of a by-value argument of 'entry' into a shared, private or constant pointer
; BYVAL_RECURSION: warning: InputGen GPU does not support calling 'entry', which takes arguments by value, from code it reaches

; The generate image reads the struct through the entry argument, with
; callbacks; the program's own kernel calls it without the attribute too.
; BYVAL_ENTRY-LABEL: define i32 @entry(ptr %s)
; BYVAL_ENTRY: call ptr @__ig_pre_load(ptr %s, i32 0, i64 4,
; BYVAL_ENTRY-LABEL: define ptx_kernel void @kernel(
; BYVAL_ENTRY: call i32 @entry(ptr %s)
; BYVAL_ENTRY: define ptx_kernel void @__ig_entry(
; BYVAL_REPLAY-LABEL: define i32 @entry(ptr byval(%struct) %s)
; BYVAL_REPLAY: call i32 @entry(ptr byval(%struct) %s)

; The table's targets are instrumented, and the call checks the error after.
; INDIRECT_DEFINED-LABEL: define internal i32 @first(
; INDIRECT_DEFINED: call ptr @__ig_pre_load(ptr %p,
; INDIRECT_DEFINED-LABEL: define internal i32 @second(
; INDIRECT_DEFINED: call ptr @__ig_pre_load(ptr %p,
; INDIRECT_DEFINED-LABEL: define i32 @entry(
; INDIRECT_DEFINED: %r = call i32 %callee(ptr %p)
; INDIRECT_DEFINED-NEXT: call i32 @__ig_error_pending()
; INDIRECT_DEFINED: define ptx_kernel void @__ig_entry(

;--- declared-pointer.ll
declare void @external(ptr)
define void @entry(ptr %p) {
  call void @external(ptr %p)
  ret void
}

;--- declared-local.ll
declare void @external(ptr)
define void @entry() {
  %local = alloca i32
  call void @external(ptr %local)
  ret void
}

;--- declared-integer.ll
declare i64 @scalar(i64)
define i64 @entry(i64 %x) {
  %r = call i64 @scalar(i64 %x)
  ret i64 %r
}

;--- declared-none.ll
declare void @nothing()
define void @entry() {
  call void @nothing()
  ret void
}

;--- available-externally.ll
define available_externally i32 @inlined(i32 %x) {
  ret i32 %x
}
define i32 @entry(i32 %x) {
  %r = call i32 @inlined(i32 %x)
  ret i32 %r
}

;--- assert.ll
@message = private constant [6 x i8] c"x > 0\00"
@file = private constant [4 x i8] c"a.c\00"
@function = private constant [6 x i8] c"entry\00"
declare void @__assertfail(ptr, ptr, i32, ptr, i64)
define void @entry(i32 %x) {
  %ok = icmp sgt i32 %x, 0
  br i1 %ok, label %done, label %fail
fail:
  call void @__assertfail(ptr @message, ptr @file, i32 3, ptr @function, i64 1)
  br label %done
done:
  ret void
}

;--- vprintf.ll
@format = private constant [4 x i8] c"hi\0A\00"
declare i32 @vprintf(ptr, ptr)
define void @entry() {
  %r = call i32 @vprintf(ptr @format, ptr null)
  ret void
}

;--- defined-printf.ll
define i64 @__ockl_printf_begin(i64 %version) {
  ret i64 %version
}
define void @entry() {
  %desc = call i64 @__ockl_printf_begin(i64 0)
  ret void
}

;--- defined-malloc.ll
define ptr @malloc(i64 %size) {
  ret ptr null
}
define void @entry(i64 %n) {
  %m = call ptr @malloc(i64 %n)
  ret void
}

;--- inline-asm.ll
define i32 @entry(i32 %x) {
  %r = call i32 asm "mov.u32 $0, $1;", "=r,r"(i32 %x)
  ret i32 %r
}

;--- callbr.ll
define void @entry() {
  callbr void asm "", "!i"() to label %normal [label %other]
normal:
  ret void
other:
  ret void
}

;--- indirect-declared.ll
@table = internal constant [2 x ptr] [ptr @defined, ptr @declared]
declare i32 @declared(ptr)
define internal i32 @defined(ptr %p) {
  ret i32 0
}
define i32 @entry(ptr %p, i1 %c) {
  %index = zext i1 %c to i64
  %slot = getelementptr [2 x ptr], ptr @table, i64 0, i64 %index
  %callee = load ptr, ptr %slot, align 8
  %r = call i32 %callee(ptr %p)
  ret i32 %r
}

;--- indirect-defined.ll
@table = internal constant [2 x ptr] [ptr @first, ptr @second]
define internal i32 @first(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}
define internal i32 @second(ptr %p) {
  %v = load i32, ptr %p, align 4
  %w = add i32 %v, 1
  ret i32 %w
}
define i32 @entry(ptr %p, i1 %c) {
  %index = zext i1 %c to i64
  %slot = getelementptr [2 x ptr], ptr @table, i64 0, i64 %index
  %callee = load ptr, ptr %slot, align 8
  %r = call i32 %callee(ptr %p)
  ret i32 %r
}

;--- masked-gather.ll
define <2 x i32> @entry(ptr %p) {
  %lanes = insertelement <2 x ptr> poison, ptr %p, i64 0
  %all = shufflevector <2 x ptr> %lanes, <2 x ptr> poison, <2 x i32> zeroinitializer
  %v = call <2 x i32> @llvm.masked.gather.v2i32.v2p0(<2 x ptr> align 4 %all, <2 x i1> <i1 true, i1 false>, <2 x i32> zeroinitializer)
  ret <2 x i32> %v
}

;--- vp-load.ll
define void @entry(i32 %n) {
  %local = alloca [2 x i32]
  %v = call <2 x i32> @llvm.vp.load.v2i32.p0(ptr align 4 %local, <2 x i1> <i1 true, i1 true>, i32 %n)
  ret void
}

;--- intrinsic-pointer.ll
define void @entry(ptr %p) {
  call void @llvm.prefetch.p0(ptr %p, i32 0, i32 3, i32 1)
  ret void
}

;--- vector-cast.ll
define i32 @entry(ptr %p) {
  %lanes = insertelement <2 x ptr> poison, ptr %p, i64 0
  %global = addrspacecast <2 x ptr> %lanes to <2 x ptr addrspace(1)>
  %lane = extractelement <2 x ptr addrspace(1)> %global, i64 0
  %v = load i32, ptr addrspace(1) %lane, align 4
  ret i32 %v
}

;--- shared-field.ll
define i32 @entry(ptr %p) {
  %shared = load ptr addrspace(3), ptr %p, align 8
  %v = load i32, ptr addrspace(3) %shared, align 4
  ret i32 %v
}

;--- byval-helper.ll
%struct = type { i32, i32 }
define internal i32 @helper(ptr byval(%struct) %s) {
  %v = load i32, ptr %s, align 4
  ret i32 %v
}
define i32 @entry(ptr %p) {
  %r = call i32 @helper(ptr byval(%struct) %p)
  ret i32 %r
}

;--- byval-entry.ll
%struct = type { i32, i32 }
define i32 @entry(ptr byval(%struct) %s) {
  %v = load i32, ptr %s, align 4
  ret i32 %v
}
define ptx_kernel void @kernel(ptr byval(%struct) %s) {
  %r = call i32 @entry(ptr byval(%struct) %s)
  ret void
}

;--- byval-recursion.ll
%struct = type { i32, i32 }
define i32 @entry(ptr byval(%struct) %s, i1 %again) {
  %v = load i32, ptr %s, align 4
  br i1 %again, label %recurse, label %done
recurse:
  %r = call i32 @entry(ptr byval(%struct) %s, i1 false)
  ret i32 %r
done:
  ret i32 %v
}

;--- big-endian.ll
target datalayout = "E-p:64:64"
define void @entry() {
  ret void
}

;--- available-entry.ll
define available_externally i32 @entry(ptr %p) {
  %v = load i32, ptr %p, align 4
  ret i32 %v
}

;--- vp-load-ff.ll
define void @entry(i32 %n) {
  %local = alloca [2 x i32]
  %v = call { <2 x i32>, i32 } @llvm.vp.load.ff.v2i32.p0(ptr align 4 %local, <2 x i1> <i1 true, i1 true>, i32 %n)
  ret void
}

;--- histogram.ll
define void @entry(ptr %p) {
  %lanes = insertelement <2 x ptr> poison, ptr %p, i64 0
  call void @llvm.experimental.vector.histogram.add.v2p0.i32(<2 x ptr> %lanes, i32 1, <2 x i1> <i1 true, i1 false>)
  ret void
}

;--- buffer.ll
define i32 @entry(<4 x i32> %rsrc) {
  %v = call i32 @llvm.amdgcn.raw.buffer.load.i32(<4 x i32> %rsrc, i32 0, i32 0, i32 0)
  ret i32 %v
}

;--- va-arg.ll
define i32 @entry(ptr %p) {
  %v = va_arg ptr %p, i32
  ret i32 %v
}

;--- vector-inttoptr.ll
define i32 @entry(<2 x i64> %bits) {
  %lanes = inttoptr <2 x i64> %bits to <2 x ptr addrspace(3)>
  %lane = extractelement <2 x ptr addrspace(3)> %lanes, i64 0
  %v = load i32, ptr addrspace(3) %lane, align 4
  ret i32 %v
}

;--- vector-reload.ll
; An input struct's shared-pointer field copied as an integer into a local,
; then read back as a vector of shared pointers.
define void @copy(ptr %dst, ptr %src) noinline {
  %bits = load i64, ptr %src, align 8
  store i64 %bits, ptr %dst, align 8
  ret void
}
define i32 @entry(ptr %src) {
  %local = alloca [2 x ptr addrspace(3)], align 16
  call void @copy(ptr %local, ptr %src)
  %lanes = load <2 x ptr addrspace(3)>, ptr %local, align 16
  %lane = extractelement <2 x ptr addrspace(3)> %lanes, i32 0
  %v = load i32, ptr addrspace(3) %lane, align 4
  ret i32 %v
}

;--- wide-inttoptr.ll
define i32 @entry(i128 %bits) {
  %shared = inttoptr i128 %bits to ptr addrspace(3)
  %v = load i32, ptr addrspace(3) %shared, align 4
  ret i32 %v
}

;--- byval-private.ll
%struct.S = type { [8 x i32] }
define internal i32 @read_local(ptr addrspace(5) %p) {
  %v = load volatile i32, ptr addrspace(5) %p, align 4
  ret i32 %v
}
define i32 @entry(ptr byval(%struct.S) align 4 %s) {
  store i32 7, ptr %s, align 4
  %private = addrspacecast ptr %s to ptr addrspace(5)
  %r = call i32 @read_local(ptr addrspace(5) %private)
  ret i32 %r
}
