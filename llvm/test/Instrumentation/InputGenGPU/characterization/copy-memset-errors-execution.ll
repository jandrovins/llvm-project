; A failed typed copy must not write a partial destination. A failed memset
; must not write anything: the generate image's memset is __ig_memset, which
; writes the range itself, and the mock here writes it only when it does not
; fail, after recording the byte and the length it was given. In either case
; the caller must stop before its next external side effect. Successful
; operations must still run that side effect. Observers and callbacks are
; linked after instrumentation.
; RUN: split-file %s %t
; RUN: opt -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry %t/program.ll -o %t/instrumented.bc
; RUN: llvm-extract --delete --func=__ig_entry --func=observe %t/instrumented.bc -o %t/functions.bc
; RUN: llvm-link %t/functions.bc %t/harness.ll -o %t/linked.bc
; RUN: opt -mtriple=x86_64-unknown-linux-gnu --data-layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128" %t/linked.bc -o %t/host.bc
; RUN: %lli %t/host.bc
; REQUIRES: native, target-x86_64, system-linux, object-emission

;--- program.ll
target triple = "nvptx64-nvidia-cuda"
define void @observe() {
  ret void
}
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)

define internal void @copy(ptr %d, ptr %s) {
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %d, ptr align 4 %s, i64 8, i1 false), !tbaa.struct !0
  ret void
}
define internal void @fill(ptr %d) {
  call void @llvm.memset.p0.i64(ptr align 4 %d, i8 0, i64 8, i1 false)
  ret void
}
define void @entry(ptr %d, ptr %s, i1 %memset) {
  br i1 %memset, label %set, label %transfer
set:
  call void @fill(ptr %d)
  br label %done
transfer:
  call void @copy(ptr %d, ptr %s)
  br label %done
done:
  call void @observe()
  ret void
}
!0 = !{i64 0, i64 4, !1, i64 4, i64 4, !1}
!1 = !{!2, !2, i64 0}
!2 = !{!"int", !3, i64 0}
!3 = !{!"omnipotent char", !4, i64 0}
!4 = !{!"Simple C/C++ TBAA"}

;--- harness.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@pending = internal global i32 0
@fail = internal global i1 false
@observations = internal global i32 0
@source = internal global [2 x i32] [i32 11, i32 22], align 8
@dest = internal global [2 x i32] [i32 77, i32 88], align 8

declare void @entry(ptr, ptr, i1)
define ptr @__ig_pre_load(ptr %p, i32 %as, i64 %size, i64 %align,
                          i32 %kind, i64 %min, i64 %max) {
  %fail = load i1, ptr @fail
  %second = icmp eq ptr %p, getelementptr ([2 x i32], ptr @source, i64 0, i64 1)
  %bad = and i1 %fail, %second
  %error = zext i1 %bad to i32
  store i32 %error, ptr @pending
  ret ptr %p
}
define ptr @__ig_pre_store(ptr %p, i32 %as, i64 %size, i64 %align, i32 %kind) {
  ret ptr %p
}
@filled = internal global i64 0
define void @__ig_memset(ptr %p, i32 %as, i32 %value, i64 %size,
                         i64 %alignment, i32 %volatile) {
  %fail = load i1, ptr @fail
  %error = zext i1 %fail to i32
  store i32 %error, ptr @pending
  ; The byte and the length as the program's memset had them, not volatile.
  %value64 = zext i32 %value to i64
  %flags = shl i64 %value64, 40
  %withVolatile = zext i32 %volatile to i64
  %v = shl i64 %withVolatile, 32
  %a = or i64 %flags, %v
  %all = or i64 %a, %size
  store i64 %all, ptr @filled
  br i1 %fail, label %done, label %write
write:
  %byte = trunc i32 %value to i8
  call void @llvm.memset.p0.i64(ptr %p, i8 %byte, i64 %size, i1 false)
  br label %done
done:
  ret void
}
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
define i32 @__ig_error_pending() {
  %error = load i32, ptr @pending
  ret i32 %error
}
define void @observe() {
  %old = load i32, ptr @observations
  %new = add i32 %old, 1
  store i32 %new, ptr @observations
  ret void
}
define i1 @check(i1 %memset, i1 %fail, i32 %expected0, i32 %expected1) {
  store i32 0, ptr @pending
  store i32 0, ptr @observations
  store i1 %fail, ptr @fail
  store i32 77, ptr @dest
  store i32 88, ptr getelementptr ([2 x i32], ptr @dest, i64 0, i64 1)
  call void @entry(ptr @dest, ptr @source, i1 %memset)
  %a = load i32, ptr @dest
  %b = load i32, ptr getelementptr ([2 x i32], ptr @dest, i64 0, i64 1)
  %hits = load i32, ptr @observations
  %error = load i32, ptr @pending
  %wantError = zext i1 %fail to i32
  %wantHits = sub i32 1, %wantError
  %aOK = icmp eq i32 %a, %expected0
  %bOK = icmp eq i32 %b, %expected1
  %hitsOK = icmp eq i32 %hits, %wantHits
  %errorOK = icmp eq i32 %error, %wantError
  %dataOK = and i1 %aOK, %bOK
  %controlOK = and i1 %hitsOK, %errorOK
  %ok = and i1 %dataOK, %controlOK
  ret i1 %ok
}
define i32 @main() {
  %a = call i1 @check(i1 false, i1 true, i32 77, i32 88)
  %b = call i1 @check(i1 true, i1 true, i32 77, i32 88)
  %c = call i1 @check(i1 false, i1 false, i32 11, i32 22)
  %d = call i1 @check(i1 true, i1 false, i32 0, i32 0)
  %filled = load i64, ptr @filled
  %forwarded = icmp eq i64 %filled, 8
  %dd = and i1 %d, %forwarded
  %ab = and i1 %a, %b
  %cd = and i1 %c, %dd
  %ok = and i1 %ab, %cd
  %bad = xor i1 %ok, true
  %status = zext i1 %bad to i32
  ret i32 %status
}
