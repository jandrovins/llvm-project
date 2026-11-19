; In the generate image a pointer may be a token, and the error path returns
; zero or null, so the promises they break go from the instrumented functions
; and the calls to them: dereferenceability and initializes on parameters and
; results, !dereferenceable and !dereferenceable_or_null on loads and
; inttoptr, the dereferenceability bundles of llvm.assume, the result's
; nonnull, noundef, range, align and nofpclass and the calls' !range, !nonnull
; and !noundef, the parameter attributes returned, sret and byref (which imply
; dereferenceable storage), and noreturn. A parameter's
; align and nonnull stay, as tokens keep them. The replay image keeps all.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%S/runtimes/inputgen_gpu_replay_rt.ll -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s --check-prefix=REPLAY

; CHECK-NOT: warning:
; CHECK-LABEL: define ptr @deref(ptr nonnull align 4 %p)
; CHECK-LABEL: define i64 @ranged(ptr %p)
; CHECK-LABEL: define ptr @identity(ptr %p)
; CHECK-LABEL: define void @fill(ptr %p)
; CHECK-LABEL: define void @stop(ptr %p)
; CHECK-NOT: noreturn
; CHECK-LABEL: define void @make(ptr %out)
; CHECK-LABEL: define i32 @look(ptr %q)
; CHECK-LABEL: define i64 @entry(
; CHECK: %d = call ptr @deref(ptr %p)
; CHECK: %r = call i64 @ranged(ptr %p){{$}}
; CHECK: %i = call ptr @identity(ptr %p)
; CHECK: call void @fill(ptr %p)
; CHECK: call void @make(ptr %p){{$}}
; CHECK: call i32 @look(ptr %p){{$}}
; CHECK: %field = load ptr, ptr {{%.*}}, align 8{{$}}
; CHECK: %cast = inttoptr i64 %bits to ptr{{$}}
; CHECK: call void @llvm.assume(i1 true){{$}}
; CHECK: call void @stop(ptr %p){{$}}

; REPLAY-LABEL: define dereferenceable(4) ptr @deref(ptr nonnull align 4 dereferenceable(4) %p)
; REPLAY-LABEL: define noundef range(i64 1, 0) i64 @ranged(ptr %p)
; REPLAY-LABEL: define nonnull ptr @identity(ptr returned %p)
; REPLAY-LABEL: define void @fill(ptr initializes((0, 4)) %p)
; REPLAY-LABEL: define void @stop(ptr %p) #{{[0-9]+}}
; REPLAY-LABEL: define void @make(ptr sret([4 x i32]) %out)
; REPLAY-LABEL: define i32 @look(ptr byref(i32) %q)
; REPLAY-LABEL: define i64 @entry(
; REPLAY: %r = call i64 @ranged(ptr %p), !range
; REPLAY: %field = load ptr, ptr %p, align 8, !dereferenceable
; REPLAY: %cast = inttoptr i64 %bits to ptr, !dereferenceable
; REPLAY: call void @llvm.assume(i1 true) [ "dereferenceable"(ptr %p, i64 4), "dereferenceable_or_null"(ptr %p, i64 4) ]
; REPLAY: call void @stop(ptr %p) #{{[0-9]+}}
; REPLAY: attributes #{{[0-9]+}} = { noreturn }

define dereferenceable(4) ptr @deref(ptr align 4 nonnull dereferenceable(4) %p) {
  %v = load i32, ptr %p
  ret ptr %p
}

define noundef range(i64 1, 0) i64 @ranged(ptr %p) {
  %v = load i64, ptr %p
  ret i64 %v
}

define nonnull ptr @identity(ptr returned %p) {
  %v = load i32, ptr %p
  ret ptr %p
}

define void @fill(ptr initializes((0, 4)) %p) {
  store i32 0, ptr %p
  ret void
}

define void @stop(ptr %p) noreturn {
  %v = load i32, ptr %p
  unreachable
}

define void @make(ptr sret([4 x i32]) %out) {
  store i32 42, ptr %out
  ret void
}

define i32 @look(ptr byref(i32) %q) {
  %v = load i32, ptr %q
  ret i32 %v
}

define i64 @entry(ptr %p, i1 %c) {
  %d = call ptr @deref(ptr %p)
  %r = call i64 @ranged(ptr %p), !range !0
  %i = call ptr @identity(ptr %p)
  call void @fill(ptr %p)
  call void @make(ptr sret([4 x i32]) %p)
  %l = call i32 @look(ptr byref(i32) %p)
  %field = load ptr, ptr %p, align 8, !dereferenceable !1, !dereferenceable_or_null !1
  %bits = ptrtoint ptr %field to i64
  %cast = inttoptr i64 %bits to ptr, !dereferenceable !1, !dereferenceable_or_null !1
  call void @llvm.assume(i1 true) [ "dereferenceable"(ptr %p, i64 4), "dereferenceable_or_null"(ptr %p, i64 4) ]
  br i1 %c, label %end, label %die
die:
  call void @stop(ptr %p) noreturn
  unreachable
end:
  ret i64 %r
}

declare void @llvm.assume(i1)

!0 = !{i64 1, i64 100}
!1 = !{i64 4}
