; Lifetime markers describe only locals, which are never input, so they do not
; reject the program the way other calls taking a pointer do.
; RUN: opt -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s
; CHECK-NOT: warning
; CHECK: call void @llvm.lifetime.start.p0(ptr %local)
; CHECK: call void @llvm.lifetime.end.p0(ptr %local)
; CHECK: define ptx_kernel void @__ig_entry(

target triple = "nvptx64-nvidia-cuda"

define i32 @entry(ptr %p) {
  %local = alloca i32, align 4
  call void @llvm.lifetime.start.p0(ptr %local)
  %x = load i32, ptr %p, align 4
  store i32 %x, ptr %local, align 4
  %y = load i32, ptr %local, align 4
  call void @llvm.lifetime.end.p0(ptr %local)
  ret i32 %y
}
