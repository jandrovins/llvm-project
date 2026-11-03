; Keep a symbol that already uses the entry kernel's name, and do not wrap.
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu -inputgen-gpu-entry-function=entry -S %s 2>&1 | FileCheck %s

; CHECK: warning: {{.*}}inputgen entry point '__ig_entry' already exists
; CHECK-NOT: __ig_pre_load
; CHECK: define void @__ig_entry()
; CHECK-NOT: __ig_pre_load
define void @__ig_entry() {
  ret void
}

define i32 @entry(ptr %p) {
  %x = load i32, ptr %p, align 4
  ret i32 %x
}
