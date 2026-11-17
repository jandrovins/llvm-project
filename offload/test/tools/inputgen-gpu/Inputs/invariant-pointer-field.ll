; A pointer field read through a load the program marked invariant, in global
; memory: NVPTX reads it with ld.global.nc, which may miss a write made earlier
; in the same launch. Used by address-spaces-nvptx64.c.
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define i32 @invariant_field(ptr addrspace(1) noundef %holder) {
entry:
  %values = load ptr, ptr addrspace(1) %holder, align 8, !invariant.load !0
  %first = load i32, ptr %values, align 4
  %slot = getelementptr inbounds i32, ptr %values, i64 1
  %second = load i32, ptr %slot, align 4
  %scaled = mul i32 %second, 10
  %result = add i32 %first, %scaled
  ret i32 %result
}

!0 = !{}
