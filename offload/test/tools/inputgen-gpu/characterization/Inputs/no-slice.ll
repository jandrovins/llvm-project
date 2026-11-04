; A valid, empty kernel: it leaves every factory slice untouched. It ignores its
; launch argument and does not use the InputGen factory representation.
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @__ig_entry(ptr %context) {
  ret void
}
