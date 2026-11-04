; A valid, empty kernel: it leaves every factory slice untouched. It does not
; consume any launch arguments or use the InputGen factory representation.
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @__ig_entry() {
  ret void
}
