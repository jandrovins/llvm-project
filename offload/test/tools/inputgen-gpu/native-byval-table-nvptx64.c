// A native replay copies each by-value struct whole from the object its record
// names, with no callback, so the driver checks the record against the replay
// image's own by-value table first, which the image always carries, with its
// count: an image without the count, or with a count of the wrong size, stops
// before anything runs, as does one whose struct is larger than the record's
// object. An image with the table replays. NVPTX only: the images are edited
// as PTX-bound IR.
//
// RUN: %inputgen-gpu-build pair -O2 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-threads=2 --inputgen-data=%t.record | grep '^result' > %t.gen
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record | grep '^replay result' | sed -e 's/^replay //' | cmp %t.gen -
//
// RUN: llvm-dis %t.replay.bc -o %t.replay.ll
// RUN: sed -e '/^@__ig_byval_count = /d' %t.replay.ll > %t.nocount.ll
// RUN: sed -e 's/^@__ig_byval_count = protected constant i32 1/@__ig_byval_count = protected constant i64 1/' %t.replay.ll > %t.wide.ll
// RUN: sed -e 's/{ i64 0, i64 0, i64 8 }/{ i64 0, i64 0, i64 4096 }/' %t.replay.ll > %t.large.ll
// RUN: grep -q 'i64 4096 }' %t.large.ll
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.nocount.ll -o %t.nocount.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.nocount.ptx -o %t.nocount
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.wide.ll -o %t.wide.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.wide.ptx -o %t.wide
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.large.ll -o %t.large.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.large.ptx -o %t.large
// RUN: %not %inputgen-gpu replay %t.nocount --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: %not %inputgen-gpu replay %t.wide --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: %not %inputgen-gpu replay %t.large --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=LARGE
//
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
//
// MISSING: llvm-inputgen-gpu: error: failed to read the by-value argument count '__ig_byval_count' of image '{{.*}}'
// MISSING-NOT: result
// LARGE: llvm-inputgen-gpu: error: the record's object for the by-value argument at offset 0 of the arguments is not one of its 4096-byte struct
// LARGE-NOT: result

struct Pair {
  int A, B;
};

int pair(struct Pair P) { return P.A + 2 * P.B; }
