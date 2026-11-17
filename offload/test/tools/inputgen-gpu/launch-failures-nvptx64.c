// A failure from the device layer is an ordinary error: exit 1 rather than a
// crash, no record written, and an existing record left alone. This needs a
// backend that returns the error. The AMDGPU plugin aborts on a kernel fault or
// a rejected launch before the driver can report it.
//
// RUN: %inputgen-gpu-build fault -O0 %s %t
// RUN: %inputgen-gpu-build read -O0 %s %t.read
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -emit-llvm -c %s -o %t.no-entry.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.no-entry.bc -o %t.no-entry.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.no-entry.ptx -o %t.no-entry.image
// RUN: echo garbage > %t.garbage.image
// RUN: echo -n > %t.empty.image
// RUN: echo keep > %t.original
//
// The kernel faults.
// RUN: cp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=FAULT
// RUN: cmp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.generate --inputgen-data=%t.absent 2>&1 | FileCheck %s --check-prefix=FAULT
// RUN: not test -e %t.absent
//
// The image has no __ig_entry.
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.no-entry.image --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=NO-ENTRY
// RUN: cmp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.no-entry.image --inputgen-data=%t.absent 2>&1 | FileCheck %s --check-prefix=NO-ENTRY
// RUN: not test -e %t.absent
//
// The backend rejects the launch. The small capacities keep the factory small,
// so that allocating it cannot be what fails.
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.read.generate --num-threads=100000 --object-bytes=8 --objects-per-thread=1 --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=REJECTED
// RUN: cmp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.read.generate --num-threads=100000 --object-bytes=8 --objects-per-thread=1 --inputgen-data=%t.absent 2>&1 | FileCheck %s --check-prefix=REJECTED
// RUN: not test -e %t.absent
//
// No device can run the image: there is no GPU, or the file is not an image.
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit env CUDA_VISIBLE_DEVICES=-1 %inputgen-gpu generate %t.read.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=NO-DEVICE
// RUN: cmp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit env CUDA_VISIBLE_DEVICES=-1 %inputgen-gpu generate %t.read.generate --inputgen-data=%t.absent 2>&1 | FileCheck %s --check-prefix=NO-DEVICE
// RUN: not test -e %t.absent
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.garbage.image --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=NO-DEVICE
// RUN: cmp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.garbage.image --inputgen-data=%t.absent 2>&1 | FileCheck %s --check-prefix=NO-DEVICE
// RUN: not test -e %t.absent
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.empty.image --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=NO-DEVICE
// RUN: cmp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.empty.image --inputgen-data=%t.absent 2>&1 | FileCheck %s --check-prefix=NO-DEVICE
// RUN: not test -e %t.absent
//
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
//
// FAULT: {{^}}llvm-inputgen-gpu: error: failed to launch entry kernel '__ig_entry': {{.*}}illegal memory access
// NO-ENTRY: {{^}}llvm-inputgen-gpu: error: failed to find kernel '__ig_entry' in image '{{.*}}.no-entry.image': {{.*}}named symbol not found
// REJECTED: {{^}}llvm-inputgen-gpu: error: failed to launch entry kernel '__ig_entry': {{.*}}invalid argument
// NO-DEVICE: {{^}}llvm-inputgen-gpu: error: no device is compatible with image

int fault(int *P) { return *(volatile int *)0x10 + *P; }

int read(int *P) { return *P; }
