// Scalar ABI alignment, all supported returns, and decimal floating-point output.
// Seed 0 gives thread 0 the integer 15 and the floating-point 11.9375 for a
// field at offset 0. memory() gets 15, 13.375, 8 and 10.125.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.u8.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=u8 %t.u8.bc -o %t.u8.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.u8.linked.bc -o %t.u8.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.u8.ptx -o %t.u8.image
// RUN: %inputgen-gpu generate --seed=0 %t.u8.image --inputgen-data %t.u8.inputgen | FileCheck %s --check-prefix=U8-GEN
// RUN: %inputgen-gpu replay %t.u8.image --inputgen-data %t.u8.inputgen --num-teams=2 --num-threads=3 | FileCheck %s --check-prefix=U8-REP
// U8-GEN: {{^}}result[0] = 15{{$}}
// U8-REP: {{^}}replay result[0] = 15{{$}}
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.u16.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=u16 %t.u16.bc -o %t.u16.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.u16.linked.bc -o %t.u16.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.u16.ptx -o %t.u16.image
// RUN: %inputgen-gpu generate --seed=0 %t.u16.image --inputgen-data %t.u16.inputgen | FileCheck %s --check-prefix=U16-GEN
// RUN: %inputgen-gpu replay %t.u16.image --inputgen-data %t.u16.inputgen --num-teams=2 --num-threads=3 | FileCheck %s --check-prefix=U16-REP
// U16-GEN: {{^}}result[0] = 15{{$}}
// U16-REP: {{^}}replay result[0] = 15{{$}}
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.u32.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=u32 %t.u32.bc -o %t.u32.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.u32.linked.bc -o %t.u32.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.u32.ptx -o %t.u32.image
// RUN: %inputgen-gpu generate --seed=0 %t.u32.image --inputgen-data %t.u32.inputgen | FileCheck %s --check-prefix=U32-GEN
// RUN: %inputgen-gpu replay %t.u32.image --inputgen-data %t.u32.inputgen --num-teams=2 --num-threads=3 | FileCheck %s --check-prefix=U32-REP
// U32-GEN: {{^}}result[0] = 15{{$}}
// U32-REP: {{^}}replay result[0] = 15{{$}}
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.u64.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=u64 %t.u64.bc -o %t.u64.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.u64.linked.bc -o %t.u64.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.u64.ptx -o %t.u64.image
// RUN: %inputgen-gpu generate --seed=0 %t.u64.image --inputgen-data %t.u64.inputgen | FileCheck %s --check-prefix=U64-GEN
// RUN: %inputgen-gpu replay %t.u64.image --inputgen-data %t.u64.inputgen --num-teams=2 --num-threads=3 | FileCheck %s --check-prefix=U64-REP
// U64-GEN: {{^}}result[0] = 15{{$}}
// U64-REP: {{^}}replay result[0] = 15{{$}}
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.f32.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=f32 %t.f32.bc -o %t.f32.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.f32.linked.bc -o %t.f32.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.f32.ptx -o %t.f32.image
// RUN: %inputgen-gpu generate --seed=0 %t.f32.image --inputgen-data %t.f32.inputgen | FileCheck %s --check-prefix=F32-GEN
// RUN: %inputgen-gpu replay %t.f32.image --inputgen-data %t.f32.inputgen --num-teams=2 --num-threads=3 | FileCheck %s --check-prefix=F32-REP
// F32-GEN: {{^}}result[0] = 11.9375{{$}}
// F32-REP: {{^}}replay result[0] = 11.9375{{$}}
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.f64.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=f64 %t.f64.bc -o %t.f64.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.f64.linked.bc -o %t.f64.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.f64.ptx -o %t.f64.image
// RUN: %inputgen-gpu generate --seed=0 %t.f64.image --inputgen-data %t.f64.inputgen | FileCheck %s --check-prefix=F64-GEN
// RUN: %inputgen-gpu replay %t.f64.image --inputgen-data %t.f64.inputgen --num-teams=2 --num-threads=3 | FileCheck %s --check-prefix=F64-REP
// F64-GEN: {{^}}result[0] = 11.9375{{$}}
// F64-REP: {{^}}replay result[0] = 11.9375{{$}}
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.nothing.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=nothing %t.nothing.bc -o %t.nothing.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.nothing.linked.bc -o %t.nothing.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.nothing.ptx -o %t.nothing.image
// RUN: %inputgen-gpu generate --seed=0 %t.nothing.image --inputgen-data %t.nothing.inputgen | FileCheck --allow-empty %s --check-prefix=NOTHING-GEN
// RUN: %inputgen-gpu replay %t.nothing.image --inputgen-data %t.nothing.inputgen --num-teams=2 --num-threads=3 | FileCheck --allow-empty %s --check-prefix=NOTHING-REP
// NOTHING-GEN-NOT: result[
// NOTHING-REP-NOT: result[
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.memory.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=memory %t.memory.bc -o %t.memory.linked.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.memory.linked.bc -o %t.memory.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.memory.ptx -o %t.memory.image
// RUN: %inputgen-gpu generate --seed=0 %t.memory.image --inputgen-data %t.memory.inputgen | FileCheck %s --check-prefix=MEMORY-GEN
// RUN: %inputgen-gpu replay %t.memory.image --inputgen-data %t.memory.inputgen --num-teams=2 --num-threads=3 | FileCheck %s --check-prefix=MEMORY-REP
// MEMORY-GEN: {{^}}result[0] = 48{{$}}
// MEMORY-REP: {{^}}replay result[0] = 48{{$}}
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image

unsigned char u8(unsigned char a) { return a; }
unsigned short u16(unsigned short a) { return a; }
unsigned u32(unsigned a) { return a; }
unsigned long long u64(unsigned long long a) { return a; }
float f32(float a) { return a; }
double f64(double a) { return a; }
void nothing(void) {}

static int Global = 7;
static __attribute__((address_space(1))) int Device = 11;
// Mixed argument widths exercise packing and ABI padding. Global/AS1 memory
// and volatile local accesses must retain their real values.
int memory(unsigned char a, double b, unsigned short c, float d) {
  volatile int Local = 2;
  return a + (int)b + c + (int)d + Global + Device + Local - 18;
}
