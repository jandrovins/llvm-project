// Native replay of every scalar argument and result: the replay image, which
// passes the recorded arguments to the program's own code, prints for each of
// six GPU threads what generation printed. The entries are those of the
// characterization tests, which pin their values for checked replay: unsigned
// integers of 8, 16, 32 and 64 bits, float, double, no result, four arguments
// of mixed widths packed with their alignment, and both Boolean results. Built
// at -O0 and -O2. The default data file is shared by a program's two images.
// RUN: %inputgen-gpu-build u8 -O0 %S/characterization/scalars-nvptx64.c %t.u8.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.u8.o0.generate | sed -e "/^serialized input = /d" > %t.u8.o0.generated
// RUN: %inputgen-gpu replay %t.u8.o0.replay | sed -e "s/^replay //" > %t.u8.o0.native
// RUN: cmp %t.u8.o0.generated %t.u8.o0.native
// RUN: FileCheck %s < %t.u8.o0.native
//
// RUN: %inputgen-gpu-build u8 -O2 %S/characterization/scalars-nvptx64.c %t.u8.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.u8.o2.generate | sed -e "/^serialized input = /d" > %t.u8.o2.generated
// RUN: %inputgen-gpu replay %t.u8.o2.replay | sed -e "s/^replay //" > %t.u8.o2.native
// RUN: cmp %t.u8.o2.generated %t.u8.o2.native
// RUN: FileCheck %s < %t.u8.o2.native
//
// RUN: %inputgen-gpu-build u16 -O0 %S/characterization/scalars-nvptx64.c %t.u16.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.u16.o0.generate | sed -e "/^serialized input = /d" > %t.u16.o0.generated
// RUN: %inputgen-gpu replay %t.u16.o0.replay | sed -e "s/^replay //" > %t.u16.o0.native
// RUN: cmp %t.u16.o0.generated %t.u16.o0.native
// RUN: FileCheck %s < %t.u16.o0.native
//
// RUN: %inputgen-gpu-build u16 -O2 %S/characterization/scalars-nvptx64.c %t.u16.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.u16.o2.generate | sed -e "/^serialized input = /d" > %t.u16.o2.generated
// RUN: %inputgen-gpu replay %t.u16.o2.replay | sed -e "s/^replay //" > %t.u16.o2.native
// RUN: cmp %t.u16.o2.generated %t.u16.o2.native
// RUN: FileCheck %s < %t.u16.o2.native
//
// RUN: %inputgen-gpu-build u32 -O0 %S/characterization/scalars-nvptx64.c %t.u32.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.u32.o0.generate | sed -e "/^serialized input = /d" > %t.u32.o0.generated
// RUN: %inputgen-gpu replay %t.u32.o0.replay | sed -e "s/^replay //" > %t.u32.o0.native
// RUN: cmp %t.u32.o0.generated %t.u32.o0.native
// RUN: FileCheck %s < %t.u32.o0.native
//
// RUN: %inputgen-gpu-build u32 -O2 %S/characterization/scalars-nvptx64.c %t.u32.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.u32.o2.generate | sed -e "/^serialized input = /d" > %t.u32.o2.generated
// RUN: %inputgen-gpu replay %t.u32.o2.replay | sed -e "s/^replay //" > %t.u32.o2.native
// RUN: cmp %t.u32.o2.generated %t.u32.o2.native
// RUN: FileCheck %s < %t.u32.o2.native
//
// RUN: %inputgen-gpu-build u64 -O0 %S/characterization/scalars-nvptx64.c %t.u64.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.u64.o0.generate | sed -e "/^serialized input = /d" > %t.u64.o0.generated
// RUN: %inputgen-gpu replay %t.u64.o0.replay | sed -e "s/^replay //" > %t.u64.o0.native
// RUN: cmp %t.u64.o0.generated %t.u64.o0.native
// RUN: FileCheck %s < %t.u64.o0.native
//
// RUN: %inputgen-gpu-build u64 -O2 %S/characterization/scalars-nvptx64.c %t.u64.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.u64.o2.generate | sed -e "/^serialized input = /d" > %t.u64.o2.generated
// RUN: %inputgen-gpu replay %t.u64.o2.replay | sed -e "s/^replay //" > %t.u64.o2.native
// RUN: cmp %t.u64.o2.generated %t.u64.o2.native
// RUN: FileCheck %s < %t.u64.o2.native
//
// RUN: %inputgen-gpu-build f32 -O0 %S/characterization/scalars-nvptx64.c %t.f32.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.f32.o0.generate | sed -e "/^serialized input = /d" > %t.f32.o0.generated
// RUN: %inputgen-gpu replay %t.f32.o0.replay | sed -e "s/^replay //" > %t.f32.o0.native
// RUN: cmp %t.f32.o0.generated %t.f32.o0.native
// RUN: FileCheck %s < %t.f32.o0.native
//
// RUN: %inputgen-gpu-build f32 -O2 %S/characterization/scalars-nvptx64.c %t.f32.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.f32.o2.generate | sed -e "/^serialized input = /d" > %t.f32.o2.generated
// RUN: %inputgen-gpu replay %t.f32.o2.replay | sed -e "s/^replay //" > %t.f32.o2.native
// RUN: cmp %t.f32.o2.generated %t.f32.o2.native
// RUN: FileCheck %s < %t.f32.o2.native
//
// RUN: %inputgen-gpu-build f64 -O0 %S/characterization/scalars-nvptx64.c %t.f64.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.f64.o0.generate | sed -e "/^serialized input = /d" > %t.f64.o0.generated
// RUN: %inputgen-gpu replay %t.f64.o0.replay | sed -e "s/^replay //" > %t.f64.o0.native
// RUN: cmp %t.f64.o0.generated %t.f64.o0.native
// RUN: FileCheck %s < %t.f64.o0.native
//
// RUN: %inputgen-gpu-build f64 -O2 %S/characterization/scalars-nvptx64.c %t.f64.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.f64.o2.generate | sed -e "/^serialized input = /d" > %t.f64.o2.generated
// RUN: %inputgen-gpu replay %t.f64.o2.replay | sed -e "s/^replay //" > %t.f64.o2.native
// RUN: cmp %t.f64.o2.generated %t.f64.o2.native
// RUN: FileCheck %s < %t.f64.o2.native
//
// RUN: %inputgen-gpu-build nothing -O0 %S/characterization/scalars-nvptx64.c %t.nothing.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.nothing.o0.generate | sed -e "/^serialized input = /d" > %t.nothing.o0.generated
// RUN: %inputgen-gpu replay %t.nothing.o0.replay | sed -e "s/^replay //" > %t.nothing.o0.native
// RUN: cmp %t.nothing.o0.generated %t.nothing.o0.native
//
// RUN: %inputgen-gpu-build nothing -O2 %S/characterization/scalars-nvptx64.c %t.nothing.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.nothing.o2.generate | sed -e "/^serialized input = /d" > %t.nothing.o2.generated
// RUN: %inputgen-gpu replay %t.nothing.o2.replay | sed -e "s/^replay //" > %t.nothing.o2.native
// RUN: cmp %t.nothing.o2.generated %t.nothing.o2.native
//
// RUN: %inputgen-gpu-build memory -O0 %S/characterization/scalars-nvptx64.c %t.memory.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.memory.o0.generate | sed -e "/^serialized input = /d" > %t.memory.o0.generated
// RUN: %inputgen-gpu replay %t.memory.o0.replay | sed -e "s/^replay //" > %t.memory.o0.native
// RUN: cmp %t.memory.o0.generated %t.memory.o0.native
// RUN: FileCheck %s < %t.memory.o0.native
//
// RUN: %inputgen-gpu-build memory -O2 %S/characterization/scalars-nvptx64.c %t.memory.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.memory.o2.generate | sed -e "/^serialized input = /d" > %t.memory.o2.generated
// RUN: %inputgen-gpu replay %t.memory.o2.replay | sed -e "s/^replay //" > %t.memory.o2.native
// RUN: cmp %t.memory.o2.generated %t.memory.o2.native
// RUN: FileCheck %s < %t.memory.o2.native
//
// RUN: %inputgen-gpu-build identity -O0 %S/characterization/bool-nvptx64.c %t.identity.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.identity.o0.generate | sed -e "/^serialized input = /d" > %t.identity.o0.generated
// RUN: %inputgen-gpu replay %t.identity.o0.replay | sed -e "s/^replay //" > %t.identity.o0.native
// RUN: cmp %t.identity.o0.generated %t.identity.o0.native
// RUN: FileCheck %s < %t.identity.o0.native
//
// RUN: %inputgen-gpu-build identity -O2 %S/characterization/bool-nvptx64.c %t.identity.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.identity.o2.generate | sed -e "/^serialized input = /d" > %t.identity.o2.generated
// RUN: %inputgen-gpu replay %t.identity.o2.replay | sed -e "s/^replay //" > %t.identity.o2.native
// RUN: cmp %t.identity.o2.generated %t.identity.o2.native
// RUN: FileCheck %s < %t.identity.o2.native
//
// RUN: %inputgen-gpu-build negate -O0 %S/characterization/bool-nvptx64.c %t.negate.o0
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.negate.o0.generate | sed -e "/^serialized input = /d" > %t.negate.o0.generated
// RUN: %inputgen-gpu replay %t.negate.o0.replay | sed -e "s/^replay //" > %t.negate.o0.native
// RUN: cmp %t.negate.o0.generated %t.negate.o0.native
// RUN: FileCheck %s < %t.negate.o0.native
//
// RUN: %inputgen-gpu-build negate -O2 %S/characterization/bool-nvptx64.c %t.negate.o2
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=3 %t.negate.o2.generate | sed -e "/^serialized input = /d" > %t.negate.o2.generated
// RUN: %inputgen-gpu replay %t.negate.o2.replay | sed -e "s/^replay //" > %t.negate.o2.native
// RUN: cmp %t.negate.o2.generated %t.negate.o2.native
// RUN: FileCheck %s < %t.negate.o2.native
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// CHECK: {{^}}result[0] = {{.+}}
// CHECK: {{^}}result[5] = {{.+}}
