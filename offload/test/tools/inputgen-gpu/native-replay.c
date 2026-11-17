// The replay image runs the program's own code on a record, with nothing
// checked, and each command takes one image of a program and says so when it
// is given the other.
//
// RUN: %inputgen-gpu-build recorded -O0 %s %t
// RUN: %inputgen-gpu-build more -O0 %s %t.more
// RUN: %inputgen-gpu-build wider -O0 %s %t.wider
// RUN: %inputgen-gpu generate %t.generate --int-min=7 --int-max=7 | FileCheck %s --check-prefix=GEN
// The two images of a program share the default data file.
// RUN: test -s %t.inputgen
// RUN: %inputgen-gpu replay %t.replay | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.generate | FileCheck %s --check-prefix=REP
//
// One record tells the two replays apart. A program that also reads a byte the
// recording did not read finds zero there when it runs as it is, and is
// stopped by the generate image's callback, with error 4.
// RUN: %inputgen-gpu replay %t.more.replay --inputgen-data=%t.inputgen | FileCheck %s --check-prefix=MORE
// RUN: %not %inputgen-gpu replay-checked %t.more.generate --inputgen-data=%t.inputgen 2>&1 | FileCheck %s --check-prefix=UNRECORDED
//
// The replay image's kernel does check that its program takes the arguments
// that were recorded, before it runs it.
// RUN: %not %inputgen-gpu replay %t.wider.replay --inputgen-data=%t.inputgen 2>&1 | FileCheck %s --check-prefix=LAYOUT
//
// Each command with the other image fails before anything is launched or
// written: generate leaves an existing record as it is and creates none.
// RUN: cp %t.inputgen %t.kept
// RUN: %not %inputgen-gpu generate %t.replay --inputgen-data=%t.kept 2>&1 | FileCheck %s --check-prefix=GENERATE-NEEDS -DMODE=generate
// RUN: cmp %t.inputgen %t.kept
// RUN: rm -f %t.absent
// RUN: %not %inputgen-gpu generate %t.replay --inputgen-data=%t.absent 2>&1 | FileCheck %s --check-prefix=GENERATE-NEEDS -DMODE=generate
// RUN: test ! -e %t.absent
// RUN: %not %inputgen-gpu replay-checked %t.replay --inputgen-data=%t.inputgen 2>&1 | FileCheck %s --check-prefix=GENERATE-NEEDS -DMODE=replay-checked
// RUN: %not %inputgen-gpu replay %t.generate --inputgen-data=%t.inputgen 2>&1 | FileCheck %s --check-prefix=REPLAY-NEEDS
// RUN: cmp %t.inputgen %t.kept
//
// RUN: %inputgen-gpu --help | FileCheck %s --check-prefix=HELP
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GEN: {{^}}result[0] = 7{{$}}
// REP: {{^}}replay result[0] = 7{{$}}
// MORE: {{^}}replay result[0] = 8{{$}}
// UNRECORDED: device GPU thread 0 reported InputGen factory error 4
// LAYOUT: device GPU thread 0 reported InputGen factory error 1
// GENERATE-NEEDS: {{^}}llvm-inputgen-gpu: error: image '{{.*}}.replay' is a replay image; [[MODE]] needs the generate image{{$}}
// REPLAY-NEEDS: {{^}}llvm-inputgen-gpu: error: image '{{.*}}.generate' is a generate image; replay needs the replay image, and replay-checked replays with the generate image{{$}}
// HELP: generate <image>
// HELP: replay <image>
// HELP: replay-checked <image>
// HELP: extension replaced by
// HELP: <generate|replay|replay-checked> <image>

int recorded(int *P) { return P[0]; }

// P[1] was not recorded: 7 + 100 * 0 + 1.
int more(int *P) { return P[0] + 100 * P[1] + 1; }

long wider(long A, long B) { return A + B; }
