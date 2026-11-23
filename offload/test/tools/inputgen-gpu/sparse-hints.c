// A switch on constants too far apart for one interval, 3, 500 and 9000:
// with default options, the candidates hint makes the generated values take
// every case and the default over seeds 0 to 4 of a 2x2 launch, at -O0 and
// -O2, and each record replays to the results it generated. Without hints the
// default range, 0 to 16, never reaches 500 or 9000. Every thread shares the
// argument, so each switches on its own element of it.
// RUN: %inputgen-gpu-build cases -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=2 %t.o0.generate --inputgen-data=%t.o0.0.record | sed -n "s/^result\[.\] = //p" > %t.o0.0.generated
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.0.record | sed -n "s/^replay result\[.\] = //p" > %t.o0.0.replayed
// RUN: cmp %t.o0.0.generated %t.o0.0.replayed
// RUN: %inputgen-gpu generate --seed=1 --num-teams=2 --num-threads=2 %t.o0.generate --inputgen-data=%t.o0.1.record | sed -n "s/^result\[.\] = //p" > %t.o0.1.generated
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.1.record | sed -n "s/^replay result\[.\] = //p" > %t.o0.1.replayed
// RUN: cmp %t.o0.1.generated %t.o0.1.replayed
// RUN: %inputgen-gpu generate --seed=2 --num-teams=2 --num-threads=2 %t.o0.generate --inputgen-data=%t.o0.2.record | sed -n "s/^result\[.\] = //p" > %t.o0.2.generated
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.2.record | sed -n "s/^replay result\[.\] = //p" > %t.o0.2.replayed
// RUN: cmp %t.o0.2.generated %t.o0.2.replayed
// RUN: %inputgen-gpu generate --seed=3 --num-teams=2 --num-threads=2 %t.o0.generate --inputgen-data=%t.o0.3.record | sed -n "s/^result\[.\] = //p" > %t.o0.3.generated
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.3.record | sed -n "s/^replay result\[.\] = //p" > %t.o0.3.replayed
// RUN: cmp %t.o0.3.generated %t.o0.3.replayed
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=2 %t.o0.generate --inputgen-data=%t.o0.4.record | sed -n "s/^result\[.\] = //p" > %t.o0.4.generated
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.4.record | sed -n "s/^replay result\[.\] = //p" > %t.o0.4.replayed
// RUN: cmp %t.o0.4.generated %t.o0.4.replayed
// RUN: cat %t.o0.0.generated %t.o0.1.generated %t.o0.2.generated %t.o0.3.generated %t.o0.4.generated | sort | uniq > %t.o0.taken
// RUN: FileCheck %s --check-prefix=TAKEN < %t.o0.taken
// RUN: %inputgen-gpu-build cases -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=2 %t.o2.generate --inputgen-data=%t.o2.0.record | sed -n "s/^result\[.\] = //p" > %t.o2.0.generated
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.0.record | sed -n "s/^replay result\[.\] = //p" > %t.o2.0.replayed
// RUN: cmp %t.o2.0.generated %t.o2.0.replayed
// RUN: %inputgen-gpu generate --seed=1 --num-teams=2 --num-threads=2 %t.o2.generate --inputgen-data=%t.o2.1.record | sed -n "s/^result\[.\] = //p" > %t.o2.1.generated
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.1.record | sed -n "s/^replay result\[.\] = //p" > %t.o2.1.replayed
// RUN: cmp %t.o2.1.generated %t.o2.1.replayed
// RUN: %inputgen-gpu generate --seed=2 --num-teams=2 --num-threads=2 %t.o2.generate --inputgen-data=%t.o2.2.record | sed -n "s/^result\[.\] = //p" > %t.o2.2.generated
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.2.record | sed -n "s/^replay result\[.\] = //p" > %t.o2.2.replayed
// RUN: cmp %t.o2.2.generated %t.o2.2.replayed
// RUN: %inputgen-gpu generate --seed=3 --num-teams=2 --num-threads=2 %t.o2.generate --inputgen-data=%t.o2.3.record | sed -n "s/^result\[.\] = //p" > %t.o2.3.generated
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.3.record | sed -n "s/^replay result\[.\] = //p" > %t.o2.3.replayed
// RUN: cmp %t.o2.3.generated %t.o2.3.replayed
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=2 %t.o2.generate --inputgen-data=%t.o2.4.record | sed -n "s/^result\[.\] = //p" > %t.o2.4.generated
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.4.record | sed -n "s/^replay result\[.\] = //p" > %t.o2.4.replayed
// RUN: cmp %t.o2.4.generated %t.o2.4.replayed
// RUN: cat %t.o2.0.generated %t.o2.1.generated %t.o2.2.generated %t.o2.3.generated %t.o2.4.generated | sort | uniq > %t.o2.taken
// RUN: FileCheck %s --check-prefix=TAKEN < %t.o2.taken
// RUN: %inputgen-gpu-build cases -O2 %s %t.off -inputgen-gpu-hints=0
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=2 %t.off.generate --inputgen-data=%t.off.0.record | sed -n "s/^result\[.\] = //p" >> %t.off.generated
// RUN: %inputgen-gpu generate --seed=1 --num-teams=2 --num-threads=2 %t.off.generate --inputgen-data=%t.off.1.record | sed -n "s/^result\[.\] = //p" >> %t.off.generated
// RUN: %inputgen-gpu generate --seed=2 --num-teams=2 --num-threads=2 %t.off.generate --inputgen-data=%t.off.2.record | sed -n "s/^result\[.\] = //p" >> %t.off.generated
// RUN: %inputgen-gpu generate --seed=3 --num-teams=2 --num-threads=2 %t.off.generate --inputgen-data=%t.off.3.record | sed -n "s/^result\[.\] = //p" >> %t.off.generated
// RUN: %inputgen-gpu generate --seed=4 --num-teams=2 --num-threads=2 %t.off.generate --inputgen-data=%t.off.4.record | sed -n "s/^result\[.\] = //p" >> %t.off.generated
// RUN: sort %t.off.generated | uniq | FileCheck %s --check-prefix=OFF
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// The distinct results, sorted: the default, then each case.
// TAKEN: {{^}}0{{$}}
// TAKEN-NEXT: {{^}}1{{$}}
// TAKEN-NEXT: {{^}}2{{$}}
// TAKEN-NEXT: {{^}}3{{$}}
// TAKEN-NOT: {{.}}
//
// OFF: {{^}}0{{$}}
// OFF-NOT: {{^[23]$}}

#include "apps/gpu-thread-id.h"

int cases(const int *X) {
  switch (X[GPU_TEAM_ID() * 2 + GPU_THREAD_ID()]) {
  case 3:
    return 1;
  case 500:
    return 2;
  case 9000:
    return 3;
  default:
    return 0;
  }
}
