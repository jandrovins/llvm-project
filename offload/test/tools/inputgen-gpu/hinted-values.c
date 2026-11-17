// Generated values follow how the program uses them: a mode compared against
// switch cases, a count bounding a loop and an index. The uniform range, 0 to
// 16, rarely gives a case and often an index past the end of its object.
//
// RUN: %inputgen-gpu-build hinted -O0 %s %t -inputgen-gpu-hint-max=8
// RUN: %inputgen-gpu-build hinted -O0 %s %t.off -inputgen-gpu-hints=0 -inputgen-gpu-hint-max=8
//
// RUN: %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.0 --num-teams=2 --num-threads=2 --object-bytes=1024 > %t.out
// RUN: %inputgen-gpu generate --seed=1 %t.generate --inputgen-data %t.1 --num-teams=2 --num-threads=2 --object-bytes=1024 >> %t.out
// RUN: %inputgen-gpu generate --seed=2 %t.generate --inputgen-data %t.2 --num-teams=2 --num-threads=2 --object-bytes=1024 >> %t.out
// RUN: %inputgen-gpu generate --seed=3 %t.generate --inputgen-data %t.3 --num-teams=2 --num-threads=2 --object-bytes=1024 >> %t.out
// RUN: %inputgen-gpu generate --seed=4 %t.generate --inputgen-data %t.4 --num-teams=2 --num-threads=2 --object-bytes=1024 >> %t.out
// RUN: FileCheck --check-prefix=HINTED %s < %t.out
// RUN: %inputgen-gpu generate --seed=3 %t.generate --inputgen-data %t.again --num-teams=2 --num-threads=2 --object-bytes=1024 > %t.three
// RUN: cmp %t.3 %t.again
// RUN: %inputgen-gpu replay %t.generate --inputgen-data %t.3 >> %t.three
// RUN: FileCheck --check-prefix=REPLAY %s < %t.three
//
// RUN: %inputgen-gpu generate --seed=0 %t.off.generate --inputgen-data %t.off.0 --num-teams=1 --num-threads=1 --object-bytes=1024 | FileCheck --check-prefix=OFF0 %s
// RUN: %inputgen-gpu generate --seed=4 %t.off.generate --inputgen-data %t.off.4 --num-teams=1 --num-threads=1 --object-bytes=1024 | FileCheck --check-prefix=OFF4 %s
// RUN: %not %inputgen-gpu generate --seed=1 %t.off.generate --inputgen-data %t.off.1 --num-teams=1 --num-threads=1 --object-bytes=1024 2>&1 | FileCheck --check-prefix=OFF1 %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// A result is 100 times the case taken, 1 to 3 or 0 for none, plus the loop's
// iterations. With hints, every thread of seeds 0 to 4 takes a case, runs the
// loop at least once and reads inside its object.
// HINTED-COUNT-20: {{^}}result[{{[0-3]}}] = {{[1-3]0[1-8]}}{{$}}
// HINTED-NOT: result
//
// Generating again gives the same record, and replay the same results.
// REPLAY: {{^}}result[0] = [[R0:[1-3]0[1-8]]]{{$}}
// REPLAY-NEXT: {{^}}result[1] = [[R1:[1-3]0[1-8]]]{{$}}
// REPLAY-NEXT: {{^}}result[2] = [[R2:[1-3]0[1-8]]]{{$}}
// REPLAY-NEXT: {{^}}result[3] = [[R3:[1-3]0[1-8]]]{{$}}
// REPLAY: {{^}}replay result[0] = [[R0]]{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = [[R1]]{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = [[R2]]{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = [[R3]]{{$}}
//
// Without hints and with the same options, seeds 0 and 4 take no case, seed 4
// never runs the loop, and seed 1 reads past the end of the 1024-byte object.
// OFF0: {{^}}result[0] = 12{{$}}
// OFF4: {{^}}result[0] = 0{{$}}
// OFF1: device GPU thread 0 reported InputGen factory error 3

struct Work {
  int Count;
};

__attribute__((noinline)) static int pick(int Mode) {
  switch (Mode) {
  case 13:
    return 1;
  case 14:
    return 2;
  case 15:
    return 3;
  default:
    return 0;
  }
}

long hinted(int Mode, int Index, const struct Work *W, const int *Table) {
  long Case = pick(Mode);
  long Iterations = 0;
  for (int I = 0; I < W->Count; ++I)
    ++Iterations;
  // 30 ints apart: indices 0 to 8 stay inside 1024 bytes, 9 to 16 do not.
  int Entry = Table[Index * 30];
  (void)Entry;
  return Case * 100 + Iterations;
}
