// Replay takes its input from the record, even when all generation options
// conflict with it. Compare observed results, without pinning generated values.
// RUN: %inputgen-gpu-build mixed -O0 %s %t
// RUN: %inputgen-gpu generate %t.generate --seed=7 --num-teams=2 --num-threads=2 --inputgen-data=%t.record > %t.out
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record --seed=18446744073709551615 --int-min=1000 --int-max=-1000 --float-min=10 --float-max=-10 --num-teams=1 --num-threads=1 --object-bytes=7 --max-objects=0 >> %t.out
// RUN: FileCheck %s < %t.out
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: serialized input = {{.*}}.record
// CHECK-NEXT: result[0] = [[R0:[-+0-9.eE]+]]{{$}}
// CHECK-NEXT: result[1] = [[R1:[-+0-9.eE]+]]{{$}}
// CHECK-NEXT: result[2] = [[R2:[-+0-9.eE]+]]{{$}}
// CHECK-NEXT: result[3] = [[R3:[-+0-9.eE]+]]{{$}}
// CHECK-NEXT: object args = [[O0:0x[0-9a-f]+]]{{$}}
// CHECK-NEXT: object args+16 = [[O1:0x[0-9a-f]+]]{{$}}
// CHECK-NEXT: replay result[0] = [[R0]]{{$}}
// CHECK-NEXT: replay result[1] = [[R1]]{{$}}
// CHECK-NEXT: replay result[2] = [[R2]]{{$}}
// CHECK-NEXT: replay result[3] = [[R3]]{{$}}
// CHECK-NEXT: object args = [[O0]]{{$}}
// CHECK-NEXT: object args+16 = [[O1]]{{$}}
// CHECK-NOT: {{.}}

double mixed(int I, float F, double D, const double *P) {
  return I + F + D + P[0];
}
