// i1 arguments are drawn as 0 or 1 (since virtual-pointers-simple; they used
// the generated value's low bit before). Both possible return values
// must print as Boolean numbers, including after the result-kind ABI changes.
// RUN: %inputgen-gpu-build identity -O0 %s %t.true
// RUN: %inputgen-gpu-build negate -O0 %s %t.false
// RUN: %inputgen-gpu generate --seed=0 %t.true.generate --inputgen-data=%t.true.record | FileCheck %s --check-prefix=TRUE-GEN
// RUN: %inputgen-gpu replay-checked %t.true.generate --inputgen-data=%t.true.record | FileCheck %s --check-prefix=TRUE-REP
// RUN: %inputgen-gpu generate --seed=0 %t.false.generate --inputgen-data=%t.false.record | FileCheck %s --check-prefix=FALSE-GEN
// RUN: %inputgen-gpu replay-checked %t.false.generate --inputgen-data=%t.false.record | FileCheck %s --check-prefix=FALSE-REP
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// TRUE-GEN: {{^}}result[0] = 1{{$}}
// TRUE-REP: {{^}}replay result[0] = 1{{$}}
// FALSE-GEN: {{^}}result[0] = 0{{$}}
// FALSE-REP: {{^}}replay result[0] = 0{{$}}

_Bool identity(_Bool Value) { return Value; }
_Bool negate(_Bool Value) { return !Value; }
