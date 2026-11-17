// These failures must be diagnosed before trying to use a device. Deliberately
// combine errors, so the first diagnostic also checks their precedence.
// RUN: rm -rf %t.dir
// RUN: mkdir -p %t.dir
// RUN: echo not-a-record > %t.dir/bad.record
// RUN: echo keep > %t.dir/kept.record
// RUN: cp %t.dir/kept.record %t.dir/expected.record
//
// Mode validation precedes factory validation and image reading.
// RUN: %not %inputgen-gpu invalid %t.dir/missing.image --object-bytes=7 --inputgen-data=%t.dir/kept.record > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=MODE --implicit-check-not='{{.}}' < %t.out
// RUN: %not %inputgen-gpu invalid %t.dir/missing.image --objects-per-thread=0 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=MODE --implicit-check-not='{{.}}' < %t.out
//
// Invalid generation geometry precedes image reading (and device discovery).
// RUN: %not %inputgen-gpu generate %t.dir/missing.image --object-bytes=0 --inputgen-data=%t.dir/kept.record > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=LAYOUT --implicit-check-not='{{.}}' < %t.out
// RUN: %not %inputgen-gpu generate %t.dir/missing.image --object-bytes=7 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=LAYOUT --implicit-check-not='{{.}}' < %t.out
// RUN: %not %inputgen-gpu generate %t.dir/missing.image --object-bytes=4294967296 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=LAYOUT --implicit-check-not='{{.}}' < %t.out
// RUN: %not %inputgen-gpu generate %t.dir/missing.image --objects-per-thread=0 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=LAYOUT --implicit-check-not='{{.}}' < %t.out
// RUN: %not %inputgen-gpu generate %t.dir/missing.image --num-teams=4294967295 --num-threads=2 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=LAYOUT --implicit-check-not='{{.}}' < %t.out
//
// Replay reads and validates the record before reading the image. Generation
// capacity options are ignored on replay, even when invalid for generation.
// RUN: %not %inputgen-gpu replay-checked %t.dir/missing.image --inputgen-data=%t.dir/missing.record --object-bytes=7 --objects-per-thread=0 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=MISSING-RECORD --implicit-check-not='{{.}}' < %t.out
// RUN: %not %inputgen-gpu replay-checked %t.dir/missing.image --inputgen-data=%t.dir/bad.record --object-bytes=7 --objects-per-thread=0 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=BAD-RECORD --implicit-check-not='{{.}}' < %t.out
// RUN: %not %inputgen-gpu replay-checked %t.dir/missing.image --inputgen-data=%t.dir > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=READ-RECORD --implicit-check-not='{{.}}' < %t.out
//
// With valid generation options, image reading precedes device discovery.
// RUN: %not %inputgen-gpu generate %t.dir/missing.image --inputgen-data=%t.dir/kept.record > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=IMAGE --implicit-check-not='{{.}}' < %t.out
// RUN: cmp %t.dir/expected.record %t.dir/kept.record
// RUN: not test -e %t.dir/missing.inputgen
// REQUIRES: inputgen-gpu-launcher
//
// Match the complete output, so a later device diagnostic cannot satisfy a
// check for an earlier error. %not also rejects a crash rather than exit 1.
// MODE: {{^}}llvm-inputgen-gpu: error: invalid mode 'invalid'; expected 'generate', 'replay' or 'replay-checked'{{$}}
// MODE-NOT: {{.}}
// LAYOUT: {{^}}llvm-inputgen-gpu: error: invalid InputGen factory layout{{$}}
// LAYOUT-NOT: {{.}}
// MISSING-RECORD: {{^}}llvm-inputgen-gpu: error: failed to open replay data file '{{.*}}/missing.record'{{$}}
// MISSING-RECORD-NOT: {{.}}
// BAD-RECORD: {{^}}llvm-inputgen-gpu: error: invalid InputGen data file '{{.*}}/bad.record'{{$}}
// BAD-RECORD-NOT: {{.}}
// READ-RECORD: {{^}}llvm-inputgen-gpu: error: failed to read InputGen data{{$}}
// READ-RECORD-NOT: {{.}}
// IMAGE: {{^}}llvm-inputgen-gpu: error: failed to read image file '{{.*}}/missing.image'{{$}}
// IMAGE-NOT: {{.}}
