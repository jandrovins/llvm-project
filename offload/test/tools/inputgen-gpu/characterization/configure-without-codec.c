// A build embedding the tool without compiler-rt must configure successfully
// and explicitly report that the tool was skipped.
// RUN: rm -rf %t.build
// RUN: cmake -S %S/Inputs/no-codec -B %t.build -DINPUTGEN_TOOL_DIR=%S/../../../../tools/inputgen 2>&1 | FileCheck %s
// RUN: %not cmake --build %t.build --target llvm-inputgen-gpu
// CHECK: Skipping llvm-inputgen-gpu: compiler-rt's inputgen_gpu_host target is not available
