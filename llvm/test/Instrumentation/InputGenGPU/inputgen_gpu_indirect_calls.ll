; An indirect call is accepted only when its callee is a function, or a load from
; a table of functions that only this module can write. A function pointer
; that may come from input holds a generated value, so calling it would jump
; into data. Each case runs for both targets and both images.
; RUN: split-file %s %t
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/argument.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/argument.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/argument.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/argument.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/helper-parameter.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/helper-parameter.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/helper-parameter.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/helper-parameter.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/load-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/load-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/load-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/load-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/vtable.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/vtable.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/vtable.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/vtable.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/select.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/select.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/select.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/select.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/phi.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/phi.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/phi.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/phi.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/invoke.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/invoke.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/invoke.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/invoke.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/memcpy-table.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/memcpy-table.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/memcpy-table.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/memcpy-table.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/table-of-globals.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/table-of-globals.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/table-of-globals.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/table-of-globals.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/exported-table.ll 2>&1 | FileCheck %s --check-prefix=OPAQUE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/exported-table.ll 2>&1 | FileCheck %s --check-prefix=OPAQUE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/exported-table.ll 2>&1 | FileCheck %s --check-prefix=OPAQUE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/exported-table.ll 2>&1 | FileCheck %s --check-prefix=OPAQUE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/inttoptr-initializer.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/inttoptr-initializer.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/inttoptr-initializer.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/inttoptr-initializer.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/external-table.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/external-table.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/external-table.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/external-table.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/externally-initialized.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/externally-initialized.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/externally-initialized.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/externally-initialized.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/rebuilt-address.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/rebuilt-address.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/rebuilt-address.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/rebuilt-address.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/stored-into-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/stored-into-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/stored-into-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/stored-into-input.ll 2>&1 | FileCheck %s --check-prefix=REJECTED --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/opaque-writer.ll 2>&1 | FileCheck %s --check-prefix=OPAQUE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/opaque-writer.ll 2>&1 | FileCheck %s --check-prefix=OPAQUE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/opaque-writer.ll 2>&1 | FileCheck %s --check-prefix=OPAQUE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/opaque-writer.ll 2>&1 | FileCheck %s --check-prefix=OPAQUE --implicit-check-not=define{{.*}}@__ig_
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/functions.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/functions.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/functions.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/functions.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/constant-table.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/constant-table.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/constant-table.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/constant-table.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/mutable-table.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/mutable-table.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/mutable-table.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/mutable-table.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/written-table.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/written-table.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/written-table.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/written-table.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-copy.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-copy.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/local-copy.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/local-copy.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/alias.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/alias.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/alias.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/alias.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/used-list.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=nvptx64-nvidia-cuda -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/used-list.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=generate -inputgen-gpu-entry-function=entry -S %t/used-list.ll 2>&1 | FileCheck %s --check-prefix=GENERATE --implicit-check-not=warning:
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=inputgen-gpu,verify -inputgen-gpu-image=replay -inputgen-gpu-entry-function=entry -S %t/used-list.ll 2>&1 | FileCheck %s --check-prefix=REPLAY --implicit-check-not=warning:
; REJECTED: warning: InputGen GPU does not support calling a function pointer that may come from input in 'entry'
; Since virtual-pointers-simple the opaque writer is itself a call the pass
; cannot instrument, which is rejected first.
; OPAQUE: warning: InputGen GPU does not support calling '{{write_slot|write_bits}}', which it cannot instrument, in 'entry'
; GENERATE: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_entry(
; REPLAY: define {{(ptx_kernel|amdgpu_kernel)}} void @__ig_replay_entry(

;--- argument.ll
; Rejected: An entry argument.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(ptr %fn) {
  %r = call i32 %fn(i32 1)
  ret i32 %r
}

;--- helper-parameter.ll
; Rejected: An entry argument called in a helper.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define internal i32 @apply(ptr %g) {
  %r = call i32 %g(i32 1)
  ret i32 %r
}
define i32 @entry(ptr %fn) {
  %r = call i32 @apply(ptr %fn)
  ret i32 %r
}

;--- load-input.ll
; Rejected: A function pointer loaded from input.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(ptr %t) {
  %f = load ptr, ptr %t, align 8
  %r = call i32 %f(i32 1)
  ret i32 %r
}

;--- vtable.ll
; Rejected: The shape of a C++ virtual call: the table pointer is loaded from input.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(ptr %obj) {
  %vt = load ptr, ptr %obj, align 8
  %slot = getelementptr ptr, ptr %vt, i64 1
  %f = load ptr, ptr %slot, align 8
  %r = call i32 %f(i32 1)
  ret i32 %r
}

;--- select.ll
; Rejected: A select of an input callee and a function.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(ptr %t, i1 %c) {
  %f = load ptr, ptr %t, align 8
  %s = select i1 %c, ptr %f, ptr @known
  %r = call i32 %s(i32 1)
  ret i32 %r
}

;--- phi.ll
; Rejected: A PHI of an input callee and a function.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(ptr %t, i1 %c) {
start:
  %f = load ptr, ptr %t, align 8
  br i1 %c, label %join, label %other
other:
  br label %join
join:
  %p = phi ptr [ %f, %start ], [ @known, %other ]
  %r = call i32 %p(i32 1)
  ret i32 %r
}

;--- invoke.ll
; Rejected: An invoke of an entry argument.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
declare i32 @personality(...)
define i32 @entry(ptr %fn) personality ptr @personality {
  %r = invoke i32 %fn(i32 1) to label %ok unwind label %lp
ok:
  ret i32 %r
lp:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
}

;--- local-input.ll
; Rejected: At -O0, a local holding a callee loaded from input.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(ptr %t) {
  %l.storage = alloca ptr, align 8, addrspace(5)
  %l = addrspacecast ptr addrspace(5) %l.storage to ptr
  %f0 = load ptr, ptr %t, align 8
  store ptr %f0, ptr %l, align 8
  %f = load ptr, ptr %l, align 8
  %r = call i32 %f(i32 1)
  ret i32 %r
}

;--- memcpy-table.ll
; Rejected: A table that a copy may fill.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
@from = internal constant ptr @known
define i32 @entry(i32 %x) {
  %l.storage = alloca ptr, align 8, addrspace(5)
  %l = addrspacecast ptr addrspace(5) %l.storage to ptr
  call void @llvm.memcpy.p0.p0.i64(ptr %l, ptr @from, i64 8, i1 false)
  %f = load ptr, ptr %l, align 8
  %r = call i32 %f(i32 %x)
  ret i32 %r
}

;--- table-of-globals.ll
; Rejected: A constant table holding a mutable global's address, not a function.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@slot = internal global ptr @known
@root = internal constant ptr @slot
define i32 @entry(ptr %p) {
  store ptr %p, ptr @slot, align 8
  %f = load ptr, ptr @root, align 8
  %r = call i32 %f(i32 1)
  ret i32 %r
}

;--- exported-table.ll
; Rejected: A table other modules can write, here through an opaque function given the bits of an input pointer.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@slot = global ptr @known
declare void @write_slot(i64)
define i32 @entry(ptr %fn) {
  %bits = ptrtoint ptr %fn to i64
  call void @write_slot(i64 %bits)
  %f = load ptr, ptr @slot, align 8
  %r = call i32 %f(i32 1)
  ret i32 %r
}

;--- inttoptr-initializer.ll
; Rejected: A table whose initial value is not a function.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@slot = internal global ptr inttoptr (i64 123456 to ptr)
define i32 @entry(i32 %x) {
  %f = load ptr, ptr @slot, align 8
  %r = call i32 %f(i32 %x)
  ret i32 %r
}

;--- external-table.ll
; Rejected: A constant table defined elsewhere.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@slot = external constant ptr
define i32 @entry(i32 %x) {
  %f = load ptr, ptr @slot, align 8
  %r = call i32 %f(i32 %x)
  ret i32 %r
}

;--- externally-initialized.ll
; Rejected: A table the host may set before the launch.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@slot = internal externally_initialized constant ptr @known
define i32 @entry(i32 %x) {
  %f = load ptr, ptr @slot, align 8
  %r = call i32 %f(i32 %x)
  ret i32 %r
}

;--- rebuilt-address.ll
; Rejected: An address rebuilt from an input pointer's bits by a GEP on null.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(ptr %fn) {
  %bits = ptrtoint ptr %fn to i64
  %f = getelementptr i8, ptr null, i64 %bits
  %r = call i32 %f(i32 1)
  ret i32 %r
}

;--- stored-into-input.ll
; Rejected: A function the program stores into input and loads back: the load is from input.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(ptr %obj) {
  store ptr @known, ptr %obj, align 8
  %f = load ptr, ptr %obj, align 8
  %r = call i32 %f(i32 1)
  ret i32 %r
}

;--- opaque-writer.ll
; Rejected: A local an external function may write, given the bits of an input pointer.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
declare void @write_bits(ptr, i64)
define i32 @entry(ptr %fn) {
  %l.storage = alloca ptr, align 8, addrspace(5)
  %l = addrspacecast ptr addrspace(5) %l.storage to ptr
  store ptr @known, ptr %l, align 8
  %bits = ptrtoint ptr %fn to i64
  call void @write_bits(ptr %l, i64 %bits)
  %f = load ptr, ptr %l, align 8
  %r = call i32 %f(i32 1)
  ret i32 %r
}

;--- functions.ll
; Accepted: A function, and a select of two.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @entry(i32 %x, i1 %c) {
  %s = select i1 %c, ptr @known, ptr @other
  %r = call i32 %s(i32 %x)
  ret i32 %r
}

;--- constant-table.ll
; Accepted: A constant table indexed by input.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@table = internal constant [2 x ptr] [ptr @known, ptr @other]
define i32 @entry(i32 %x, i64 %i) {
  %slot = getelementptr [2 x ptr], ptr @table, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  %r = call i32 %f(i32 %x)
  ret i32 %r
}

;--- mutable-table.ll
; Accepted: A module-internal table nothing writes, loaded volatile as the GPU test does.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@table = internal global [2 x ptr] [ptr @known, ptr @other]
define i32 @entry(i32 %x, i64 %i) {
  %slot = getelementptr [2 x ptr], ptr @table, i64 0, i64 %i
  %f = load volatile ptr, ptr %slot, align 8
  %r = call i32 %f(i32 %x)
  ret i32 %r
}

;--- written-table.ll
; Accepted: A module-internal table the program writes with a function.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@table = internal global [2 x ptr] [ptr @known, ptr null]
define i32 @entry(i32 %x, i64 %i) {
  %second = getelementptr [2 x ptr], ptr @table, i64 0, i64 1
  store ptr @other, ptr %second, align 8
  %slot = getelementptr [2 x ptr], ptr @table, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  %r = call i32 %f(i32 %x)
  ret i32 %r
}

;--- local-copy.ll
; Accepted: At -O0, a table entry copied into a local and called.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@table = internal constant [2 x ptr] [ptr @known, ptr @other]
define i32 @entry(i32 %x, i64 %i) {
  %l.storage = alloca ptr, align 8, addrspace(5)
  %l = addrspacecast ptr addrspace(5) %l.storage to ptr
  call void @llvm.lifetime.start.p5(ptr addrspace(5) %l.storage)
  %slot = getelementptr [2 x ptr], ptr @table, i64 0, i64 %i
  %f0 = load ptr, ptr %slot, align 8
  store ptr %f0, ptr %l, align 8
  %f = load ptr, ptr %l, align 8
  %r = call i32 %f(i32 %x)
  call void @llvm.lifetime.end.p5(ptr addrspace(5) %l.storage)
  ret i32 %r
}

;--- alias.ll
; Accepted: A call through an alias of a function.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@alias = internal alias i32 (i32), ptr @known
define i32 @entry(i32 %x) {
  %r = call i32 @alias(i32 %x)
  ret i32 %r
}

;--- used-list.ll
; Accepted: A table CUDA lists in llvm.compiler.used.
define internal i32 @known(i32 %x) {
  ret i32 %x
}
define internal i32 @other(i32 %x) {
  %y = add i32 %x, 1
  ret i32 %y
}
@table = internal global ptr @known
@llvm.compiler.used = appending global [1 x ptr] [ptr @table], section "llvm.metadata"
define i32 @entry(i32 %x) {
  %f = load ptr, ptr @table, align 8
  %r = call i32 %f(i32 %x)
  ret i32 %r
}
