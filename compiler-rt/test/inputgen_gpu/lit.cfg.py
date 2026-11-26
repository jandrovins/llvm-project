import os
import re
import shlex
import subprocess

import lit.formats

config.name = "InputGenGPU"
config.test_format = lit.formats.ShTest()
config.suffixes = [".c", ".cpp"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.inputgen_gpu_lit_binary_dir, "Output")
config.substitutions.append(("%inputgen-gpu-src", config.inputgen_gpu_src))
config.substitutions.append(("%inputgen-gpu-runtime-bc", config.inputgen_gpu_runtime_bc))
config.substitutions.append(("%inputgen-gpu-cc", config.clang))
config.substitutions.append(("%inputgen-gpu-cxx", config.clang + " --driver-mode=g++"))
config.substitutions.append(("%inputgen-gpu-include", config.inputgen_gpu_include))

if config.inputgen_gpu_runtime_available:
    config.available_features.add("inputgen-gpu-runtime")
if config.inputgen_gpu_host_test:
    config.available_features.add("inputgen-gpu-host-test")

# Whether the compiler can produce PTX: a build for AMDGPU alone has no NVPTX
# backend, although it still emits NVPTX IR.
try:
    targets = subprocess.run(
        shlex.split(config.clang) + ["-print-targets"],
        capture_output=True,
        text=True,
    ).stdout
except OSError:
    targets = ""
if re.search(r"^\s*nvptx64\s", targets, re.MULTILINE):
    config.available_features.add("inputgen-gpu-nvptx-backend")
