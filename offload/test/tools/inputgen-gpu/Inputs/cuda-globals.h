// What a CUDA program declares, for device-only compiles of the input global
// tests: clang marks every __device__ and __constant__ variable
// externally_initialized, which is how the pass tells input globals apart.
// The tests compile with
//   -x cuda --cuda-device-only --cuda-gpu-arch=<arch> -nocudainc -nocudalib
//   -Wno-unknown-cuda-version
// and declare their entry functions extern "C".
#define __device__ __attribute__((device))
#define __constant__ __attribute__((constant))
extern "C" __device__ int printf(const char *, ...);
