// Many threads in two teams first-touch neighbouring bytes of the same mark
// words at once: chars, shorts and ints that share a 64-bit mark word, which
// each thread claims without the launch lock; longs that fill a word; unaligned
// ints across two words, which take the lock; stores of even bytes while other
// threads load the odd bytes of the same words; and, in thread 0, a runtime
// memset across the boundary of an object's first piece while other threads
// load the bytes after it. Every integer drawn is 1, so every order of the first
// touches gives the same results and the same record: the three modes agree,
// and three generations give one record, at -O0 and -O2.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// DEFINE: %{generate} = %inputgen-gpu generate --seed=3 --int-min=1 --int-max=1 --num-teams=2 --num-threads=128
//
// RUN: %inputgen-gpu-build races -O0 %s %t.o0
// RUN: %{generate} %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.gen
// RUN: %{generate} %t.o0.generate --inputgen-data=%t.o0.second > /dev/null
// RUN: %{generate} %t.o0.generate --inputgen-data=%t.o0.third > /dev/null
// RUN: cmp %t.o0.record %t.o0.second
// RUN: cmp %t.o0.record %t.o0.third
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.chk
// RUN: FileCheck %s < %t.o0.gen
// RUN: FileCheck %s < %t.o0.rep
// RUN: FileCheck %s < %t.o0.chk
//
// RUN: %inputgen-gpu-build races -O2 %s %t.o2
// RUN: %{generate} %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.gen
// RUN: %{generate} %t.o2.generate --inputgen-data=%t.o2.second > /dev/null
// RUN: %{generate} %t.o2.generate --inputgen-data=%t.o2.third > /dev/null
// RUN: cmp %t.o2.record %t.o2.second
// RUN: cmp %t.o2.record %t.o2.third
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record > %t.o2.rep
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.chk
// RUN: FileCheck %s < %t.o2.gen
// RUN: FileCheck %s < %t.o2.rep
// RUN: FileCheck %s < %t.o2.chk
//
// Thread 0 of each team reads the memset's bytes, 0, in place of its odd byte.
// CHECK: {{^(replay )?}}result[0] = 11111{{$}}
// CHECK-COUNT-127: {{^(replay )?}}result[{{[0-9]+}}] = 111111{{$}}
// CHECK-NEXT: {{^(replay )?}}result[128] = 11111{{$}}
// CHECK-COUNT-127: {{^(replay )?}}result[{{[0-9]+}}] = 111111{{$}}
// CHECK-NOT: {{^(replay )?}}result[

#include "apps/gpu-thread-id.h"

typedef int UnalignedInt __attribute__((aligned(1), may_alias));

long races(const char *C, const short *S, const int *I, const long *L,
           const char *U, char *W, char *M) {
  long T = GPU_THREAD_ID();
  // Eight threads per char, four per short, two per int and long.
  long Value = C[T % 32] + 10 * S[T % 32] + 100 * I[T % 64] + 1000 * L[T % 64];
  // Bytes 6 to 9 of every 8: across two mark words.
  Value += 10000 * *(const UnalignedInt *)(U + 6 + 8 * (T % 32));
  if (T == 0) {
    __builtin_memset(M + 1000, 0, 100);
    return Value + 100000 * M[1050];
  }
  // Half the threads store even bytes, the others load the odd ones next to
  // them, and the rest load past the memset.
  if (T % 2)
    return Value + 100000 * W[T];
  W[T] = 7;
  return Value + 100000 * M[1100 + T];
}
