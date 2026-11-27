// Many threads in two teams first-touch neighbouring bytes of the same mark
// words at once: chars, shorts and ints that share a 64-bit mark word, which
// each thread claims without the launch lock; longs that fill a word; unaligned
// ints across two words, which take the lock; stores of even bytes while other
// threads load the odd bytes of the same words; and, in global thread 0, a
// runtime memset across the boundary of an object's first piece while other
// threads load the bytes after it. Every location the program writes has one
// writer in the launch. Every integer drawn is 1, so every order of the first
// touches gives the same results and the same record: the three modes agree,
// and three generations give one record, at -O0 and -O2.
//
// Two more entries race on one field, where the order decides the outcome, so
// the test accepts each outcome a lock order gives. same_byte: thread 0 stores
// 7 to a word thread 1 loads, both relaxed atomics: thread 1 reads the drawn 1
// (it was first), the store's initial 0 (the store's first touch was first,
// its write not yet done) or 7. pointer_scalar: thread 0 loads a pointer field and reads through
// it while thread 1 reads the same eight bytes as an integer: either the
// pointer load is first, and both finish, or the integer load is, and the
// pointer load is error 5.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// DEFINE: %{generate} = %inputgen-gpu generate --seed=3 --int-min=1 --int-max=1
//
// RUN: %inputgen-gpu-build races -O0 %s %t.o0
// RUN: %{generate} --num-teams=2 --num-threads=128 %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.gen
// RUN: %{generate} --num-teams=2 --num-threads=128 %t.o0.generate --inputgen-data=%t.o0.second > /dev/null
// RUN: %{generate} --num-teams=2 --num-threads=128 %t.o0.generate --inputgen-data=%t.o0.third > /dev/null
// RUN: cmp %t.o0.record %t.o0.second
// RUN: cmp %t.o0.record %t.o0.third
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.chk
// RUN: FileCheck %s < %t.o0.gen
// RUN: FileCheck %s < %t.o0.rep
// RUN: FileCheck %s < %t.o0.chk
//
// RUN: %inputgen-gpu-build races -O2 %s %t.o2
// RUN: %{generate} --num-teams=2 --num-threads=128 %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.gen
// RUN: %{generate} --num-teams=2 --num-threads=128 %t.o2.generate --inputgen-data=%t.o2.second > /dev/null
// RUN: %{generate} --num-teams=2 --num-threads=128 %t.o2.generate --inputgen-data=%t.o2.third > /dev/null
// RUN: cmp %t.o2.record %t.o2.second
// RUN: cmp %t.o2.record %t.o2.third
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record > %t.o2.rep
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.chk
// RUN: FileCheck %s < %t.o2.gen
// RUN: FileCheck %s < %t.o2.rep
// RUN: FileCheck %s < %t.o2.chk
//
// RUN: %inputgen-gpu-build same_byte -O2 %s %t.same
// RUN: %{generate} --num-threads=2 %t.same.generate --inputgen-data=%t.same.record | FileCheck %s --check-prefix=SAME
// RUN: %inputgen-gpu replay-checked %t.same.generate --inputgen-data=%t.same.record | FileCheck %s --check-prefix=SAME
//
// RUN: %inputgen-gpu-build pointer_scalar -O2 %s %t.ptr
// RUN: %{generate} --num-threads=2 %t.ptr.generate --inputgen-data=%t.ptr.record > %t.ptr.out 2>&1 || true
// RUN: grep -E 'InputGen factory error 5|^result\[1\] = ' %t.ptr.out
// RUN: not grep -E 'InputGen factory error [0-46-9]' %t.ptr.out
//
// Global thread 0 reads the memset's bytes, 0, in place of its odd byte.
// CHECK: {{^(replay )?}}result[0] = 11111{{$}}
// CHECK-COUNT-255: {{^(replay )?}}result[{{[0-9]+}}] = 111111{{$}}
// CHECK-NOT: {{^(replay )?}}result[
//
// SAME: {{^(replay )?}}result[1] = {{[017]$}}

#include "apps/gpu-thread-id.h"

typedef int UnalignedInt __attribute__((aligned(1), may_alias));

long races(const char *C, const short *S, const int *I, const long *L,
           const char *U, char *W, char *M) {
  long G = GPU_TEAM_ID() * GPU_TEAM_SIZE() + GPU_THREAD_ID();
  // Sixteen threads per char and short, four per int and long.
  long Value = C[G % 32] + 10 * S[G % 32] + 100 * I[G % 64] + 1000 * L[G % 64];
  // Bytes 6 to 9 of every 8: across two mark words.
  Value += 10000 * *(const UnalignedInt *)(U + 6 + 8 * (G % 32));
  if (G == 0) {
    __builtin_memset(M + 1000, 0, 100);
    return Value + 100000 * M[1050];
  }
  // Odd threads load an odd byte, even ones store the even byte next to it,
  // then load past the memset.
  if (G % 2)
    return Value + 100000 * W[G];
  W[G] = 7;
  return Value + 100000 * M[1100 + G];
}

int same_byte(int *Q) {
  if (GPU_THREAD_ID() == 0) {
    __atomic_store_n(Q, 7, __ATOMIC_RELAXED);
    return 0;
  }
  return __atomic_load_n(Q, __ATOMIC_RELAXED);
}

long pointer_scalar(long **P) {
  if (GPU_THREAD_ID() == 0)
    return *P[0];
  return *(volatile long *)P;
}
