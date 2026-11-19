//===-- inputgen_gpu_value_draw.h - Scalar values for GPU InputGen --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// How a generated scalar is drawn from a random word and the user's ranges.
// The device runtime draws the scalars a program reads first; the host codec
// draws the bytes of input globals before a launch. Both include this header,
// so the two draw a value of a kind and width the same way. Everything here is
// computed rather than tabled, so that the runtime reads no constant memory.
//
//===----------------------------------------------------------------------===//

#ifndef INPUTGEN_GPU_VALUE_DRAW_H
#define INPUTGEN_GPU_VALUE_DRAW_H

#include "inputgen_gpu_runtime_internal.h"

#include <stdint.h>

// The ranges generated values come from, as in the factory header.
typedef struct InputGenGPUValueRanges {
  int64_t IntMin;
  int64_t IntMax;
  double FloatMin;
  double FloatMax;
} InputGenGPUValueRanges;

// Scramble the bits of X, as the finalizer of splitmix64 does.
static inline uint64_t inputgenGPUMix(uint64_t X) {
  X ^= X >> 30;
  X *= 0xbf58476d1ce4e5b9ULL;
  X ^= X >> 27;
  X *= 0x94d049bb133111ebULL;
  return X ^ (X >> 31);
}

// The sixteenths from the first at or above Min to the last at or below Max,
// in units of 1/16; First is above Last when there is none. Min and Max are
// within the host-checked floating-point range, so these fit.
static inline void inputgenGPUSixteenths(double Min, double Max, int64_t *First,
                                         int64_t *Last) {
  double Lowest = Min * 16, Highest = Max * 16;
  *First = (int64_t)Lowest;
  *Last = (int64_t)Highest;
  *First += *First < Lowest;
  *Last -= *Last > Highest;
}

// The bands of the non-negative halves that are multiples of 1/16, in
// sixteenths: band 0 is every sixteenth below 128; band B from 1 to 9 holds the
// values from 2^(B+6) below 2^(B+7), which have ten bits of mantissa, so a step
// of 2^B sixteenths. Band 9 ends at 65504, the largest finite half. Each band
// starts and ends on a multiple of its step. Computed rather than tabled, so
// that the runtime reads no constant memory.
#define INPUTGEN_GPU_HALF_BANDS 10

// The multiples of Step from Lo to Hi that lie from Min to Max. Lo, Hi, Min
// and Max are not negative, and Lo and Hi are multiples of Step.
static inline int64_t inputgenGPUCountMultiples(int64_t Lo, int64_t Hi,
                                                int64_t Step, int64_t Min,
                                                int64_t Max, int64_t *First) {
  Lo = Lo > Min ? Lo : (Min + Step - 1) / Step * Step;
  Hi = Hi < Max ? Hi : Max / Step * Step;
  *First = Lo;
  return Lo <= Hi ? (Hi - Lo) / Step + 1 : 0;
}

// The magnitudes, in sixteenths, of the halves that are multiples of 1/16 from
// Min to Max sixteenths, all at least zero; with Index below their count,
// stores the Index-th in *Value and returns the count.
static inline int64_t inputgenGPUHalfMagnitudes(int64_t Min, int64_t Max,
                                                uint64_t Index,
                                                int64_t *Value) {
  int64_t Count = 0;
  for (int Band = 0; Band < INPUTGEN_GPU_HALF_BANDS; ++Band) {
    int64_t Step = (int64_t)1 << Band;
    int64_t Lo = Band ? (int64_t)2048 << (Band - 1) : 0;
    int64_t Hi = Band ? ((int64_t)4096 << (Band - 1)) - Step : 2047;
    int64_t First;
    int64_t InBand = inputgenGPUCountMultiples(Lo, Hi, Step, Min, Max, &First);
    if (Index >= (uint64_t)Count && Index < (uint64_t)(Count + InBand))
      *Value = First + (int64_t)(Index - (uint64_t)Count) * Step;
    Count += InBand;
  }
  return Count;
}

// The bits of the half K/16, which is exact.
static inline uint16_t inputgenGPUHalfBits(int64_t K) {
  uint16_t Sign = K < 0 ? 0x8000 : 0;
  uint64_t A = (uint64_t)(K < 0 ? -K : K);
  if (!A)
    return Sign;
  int E = 63 - __builtin_clzll(A);
  // A = 1.M * 2^E, so the value is 1.M * 2^(E - 4), with exponent field E + 11.
  uint64_t Mantissa = E <= 10 ? A << (10 - E) : A >> (E - 10);
  return (uint16_t)(Sign | (uint16_t)(E + 11) << 10 | (Mantissa & 0x3ff));
}

// Whether Value is one of the Count candidates.
static inline int inputgenGPUIsCandidate(const int64_t *Candidates,
                                         int32_t Count, int64_t Value) {
  for (int32_t I = 0; I < Count; ++I)
    if (Candidates[I] == Value)
      return 1;
  return 0;
}

// A value from Lowest to Highest that is none of the candidates, starting from
// Start: the first non-candidate above it, else below it. The candidates are
// at most a few, far fewer than the values of any access, so one exists.
static inline int64_t inputgenGPUNonCandidate(const int64_t *Candidates,
                                              int32_t Count, int64_t Start,
                                              int64_t Lowest, int64_t Highest) {
  int64_t Value = Start;
  while (inputgenGPUIsCandidate(Candidates, Count, Value) && Value < Highest)
    ++Value;
  if (!inputgenGPUIsCandidate(Candidates, Count, Value))
    return Value;
  Value = Start;
  while (inputgenGPUIsCandidate(Candidates, Count, Value) && Value > Lowest)
    --Value;
  return Value;
}

// Draw the value of an unseen input in Bits, low word first, from Random, and
// return whether there is one. The caller derives Random from its seed and the
// field, so the value does not depend on the order of loads; Offset is the
// field's offset in its object, which places an ascending element. Integers are
// from IntMin to IntMax, so the user can keep sizes and indices small and
// positive, and keep to what the access holds as a signed integer, so they read
// back unchanged; there is none when no value of the range fits the access.
// Floating-point values are multiples of 1/16 from FloatMin to FloatMax, exact
// in both formats; the host checked that the range has one. Either is drawn
// from the part of its range from HintMin to HintMax instead, if that part has
// a value; so a hint never leaves the range, and INT64_MIN to INT64_MAX, or any
// HintMin above HintMax, changes nothing.
//
// An exact hint (INPUTGEN_GPU_VALUE_EXACT_HINT), taken from the constants the
// program compares the integer against, is the exception when it lies wholly
// outside the range: its values are then drawn from HintMin to HintMax within
// what the access holds, and the range applies only when no such value exists.
// An exact hint with a value in the range keeps to the range like any other, so
// a guard such as n > 0 still gives 0 or 1, not -1.
//
// Candidates, constants too far apart for one interval, come first: with N of
// them that the access holds, the value is one of those N, or, as often as
// each, a value equal to none of them, so that every branch they decide is
// taken. That value is the range's, unless it is a candidate: then the nearest
// value above it through the run of consecutive candidates that the access
// holds, or failing that, below. With no candidate the access holds, the hint
// is ignored.
//
// An ascending integer, one of a pair of consecutive loop bounds, is element k
// (its offset in the object over its size) of an ascending array: Lo + k * D
// plus a seeded step from 0 to D, at most Hi, where Lo is the range's minimum
// raised to HintMin, Hi the range's maximum and D its span over twice HintMax,
// the number of elements the pass expects, and at least 1. Consecutive
// elements then differ by D minus one step plus the next, never less than 0,
// whatever the order of the loads, and every value stays in the range.
//
// A 128-bit integer is an integer of the range, as it would be at 64 bits,
// sign-extended. A half is drawn evenly from the multiples of 1/16 in the
// floating-point range that half holds exactly, which are all of them below
// 128 and fewer above, up to 65504; there is none when the range holds no
// such value. Neither takes a hint.
static inline int inputgenGPUDrawValue(
    const InputGenGPUValueRanges *Ranges, uint64_t Random, uint64_t Offset,
    int64_t Size, int32_t ValueKind, int64_t HintMin, int64_t HintMax,
    const int64_t *Candidates, int32_t CandidateCount, uint64_t Bits[2]) {
  int Ascending = (ValueKind & INPUTGEN_GPU_VALUE_ASCENDING) != 0;
  int Exact = (ValueKind & INPUTGEN_GPU_VALUE_EXACT_HINT) != 0;
  int Legal = (ValueKind & INPUTGEN_GPU_VALUE_LEGAL) != 0;
  int BoolBytes = (ValueKind & INPUTGEN_GPU_VALUE_BOOL_BYTES) != 0;
  ValueKind &= ~(INPUTGEN_GPU_VALUE_ASCENDING | INPUTGEN_GPU_VALUE_EXACT_HINT |
                 INPUTGEN_GPU_VALUE_LEGAL | INPUTGEN_GPU_VALUE_BOOL_BYTES);
  Bits[1] = 0;
  if (BoolBytes) {
    // Each byte a C bool.
    Bits[0] = Random & 0x0101010101010101ULL;
    return 1;
  }
  if (ValueKind == INPUTGEN_GPU_VALUE_INTEGER128) {
    int64_t Min = Ranges->IntMin, Max = Ranges->IntMax;
    uint64_t Span = (uint64_t)Max - (uint64_t)Min;
    Bits[0] =
        (uint64_t)Min + (Span == UINT64_MAX ? Random : Random % (Span + 1));
    Bits[1] = (int64_t)Bits[0] < 0 ? UINT64_MAX : 0;
    return 1;
  }
  if (ValueKind == INPUTGEN_GPU_VALUE_HALF) {
    int64_t First, Last, Unused = 0;
    inputgenGPUSixteenths(Ranges->FloatMin, Ranges->FloatMax, &First, &Last);
    // The non-negative values, then the negative ones by their magnitudes.
    int64_t Positive =
        Last < 0 ? 0
                 : inputgenGPUHalfMagnitudes(First > 0 ? First : 0, Last,
                                             UINT64_MAX, &Unused);
    int64_t Negative =
        First >= 0 ? 0
                   : inputgenGPUHalfMagnitudes(Last < -1 ? -Last : 1, -First,
                                               UINT64_MAX, &Unused);
    if (!Positive && !Negative)
      return 0;
    uint64_t Index = Random % (uint64_t)(Positive + Negative);
    int64_t K = 0;
    if (Index < (uint64_t)Positive) {
      inputgenGPUHalfMagnitudes(First > 0 ? First : 0, Last, Index, &K);
    } else {
      inputgenGPUHalfMagnitudes(Last < -1 ? -Last : 1, -First,
                                Index - (uint64_t)Positive, &K);
      K = -K;
    }
    Bits[0] = inputgenGPUHalfBits(K);
    return 1;
  }
  if (ValueKind == INPUTGEN_GPU_VALUE_INTEGER) {
    // What the access holds as a signed integer.
    int64_t Lowest = INT64_MIN, Highest = INT64_MAX;
    if (Size < 8) {
      int64_t Limit = (int64_t)1 << (8 * Size - 1);
      Lowest = -Limit;
      Highest = Limit - 1;
    }
    int64_t Min = Ranges->IntMin > Lowest ? Ranges->IntMin : Lowest;
    int64_t Max = Ranges->IntMax < Highest ? Ranges->IntMax : Highest;
    // A legal hint bounds every value, the one that avoids the candidates too:
    // where it meets the range, else the hint alone.
    if (Legal && HintMin <= HintMax) {
      int64_t Lo = Min > HintMin ? Min : HintMin;
      int64_t Hi = Max < HintMax ? Max : HintMax;
      Min = Lo <= Hi ? Lo : HintMin;
      Max = Lo <= Hi ? Hi : HintMax;
    }
    if (CandidateCount > 0) {
      // The candidates the access holds.
      int32_t Usable = 0;
      for (int32_t I = 0; I < CandidateCount; ++I)
        Usable += Candidates[I] >= Lowest && Candidates[I] <= Highest;
      if (Usable) {
        uint64_t Choice = Random % (uint64_t)(Usable + 1);
        for (int32_t I = 0; I < CandidateCount; ++I) {
          if (Candidates[I] < Lowest || Candidates[I] > Highest)
            continue;
          if (Choice-- == 0) {
            Bits[0] = (uint64_t)Candidates[I];
            return 1;
          }
        }
        // A value of the range, from another part of Random, or with an
        // empty range the least usable candidate, moved off the candidates.
        int64_t Start = Lowest;
        if (Min <= Max) {
          uint64_t Span = (uint64_t)Max - (uint64_t)Min;
          uint64_t Other = inputgenGPUMix(Random);
          Start = (int64_t)((uint64_t)Min +
                            (Span == UINT64_MAX ? Other : Other % (Span + 1)));
        } else {
          for (int32_t I = CandidateCount - 1; I >= 0; --I)
            if (Candidates[I] >= Lowest && Candidates[I] <= Highest)
              Start = Candidates[I];
        }
        Bits[0] = (uint64_t)inputgenGPUNonCandidate(
            Candidates, CandidateCount, Start, Legal ? Min : Lowest,
            Legal ? Max : Highest);
        return 1;
      }
      // No candidate fits, so the hint means nothing.
      Exact = 0;
      HintMin = INT64_MIN;
      HintMax = INT64_MAX;
    }
    if (Exact && HintMin <= HintMax && (HintMax < Min || HintMin > Max)) {
      int64_t Lo = HintMin > Lowest ? HintMin : Lowest;
      int64_t Hi = HintMax < Highest ? HintMax : Highest;
      if (Lo <= Hi) {
        uint64_t Span = (uint64_t)Hi - (uint64_t)Lo;
        Bits[0] =
            (uint64_t)Lo + (Span == UINT64_MAX ? Random : Random % (Span + 1));
        return 1;
      }
    }
    if (Min > Max)
      return 0;
    if (Ascending) {
      int Hinted = HintMin <= HintMax;
      int64_t Lo = Hinted && HintMin > Min && HintMin <= Max ? HintMin : Min;
      uint64_t Elements = Hinted && HintMax > 0 ? (uint64_t)HintMax : 1;
      uint64_t Span = (uint64_t)Max - (uint64_t)Lo;
      uint64_t Step = Span / Elements / 2;
      Step = Step ? Step : 1;
      uint64_t Element = Offset / (uint64_t)Size;
      uint64_t Extra = Random % (Step + 1);
      uint64_t Above = Element > Span / Step ? Span : Element * Step;
      Above = Span - Above < Extra ? Span : Above + Extra;
      Bits[0] = (uint64_t)Lo + Above;
      return 1;
    }
    if (HintMin <= HintMax && HintMin <= Max && HintMax >= Min) {
      Min = HintMin > Min ? HintMin : Min;
      Max = HintMax < Max ? HintMax : Max;
    }
    // The span of a full int64_t range does not fit, so use the bits as they
    // are.
    uint64_t Span = (uint64_t)Max - (uint64_t)Min;
    Bits[0] =
        (uint64_t)Min + (Span == UINT64_MAX ? Random : Random % (Span + 1));
    return 1;
  }
  // The sixteenths of the range, or of its hinted part if it has one. They are
  // within 2^24 of zero, so exact in a float.
  int64_t First, Last;
  inputgenGPUSixteenths(Ranges->FloatMin, Ranges->FloatMax, &First, &Last);
  double Min =
      (double)HintMin > Ranges->FloatMin ? (double)HintMin : Ranges->FloatMin;
  double Max =
      (double)HintMax < Ranges->FloatMax ? (double)HintMax : Ranges->FloatMax;
  // Only an overlap lies within the range, so only it converts safely.
  if (HintMin <= HintMax && Min <= Max) {
    int64_t HintFirst, HintLast;
    inputgenGPUSixteenths(Min, Max, &HintFirst, &HintLast);
    if (HintFirst <= HintLast) {
      First = HintFirst;
      Last = HintLast;
    }
  }
  double Point =
      (double)(First + (int64_t)(Random % (uint64_t)(Last - First + 1))) / 16;
  union {
    float Float;
    double Double;
    uint32_t FloatBits;
    uint64_t DoubleBits;
  } Value;
  if (ValueKind == INPUTGEN_GPU_VALUE_FLOAT) {
    Value.Float = (float)Point;
    Bits[0] = Value.FloatBits;
  } else {
    Value.Double = Point;
    Bits[0] = Value.DoubleBits;
  }
  return 1;
}

#endif
