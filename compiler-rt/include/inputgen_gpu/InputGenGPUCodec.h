//===-- InputGenGPUCodec.h - InputGen GPU host codec API --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef COMPILER_RT_INPUTGEN_GPU_CODEC_H
#define COMPILER_RT_INPUTGEN_GPU_CODEC_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace inputgen_gpu {

struct FactoryConfig {
  // Teams to launch and threads per team, in X here and in Y and Z at the end.
  uint32_t NumTeamsX = 1;
  uint32_t NumThreadsX = 1;
  // The capacity of every object but object zero, and the most argument bytes.
  uint64_t ObjectBytes = 0;
  // Object ids of the launch, which every thread shares, including object
  // zero, the arguments.
  uint32_t MaxObjects = 1024;
  // Generation draws every value from Seed, the same for every GPU thread, and
  // makes integers from IntMin to IntMax and floating-point multiples of 1/16 from FloatMin to
  // FloatMax, all inclusive. An integer keeps to what its access holds as a
  // signed integer, and a load where no value of the range fits is error 5; the
  // floating-point range must lie within 2^20 of zero and include a multiple of
  // 1/16. This is the one place the default ranges are set; no
  // single range suits every program, so tests set their own.
  uint64_t Seed = 0;
  int64_t IntMin = 0;
  int64_t IntMax = 16;
  double FloatMin = -16;
  double FloatMax = 16;
  // Last, so that initializers listing the fields above keep their meaning.
  uint32_t NumTeamsY = 1;
  uint32_t NumTeamsZ = 1;
  uint32_t NumThreadsY = 1;
  uint32_t NumThreadsZ = 1;
  // Bytes of the pool, which holds every object of the launch; 0 means 16
  // times ObjectBytes. MaxPoolBytes bounds the pool a generation runs again
  // with when objects or the pool turn out too small, and the largest object;
  // 0 means the larger of DefaultMaxPoolBytes and PoolBytes. A factory's Config
  // holds the
  // values used.
  uint64_t PoolBytes = 0;
  uint64_t MaxPoolBytes = 0;
};

class Error {
public:
  Error() = default;
  explicit Error(std::string Message) : Message(std::move(Message)) {}

  explicit operator bool() const { return !Message.empty(); }
  const std::string &message() const { return Message; }

private:
  std::string Message;
};

template <class T> class Result {
public:
  Result(T Value) : Storage(std::move(Value)) {}
  Result(Error Failure) : Storage(std::move(Failure)) {}

  explicit operator bool() const { return std::holds_alternative<T>(Storage); }
  T &value() & { return std::get<T>(Storage); }
  const T &value() const & { return std::get<T>(Storage); }
  T &&value() && { return std::get<T>(std::move(Storage)); }
  const Error &error() const { return std::get<Error>(Storage); }

private:
  std::variant<T, Error> Storage;
};

// An input global: its name, address space and the bytes it starts with.
struct InputGlobal {
  std::string Name;
  uint32_t AddressSpace = 0;
  uint64_t NameHash = 0;
  std::vector<uint8_t> Bytes;
};

// A factory's bytes, zero when made. Most of a large pool is never touched, so
// they come from calloc, whose zero pages take no memory until written: the
// host's memory follows the bytes a launch uses, not the pool's size. The
// process still needs the factory's whole size as address space. A failed
// allocation leaves data() null and size() 0.
class FactoryBytes {
public:
  FactoryBytes() = default;
  explicit FactoryBytes(size_t Size);
  FactoryBytes(const FactoryBytes &Other);
  FactoryBytes(FactoryBytes &&Other) noexcept;
  FactoryBytes &operator=(FactoryBytes Other) noexcept;
  ~FactoryBytes();

  uint8_t *data() { return Data; }
  const uint8_t *data() const { return Data; }
  size_t size() const { return Size; }
  bool operator==(const FactoryBytes &Other) const;
  bool operator!=(const FactoryBytes &Other) const { return !(*this == Other); }

private:
  uint8_t *Data = nullptr;
  size_t Size = 0;
};

struct Factory {
  FactoryConfig Config;
  // What the host made the factory for: INPUTGEN_MODE_GENERATE or
  // INPUTGEN_MODE_REPLAY, kept on the host, as the device's copy is in memory
  // user code shares.
  uint32_t Mode = 0;
  // Object zero's bytes at the start of the pool, as the host set them:
  // ObjectBytes in a generation, the recorded arguments rounded up to 16 in a
  // replay.
  uint64_t ArgumentReservation = 0;
  // A replay's capacity of each object, from the record, which places object
  // K > 0 at ArgumentReservation plus the capacities of objects 1 to K - 1, in
  // one piece. Empty in a generation, whose objects the device places.
  std::vector<uint64_t> Capacities;
  // The input globals, in the order of the factory's global section.
  std::vector<InputGlobal> Globals;
  FactoryBytes Bytes;

  const uint8_t *data() const { return Bytes.data(); }
  uint8_t *data() { return Bytes.data(); }
  size_t size() const { return Bytes.size(); }
};

// A part of a factory's bytes, [Offset, Offset + Bytes).
struct FactoryRange {
  uint64_t Offset = 0;
  uint64_t Bytes = 0;
};
// What the host copies of Value to a device factory it first zeroed: the
// header through the tables, a replay's recorded objects in each region of
// the pool, and the input globals. A generation's pool starts zero.
std::vector<FactoryRange> uploadRanges(const Factory &Value);
// What the host reads back after the setup kernel: the header, where it says
// whether the globals match, and the global table, where it puts addresses.
std::vector<FactoryRange> globalSetupRanges(const Factory &Value);
// What the host reads back first after the program's launch: the header
// through the tables, which hold the launch state, the results and where each
// object is.
FactoryRange fixedRange(const Factory &Value);
// Then, with that part read: the used part of each region of the pool, from 0
// to the launch's PoolTop in a generation, when it is a multiple of 16 inside
// the pool (none otherwise, and the host then rejects the launch), and the
// whole pool of a replay, whose objects the host placed. The rest of the pool,
// the by-value slots and the globals are never read back.
std::vector<FactoryRange> usedPoolRanges(const Factory &Value);

// The default pool of a generation on a device of DeviceBytes of memory: the
// factory takes at most half of it, and at most 6 GiB, so the pool's three
// regions share what the header, the tables, the result slots, the globals and
// SlotBytes of by-value slots per thread leave; a multiple of 16, and 0 when
// they leave nothing.
constexpr uint64_t MaxDefaultFactoryBytes = uint64_t(6) << 30;
uint64_t defaultPoolBytes(const FactoryConfig &Config,
                          const std::vector<InputGlobal> &Globals,
                          uint64_t SlotBytes, uint64_t DeviceBytes);

// Whether a generation configuration is valid, as createGenerationFactory
// checks it, without allocating a factory.
Error validateGenerationConfig(const FactoryConfig &Config);
Result<Factory> createGenerationFactory(const FactoryConfig &Config,
                                        std::vector<InputGlobal> Globals = {});
// The bytes of one thread's by-value slots that an image's by-value slot table,
// the bytes of its "__ig_byval_slots" global, asks for; an error for bytes
// that are not such a table.
Result<uint64_t> byValSlotBytes(const std::vector<uint8_t> &Table);
// Reserve SlotBytes of by-value slots for every thread of Value, at its end,
// all marked absent, so that a by-value argument's writes stay each thread's.
// Before the factory goes to the device; at most once.
Error addByValSlots(Factory &Value, uint64_t SlotBytes);
// The largest pool a replay allocates by default, that of the largest default
// factory: a record claiming more is rejected, so that a corrupt one cannot
// exhaust host memory. Also the largest pool a configuration that names none
// gets.
constexpr uint64_t DefaultMaxPoolBytes = uint64_t(2) << 30;
// A replay factory for the record in Filename, whose pool may take at most
// MaxPoolBytes, or DefaultMaxPoolBytes for 0.
Result<Factory> createReplayFactory(const std::string &Filename,
                                    uint64_t MaxPoolBytes = 0);
// Whether the program's own code can run on a replay factory without the
// callbacks. The device then writes every recorded pointer field before the
// program starts, so each must be unseen, not scalar input, and overlap no
// other. Checked replay needs no such thing: its callbacks report error 5.
Error checkNativeReplay(const Factory &Value);
Error writeGenerationRecord(const std::string &Filename, const Factory &Value);

// After the setup launch: the address the image's setup kernel published for
// each input global, 0 for one the host must write by name, or an error naming
// the first global the image does not have as an input global of that size.
Result<std::vector<uint64_t>> inspectGlobalSetup(const Factory &Value);

// What a thread's ResultBits hold, low word first. An integer of up to 64 bits
// is extended to 64 bits in the low word, and the high word is its sign; a
// 128-bit integer fills both; a floating-point value has its bits in the low
// word.
enum class ResultKind : uint32_t {
  None = 0,
  Integer = 1,
  Float = 2,
  Double = 3,
  Half = 6,
  Integer128 = 7,
};

struct ThreadResult {
  // The launch's error, for the thread that reported it, and 0 for the others.
  uint32_t ErrorCode = 0;
  ResultKind Kind = ResultKind::None;
  uint64_t ResultBits[2] = {0, 0};
};

Result<std::vector<ThreadResult>> inspectThreadResults(const Factory &Value);

// The device's error codes a generation can recover from by running again:
// the pool had no room for an object, or an access across two pieces apart in
// the pool needed objects whose first piece holds it.
constexpr uint32_t PoolErrorCode = 8;
constexpr uint32_t ObjectErrorCode = 9;
// Why the pool ran out: a new object did not fit, or an object could not grow.
constexpr uint32_t PoolCreation = 1;
constexpr uint32_t PoolGrowth = 2;

// The launch's first error and the thread that reported it; Code 0 for none.
struct LaunchError {
  uint32_t Code = 0;
  uint32_t Thread = 0;
};
LaunchError inspectLaunchError(const Factory &Value);

// After a generation that stopped with error 9: the end of the largest access
// past an object's capacity, which larger objects would hold.
uint64_t neededObjectBytes(const Factory &Value);

// What the runs of one generation have shown about the memory it needs: the
// largest object any of them needed, at least the argument bytes, which object
// zero's reservation of ObjectBytes holds, a multiple of 16; and the most
// objects any of them needed, object zero included.
struct MemoryNeeds {
  uint64_t ObjectBytes = 0;
  uint32_t Objects = 0;
};

// The configuration a generation runs again with after a run with
// configuration Ran stopped with error Code, PoolErrorCode or ObjectErrorCode,
// having created ObjectCount objects (object zero included), with
// ArgumentBytes of arguments; NeededBytes is the largest end an object of the
// run had to hold past its pieces (0 when nothing grew), and for
// PoolErrorCode, PoolFailure says why the pool ran out; Needs gathers what the
// runs have shown. Objects grow in the launch, so only these run again:
//  - the pool running out when it is the largest, Ran.MaxPoolBytes (a smaller
//    pool the user asked for is final), for a known reason;
//  - an access across two pieces apart in the pool (error 9).
// The next run takes the largest pool, and gives every object a first piece
// of the largest multiple of 16 that leaves room for twice the most objects
// any run needed (at least 16 of them), but no smaller than any object needed:
// smaller than the run's when a new object did not fit and nothing grew; larger
// otherwise, so that every object needed so far fits its first piece, as large
// as needed so far. No configuration when that does not get further. The next
// run holds every object needed so far, each as large as needed so far, so if
// it fails again it raises Needs.ObjectBytes or Needs.Objects, both bounded: a
// generation ends.
std::optional<FactoryConfig>
retryConfig(const FactoryConfig &Ran, uint32_t Code, uint32_t ObjectCount,
            uint64_t ArgumentBytes, uint64_t NeededBytes, uint32_t PoolFailure,
            MemoryNeeds &Needs);
// The same, from a generation factory's launch state after its run.
std::optional<FactoryConfig> retryConfig(const Factory &Ran,
                                         MemoryNeeds &Needs);

// The objects of a launch as the host may trust them: how many, the argument
// bytes, and each relation's {owner, field offset} -> {target, offset}, read
// from a factory and checked against its configuration.
struct ObjectRelation {
  uint32_t Owner = 0;
  uint32_t FieldOffset = 0;
  uint32_t Target = 0;
  uint32_t TargetOffset = 0;
  // The INPUTGEN_GPU_VALUE_* pointer kind the field was first read as.
  uint32_t Kind = 0;
};
// One piece of an object: the object's offsets [Start, Start + Bytes), at
// PoolAt in each of the pool's regions.
struct ObjectPiece {
  uint64_t Start = 0;
  uint64_t PoolAt = 0;
  uint64_t Bytes = 0;
};
struct ObjectLayout {
  uint32_t ObjectCount = 0;
  uint64_t ArgumentBytes = 0;
  std::vector<ObjectRelation> Relations;
  // Each object's pieces, in offset order, as checked when the layout was
  // read: what the digests read, whatever the factory's bytes say since.
  std::vector<std::vector<ObjectPiece>> Pieces;
  // The bytes of each object a digest covers, the same in every mode: object
  // zero's argument bytes, and every other object's recorded capacity (see
  // InputGenGPUInputFileHeader).
  std::vector<uint64_t> Spans;
};
// Read before a replay's launch, whose program may overwrite the table, or
// after a generation, from the table the runtime filled.
Result<ObjectLayout> describeObjects(const Factory &Value);

// Whether a native replay of a record with the objects of Layout can run on a
// replay image whose by-value arguments are the Count entries of Table, the
// bytes of its "__ig_byval_slots" (empty for none): the image copies each
// struct whole from the object its argument's pointer field names, with no
// callback to check it, so each argument needs a by-value relation of the
// record at its offset in the arguments, to offset 0 of an object that holds
// the whole struct; and the record may have no by-value relation the image
// does not take.
Error checkNativeByValues(const ObjectLayout &Layout,
                          const std::vector<uint8_t> &Table, uint32_t Count);

// One object's final bytes: its path from the arguments ("args", then
// "+<field offset>" for each relation from them, "#<id>" for an object no
// path reaches) and an FNV-1a digest of its data up to its span, leaving out
// the 8 bytes of
// each recorded pointer field it owns, which hold a token in the generate
// image and an address in native replay. In breadth-first order from the
// arguments, fields by offset, so the order follows the paths, not the ids.
struct ObjectDigest {
  std::string Path;
  uint64_t Digest = 0;
};
std::vector<ObjectDigest> objectDigests(const Factory &Value,
                                        const ObjectLayout &Layout);

// Generates the input globals a generate image's layout describes (the bytes
// of its __ig_global_layout), from Config's seed and ranges. Every thread reads
// the same values: they depend on the seed, the global's name and the field's
// offset, as an unhinted argument scalar of that kind and width would. Fails on
// a malformed layout, or naming the global when no value of the ranges fits a
// field.
Result<std::vector<InputGlobal>>
generateInputGlobals(const std::vector<uint8_t> &Layout,
                     const FactoryConfig &Config);

} // namespace inputgen_gpu

#endif // COMPILER_RT_INPUTGEN_GPU_CODEC_H
