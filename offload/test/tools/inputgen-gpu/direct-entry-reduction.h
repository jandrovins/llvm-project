// MISSING-DATA: error: failed to open replay data file
// GENERATE: serialized input =
// Count bounds a loop, so it is 1 to 8. With seed 0 the values sum to 15.
// GENERATE: result[0] = 15
// REPLAY: replay result[0] = 15
// OUTPUT-ERROR: error: failed to open generated data file

struct Inputs {
  int *Values;
  int Count;
};

__attribute__((noinline)) int reduce(int *Values, int Count) {
  int Sum = 0;
  for (int I = 0; I < Count; ++I)
    Sum += Values[I];
  return Sum;
}

int vvv_foo(struct Inputs *Input) {
  return reduce(Input->Values, Input->Count);
}
