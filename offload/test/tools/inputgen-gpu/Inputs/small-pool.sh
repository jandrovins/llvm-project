#!/bin/sh
# %inputgen-gpu: run llvm-inputgen-gpu ($1) on the rest of the arguments. A
# generation the test gives neither pool option runs with a pool, and a largest
# pool, of 16 MiB, as lit runs many GPU tests at once and the default pool is
# the largest one. %inputgen-gpu-tool runs the tool itself, for the defaults.
Tool=$1
shift
if [ "$1" = generate ]; then
  case " $* " in
  *" --pool-bytes"* | *" --max-pool-bytes"*) ;;
  *) set -- "$@" --pool-bytes=16777216 --max-pool-bytes=16777216 ;;
  esac
fi
exec "$Tool" "$@"
