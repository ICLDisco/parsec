#!/usr/bin/env python3
#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#
"""Instructions, branches and locked instructions per task of data_overhead.

Each pattern is run under callgrind at two sizes; the difference of the counts
divided by the difference of the number of tasks removes the cost of setting up.
Events are collected only in the thread running the taskpool, between entering
and leaving run_ptg() or run_dtd(). "parsec" counts what runs in libparsec and
in the test itself (the generated task code), "all" adds libc and the rest.

    count.py <path to data_overhead> [--valgrind V] [--top N]

VALGRIND_LIB is honoured, for a valgrind unpacked outside its prefix.
"""
import argparse
import collections
import os
import subprocess
import sys
import tempfile

READERS = 4
# pattern -> tasks for a given size
PATTERNS = {
    "chain": lambda size: size,
    "pipe": lambda size: 2 * size,
    "fan": lambda size: size * (1 + READERS),
    "convert": lambda size: 2 * size,
    "dtd-chain": lambda size: size,
    "dtd-fan": lambda size: size * (1 + READERS),
}
SIZES = (1000, 3000)


def parse(path):
    """Self cost of every function: {(object, function): {event: count}}."""
    costs = collections.defaultdict(collections.Counter)
    events, obj, function, skip = [], "?", "?", False
    with open(path) as profile:
        for line in profile:
            if line.startswith("events:"):
                events = line.split()[1:]
            elif line.startswith("ob="):
                obj = os.path.basename(line[3:].strip())
            elif line.startswith("fn="):
                function = line[3:].strip()
            elif line.startswith("calls="):
                skip = True  # the next line is the inclusive cost of the call
            elif line[:1].isdigit():
                if skip:
                    skip = False
                    continue
                values = line.split()[1:]
                costs[(obj, function)].update(dict(zip(events, map(int, values))))
    return costs


def run(args, pattern, size):
    with tempfile.TemporaryDirectory() as workdir:
        out = os.path.join(workdir, "callgrind.out")
        env = dict(os.environ,
                   PARSEC_MCA_device_cuda_enabled="0",
                   PARSEC_MCA_device_hip_enabled="0",
                   PARSEC_MCA_device_level_zero_enabled="0",
                   OMPI_MCA_pml="ob1", OMPI_MCA_btl="self")
        command = [args.valgrind, "--tool=callgrind", "--collect-bus=yes",
                   "--branch-sim=yes", "--compress-strings=no", "--compress-pos=no",
                   "--collect-atstart=no",
                   "--toggle-collect=run_ptg*", "--toggle-collect=run_dtd*",
                   "--callgrind-out-file=" + out,
                   args.binary, pattern, str(size), str(READERS)]
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=1200)
        if done.returncode != 0:
            sys.exit("%s %d failed (%d):\n%s" % (pattern, size, done.returncode, done.stderr[-3000:]))
        return parse(out)


def total(costs, ours_only):
    result = collections.Counter()
    for (obj, _), events in costs.items():
        if ours_only and not (obj.startswith("libparsec") or obj == "data_overhead"):
            continue
        result.update(events)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary")
    parser.add_argument("--valgrind", default="valgrind")
    parser.add_argument("--top", type=int, default=0,
                        help="also list the N functions with the most locked instructions per task")
    parser.add_argument("--pattern", action="append", choices=PATTERNS)
    args = parser.parse_args()

    print("%-10s %-7s %12s %10s %10s" % ("pattern", "scope", "instructions", "branches", "locked"))
    for pattern in args.pattern or PATTERNS:
        small, large = (run(args, pattern, size) for size in SIZES)
        tasks = PATTERNS[pattern](SIZES[1]) - PATTERNS[pattern](SIZES[0])
        for scope, ours_only in (("parsec", True), ("all", False)):
            delta = total(large, ours_only)
            delta.subtract(total(small, ours_only))
            print("%-10s %-7s %12.1f %10.1f %10.2f" %
                  (pattern, scope, delta["Ir"] / tasks,
                   (delta["Bc"] + delta["Bi"]) / tasks, delta["Ge"] / tasks))
        if args.top:
            per_function = []
            for key in large:
                delta = collections.Counter(large[key])
                delta.subtract(small.get(key, {}))
                per_function.append((delta["Ge"] / tasks, (delta["Bc"] + delta["Bi"]) / tasks, key))
            for locked, branches, (obj, function) in sorted(per_function, reverse=True)[:args.top]:
                print("    %6.2f locked %8.1f branches  %s (%s)" % (locked, branches, function, obj))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
