# Stage 6 plan: what dependencies carry

Status: proposed, for review. No code yet. Refines stage 6 of [data-model.md](data-model.md)
and changes parts of it (section 4).

## 1. How data crosses a dependency today

| Path | What is handed over | Where |
|---|---|---|
| PTG, same rank | A `parsec_datacopy_future_t` (promise) in the producer's repository entry, one slot per flow | `parsec_set_up_reshape_promise`, generated `data_lookup` |
| PTG, from a collection | A copy; a promise in the task's own entry only to convert it | `parsec_get_copy_reshape_from_desc` |
| Communication | A copy and its wire layout; on arrival, promises as for a local producer | `remote_dep_comm.c`, `parsec.c` |
| DTD | The tile's copy, written in place; `last_writer` and `readers` order the accesses | `insert_function.c`, `overlap_strategies.c` |
| Accelerators | The copies in `task->data[]`; replicas of a datum are compared by `version` | `device_gpu.c` |

A repository entry never holds a copy: every PTG data dependency goes through a promise, and
the consumer asserts there is one. When nothing has to be converted the promise is created
already fulfilled, and only counts consumers.

For an input with one consumer and no conversion, today costs:

| Who | Work |
|---|---|
| Producer | allocate the promise object and its description (`malloc`), retain the copy |
| Consumer, `data_lookup` | read the promise, retain the copy, release the promise |
| Promise destructor | release the copy, free both allocations |
| Consumer, completion | release the copy |

Five locked instructions and two allocations to hand over one pointer.

## 2. Where a version lives

No new object is needed in this stage.

- **A version that exists** is a copy and its `version` number. The repository slot holds the
  copy itself. The producer takes one reference per consumer, all in one atomic add after the
  first pass over the successors. A consumer takes over its reference instead of taking
  another.
- **A version that does not exist yet**, because it has to be converted, stays a promise.
- A slot holds one or the other. The low bit of the pointer says which: a shared mask in the
  entry would be written by several producers at once when a promise is set up in a
  successor's entry.

The same input then costs two locked instructions and no allocation: the producer's add and
the consumer's release. N consumers cost one add instead of N.

Stage 9 (copy-on-write) is the first to need to know when the readers of one flow are done.
A per-flow count goes in the entry then, not before.

## 3. Steps

Each step is its own commit, passes the three builds, and meets the gate.

### 6.0 Measure and clear the way

- `count.py --top` on the PTG patterns: locked instructions and allocations by function.
  Section 1's counts come from reading the code; confirm them.
- Add the two patterns the benchmark lacks: a producer with many consumers, and a consumer
  that converts.
- Delete the code under `PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE`. Nothing defines it, and it
  is a second reader of the repository slots.

### 6.1 Repository slots hold copies

| Site | Change |
|---|---|
| `parsec_set_up_reshape_promise` | without conversion, store the copy and count the consumer; no promise |
| `parsec_create_reshape_promise` | tag the pointer; "slot holds another copy" compares copies directly |
| `parsec_release_dep_fct` | pass on the slot, copy or promise |
| generated `data_lookup` (`jdf2c.c`) | a copy: use it, the reference is already ours; a promise: as today |
| `parsec_get_copy_reshape_from_desc`, `_inline` | unchanged apart from the tag |
| release of the producer's successors | one atomic add of the consumer count |

Risks:

- **A missing or extra reference.** Today every consumer releases a promise and retains a
  copy; both disappear together. A debug build should count the references handed out per
  entry and check them when the entry is freed.
- **`data_lookup` running twice** for one task, after `PARSEC_HOOK_RETURN_AGAIN`. A
  reference must be taken over only on the path that completes the flow.
- **`data_in` changes meaning** for a task just made ready: today it is the promise, then a
  copy. Anything that reads it before `data_lookup` needs checking.

Tests beyond the suites: one output consumed by several successors of which some convert
and some do not; the same after a remote receive; temporaries consumed on an accelerator.

Exit: PTG locked instructions and instructions per task strictly below the current counts
(chain: 60.02 and 4996.7).

### 6.2 DTD, accelerators, communication: no change

They already hand over copies. DTD writes in place, so it has one buffer per tile and
nothing for a version to distinguish until copy-on-write (stage 9) or timelines (stage 7).
This step is only the decision to leave them alone.

### 6.3 Self-contained release: design first

A datum without a collection is freed when only its own copies reference it, which every
release of such a copy has to test, claiming the copy on each device under the data lock.
Removing this means copies stop referencing their datum and consumers reference the datum
instead. The difficulty is a replica on a device list, which must be reclaimable without
keeping the datum alive and without dangling.

This is a simplification of eviction code with a history of races, not a speedup of 6.1.
It gets its own design note after 6.1, and can be refused there.

## 4. Changes to data-model.md

These need approval.

| data-model.md says | Proposed |
|---|---|
| Stage 6 deletes the `version` counter | Keep it. It is the identity of a version. Accelerator code compares replicas of one datum with it, and an object pointer would need an allocation for every collection tile to say the same. |
| A `parsec_data_version_t` object per write | Only for versions not yet produced: the existing promise, extended in stage 7 when tasks of another taskpool must name them. |
| Stage 6 covers DTD tiles, device and communication | PTG only. |
| Self-contained release deleted in stage 6 | Separate decision (6.3). |

Model section 3 stays as the description of the concepts.

## 5. Not covered

- Hash-table locks. 24 of the 60 locked instructions of the PTG chain are bucket locks for
  dependency tracking and repositories. 6.1 does not touch them. Recording every input of a
  task in its dependency-tracking entry would let consumers skip the lookup of their
  predecessors' entries; that is a change to dependency tracking, to weigh after 6.1.
- TTG and DPLASMA: whether they read repository slots has not been checked.
