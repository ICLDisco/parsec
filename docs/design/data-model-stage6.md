# Stage 6 plan: what dependencies carry

Refines stage 6 of [data-model.md](data-model.md).

Goal: in PTG and DTD, a dependency hands the consumer the copy it has to read, at the version
it has to read, so that no consumer searches for it. No `parsec_data_version_t` in this
stage: a version is a copy and its `version` number. PTG comes first. TTG is not part of this
plan; it is left to its maintainers.

## 1. Where each DSL stood before this stage

| Path | What is handed over today | Gap |
|---|---|---|
| PTG, same rank | A `parsec_datacopy_future_t` (promise) in the producer's repository entry, one slot per flow | A promise even with nothing to convert |
| PTG, after a receive | As above | Same |
| DTD, same rank | The predecessor's copy, stored in the successor's `data_in` at release | It can be stale, so every writer searches for a newer one |
| DTD, after a receive | The received copy | None found |
| Hand-written task classes (`map_operator.c`) | The copy | None |
| TTG | Its own tracking, outside this repository | Not examined, not covered here |

### Measured (stage 5 Release, locked instructions per task)

PTG chain, 60.02 in total: 24 are hash-table bucket locks, and the three promise functions
take 4 (`parsec_new_reshape_promise` 1, `parsec_get_copy_reshape_from_dep` 2,
`parsec_cleanup_reshape_promise` 1). The consumer also releases the copy.

DTD chain, 36.02 in total: `parsec_dtd_data_retain_latest_copy` takes 3, and giving back what
it retained takes one more.

## 2. The `version` counter: what it is for

| Use | Example | Could something else do it? |
|---|---|---|
| Which copy of a datum is current. A write leaves the other copies valid, so this is the only record that they are stale. | source selection in `data.c`, write-back and eviction in `device_gpu.c` | Yes, one "current" bit per device on the datum, updated by readers and writers |
| Whether two copies hold the same value | reading from a peer accelerator instead of the host | Same bits |
| Whether a copy was rewritten while no lock was held | `parsec_gpu_data_copy_acquire_reader`, the write-back task in `transfer_gpu.c` | No, a generation number is needed |
| Which value a DTD message carries | `remote_dep.c`, `remote_dep_comm.c` | No |

It does not order tasks or detect a missing dependency, and PTG messages do not carry it.

It costs plain loads and increments, except for DTD `ATOMIC_WRITE`, which increments it
atomically. It is only as good as the writers: a write through a read access is invisible to
it, as in `stencil_1D.jdf`.

Conclusion: keep it. Removing it would still need a generation number and a value on the
wire, and would trade a private increment for updates of a word shared by all copies.

## 3. Steps

Each step is its own commit, passes the three builds, and meets the gate.

### 6.0 Measure and clear the way

Done:

- The measurements of section 1.
- The benchmark pattern that was missing, `convert`: a consumer that converts.
- The code under `PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE` is deleted. Nothing defined it, and
  it was a second reader of the repository slots.

### 6.1 PTG: repository slots hold copies (done)

A copy that needs no conversion goes into the slot itself. The producer takes one reference
per consumer, in one atomic add after the first pass over the successors. A consumer takes
over its reference. A value that may have to be converted stays a promise. The low bit of the
pointer tells which: a shared mask in the entry would be written by several producers at once.

The producer cannot see at run time whether a consumer asks for another shape (`[type]` on
its input). `ptgpp` decides it per output flow: `PARSEC_FLOW_HANDS_OVER_COPY` is set when no
successor of the flow has a typed input. If one does, every successor of that flow gets a
promise. Task classes not written by `ptgpp` do not set the flag and are unchanged.

| Site | Change |
|---|---|
| `jdf2c.c` | set the flag; a consumer of such a flow takes a copy from the slot as it is |
| `parsec_set_up_reshape_promise` | flagged flow, no remote conversion: store the copy, count the consumer |
| `parsec_create_reshape_promise`, `_inline` | tag promises; a slot holding a copy leaves no promise to share |
| generated `release_deps` | one atomic add of the consumer count |

Until `data_lookup` runs, `data_in` holds what the slot holds. Only the task printer of debug
builds read it that early; it now prints `*` for a promise.

Results (Release, per task, against the same build without 6.1):

| Pattern | Instructions | Branches | Locked |
|---|---|---|---|
| chain | 4996.7 to 4592.7 | 592.7 to 545.7 | 60.02 to 57.02 |
| pipe | 4820.7 to 4618.7 | 598.7 to 575.2 | 65.52 to 64.02 |
| fan | 5438.5 to 5185.5 | 644.7 to 618.5 | 65.42 to 62.42 |
| convert | 6262.7 to 6272.2 | 796.2 to 799.2 | 82.52 to 82.52 |

The converting path pays 9.5 instructions and 3 branches for the added tests. DTD is
unchanged.

### 6.2 DTD: the value handed over is the one to work on (done)

Every writer used to search its datum for a newer copy, under the datum lock. Logging the
overrides across the DTD tests gave two causes: a task with no parent (the first to use the
data, or the first after a flush), and the task behind a `PARSEC_ATOMIC_WRITE` run, whose
tasks are readers to the dependencies and hand nothing on.

- A task with a parent works on the version it was handed, with no search. Debug builds with
  reference checks (`PARSEC_DEBUG_PARANOID`) assert nothing newer exists.
- A task with no parent looks up the current version; a late successor is handed it at
  insertion. Nothing but the parent could have changed it.
- A run makes one version, however many tasks it has: the version it started from is latched
  in the tile, and each task, and the epilogue on a device, gives its copy that plus one. The
  epilogue and the flush look the value up.
- A GPU task reloading its copy fails instead of taking a host copy older than the version it
  was handed.

Result: DTD chain from 36.02 to 32.02 locked instructions and 3230.5 to 3190.5 instructions
per task; fan from 33.40 to 32.60 and 3117.5 to 3109.5.

### 6.3 Accelerators and communication (checked)

They use the copies of `data_in` and compare versions among the copies of one datum, which is
choosing a replica, not finding the value. Neither reads a repository slot: the only readers
are `parsec.c`, `parsec_reshape.c` and the code `ptgpp` generates for `data_lookup`, so no
change was needed for 6.1.

## 4. Not in stage 6: self-contained release

A datum and its copies reference each other: the datum holds its copies, and each copy holds
its datum. A collection tile is destroyed by its collection. A datum with no collection (a
`NEW`, a received or a reshaped temporary) has nobody to destroy it. So after every release
of one of its copies, `parsec_data_release_self_contained_data_ext` asks whether only its own
copies still reference the datum and nobody else references them, and if so takes the datum
lock, claims each copy and frees everything.

It costs 5 locked instructions per temporary in that function alone (PTG `pipe` pattern), and
it has had races: a copy can be taken, evicted or filled while the question is being asked.

Removing it means replacing it, not leaking temporaries: copies stop counting as references
to their datum, consumers reference the datum, and the last consumer frees it. The hard part
is a copy that sits on an accelerator list at that moment.

Nothing in stage 6 depends on this. It is not scheduled.

## 5. Also not covered

Hash-table locks: 24 of the 60 locked instructions of the PTG chain. Recording every input of
a task in its dependency-tracking entry would let consumers skip the lookup of their
predecessors' entries; that changes dependency tracking.
