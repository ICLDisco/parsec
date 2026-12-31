# Stage 6 plan: what dependencies carry

Refines stage 6 of [data-model.md](data-model.md).

Goal: in every DSL, a dependency hands the consumer the copy it has to read, at the version
it has to read, so that no consumer searches for it. No `parsec_data_version_t` in this
stage: a version is a copy and its `version` number. PTG comes first.

## 1. Where each DSL stands

| Path | What is handed over today | Gap |
|---|---|---|
| PTG, same rank | A `parsec_datacopy_future_t` (promise) in the producer's repository entry, one slot per flow | A promise even with nothing to convert |
| PTG, after a receive | As above | Same |
| DTD, same rank | The predecessor's copy, stored in the successor's `data_in` at release | It can be stale, so every writer searches for a newer one |
| DTD, after a receive | The received copy | None found |
| Hand-written task classes (`map_operator.c`) | The copy | None |
| TTG | Its own tracking, outside this repository | Not examined |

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

- Done: the measurements of section 1.
- Add the benchmark pattern that is missing, a consumer that converts.
- Delete the code under `PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE`. Nothing defines it, and it
  is a second reader of the repository slots.

### 6.1 PTG: repository slots hold copies

A copy that needs no conversion goes into the slot itself. The producer takes one reference
per consumer, in one atomic add after the first pass over the successors. A consumer takes
over its reference. A value that has to be converted stays a promise. The low bit of the
pointer tells which: a shared mask in the entry would be written by several producers at once.

| Site | Change |
|---|---|
| `parsec_set_up_reshape_promise` | without conversion, store the copy and count the consumer |
| `parsec_create_reshape_promise` | tag the pointer; "slot holds another copy" compares copies directly |
| `parsec_release_dep_fct` | pass on the slot, copy or promise |
| generated `data_lookup` (`jdf2c.c`) | a copy: use it, the reference is already ours; a promise: as today |
| `parsec_get_copy_reshape_from_desc`, `_inline` | unchanged apart from the tag |
| release of the producer's successors | one atomic add of the consumer count |

One consumer then costs two locked instructions instead of five, and no allocation.

Risks: a missing or extra reference (count them per entry in debug builds); `data_lookup`
running again after `PARSEC_HOOK_RETURN_AGAIN`; code that reads `data_in` before
`data_lookup`, which would now see a copy where it saw a promise.

Tests: one output consumed by several successors of which some convert; the same after a
receive; temporaries consumed on an accelerator.

Exit: PTG chain below 60.02 locked instructions and 4996.7 instructions per task.

### 6.2 DTD: the copy handed over is the one to read

A writer replaces the copy it was handed when `parsec_dtd_data_retain_latest_copy` finds a
newer one, under the datum lock. The code names one cause: `PARSEC_ATOMIC_WRITE` tasks, or
CPU tasks handed a device copy, wrote another copy of the datum after the handover.

- First list every way the handed copy can be stale, with a debug check that reports it.
- Then record it where it happens, on the tile, and search only in those cases.

Exit: DTD chain below 36.02. If the cases cannot be listed with confidence, the search stays.

### 6.3 Accelerators and communication

They use the copies of `data_in` and compare versions among the copies of one datum, which is
choosing a replica, not finding the value. No change expected. Verify that nothing there
depends on a promise being in a slot.

### 6.4 TTG

Read how TTG hands data to successors once PTG and DTD are done.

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
