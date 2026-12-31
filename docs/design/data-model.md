# PaRSEC data model: datums, versions, replicas, layouts

Status: agreed design, being implemented in the stages of section 10.
Stages 0 and 1 are in [#980]; this tree also has stages 2 to 4 and part of 5.
What this document calls "today" is `master` at `ae1ef34a4`.

## 1. Goals and constraints

- Simpler code, and faster: **fewer branches and fewer atomics than today**.
- No API or ABI compatibility requirement. DPLASMA, TTG and JDFs are updated if needed.
- Designed independently of [#976] and [#977]. They get reworked if needed.

Performance gate:

- Stage 0 records instructions, branches and locked instructions per task on a compute
  node. `perf` is not available to users there (`perf_event_paranoid=4`), so
  `tests/runtime/data_overhead/count.py` counts them under callgrind. The counts inside
  PaRSEC repeat exactly from run to run.
- The counts cover CPU tasks in PTG and DTD, on one thread. Remote and GPU transfers poll,
  so counts mean little there: they are to be compared by time and bandwidth, and that
  baseline is **not recorded yet**. It is needed before stage 3.
- No merged stage may exceed the baseline. The final design must be strictly below it.
- Taskpool dataflow (section 8) adds tracking that does not exist today. It is enabled per
  taskpool or context, costs nothing when off, and when on is compared with the barrier
  it replaces. [#858] reports 0.69 to 0.84 us more per independent task with its ordering
  on, and close to nothing with it off.

Baseline per task, in libparsec and the generated code (`ae1ef34a4`, Release):

| Pattern | Instructions | Branches | Locked |
|---|---|---|---|
| PTG read-write chain | 5030 | 600 | 60.0 |
| PTG temporaries | 4834 | 601 | 65.5 |
| PTG 4 readers then a writer | 5443 | 645 | 65.4 |
| DTD read-write chain | 3232 | 504 | 36.0 |
| DTD 4 readers then a writer | 3118 | 481 | 33.4 |

After stage 2, PTG tasks run 3 to 8 fewer instructions and 2 to 4 fewer branches, DTD is
unchanged, and the locked instructions are those of the baseline. After stage 4, PTG tasks
run 10 to 33 fewer instructions and 2 to 7 fewer branches than the baseline, with DTD and
the locked instructions unchanged.

In the PTG chain, 24 of the 60 locked instructions are hash-table bucket locks and unlocks,
taken for dependency tracking and data repositories. Most of the reduction therefore has to
come from stage 6, not from the copy state.

## 2. Problem

`parsec_data_t` and `parsec_data_copy_t` answer four questions at once:

| Question | Where the answer is today |
|---|---|
| Which content is this? | `version` counter (only comparable within one `parsec_data_t`), plus whatever copy pointer a dependency carried |
| Is the memory there, and who frees it? | object refcount, `device_private`, `flags`, arena chunk, placeholder rules, self-contained release |
| What is its layout? | `dtt` on the copy (no count or displacement), `span` / `auto_sized` / `auto_displ` on the data, arena `elem_size`, `wire.layout`, `wire.forward`, reshape `from` / `to` |
| Can I read, write or reclaim it now? | `coherency_state`, `owner_device`, `data_transfer_status`, `readers` (negative values are a lock), `writers`, `flags`, LRU membership |

## 3. Model

Today's `parsec_data_copy_t` is both a version and a replica. `device_copies[]` holds the
replicas, and `older` was meant to point to the next older version; that code was never
completed. This design completes it and splits the two roles:

```
datum -> version n --older--> version n-1
            |                     |
         replicas              replicas
        (host, GPU 0)           (host)
```

`older` links versions, not the copies on one device: a promised version exists before its
device is chosen, a version may have no local replica yet, and one version may need two
layouts on one device.

- **Datum** (from `parsec_data_t`): identity of a piece of user or temporary data. It has
  a source and a newest version.
- **Version** (`parsec_data_version_t`): the content of a datum after one particular
  write. `parsec_version()` already names the library version, hence the longer type name.
- **Replica** (from `parsec_data_copy_t`): a buffer holding a version on one device in one
  layout. GPU copies, received messages and reshape results are all replicas.
- **Layout**: datatype, count and displacement, stored by value in each replica
  (`parsec_dep_layout_t`, which dependencies already use). No allocation, reference count or
  shared table; two layouts are equal when their fields are. Extent, bounds, packed size and
  contiguity are not stored: whoever needs one asks the datatype.

```c
struct layout {             /* parsec_dep_layout_t */
    parsec_datatype_t datatype;
    uint64_t          count;
    int64_t           displacement;
};

struct replica {
    parsec_data_version_t *version;
    layout_t               layout;
    void                  *memory;   /* NULL when ABSENT */
    uint8_t                device;
    uint32_t               state;    /* ABSENT, FILLING, VALID, WRITING, CLAIMED, and pins */
};

struct parsec_data_version {
    datum_t               *datum;    /* never NULL */
    parsec_data_version_t *older;    /* only until this version is writable */
    int32_t                consumers;
    replica_t             *replicas;
};
```

References go one way: consumer -> version -> replicas, and datum -> newest version.
There is no data <-> copy cycle, so the self-contained release logic has no equivalent.

## 4. Version lifecycle

Each datum has one chain of versions. The readers of a version and the writer of the next
one are all successors of the previous writer:

```
W  -> v1 -> R1..Rn
            W'  -> v2 -> ...
```

A writer's new version goes through three states:

- **Promised:** the writer is known; consumers can already name the version.
- **Writable:** the writer has a buffer it may overwrite, and can start.
- **Ready:** the writer completed; the content never changes again.

A read-write writer becomes writable once the prior version is ready where it runs, and
one of:

- every other user of that buffer has released it (reuse in place);
- it has its own buffer anyway, because it runs on another rank or device;
- the copy-on-write MCA parameter (off by default) let the runtime copy the prior version.

Only users of the same buffer delay a writer. A send in flight is such a user; a reader on
another rank is not. A write-only writer needs no copy, only a free or new buffer. Extra
copies are capped; beyond the cap the writer waits.

PTG and DTD writers follow the same rule. Today PTG leaves this ordering to the JDF, so a
control edge that orders a writer before a reader of the older version would deadlock with
copy-on-write off.

## 5. Datum source

Every datum has a source that provides its first version and takes back its final one.

```c
struct source_ops {   /* both asynchronous, through the move engine */
    int (*load) (datum_t *datum, replica_t *into);        /* NULL: no initial content */
    int (*store)(datum_t *datum, const replica_t *from);  /* NULL: nothing to give back */
};
```

- A user buffer is one kind of source (zero copy); generators and files are others.
- A temporary is an anonymous datum with an empty source.
- Loading is lazy: a datum that is first overwritten is never loaded. Storing a clean datum
  does nothing.
- The source is updated only on an explicit flush and at context wait. Writers may work in
  the user buffer, so its content is undefined until then.
- A flush is ordered after the taskpools added before it, like a reader that stores.
- Behavior change: `parsec_taskpool_wait()` no longer means user memory is up to date.

## 6. Operations and invariants

Only the data layer changes state. Everything else uses:

| Operation | Meaning |
|---|---|
| `acquire_read(version, device, layout)` | a replica, or "pending" while a move fills it |
| `acquire_write(version, device, layout, mode)` | a buffer for the new version, when writable |
| `publish(version)` | the writer is done; the version is ready |
| `release(replica)` | give back a consumed input |
| `move(source, destination)` | one asynchronous engine: memcpy, GPU transfer, network, reshape, with collection hooks |
| `flush(datum)` / `mark_modified(datum)` | store to the source / the application produced a new version |
| `evict(replica)` | free device memory; moves the version out first if this was its last replica and it still has consumers |

Invariants, all assertable in a debug build:

1. A ready version never changes.
2. Anything a task writes is declared as written (`RW`, `WRITE`, or DTD `ATOMIC_WRITE`).
3. No access to bytes without holding the version; evictable replicas are also pinned,
   including by sends, receives, reshapes and peer-device reads.
4. Memory is reused or freed only when nobody uses it, and only if the version has another
   replica or no consumers.
5. A replica's layout never changes.
6. Only the data layer writes state.
7. A task takes its successors' references, then drops its own, then makes successors
   ready.

A datum changes only by explicit publication (`-> desc(...)` in PTG, a write access in
DTD). Today a read-write flow fed from a collection changes user memory even without one.

At most one writer starts from a version, so a datum's versions form one chain and
"version of a datum" names one value. Two writers from one version are illegal in every DSL,
converting consumers included, although nothing enforces it for PTG today. A program that
wants them detaches copies into data of their own and reconciles the results itself; the
runtime never does.

The exception is a write group: several writers that together make one new version, ready
when the last ends. DTD has it (`ATOMIC_WRITE`). PTG has no way to say it, and tasks that
fill parts of one tile are chained. A future language hint could add it, so nothing may
assume a version has a single writer; nothing is built for that now.

### Replacing the coherency states

Each copy has a `coherency_state` (`INVALID`, `SHARED`, `OWNED`, `EXCLUSIVE`), as in a cache
protocol, next to a `version` counter, `data_transfer_status` and the `owner_device` of its
data. A cache protocol keeps one current value per datum: a write invalidates every other
copy. A dataflow runtime keeps several values alive, such as version n being read while
n+1 is written, and the states do not carry that:

- A write demotes the other valid copies to `SHARED`, not `INVALID`
  (`parsec_data_start_transfer_ownership_to_copy`). `SHARED` means "can be read", not
  "current".
- Which copy is current is therefore decided by comparing versions on top of the state: to
  choose a source, to decide whether a device copy must be written back (`SHARED` ones
  too), and to evict.
- `OWNED` means both "written here" and "may have to be saved before the memory is reused",
  so a read has to take care not to demote it.
- `EXCLUSIVE` is never set by PaRSEC. TTG sets it.
- In a build with accelerator support, the CPU body of a PTG task with a written flow takes
  the lock of the data and walks all its copies to update these states, even for data that
  never leaves the host.

With version identity, a replica belongs to one version, and the content of a version never
changes. A write makes a new version instead of editing the state of the other copies, so
there is nothing to invalidate or demote: an old replica is a replica of an old version,
reclaimed when that version has no consumer.

| Question | Today | Design |
|---|---|---|
| Can the bytes be read? | state not `INVALID`, and not under transfer | replica state is `VALID` |
| Is it the value wanted? | version comparisons, `owner_device` | the version the dependency names |
| Must it be saved before the memory is reused? | `OWNED`, or `SHARED` and newer than the host | last replica of a version that has consumers or must be flushed |

Stage 4 deletes the states. A copy now has two bits:

- `valid`: the bytes can be read. Which value they are is the version's business.
- `dirty`: set when the copy is written, cleared when the value reaches the host.

A device copy holds a value that must be saved, what `OWNED` meant, when it is `dirty` and
its device is the `owner_device` of the data. The owner check replaces the demotions: a
write no longer walks the other copies to change their state. `dirty` cannot be derived
from the versions, because the host copy of a temporary can be released after it received
the value, and nothing is left to compare with.

TTG (`parsec/buffer.h`) writes `coherency_state` directly and has to set `valid` instead.

### Design rules for performance

- One atomic per consumed input on the host: the release. Pins exist only on replicas that
  can be evicted, and ideally only the device manager touches them.
- No polling: the last release makes the waiting writer ready, instead of the writer
  returning `AGAIN` while readers exist.
- No lock on the task path.
- One state word per replica.
- DTD: count new readers in a plain variable of the inserting thread, and publish the total
  once when the next writer is inserted. This needs a single inserter per chain.

## 7. Receives

Several local consumers of one payload see the same stream of elements. A receive layout
says where those elements go, in order. The receive is chosen once, after all the local
consumers have been seen ([#898]):

1. Consumers with the same layout (datatype, AUTO or arena-sized, displacement) share one
   receive, of the longest count.
2. When layouts differ, the payload is received into one of them that holds the message in
   order: contiguous in order (`parsec_type_contiguous_in_order`; size equal to extent is
   not enough) and exactly the size of the message.
3. A consumer with that layout that only reads shares the buffer. Every writer, and every
   other layout, gets a converted copy of its own. The received buffer is therefore never
   written, and each conversion runs whenever its consumer does.
4. If no layout holds the message in order, or its size is unknown (DTD), or the consumers
   want it at different displacements, it is received as bytes and every consumer converts.

One layout containing another's positions is not enough to share: received as "lower", a
stream does not land where the lower part of a full receive would be.

Sharing is deliberately narrow. A copy has one datatype, which forwards and local reshapes
read, so two contiguous layouts of different datatypes each get a copy. A non-contiguous
layout is never chosen for a mixed receive: the others would have to gather from it.

Consumers that convert to the same datatype, count and arena share the converted copy,
writers included, as PTG tasks of one type share a copy. Copy-on-write (section 4) removes
this.

Behavior changes of a mixed receive, compared to receiving it as bytes:

- The consumer whose layout was chosen reads the received buffer, not a copy unpacked
  from it. Its copy has the same datatype as before.
- A shorter consumer of the chosen layout shares that receive instead of getting a copy of
  its own count, as consumers of equal layouts already do.
- The message is received with a datatype whose type signature may not be the sender's.
  MPI allows that for packed bytes only. Receives with one datatype already rely on it.

### Copies made for a successor

A copy made for a successor is made as that successor's type, so that nothing reshapes it
again.

One such copy does not convert today: the host copy rebuilt for a device copy
(`parsec_device_gpu_create_host_mirror`) takes the successor's datatype, but the stage out
copies bytes. The two agree only when both types use the same memory positions. The `move`
of stage 3 has to convert as it copies.

No test reaches that rebuild. Data allocated from an arena keeps its host copy until all
its copies are released, so it may no longer be reachable for such data; it should be
removed or tested when the device paths move to `move`.

### Tiles with fewer rows than a full one

A LAPACK storage is not padded: when `lm` or `ln` is not a multiple of the tile size, the
tiles of the last tile row or column own less than a full tile. Each has a datatype of what
it owns. A tile with fewer columns can be received or reshaped into a full one, as its
columns land first and in place. A tile with fewer rows cannot: the next column would start
in the middle of the previous one. So the datum records that its columns are short
(`short_columns`), the message that carries it says so, and receiving or reshaping it into a
larger layout is fatal. Such a dependency must give the datatype of the tile.

### Device copies of a LAPACK-storage tile

The columns of such a tile are `llm` elements apart in host memory, and the datum only holds
`mb` x `nb` elements. A device copy is laid out as a tile of a tile storage, with `mb` as
leading dimension, so that a kernel does not care which storage the matrix has. The datum
records both sides (`strided`), and the default stage in and out copy one column at a time.
Copies between devices are byte copies.

Layouts describe the host side. The communication engine is not handed a device copy of such
a tile: the value is written back first.

An application with its own stage functions decides what its device copies look like. Stage
outs the runtime makes on its own (eviction) use the default function, and so assume the
layout above.

### Reshaping a value an accelerator holds

The device that holds the value converts it. When a reshape is triggered and its source is a
device copy, the runtime runs a command of its own on that device: the two layouts are turned
into runs of contiguous bytes, which the device copies from the source into a copy of the new
datum on the same device (`parsec_device_reshape`). The reshape is fulfilled with that device
copy. Its host copy stays invalid until a task or a message needs the value on the host, and
is then written back like any other device value. Task code and the successors are unchanged.

The device declines, and the communication engine makes the conversion on the host as before,
when the datatype cannot be listed as runs (or has more than 65536 of them), when both copies
do not fit in the device pool, when some accelerator cannot read the memory of another, or
when the MCA parameter `device_reshape` is 0.

The alternative not taken is to convert on the consumer's side, during its stage in. It
would be wider: it also converts a value that is on the host without making a host copy of
the result, and it converts directly to the device of the consumer. It also costs more on the
task path: each task would carry its pending reshapes to stage in, a CPU incarnation would
need its own way to materialize them, and device selection would need a hint where today the
owner of the result gives it. We chose the source side to keep the task path free of these
branches. What this gives up:

- A value on the host that a device reads through another layout is still converted on the
  host, then staged in.
- The conversion runs on the device of the source even when the consumers run elsewhere. A
  CPU consumer pays a write-back of the result, another device a transfer between devices.

## 8. Taskpool dataflow

The version chain also spans taskpools, in the order they were added: a later taskpool's
accesses are ordered after an earlier one's, per datum, as if both were one DAG, and the
version flows from producer to consumer without passing through the source.

Within one taskpool the next version has a known writer. Across taskpools, B does not know
which version A leaves behind until A is done with the datum.

The DSL interface is two calls: `declare_access(taskpool, datum, mode)` and
`close_access(taskpool, datum)`.

- **PTG:** count the accesses per datum when the taskpool is added; close when the count
  drains. [#858] already generates this walk (`iterate_local_tasks`).
- **DTD:** declare at insertion; close per datum or with the taskpool. Today's
  `parsec_dtd_data_flush` splits into "close" and "flush".

Consequences:

- An open DTD taskpool holds back later taskpools on every datum it has not closed,
  including ones it never touched. The same holds for PTG taskpools that cannot list their
  tasks (dynamic or user-triggered termination).
- Versions outlive the taskpool that produced them, so arenas and datatypes are reference
  counted by replicas, not freed by the taskpool destructor.
- Edges only go from earlier to later taskpools, so there are no cycles. Waiting on B while
  A is left open would hang, and must be reported.
- Nested (recursive) taskpools work on their parent task's versions, not on the global chain.
- Two collections over the same memory must resolve to the same datum.

Distributed (all ranks add taskpools in the same order):

- **PTG:** a reference to a collection tile, read or write, only works on the rank that
  owns it (`jdf2c` warns otherwise, and `data_of` asserts). So the home rank sees all of a
  taskpool's accesses to its datums by enumerating its own local tasks. No directory and
  no extra messages: the next taskpool reads on the same rank, and reaches other ranks
  through its own task dependencies.
- **DTD:** every rank sees every insertion, so it knows where the last version is. When a
  datum is closed and a later taskpool reads it on the home rank, the version moves there.

## 9. What goes away (expected)

| Today | Replaced by |
|---|---|
| `version` counter, `coherency_state`, `owner_device` | version identity (the counter stays through stage 6) |
| `data_transfer_status` | state FILLING |
| `readers` and its negative sentinel | consumer count, pins on evictable replicas, state CLAIMED |
| `writers` | write group (GPU concurrent write, DTD `ATOMIC_WRITE`) |
| `flags` | memory owner; protocol flags become derived state or pending moves |
| `dtt`, `auto_sized`, `auto_displ`, `incoming_bytes`, `wire.layout` / `wire.forward` | layout |
| `EXCLUSIVE` state, self-contained release, datacopy futures | removed |

`span` stays, as the size in bytes of the datum: deriving it from a layout would take a
datatype query on the device paths. `EXCLUSIVE` is assigned by TTG (`parsec/buffer.h`), so
it goes with `coherency_state`, together with the TTG change.

`older` stays, and moves to the version.

## 10. Migration

Every stage passes the full test suite (including MPI and GPU), meets the performance gate,
and is mergeable.

| Stage | Content | Exit criterion |
|---|---|---|
| 0 | Baseline counters and transfer bandwidth; assert what can be asserted today | numbers recorded |
| 1 | All state changes behind data-layer functions | no behavior change; no direct field writes outside the data layer |
| 2 | Layout on every copy | `dtt` and `auto_*` read from it |
| 3 | One asynchronous `move`; reshape and staging use it; collection hooks; receive rule | [#920], [#919], [#898] closed |
| 4 | Coherency states replaced by `valid` and `dirty`. Done. | `coherency_state` deleted |
| 5 | Replica states and pins. Transfer status done | sentinel, transfer status and most flags deleted |
| 6 | Dependencies hand consumers the copy to read, in PTG and DTD ([plan](data-model-stage6.md)) | promises for data that needs no conversion |
| 7 | Taskpool version chains on one rank; datum sources | |
| 8 | Distributed version chains | |
| 9 | Policies: copy-on-write, peer-device reads | each behind an MCA parameter |

Stage 3 lands in four steps:

1. Write-backs and reshapes are one asynchronous move (`parsec_data_move`). A source the
   communication engine cannot read is first written back by the device that has it ([#920]).
2. LAPACK-storage matrices give boundary tiles their own datatype ([#919]).
3. The receive rule of section 7 ([#898]). Done.
4. The devices convert between layouts. Done for the stage in and out of LAPACK-storage
   tiles, and for the reshape of a value an accelerator holds (both above).

Two parts of the first stage 4 moved later:

- Version objects are not part of stage 6. The counter stays the only identity a replica
  can be compared by, and allocating an object per write would break the performance gate.
- Datum sources go to stage 7. "The source is updated only on an explicit flush and at
  context wait" needs a flush ordered after the earlier taskpools.

Of stage 5, the transfer status is now a `filling` bit and the flag that marked a message
in flight, written and never read, is gone. The readers sentinel and the other flags wait
for version objects: what tells a device it may reclaim a buffer is the consumer count of its
version, and until that exists `readers` and its claim remain the mechanism.

Stage 6 is the largest and hardest to split.
If taskpool ordering is needed before stage 7, [#858] provides it for PTG, through
collection memory.

## 11. Existing code to change

Found by a search of the PaRSEC and DPLASMA JDFs that was not exhaustive (kernel bodies
were sampled):

| Code | Breaks |
|---|---|
| `tests/apps/stencil/stencil_1D.jdf`: `READ A0` receives the ghost regions by `memcpy` | writes through `READ` |
| `parsec/data_dist/matrix/redistribute/redistribute_reshuffle.jdf`, `Receive`: `READ T <- descT` is overwritten | writes through `READ`, no publication |
| `tests/collections/kcyclic.jdf`, `FILL_A`: `RW A <- dA` with no `-> dA` | collection changed without publication |
| TTG `parsec/buffer.h`, DPLASMA `dplasmajdf_lapack_dtt.h` | use `copy->dtt`, which stage 2 replaces with `copy->layout.datatype` |

No JDF was found that orders a writer before a reader of the older version with a control
edge. DTD tests and production code declare their accesses correctly in what was sampled.

## 12. Open items

1. Views and subtiles ([#720]): a later design. This one must not prohibit them.
2. When to add `parsec_data_version_t`. Not in stage 6. The first need is a task of another
   taskpool naming a value that does not exist yet (stage 7).
3. Self-contained release: whether to replace it, and how ([stage 6 plan](data-model-stage6.md),
   section 4). No stage depends on it yet.

[#720]: https://github.com/ICLDisco/parsec/pull/720
[#858]: https://github.com/ICLDisco/parsec/pull/858
[#898]: https://github.com/ICLDisco/parsec/pull/898
[#919]: https://github.com/ICLDisco/parsec/pull/919
[#920]: https://github.com/ICLDisco/parsec/pull/920
[#976]: https://github.com/ICLDisco/parsec/pull/976
[#977]: https://github.com/ICLDisco/parsec/pull/977
[#980]: https://github.com/ICLDisco/parsec/pull/980
