<!--
Copyright (c) 2026 NVIDIA Corporation.  All rights reserved.
-->

PTG: the Shape of a Dependency {#ptg_dep_shape}
===============================================

A dependency of a PTG task class moves data: from a data collection, from or to
another task, or into a freshly allocated (`NEW`) buffer. The *shape* of a
dependency says how that data is laid out: in which arena it is allocated, as
which datatype, how many elements of it, and from which displacement. The shape
is written in the properties of the dependency, in one block of C code:

    A <- A SEND(k)  [ shape = %{
                        parsec_dep_type_set_adt(&spec->data, PARSEC_myjdf_TILE_ADT);
                      %} ]

The block runs where the runtime needs the description, and sets the fields of
`spec`. What it leaves out takes the default of the runtime, described below.
The [examples of shapes](@ref ptg_shape_examples) go through what a shape can
describe, case by case.

The two sides of a shape
------------------------

`spec` has two parts, each a `parsec_dep_type_spec_t`:

- `spec->data` is the side that holds the data: what is on the wire for a
  dependency with a remote task, the tile for a dependency with a data
  collection.
- `spec->task` is the side the task is handed. When it differs from
  `spec->data`, the data is reshaped (packed from one and unpacked into the
  other) when it goes through the dependency.

Each side is set with `parsec_dep_type_set_arena()`, `_datatype()`, `_count()`
and `_displ()` (see `parsec/remote_dep.h`), or all at once from an arena
datatype with `parsec_dep_type_set_adt()`. The arena datatypes of the JDF
(`PARSEC_<jdf>_<NAME>_ADT`) are declared before the block runs.

The block also sees `dep_ctx` (`parsec_dep_context_t`, `parsec/runtime.h`): the
task on the other side of the dependency (`parent`) and, for a receive, the size
of what comes in (`incoming_bytes`, 0 when unknown). It allows a receive to be
sized after what the producer sent:

    B <- B SEND(k)  [ shape = %{
                        parsec_dep_type_set_adt(&spec->data, PARSEC_myjdf_DBL_ADT);
                        parsec_dep_type_set_count(&spec->data,
                                                  dep_ctx->incoming_bytes / sizeof(double));
                      %} ]

What the shape leaves out
-------------------------

For an input dependency from another task, what the shape leaves out of what it
receives (`spec->data`) is decided by the runtime, which knows what comes in:

- the arena is the `DEFAULT` arena of the taskpool;
- the datatype is the one of that arena;
- the count is the number of elements of that datatype that come in. The receive
  aborts, naming the dependency, if the size is not a whole number of them: set
  the count or the datatype in the shape;
- the displacement is 0.

A shape that sets nothing therefore receives the data as `[ type = DEFAULT ]`
did, and one that sets the datatype alone receives that many elements of it.

For the other dependencies, what the shape leaves out takes the default of the
runtime.

Writes to a data collection
---------------------------

PTG releases a task's successors only after all its final copies into data
collections have completed. A successor can therefore reuse the source
buffer in place without changing the value written to a collection. This
also applies when the communication thread performs the copy or when a
write must wait for a GPU transfer.

When a task output is copied into an existing tile, `spec->data` selects
which elements of the tile to replace. The other elements keep their latest
values. For example, writing the lower triangle of A into B preserves the
strict upper triangle of B, even if only a GPU holds the latest B.

PaRSEC tracks versions for the whole tile. If the host copy is stale, the
runtime first requests the current tile from the GPU, then applies the
output shape and publishes one new version. The refresh itself is not a
write. The taskpool wait includes both the refresh and the assignment.

PaRSEC skips the refresh when it can prove that the assignment replaces
every byte of the tile: the destination starts at offset zero, has no gaps
between or within elements, and both layouts transfer the full tile span.
A matching datatype extent alone is not sufficient. If the datatype backend
cannot prove coverage, PaRSEC preserves the old contents before writing.

AUTO: receive what the producer sends
-------------------------------------

An input dependency from another task, on a `READ` flow, can receive whatever
the producer sends, in a buffer of exactly that size, without declaring an
arena for it. The data is taken from the runtime arena `PARSEC_ARENA_AUTO` and
given to the task as received. It is asked for by the shape setting that arena,
or by its short form:

    A <- A SEND(k)  [ shape = AUTO ]
    A <- A SEND(k)  [ shape = %{ parsec_dep_type_set_arena(&spec->data, PARSEC_ARENA_AUTO); %} ]

In the AUTO arena the datatype is `int8` (the bytes), and the count is the
number of bytes that come in. A shape that wants the data in elements sets
the datatype, and the size must then be a whole number of them:

    A <- A SEND(k)  [ shape = %{
                        parsec_dep_type_set_arena(&spec->data, PARSEC_ARENA_AUTO);
                        parsec_dep_type_set_datatype(&spec->data, parsec_datatype_double_t);
                      %} ]

`AUTO` is a reserved arena datatype name in a JDF. The buffers of an AUTO
receive are not pinned (`PARSEC_ARENA_AUTO` uses the default allocator): an
application that needs pinned receive buffers must use an arena of its own.

AUTO is only valid on an input dependency from another task, on a `READ` flow.
The code generated by `parsec-ptgpp` checks, at run time, the sides where it is
not valid (an output dependency, an input from a data collection, `NEW` or
`NULL`, a `RW` flow), and aborts naming the task class, the flow and the
dependency.

What a forward sends
--------------------

An output dependency that forwards a `READ` flow received with AUTO, and that
sets neither a count nor a displacement, sends what arrived: the whole payload,
from where it was received in the buffer (an AUTO receive at a displacement
holds that displacement, then the payload).

As soon as the shape sets a count, it describes the layout it sends, and the
displacement it does not set is 0, the start of the buffer. It is not the
displacement the data was received at: that one is private to the receive, and
a task is free to write around the data. A forward that sets a count and wants
the payload of an AUTO receive at a displacement must set the displacement too:

    A -> A Q(k)  [ shape = %{
                     parsec_dep_type_set_count(&spec->data, count);
                     parsec_dep_type_set_displ(&spec->data, displ);
                   %} ]

Any other copy (not received with AUTO) is sent with a count of 1 and a
displacement of 0, unless the shape says otherwise.

Several successors of one payload
---------------------------------

When the local successors of one received payload do not all describe the same
datatype, the payload is received packed, and each successor unpacks what it
declares:

- the packed receive takes the bytes that come in, rounded up to elements of the
  arena. Each successor unpacks no more than the packed copy holds, in whole
  elements of its datatype; a successor that declares more (a padded receive)
  keeps a buffer of its declared size;
- a successor shares the unpacked copy of the previous one only if their
  datatype, arena, count and displacement all match;
- an AUTO receive and another receive of the same datatype also go through the
  packed fallback, so that the AUTO one spans the payload;
- when they agree on the datatype but not on the count, the largest count is
  received, whatever their order.

The deprecated keywords
-----------------------

The shape replaces the keywords `type`, `layout`, `count`, `displ` and their
`_remote` and `_data` variants. They are deprecated: `parsec-ptgpp` warns about
them (`--Wdeprecated` turns the warning off), and refuses them on a dependency
that has a shape. `[ type = AUTO ]` is gone: `parsec-ptgpp` refuses it and
points to the AUTO arena of a shape.
