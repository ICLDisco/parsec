<!--
Copyright (c) 2026 NVIDIA Corporation.  All rights reserved.
-->

PTG: Describing Data with Shapes, by Example {#ptg_shape_examples}
===================================================================

The [shape](@ref ptg_dep_shape) of a dependency is a block of C code that tells
the runtime how the data of that dependency is laid out. This page goes through
what a shape can describe, one case at a time. Each case is a line of a JDF that
you can copy. The complete, runnable program is `examples/Ex08_Shape.jdf`
(`@ref Ex08_Shape.jdf`), where all the snippets below come from.

A dependency that needs no description needs no shape: a tile sent as the
`DEFAULT` arena of the taskpool is exactly what an unadorned dependency does.

The vocabulary
--------------

A shape fills `spec`, which has two sides:

| Side         | What it describes                                                                  |
|--------------|------------------------------------------------------------------------------------|
| `spec->data` | the data itself: what travels on the wire, or the tile of a data collection        |
| `spec->task` | what the task is handed (or, on an output, what it produced)                       |

Each side has four fields, set by four functions, and a fifth sets two at once:

| Function                              | Field it sets                                   |
|---------------------------------------|-------------------------------------------------|
| `parsec_dep_type_set_arena(side, a)`  | where the memory comes from                     |
| `parsec_dep_type_set_datatype(side, d)` | the layout of one element                     |
| `parsec_dep_type_set_count(side, n)`  | how many elements                               |
| `parsec_dep_type_set_displ(side, b)`  | the offset, in bytes, from the start of the buffer |
| `parsec_dep_type_set_adt(side, adt)`  | the arena **and** the datatype of an arena datatype |

What a shape does not set takes a default, so a shape only has to say what is not
the default. Use the setters, and not the fields: a setter also records that the
field was set.

The arenas stay where they were: the wrapper defines them, the shape picks them
by name, `PARSEC_<jdf>_<NAME>_ADT`. The example uses three, a tile, the lower
triangle of a tile, and a single double:

    parsec_arena_datatype_t *tile  = parsec_matrix_adt_new_rect(parsec_datatype_double_t, NB, NB, NB);
    parsec_arena_datatype_t *lower = parsec_matrix_adt_new_lower(parsec_datatype_double_t, 1, NB);
    parsec_arena_datatype_t *elem  = parsec_matrix_adt_new_rect(parsec_datatype_double_t, 1, 1, 1);

    tp = parsec_Ex08_Shape_new(&descA, NT, NB);
    tp->arenas_datatypes[PARSEC_Ex08_Shape_DEFAULT_ADT_IDX] = *tile;
    tp->arenas_datatypes[PARSEC_Ex08_Shape_LOWER_ADT_IDX]   = *lower;
    tp->arenas_datatypes[PARSEC_Ex08_Shape_ELEM_ADT_IDX]    = *elem;

`parsec-ptgpp` declares an arena datatype when it finds its name in the text of
a shape. Write `PARSEC_<jdf>_<NAME>_ADT` where the shape is, not only inside a
function that the shape calls.

Hand a new tile to a task
-------------------------

For data that comes from `NEW`, only the side of the task matters: the buffer
is allocated for the task, from the arena the shape names.

    WRITE T <- NEW  [ shape = %{ parsec_dep_type_set_adt(&spec->task, PARSEC_Ex08_Shape_DEFAULT_ADT); %} ]

Send a part of a tile
---------------------

A producer that wants to send less than the arena holds keeps the arena, sets
the datatype of the elements, and says how many. Here the producer fills a tile
but only the first `NB * r` doubles, `r` columns of it, matter. The dependency
sends exactly that, and nothing else crosses the network:

    -> T Auto(k)  [ shape = %{ send_part(&spec->data, PARSEC_Ex08_Shape_DEFAULT_ADT, (uint64_t)NB * r); %} ]

The shape is C, so it can call a function of the application. `send_part` is
a three-line helper of the example, which keeps the dependencies short:

    static inline void send_part(parsec_dep_type_spec_t *side,
                                 const parsec_arena_datatype_t *adt, uint64_t count)
    {
        parsec_dep_type_set_adt(side, adt);
        parsec_dep_type_set_datatype(side, parsec_datatype_double_t);
        parsec_dep_type_set_count(side, count);
    }

The helper cannot name the arena datatype itself, because the compiler would not
see it: the shape passes it in. The pointer is `const` inside a shape, and so is
the parameter of the helper.

Reshape: the tile, and what the task sees of it
-----------------------------------------------

When the two sides differ, the data is reshaped between them: it is packed with
the layout of `spec->data` and unpacked with the one of `spec->task`. Here a task
reads a tile of the data collection, and is handed its lower triangle, packed by
columns, in a buffer of `NB * (NB + 1) / 2` doubles:

    READ T <- descA(k, 0)  [ shape = %{
                               parsec_dep_type_set_adt(&spec->data, PARSEC_Ex08_Shape_LOWER_ADT);
                               parsec_dep_type_set_adt(&spec->task, PARSEC_Ex08_Shape_ELEM_ADT);
                               parsec_dep_type_set_count(&spec->task, (uint64_t)NB * (NB + 1) / 2);
                             %} ]

`spec->data` selects the lower triangle of the tile, `spec->task` is a plain
array of doubles that the task gets. The two sides must describe the same
number of bytes. The same two sides describe a reshape on an output dependency,
with the roles reversed: the layout of the producer in `spec->task`, the one of
the destination in `spec->data`.

Receive what the producer sends: AUTO
-------------------------------------

A receiver does not have to know how much will arrive. The arena
`PARSEC_ARENA_AUTO` gives it a buffer of exactly the size of what comes in, and
the task is handed the data as it was received. With nothing more, the data is
bytes; with a datatype it is elements, and the size must be a whole number of
them. The short form for the bytes is `[ shape = AUTO ]`.

    READ T <- T Fill(k)  [ shape = %{ auto_double(&spec->data); %} ]

`auto_double` is a helper of the example, a few lines of C that set the two
fields (like `send_part` above, it takes the side to fill):

    static inline void auto_double(parsec_dep_type_spec_t *side)
    {
        parsec_dep_type_set_arena(side, PARSEC_ARENA_AUTO);
        parsec_dep_type_set_datatype(side, parsec_datatype_double_t);
    }

AUTO is for an input from another task on a `READ` flow. Anywhere else it is
refused, at run time, with a message that names the task class and the flow.
The buffers it allocates are not pinned.

### At a displacement

A receive may also ask for the data to land at an offset in the buffer. The
buffer then holds the displacement and the payload. In the example the shape
adds, after `auto_double`:

    parsec_dep_type_set_displ(&spec->data, DISPL);

A displacement is a property of the receive over the network. A dependency
between two tasks of the same process hands over the buffer of the producer,
where the data is at its start. A task that uses a displacement has to know
which of the two it is in:

    const double *part = (const double*)((const char*)T + (remote ? DISPL : 0));

In the example, `remote` is a local variable of the task class that compares
the owners of the two tiles.

Forward what was received
-------------------------

A dependency that forwards data that was received with AUTO, and that sets
neither a count nor a displacement, sends what arrived: the whole payload,
from where it landed.

    -> T Elem(k)

As soon as a forward sets a count it describes the layout it sends, and the
displacement it does not set is 0. A forward that sets a count from data
received at a displacement states the displacement as well.

Receive in an arena of your own
-------------------------------

AUTO is not the only way to size a receive after what arrives. A shape that sets
only the arena, an arena whose elements are small (here one double), leaves the
count to the runtime. It is the number of elements that come in; the receive
aborts, naming the dependency, if what comes in is not a whole number of them.

    READ T <- T Auto(k)  [ shape = %{ parsec_dep_type_set_adt(&spec->data, PARSEC_Ex08_Shape_ELEM_ADT); %} ]

Unlike AUTO, the memory comes from an arena the application owns: it can be
pinned, cached and tuned the way the application wants. AUTO needs no arena at
all. Either one works for data whose size changes from task to task.

Sizing a receive from the producer
----------------------------------

A shape also sees `dep_ctx`: `dep_ctx->parent` is the task on the other side of
the dependency, and `dep_ctx->incoming_bytes` the size of what comes in, 0 when
the size is not known (for a dependency within a process, for instance). It is
the means to choose an arena, or a count, after the size of the data:

    A <- A SEND(k)  [ shape = %{
                        if( dep_ctx->incoming_bytes <= 65536 ) {
                            parsec_dep_type_set_adt(&spec->data, PARSEC_myjdf_SMALL_ADT);
                        } else {
                            parsec_dep_type_set_adt(&spec->data, PARSEC_myjdf_LARGE_ADT);
                        }
                      %} ]

A shape may run in several places of the generated code. Keep it free of side
effects and cheap, and do not assume that `dep_ctx->parent` is set or that
`incoming_bytes` is not 0.

Choosing among them
-------------------

| The dependency...                                     | The shape...                                              |
|-------------------------------------------------------|-----------------------------------------------------------|
| moves a tile of the default arena                     | is not needed                                             |
| allocates data (`NEW`)                                | sets `spec->task` to the arena                            |
| sends a part of what the arena holds                  | sets the datatype and the count of `spec->data`           |
| hands the task a different layout than the data has   | sets `spec->data` and `spec->task` to the two layouts, of the same size |
| receives what a producer sends, whatever its size     | sets the arena `PARSEC_ARENA_AUTO` (and a datatype)       |
| receives it where the application wants the memory    | sets `spec->data` to an arena of small elements           |
| receives it at an offset of the buffer                | sets the displacement of `spec->data`                     |
| forwards what it received                             | sets nothing, or a count and a displacement together      |

The complete example, `examples/Ex08_Shape.jdf`, is built with the other
examples and runs on any number of processes. The reference of the interface,
with its defaults and the rules of the forwarding and of the successors of one
payload, is the page on the [shape of a dependency](@ref ptg_dep_shape).
