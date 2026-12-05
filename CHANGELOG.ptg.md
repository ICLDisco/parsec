Changelog for features specific to the PTG Domain Specific Language


2026-11-16

 - The inline C code of a dependency property (type, layout, count, displ and
   their _remote and _data variants) receives a description of the dependency,
   dep_ctx (parsec_dep_context_t, parsec/runtime.h): the task on the other side
   (parent) and the size of the incoming data (incoming_bytes). A receive can
   be sized after what the producer sent, into the application's own arena:
         B <- B SEND(k) [type_remote = DBL layout_remote = parsec_datatype_double_t
                         count_remote = %{ return dep_ctx->incoming_bytes / sizeof(double); %}]
 - A receive is allocated as the number of elements of its arena that hold it,
   the end of its last element taken from the true extent of its datatype (a
   datatype resized below its data gets enough room). Release notes, for the
   local successors of one payload:
   * When they disagree on the datatype (the packed fallback), the receive
     takes the packed bytes rounded up to elements of the arena, no longer the
     packed bytes times the element size. Each successor unpacks no more than
     the packed copy holds, in whole elements of its datatype; a successor
     that declares more (a padded receive) keeps a buffer of its declared
     size. A successor shares the unpacked copy of the previous one only if
     their datatype, arena, count and displacement all match.
   * An AUTO receive and another receive of the same datatype also
     go through the packed fallback, so that the AUTO one spans the payload.
   * When they agree on the datatype but not on the count, the largest count
     is received, whatever their order (the last one used to win).
 - AUTO receive: on an input dependency from another task, on a READ flow,
   receive whatever the producer sends, as elements of layout (bytes by
   default), in a buffer of exactly that size taken from the runtime arena
   PARSEC_ARENA_AUTO, and give it to the task as received. It is asked for by
   the accessor of the dependency:
         A <- A SEND(k) [ accessor = %{ parsec_dep_type_set_auto(&spec->data, dep_ctx,
                                                                 parsec_datatype_double_t); %} ]
 - [ accessor = %{ ... %} ] describes the data of a dependency in one block of
   C code, instead of the keywords type, layout, count, displ and their
   _remote and _data variants. The block sets the fields of spec, with
   parsec_dep_type_set_arena / _datatype / _count / _displ / _adt on its two
   parts: spec->data is the side that holds the data (what is on the wire, or
   the data collection tile), spec->task is the side the task is handed.
   What it leaves out takes the default of the runtime. The arena datatypes
   that it names (PARSEC_<jdf>_<NAME>_ADT) are declared from the code.
   * The keywords type, layout, count, displ and their _remote and _data
     variants are deprecated: ptgpp warns about them (--Wdeprecated turns
     the warning off), and refuses them on a dependency that has an accessor.
   * [type = AUTO] is gone: ptgpp refuses it and points to
     parsec_dep_type_set_auto().

2020-12-22

 - Add PTG CUDA bodies support for:
      - User-defined stage_in/stage_out routines for data transfers.
      - User-defined size of buffers allocated on the GPU memory.
      - Data collection for which the flow logically belongs to, enables
         user-defined stage in/out routines to rely on the data collection
         to get info necessary for the transfer.
      BODY [type=CUDA
         stage_in=< user routine >
         stage_in=< user routine >
         < flowname >.size=< bytes to be reserve on GPU >
         < flowname >.dc=< datacollection for this flow >]

 - PaRSEC data copies are described by a type.
   Set up by data collection when accessing data or when creating temporary
   copies.

 - Change PTG typing of dependencies to specify datatype used to send/receive
   data between remote peers using the keyword [type_remote =...]
         TASK_A: A -> B TASK_B [type_remote = t1]
         TASK_B: B <- A TASK_A [type_remote = t2]
   * Data is sent with type_remote on the output dependency of the sender and
     received on the receiver using the type_remote on the input dependency.
   * If no types are specified, data is sent using the data copy type and
     received using the default type of the taskpool arena.

 - PTG supports reshaping of datacopies (type conversion):
   * During accesses to data collections:
      - Reading from matrix: A <- desc(m, n) [type =... type_data=...]
         If !undef(type) && !undef(type_data): Pack desc(m,n) type_data, Unpack type
         If undef(type)  && !undef(type_data): Pack desc(m,n) type_data, Unpack type_data
         If !undef(type) && undef(type_data):  Pack desc(m,n) desc(m,n).type, Unpack type
         If undef(type)  && undef(type_data):  no action
      - Writing to matrix:   A -> desc(m, n) [type =.. type_data=…]
         If !undef(type) && !undef(type_data): Pack A type,   Unpack type_data on desc(m,n)
         If undef(type)  && !undef(type_data): Pack A A.type, Unpack type_data on desc(m,n)
         If !undef(type) && undef(type_data):  Pack A type,   Unpack desc(m,n).type on desc(m,n)
         If undef(type)  && undef(type_data):  Pack A A.type, Unpack desc(m,n).type on desc(m,n)
   * During propagation of dependencies between local tasks using
     keyword [type =...] on output and input dependencies.
      TASK_A: A -> B TASK_B
      TASK_B: B <- A TASK_A
          No type, no reshape
      ---
      TASK_A: A -> B TASK_B
      TASK_B: B <- A TASK_A [type = t2]
          Pack A.dtt, Unpack t2
      ---
      TASK_A: A -> B TASK_B [type = t1]
      TASK_B: B <- A TASK_A [type = t2]
          Pack t1, Unpack t2
      ---
      TASK_A: A -> B TASK_B [type = t1]
      TASK_B: B <- A TASK_A
          Pack t1, Unpack t1

  - NEW type specify by [type = ... ]


