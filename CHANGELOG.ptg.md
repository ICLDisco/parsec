Changelog for features specific to the PTG Domain Specific Language


2026-12-23

 - A task class may be declared without BODY: the JDF describes the dataflow,
   and the application gives the incarnations at runtime with
   `parsec_taskpool_add_incarnation()`. A taskpool started with a task class
   that has none aborts.
 - The generated header defines `PARSEC_<jdf>_<task class>_BODY_ARGS(task)`,
   which declares in a body the names a BODY sees: `this_task`, the globals,
   the locals, and each flow with its data copy.
 - The BODY properties `dyld` and `dyldtype`, and `parsec_body.dyld_fn`, are
   removed: `ptgpp` rejects a JDF that uses them. A body calls the function
   itself.
 - The `stage_in` and `stage_out` properties of a GPU BODY must name a function,
   which goes into the incarnation. The BODY properties `<flow>.size` and
   `<flow>.dc` are removed and rejected: the device copy has the span of the
   data, and the stage functions find the data collection from the task.
 - A CUDA, HIP or DPCPP BODY is generated as a `parsec_body_t`, run by the
   generic GPU hook like an incarnation given at runtime: the runtime decides
   which written flows go back to the host. The BODY sees `args`, and still
   `gpu_device`, `gpu_stream` and the device-typed `<type>_device` and
   `<type>_stream`. `parsec_body` and `gpu_task` are gone: use
   `<type>_stream-><type>_stream` for the native stream, `args->gpu.pushout`
   to send a flow back to the host, and `parsec_gpu_batch()` to batch.


2026-11-16

 - A dependency describes the data it moves with `[ shape = %{ ... %} ]`, one
   block of C code that sets the arena, datatype, count and displacement of the
   data and of what the task is handed. It replaces the keywords `type`,
   `layout`, `count`, `displ` and their `_remote` and `_data` variants, which
   are deprecated (`ptgpp` warns, `--Wdeprecated` turns the warning off).
 - The block sees `dep_ctx`: the task on the other side and the size of the
   incoming data, so a receive can be sized after what the producer sent.
 - A receive leaves out what the runtime can work out from what comes in:
   the `DEFAULT` arena, its datatype, and as many elements as arrive.
 - `[ shape = AUTO ]` receives whatever the producer sends, in a buffer of
   exactly that size (arena `PARSEC_ARENA_AUTO`). It replaces `[ type = AUTO ]`,
   and is only valid on an input from another task, on a READ flow; the
   generated code aborts elsewhere.
 - The datatypes of the local successors of one payload are reconciled by the
   packed fallback, which now allocates the packed bytes rounded up to elements
   of the arena (it was the packed bytes times the element size), and the
   largest count wins when only the count differs.

 See docs/doxygen/ptg-shape.md for the details.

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


