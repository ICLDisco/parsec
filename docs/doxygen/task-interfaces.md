<!--
Copyright (c) 2026 NVIDIA Corporation.  All rights reserved.
-->

PTG Task Interfaces {#ptg_task_interfaces}
===================

A task interface describes what a kernel needs from a task: a few integer
parameters, typed values, and data flows. Task classes in any number of JDF
files implement it, and one kernel per device type, written against the
interface only, then serves all of them. The task classes keep their own
names, parameters, locals and dataflow; the interface fixes where the kernel
finds what it needs.

A task class that implements an interface is usually declared without a
`BODY`: its incarnations are given at runtime with
`parsec_taskpool_add_incarnation()`, before the taskpool is given to a
context.

## The interface file

The interfaces are declared in interface files (`.jdfi`). Each starts with the
keyword `INTERFACE`, followed by its name and parameters, its values, one C
type per line, and its data flows:

```
extern "C" %{
/* Y += alpha * X, on tiles of n elements */
%}

INTERFACE AXPY(m, k)
  int     n, nb_steps
  double  alpha
  int    *ncalls
READ X
RW   Y
```

- The **parameters** (`m`, `k`) are `int`. Each implementing task class binds
  them to some of its locals.
- The **values** can have any C type. Each implementing task class defines
  them with a C expression.
- The **flows** are `READ`, `RW` or `WRITE` data flows. An interface has at
  least one flow, and no CTL flow.
- An optional `extern "C" %{ ... %}` prologue is copied into the generated
  header, for the types the values use.

A file can declare several interfaces. `INTERFACE` is a keyword in interface
files only: a JDF can still use it as a name.

An interface declared again with the same parameters, values and flows is kept
once. A file generated for several precisions can thus declare interfaces
that become the same in some of them (`ZHERK` and `ZSYRK` both become `DSYRK`
in real precisions). An interface declared again differently is an error.

## Implementing an interface

A JDF includes the interface files with `#include`, at the top level. The file
is searched for in the directory of the including file, then in the
directories given to `parsec-ptgpp` with `--include-dir`.

A task class implements an interface with the `implements` property, and
defines each of its values with `@name = expression`:

```
#include "axpy.jdfi"

axpy_a(m, k) [implements = AXPY]

k = 0 .. KT-1
m = 0 .. descY->mt-1

: descY(m, 0)

@n        = descY->mb * descY->nb
@nb_steps = KT
@alpha    = inline_c %{ return 0.5 * (k + 1); %}
@ncalls   = ncalls + 1

READ X <- descX(m, 0)
RW   Y <- (k == 0) ? Y fill_a(m) : Y axpy_a(m, k-1)
       -> (k < KT-1) ? Y axpy_a(m, k+1) : descY(m, 0)
```

### Binding the parameters

Without arguments, as above, each parameter of the interface is bound to the
local of the task class with the same name. With arguments, the parameters are
bound to the locals named, in the order of the interface:

```
potrf_zherk(k, m) [implements = ZHERK(m, k)]
```

Here the parameter `n` of `ZHERK(n, k)` takes the local `m` of the task
class, and `k` takes `k`. A task class can name and order its parameters and
locals as it wants; only the binding is checked.

### Defining the values

- Each value of the interface has exactly one `@name = ...`, a C expression or
  an `inline_c %{ ... %}` block. It can use the locals and the globals of the
  JDF; a value can have the name of a global (`@ncalls = ncalls`).
- The parameters are not defined with `@`: they come from the bound locals.
- The values are computed at the end of `prepare_input`, once the inputs of the
  task are known, so an expression can read the data copy of an input flow
  (for instance its leading dimension).
- The values stay in the task: they are never sent to another process.

### The flows

The task class has every flow of the interface, with the same name and the
same access. It can add CTL flows, but no other data flow. Its dependencies
are its own: the interface only gives the names of the flows and how they are
accessed.

### What ptgpp checks

`parsec-ptgpp` rejects, with a message naming the task class and the
interface:

- a task class that implements an interface that is not declared (a missing
  `#include`);
- a binding with a number of locals other than the number of parameters, a
  name that is not a local, or an expression instead of a local;
- without a binding, a parameter that has no local of the same name;
- a value that is not defined, defined twice, not a value of the interface, or
  a parameter of the interface;
- a missing flow, a flow with another access, or an added data flow;
- in the interface itself, a name used twice, a CTL flow, or no flow;
- an interface declared again differently.

## The generated header

`parsec-ptgpp --interface` turns the interface file into a header. The header
generated for a JDF includes the headers of its interfaces. For `AXPY`, it
declares:

- `parsec_AXPY_values_t`, the parameters as `int`, then the values in their
  order of declaration;
- `PARSEC_AXPY_NB_FLOWS`, and `PARSEC_AXPY_FLOW_Y`, `PARSEC_AXPY_FLOW_X`, the
  index of each flow in `this_task->data`: the flows the interface can write
  first, then the ones it only reads, each in their order of declaration;
- `PARSEC_AXPY_ARGS(exec)`, which declares in a kernel:
  - `this_task`;
  - `V`, a pointer to the values;
  - each parameter, `m` and `k`, as a `const int`;
  - for each flow, `_f_X`, its data copy, and `X`, a pointer to its data.

The values and the flows sit at the same place in every task class that
implements the interface, whatever its locals and its other flows.

## Writing and registering the kernels

A kernel has the signature of every incarnation, `parsec_task_fn_t`:

```c
#include "axpy_iface.h"

static parsec_hook_return_t axpy_cpu(parsec_execution_stream_t *es,
                                     parsec_task_exec_t *exec)
{
    PARSEC_AXPY_ARGS(exec);
    const double *x = (const double *)X;
    double *y = (double *)Y;

    (void)es;
    for( int i = 0; i < V->n; i++ )
        y[i] += V->alpha * x[i];
    return PARSEC_HOOK_RETURN_DONE;
}
```

A GPU kernel finds its device and stream in `exec->gpu`:

```c
static parsec_hook_return_t dscal_cuda(parsec_execution_stream_t *es,
                                       parsec_task_exec_t *exec)
{
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t *)exec->gpu.stream;
    PARSEC_DSCAL_ARGS(exec);

    (void)es;
    cublasSetKernelStream(cuda_stream->cuda_stream);
    cublasDscal(V->n, V->alpha, (double *)A, 1);
    return (CUBLAS_STATUS_SUCCESS == cublasGetError()) ? PARSEC_HOOK_RETURN_DONE
                                                       : PARSEC_HOOK_RETURN_ERROR;
}
```

The kernels are registered on each implementing task class of a taskpool,
before the taskpool is given to a context. The incarnations are tried in the
order they are given:

```c
parsec_taskpool_add_incarnation(tp, "axpy_a", PARSEC_DEV_CPU,  NULL, axpy_cpu,   NULL, NULL);
parsec_taskpool_add_incarnation(tp, "twice",  PARSEC_DEV_CUDA, NULL, dscal_cuda, NULL, NULL);
```

The runtime manages the flows the same way for every incarnation: it stages
the data in and out of the device, and the kernel only computes. A task class
declared without `BODY` that has no incarnation when the taskpool starts is a
fatal error.

## Building

With CMake, `target_ptg_interfaces()` generates the header of each interface
file of a target, `file.jdfi` giving `file_iface.h` in the current binary
directory. Call it before `target_ptg_sources()`, which then lets the JDF files
include the interface files:

```cmake
include(ParsecCompilePTG)

target_ptg_interfaces(interface PRIVATE "fill.jdfi" "axpy.jdfi")
target_ptg_sources(interface PRIVATE "iface_a.jdf" "iface_b.jdf")
```

Without CMake:

```
parsec-ptgpp --interface -i axpy.jdfi -H axpy_iface.h
parsec-ptgpp --include-dir <dir of axpy.jdfi> -i iface_a.jdf -o iface_a
```

## Examples

- `tests/dsl/ptg/interface`: two JDF files implement `FILL` and `AXPY`, with
  one CPU kernel per interface.
- `tests/runtime/cuda/iface_cuda.jdf`: one CUDA kernel serves two task
  classes that implement `DSCAL`.
- `tests/dsl/ptg/ptgpp/iface_*.jdf`: the errors `parsec-ptgpp` reports.
