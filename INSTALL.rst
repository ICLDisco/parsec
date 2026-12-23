=================
Installing PaRSEC
=================

PaRSEC uses CMake. You can build it for a single process without MPI or
for distributed execution with MPI. Both configurations support multicore
CPUs and optional accelerators. If you are upgrading from PaRSEC 4, read
the `migration guide <MIGRATION.md>`_ before rebuilding your application.

.. contents:: On this page
   :local:


Quick start
===========

Start in the root of a PaRSEC source checkout or an unpacked
`release <https://github.com/ICLDisco/parsec/releases>`_. The commands below
use a separate build directory and install under your home directory.
On a cluster, run builds and examples in an appropriate allocation.

Single process, CPU only
------------------------

Use this configuration to try PaRSEC without an MPI or GPU installation:

.. code:: bash

   cmake -S . -B ../parsec-build \
     -DCMAKE_INSTALL_PREFIX="$HOME/opt/parsec" \
     -DPARSEC_DIST_WITH_MPI=OFF -DBUILD_TESTING=ON \
     -DPARSEC_GPU_WITH_CUDA=OFF -DPARSEC_GPU_WITH_HIP=OFF \
     -DPARSEC_GPU_WITH_LEVEL_ZERO=OFF
   cmake --build ../parsec-build --parallel 4
   ../parsec-build/examples/interfaces/dtd/dtd_example_hello_world
   cmake --install ../parsec-build

The example prints ``Hello World my rank is: 0``. The local communication
engine runs in one process and does not require an MPI launcher.

Distributed execution with MPI
------------------------------

Load your MPI implementation before configuring. MPI support is on by
default. Use the compiler wrappers, libraries and launcher from the same
installation. Adjust the number of ranks to match the available resources.

.. code:: bash

   cmake -S . -B ../parsec-build-mpi \
     -DCMAKE_INSTALL_PREFIX="$HOME/opt/parsec-mpi" \
     -DPARSEC_DIST_WITH_MPI=ON -DBUILD_TESTING=ON
   cmake --build ../parsec-build-mpi --parallel 4
   mpiexec -n 2 ../parsec-build-mpi/examples/interfaces/dtd/dtd_example_hello_world
   cmake --install ../parsec-build-mpi

Each rank prints its own greeting. If your site uses another launcher,
replace ``mpiexec -n 2`` with the corresponding command.


Software dependencies
=====================

* **Required:** `CMake <https://cmake.org/download/>`_ 3.21 or newer, a C
  compiler, a build tool such as Make or Ninja, and thread support. A C11
  compiler is recommended. CMake checks the available atomic operations.
* **MPI:** required for distributed builds only. If CMake selects the wrong
  MPI, set ``-DMPI_C_COMPILER=/path/to/mpicc`` in a fresh build directory.
* **CPU topology:** `hwloc <https://www.open-mpi.org/projects/hwloc/>`_ is
  recommended for NUMA-aware placement and thread binding. Set
  ``-DHWLOC_ROOT=/path/to/hwloc`` if needed. Use a version compatible with
  the one linked into MPI.
* **Additional languages:** CMake probes for C++ and Fortran compilers.
  Set ``CC``, ``CXX`` and ``FC`` before the first configuration to select
  compilers. Use ``-DSUPPORT_FORTRAN=OFF`` to skip the Fortran bindings.
* **Parser generation:** Flex 2.6 or newer and Bison 3 or newer regenerate
  the PTG parser. The source distribution includes pre-generated files in
  ``contrib/pregen_flex_bison.tar`` for builds without these tools.


Accelerators
============

CMake looks for accelerator toolkits by default. Enabling a search does not
guarantee that a backend was built. Check the configuration output for the
toolkit and compiler found. CUDA and HIP cannot be built together; use
separate build directories if you need both.

For distributed GPU builds, set ``-DPARSEC_MPI_IS_GPU_AWARE=OFF`` if your
MPI implementation cannot accept device pointers. The default is ``ON``,
and not all MPI implementations can report this capability at runtime.

NVIDIA CUDA
-----------

Install the `CUDA Toolkit <https://developer.nvidia.com/cuda-toolkit>`_ and
use a host compiler supported by that toolkit. Compiling CUDA kernels also
requires a CUDA compiler. For example, to target NVIDIA compute capability
9.0, add these options to the MPI configuration above:

.. code:: bash

   -DPARSEC_GPU_WITH_CUDA=ON -DPARSEC_GPU_WITH_HIP=OFF \
   -DCUDAToolkit_ROOT=/path/to/cuda -DCMAKE_CUDA_ARCHITECTURES=90

Replace ``90`` with the architecture of the GPUs that will run the code.
With CMake 3.24 or later, PaRSEC defaults to ``native`` when no architecture
is specified. Set the architecture explicitly if the build host cannot
see the target GPUs or if you use an older CMake.

AMD HIP
-------

Install `ROCm with HIP <https://rocm.docs.amd.com/projects/HIP/en/latest/>`_
5 or newer. For an installation under ``/opt/rocm``, add:

.. code:: bash

   -DPARSEC_GPU_WITH_HIP=ON -DPARSEC_GPU_WITH_CUDA=OFF \
   -DROCM_ROOT_DIR=/opt/rocm

Intel Level Zero
----------------

The experimental Level Zero backend uses the Level Zero headers and loader.
Set ``-DLEVEL_ZERO_ROOT_DIR=/path/to/level-zero`` for a nonstandard prefix.
CMake also looks for a DPC++ compiler for device code. Disable this search
with ``-DPARSEC_GPU_WITH_LEVEL_ZERO=OFF``.


Build and test options
======================

Use ``cmake -LAH -N ../parsec-build`` to inspect the cached options or
``ccmake ../parsec-build`` to edit them interactively. Reconfigure with
``cmake -S . -B ../parsec-build`` and the desired ``-D`` options. Use a
fresh build directory when switching compilers, MPI implementations or
accelerator toolkits.

* ``-DCMAKE_BUILD_TYPE=Debug`` enables a debug build. The default for
  single-configuration generators is ``Release``.
* ``-DBUILD_SHARED_LIBS=OFF`` builds static libraries instead of shared ones.
* ``-DBUILD_TESTING=OFF`` skips the tests **and** the examples.
* ``-DPARSEC_PROF_TRACE=ON`` enables binary tracing. See the
  `profiling guide <docs/doxygen/profiling.md>`_ for OTF2, NVTX and Score-P
  dependencies and runtime options.

After building with tests enabled, list and run them with CTest:

.. code:: bash

   ctest --test-dir ../parsec-build -N
   ctest --test-dir ../parsec-build --output-on-failure

For the MPI build, substitute ``../parsec-build-mpi``. Run distributed and
GPU tests only with the required resources available. Set the CMake cache
variable ``CTEST_MPI_LAUNCHER`` to your site's launcher, including the
option preceding the rank count (for example ``-DCTEST_MPI_LAUNCHER="srun -n"``).
``CTEST_SHM_LAUNCHER`` controls the launcher for shared-memory tests.


Alternative build workflows
===========================

Configure wrapper and platform files
------------------------------------

The ``configure`` script translates familiar options into CMake settings.
Run it from a separate build directory. For example, from the source root:

.. code:: bash

   srcdir="$PWD"
   mkdir -p ../parsec-build-wrapper
   cd ../parsec-build-wrapper
   "$srcdir/configure" --prefix="$HOME/opt/parsec-mpi" --with-mpi --disable-debug
   cmake --build . --parallel 4
   cmake --install .

Use ``configure --help`` for available options. The wrapper records the
configuration in ``config.log`` and creates ``config.status`` to repeat it.
It also accepts CMake ``-D`` options. For a non-MPI build, use
``-DPARSEC_DIST_WITH_MPI=OFF``; the wrapper ignores ``--without-mpi``.

The `platform files <contrib/platforms/>`_ are examples of shell scripts
that set site-specific build options. Review and adapt paths, modules and
launcher settings before loading one with ``--with-platform=FILE``.

Cross-compiling
---------------

The PTG compiler runs on the build host, even when the runtime targets
another architecture. Configure a native build first, then pass its
``ImportExecutables.cmake`` to the target build with
``-DIMPORT_EXECUTABLES=/path/to/native/ImportExecutables.cmake`` along with
``-DCMAKE_TOOLCHAIN_FILE=/path/to/toolchain.cmake``. Use Unix Makefiles
for the native tool build. See the `CMake toolchain documentation
<https://cmake.org/cmake/help/latest/manual/cmake-toolchains.7.html>`_.

Spack
-----

Use `Spack <https://spack.io/>`_ to inspect the versions and variants in
your configured package repositories before choosing a version:

.. code:: bash

   spack info parsec
   spack versions parsec
   spack install parsec

The unversioned command installs Spack's preferred version. To request
PaRSEC 5 explicitly, use ``spack install parsec@5`` once your repository
provides a compatible version.


Python Bindings
===============

The `py-parsec <https://github.com/QingleiCao/py-parsec>`_ project publishes
the ``py_parsec`` module on PyPI as
`python-parsec <https://pypi.org/project/python-parsec/>`_. In a Python
virtual environment, run:

.. code:: bash

   python -m pip install python-parsec

If no PaRSEC installation is found, a source build of the bindings builds
its bundled PaRSEC revision. This may differ from the release you downloaded.
To use an existing shared-library installation instead, check the versions
supported by the bindings and set ``PARSEC_ROOT`` when installing:

.. code:: bash

   PARSEC_ROOT="$HOME/opt/parsec-mpi" python -m pip install python-parsec

With Spack 1.0 or later, the bindings repository also provides a recipe:

.. code:: bash

   git clone https://github.com/QingleiCao/py-parsec.git
   spack repo add py-parsec/packaging/spack/spack_repo/py_parsec
   spack install py-parsec

Select GPU variants on the ``parsec`` dependency, not on ``py-parsec``.


Using an installed PaRSEC
=========================

For an existing CMake application target named ``my_app``, add:

.. code:: cmake

   find_package(PaRSEC 5 CONFIG REQUIRED)
   target_link_libraries(my_app PRIVATE PaRSEC::parsec)

Configure the application with ``-DCMAKE_PREFIX_PATH="$HOME/opt/parsec"``
or the prefix of your MPI build. See the `external build example
<contrib/build_with_parsec/>`_ for PTG and DTD applications.


Troubleshooting
===============

* If a dependency is missing, check the selected compilers and prefixes
  in ``CMakeCache.txt``. For compiler checks, inspect
  ``CMakeFiles/CMakeConfigureLog.yaml`` or, with older CMake versions,
  ``CMakeFiles/CMakeError.log`` and ``CMakeFiles/CMakeOutput.log``.
* For a compilation or linking failure, rerun the build with
  ``cmake --build ../parsec-build --verbose``.
* If a process sees fewer cores than expected, check the launcher's CPU
  allocation and the `thread binding guide <docs/doxygen/binding.md>`_.

Ask installation questions in `GitHub Discussions
<https://github.com/ICLDisco/parsec/discussions>`_. Report reproducible
bugs in `GitHub Issues <https://github.com/ICLDisco/parsec/issues>`_.
Include the PaRSEC revision, compiler and CMake versions, configuration
command, relevant MPI or GPU versions, and the first error with its context.
