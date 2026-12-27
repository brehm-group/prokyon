Installation
============

Prokyon is built from source with CMake. The build produces the Prokyon libraries, which a
host code links, and optionally the stand-alone executable ``prokyon.omp``.


Prerequisites
-------------

* A C++17 compiler: GCC or Clang.
* CMake 3.18 or newer.
* OpenMP (required for the default OpenMP variant).
* Optional: OpenBLAS, or another BLAS together with LAPACK and LAPACKE. CMake looks for
  OpenBLAS first, then for BLAS and LAPACK. Without them, Eigen uses its own code, which
  works but is slower for the large matrix operations.
* Optional: a Fortran compiler, for the Fortran module that Fortran hosts use.

Eigen and an L-BFGS-B implementation are bundled in ``contrib/``; no further libraries are
needed.


Building with CMake
-------------------

Configure a Release build of the libraries ``libprokyon_omp.so`` and ``libprokyon_omp.a``:

.. code-block:: bash

   cmake -S . -B build

Add the stand-alone executable ``prokyon.omp``:

.. code-block:: bash

   cmake -S . -B build -DBUILD_EXECUTABLES=ON

Build:

.. code-block:: bash

   cmake --build build -j 4

Install. Without ``--prefix``, the files go to ``lib/`` and ``bin/`` in the source tree:

.. code-block:: bash

   cmake --install build --prefix /your/install/path


Build options
~~~~~~~~~~~~~

Set an option with ``-D<option>=ON`` or ``OFF``.

.. list-table::
   :header-rows: 1
   :widths: 25 12 63

   * - Option
     - Default
     - Builds
   * - ``BUILD_OMP``
     - ON
     - The OpenMP variant: ``prokyon.omp``, ``libprokyon_omp``.
   * - ``BUILD_SERIAL``
     - OFF
     - The serial variant, without OpenMP and BLAS: ``prokyon``, ``libprokyon``.
   * - ``BUILD_EXECUTABLES``
     - OFF
     - The executables of the chosen variants.
   * - ``BUILD_SHARED_LIB``
     - ON
     - The shared libraries (``.so``) of the chosen variants.
   * - ``BUILD_STATIC_LIB``
     - ON
     - The static libraries (``.a``) of the chosen variants.
   * - ``BUILD_FORTRAN``
     - ON if CMake finds a Fortran compiler
     - The Fortran module ``prokyon`` for host programs, together with the libraries.
   * - ``BUILD_TESTS``
     - OFF
     - The unit tests.
   * - ``USE_MARCH_NATIVE``
     - ON
     - The OpenMP variant and the tests with ``-march=native``.

``-DCMAKE_BUILD_TYPE=Debug`` gives a debug build. It is still optimized, but has ``-g`` and
assertions.

.. note::

   With ``USE_MARCH_NATIVE=ON``, the binaries use the instruction set of the build machine.
   Switch it off when the build machine and the compute nodes have different CPUs.


Choosing the BLAS library
~~~~~~~~~~~~~~~~~~~~~~~~~

To use a certain BLAS, give both ``BLAS_LIBRARIES`` and ``LAPACK_LIBRARIES``, including the
libraries they need themselves (such as ``-lm``). CMake then takes them as they are, and
searches only for LAPACKE if they do not contain it.

If CMake finds Intel MKL, it takes the threading layer for the OpenMP runtime of the C++
compiler, for example ``mkl_gnu_thread`` with GCC. Two OpenMP runtimes in one process do not
work reliably, so keep to this rule if you give the MKL libraries yourself.


Installed files
~~~~~~~~~~~~~~~

``cmake --install`` copies the libraries to ``<prefix>/lib`` and the executables to
``<prefix>/bin``. A library build also installs:

* the interface header ``pk_interface.h`` and, if it was built, the Fortran module
  ``prokyon.mod`` in ``<prefix>/include``,
* the CMake package in ``<prefix>/lib/cmake/prokyon``, for ``find_package(prokyon CONFIG)``.

The installed libraries and executables keep the run path to a BLAS library outside the
system paths. The installation can be moved to another directory.

The header is C++ only: it declares the functions with ``extern "C"`` without a
``__cplusplus`` guard. C hosts declare the prototypes themselves; Fortran hosts use the
Fortran module (see :doc:`interface/fortran`).


Linking Prokyon into a host program
-----------------------------------

With CMake
~~~~~~~~~~

.. code-block:: cmake

   find_package(prokyon CONFIG REQUIRED)
   target_link_libraries(host PRIVATE prokyon::prokyon_omp)

Tell CMake where Prokyon is with ``-DCMAKE_PREFIX_PATH=<prefix>``. The targets bring the include
directory and, for a static library, everything it needs:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Target
     - Library
   * - ``prokyon::prokyon_omp``
     - The OpenMP variant: the shared library, or the static one if only that is installed.
   * - ``prokyon::prokyon_omp_static``
     - The static library of the OpenMP variant.
   * - ``prokyon::prokyon``
     - The serial variant, shared or static in the same way.
   * - ``prokyon::prokyon_static``
     - The static library of the serial variant.

A Fortran host adds ``COMPONENTS Fortran``; ``find_package`` then stops if the Fortran module
was not built.

The static libraries need ``CXX`` in the languages of the host project. The OpenMP variant is
linked with the BLAS library Prokyon was built with. To use another one, set
``PROKYON_BLAS_LIBRARIES`` (BLAS, LAPACK and LAPACKE) before ``find_package``. If the original
one no longer exists and no shared library is installed, CMake searches for them itself.


Without CMake
~~~~~~~~~~~~~

A C++ or Fortran host compiles with ``-I<prefix>/include`` to find ``pk_interface.h`` or
``prokyon.mod``.

With the shared library, link ``-lprokyon_omp``.

A program that links the static ``libprokyon_omp.a`` also needs:

* ``-fopenmp``,
* the BLAS/LAPACK libraries CMake found (printed as ``Prokyon BLAS backend`` when configuring),
* ``-ldl``.

The serial ``libprokyon.a`` needs only ``-ldl``.

If the program is linked with a C or Fortran compiler, it also needs ``-lstdc++``.

Example for a Fortran host linked with gfortran:

.. code-block:: bash

   gfortran -o host host.f90 -L/your/install/path/lib -lprokyon_omp -fopenmp -lstdc++ -ldl


Running the tests
-----------------

.. code-block:: bash

   cmake -S . -B build -DBUILD_TESTS=ON
   cmake --build build -j 4
   ctest --test-dir build [--output-on-failure]


Compile-time switches
---------------------

Some features are set when compiling, in ``src/pk_config.h``. The main ones:

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Switch
     - Default
     - Effect
   * - ``PK_USE_OMP``
     - on
     - OpenMP parallelization (OpenMP variant only).
   * - ``PK_XFLARE_STRESS``
     - on
     - Stress training and prediction.
   * - ``PK_XFLARE_LOWMEM``
     - on
     - The low-memory implementation of xFLARE.
   * - ``PK_XFLARE_LOWPREC_FORCE_DERVS``
     - 32
     - Precision of the stored descriptor derivatives: 64, 32 or 16 bit. Lower saves memory.
   * - ``PK_XFLARE_LOWPREC_DESC_VALS``
     - 32
     - Precision of the stored descriptor values: 64, 32 or 16 bit.
   * - ``PK_NDP_FAST_BRANCH``
     - on
     - Faster code path for NDP kernels with B1/B2/B3 descriptors; needs ``PK_XFLARE_LOWMEM``.
   * - ``PK_MEMLOG``
     - on
     - Tracks the memory use of the large arrays (shown in the log).
   * - ``PK_XFLARE_COMPUTE_SOR``, ``PK_XFLARE_COMPUTE_DTC``
     - off
     - Additional GP uncertainty measures.


Building this documentation
---------------------------

The documentation is built with Sphinx. The packages are listed in
``docs/requirements.txt``:

.. code-block:: bash

   pip install -r docs/requirements.txt
   make -C docs html

The HTML pages are written to ``docs/build/html``.
