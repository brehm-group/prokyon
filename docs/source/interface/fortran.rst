Fortran module
==============

The Fortran module ``prokyon`` declares all functions of the C interface, so that a Fortran
host can call them without writing its own ``INTERFACE`` blocks:

.. code-block:: fortran

   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_INT, C_NULL_CHAR
   USE prokyon, ONLY: prokyon_initialize, prokyon_create_instance, prokyon_set_basename

   INTEGER(C_INT) :: inst, ret

   ret = prokyon_initialize()
   ret = prokyon_create_instance(inst)
   ret = prokyon_set_basename(inst, "h2o"//C_NULL_CHAR)

The functions have the same names, arguments and return codes as in C (see :doc:`api`). The
module contains only these interfaces: the host takes the kinds from ``ISO_C_BINDING``, and
links the Prokyon library as usual.

How the C types are declared:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - C
     - Fortran
   * - ``const int``, ``const double``
     - ``INTEGER(C_INT), VALUE`` and ``REAL(C_DOUBLE), VALUE``
   * - ``int *``, ``double *``
     - ``INTEGER(C_INT)`` and ``REAL(C_DOUBLE)``, a scalar or an array ``(*)``. This includes the
       result of :c:func:`prokyon_receive_can_predict`, which is an integer and not a
       ``LOGICAL(C_BOOL)``.
   * - ``const char *``
     - ``CHARACTER(KIND=C_CHAR)``, a string that ends with ``C_NULL_CHAR``
   * - ``const char **``, ``char **``
     - an array of ``TYPE(C_PTR)``, with the ``C_LOC()`` of one string or buffer each. Only
       :c:func:`prokyon_set_atom_labels` and :c:func:`prokyon_model_querystatus_stringarray`
       use this.

:doc:`examples` has a complete host driver that uses the module.


Building and using the module
-----------------------------

Prokyon builds the module if CMake finds a Fortran compiler, and installs it as
``prokyon.mod`` next to the C header (option ``BUILD_FORTRAN``, see :doc:`../installation`).

With CMake, ask for the component ``Fortran``. ``find_package`` then stops if the installed
Prokyon has no module:

.. code-block:: cmake

   find_package(prokyon CONFIG REQUIRED COMPONENTS Fortran)
   target_link_libraries(host PRIVATE prokyon::prokyon_omp)

Without CMake, add ``-I<prefix>/include`` to the compiler flags.

.. note::

   A ``.mod`` file can only be read by the compiler that wrote it, often only by the same major
   version. Build Prokyon with the Fortran compiler of the host, or compile
   ``src/interface/prokyon.f90`` together with the host.
