Examples
========

Both examples run the complete call sequence of :doc:`workflow` for a periodic system:
setup, then a loop over the simulation steps with ML and reference steps, then teardown.
The ``host_*`` routines stand for the host program's own code:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Routine
     - Does
   * - ``host_energy_offset``
     - Returns the energy offset (:math:`\mathrm{kJ\,mol^{-1}}`): an energy close to the
       system's total energy, so that the energies the model learns stay small (see
       :c:func:`prokyon_set_energy_offset`).
   * - ``host_get_configuration``
     - Returns the positions (:math:`\mathrm{Å}`) and the cell vectors (:math:`\mathrm{Å}`)
       of a step.
   * - ``host_reference_calculation``
     - Runs the reference calculation and returns the forces
       (:math:`\mathrm{kJ\,mol^{-1}\,Å^{-1}}`) and the energy (:math:`\mathrm{kJ\,mol^{-1}}`),
       converted from the host's units (see :doc:`conventions`).
   * - ``host_use_forces``
     - Uses the forces, for example to propagate the system.

Both examples set a few model parameters through the interface and leave the rest to the
defaults; no input file is needed. On an error, they stop without destroying the instance;
a real host should call :c:func:`prokyon_destroy_instance` and :c:func:`prokyon_finalize`
before it stops.

These files are compiled and run against the library as part of testing this documentation.
They are in ``docs/source/interface/examples/``.


C++
---

The interface header is C++ only (see :doc:`../installation`), so this example is C++.
A C host declares the prototypes it needs without ``extern "C"``.

.. literalinclude:: examples/host_driver.cpp
   :language: cpp
   :tab-width: 4

Compile and link:

.. code-block:: bash

   g++ -std=c++17 -I/your/install/path/include -c host_driver.cpp
   g++ -o host host_driver.o host_code.o -L/your/install/path/lib -lprokyon_omp


Fortran
-------

Fortran cannot include the C header. Instead, the host declares each Prokyon function it
calls in an ``INTERFACE`` block, with ``BIND(C)`` and the kinds from ``ISO_C_BINDING``. The
module ``prokyon_c`` below holds these declarations for the functions the example uses; the
other functions follow the same pattern.

.. literalinclude:: examples/host_driver.f90
   :language: fortran
   :tab-width: 4

Compile and link with gfortran:

.. code-block:: bash

   gfortran -c host_driver.f90
   gfortran -o host host_driver.o host_code.o -L/your/install/path/lib -lprokyon_omp -fopenmp -lstdc++ -ldl
