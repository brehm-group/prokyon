Host-code interface
===================

This section guides developers who want to couple Prokyon to an electronic-structure or
molecular dynamics program, called the *host* below. CP2K is the first such host, but the 
interface is not specific to it.

The host talks to Prokyon through a plain C interface, declared in
``src/interface/pk_interface.h``. Every function is ``extern "C"``, takes only plain C
types, and returns an ``int`` error code, so the interface can be called from C, C++ and
Fortran (through ``ISO_C_BINDING``).

A host runs through six phases:

.. code-block:: text

   1. Library     prokyon_initialize, prokyon_create_instance
   2. Instance    settings (host, threads, file names, restart), prokyon_initialize_instance
   3. System      atom count, atom labels, periodicity
   4. Model       prokyon_model_select, parameters, prokyon_model_initialize
   5. Run         once per step: snapshot, positions, cell, can_predict,
                  then either train on reference data or predict
   6. Teardown    prokyon_destroy_instance, prokyon_finalize

This section is organized as follows:

* :doc:`workflow` gives the call sequence phase by phase, and the order rules Prokyon checks.
* :doc:`conventions` covers return codes, array layout, units, threads and screen output.
* :doc:`parameters` shows how a host sets model parameters and queries the model status.
* :doc:`api` documents every interface function.
* :doc:`examples` has a complete C++ driver and the same driver in Fortran.
* :doc:`cp2k` describes the CP2K side of the interface.

.. toctree::
   :maxdepth: 2
   :hidden:

   workflow
   conventions
   parameters
   api
   examples
   cp2k
