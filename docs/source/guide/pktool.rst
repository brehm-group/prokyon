Stand-alone tool
================

Besides the library, Prokyon can build a stand-alone executable, ``prokyon.omp`` (CMake
option ``-DBUILD_EXECUTABLES=ON``, see :doc:`../installation`). It replays existing
trajectories through the on-the-fly learning loop. Use it to:

* test Prokyon and tune the parameters by building a model from existing position and force trajectories;
* select a diverse subset of the frames of a trajectory: with ``write_archive = true``, the
  frames that become reference steps are written to ``structures.xyz``.

The executable takes no command-line arguments. It reads its settings from ``input.inp`` in
the current working directory, so run it from the directory that holds your ``input.inp``:

.. code-block:: bash

   /path/to/prokyon.omp

The settings of the tool are in the ``<PKTool>`` section of the input file (see :doc:`input`).

.. note::

   This page is still being written. It will describe the trajectory formats and units,
   the screen table, and the statistics files ``pktool-statistics.csv`` and
   ``pktool-error-percentile.csv``.
