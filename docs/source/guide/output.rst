Output files
============

This page will describe the files Prokyon writes. With a base name set by the host, every
name gets the prefix ``<base name>-``.

* ``prokyon.log``: the run's log file.
* ``prokyon.restart``: the reference frames of the current model.
* ``prokyon.state``: counters and model state for exact restarts.
* ``prokyon-statistics.csv``: one line per step with the timings (s), the largest local uncertainty
  of each kernel, the force errors (:math:`\mathrm{kJ\,mol^{-1}\,Å^{-1}}`) and the energy error
  (:math:`\mathrm{kJ\,mol^{-1}}` per atom) of reference steps, the total ZBL energy
  (:math:`\mathrm{kJ\,mol^{-1}}`, with ZBL on), the maximum memory so far (GiB), and the numbers of
  reference frames and sparse atomic environments.
* ``structures.xyz``: every reference frame as extended XYZ in ASE format (unless
  ``write_archive = false``). If the host sends isolated-atom energies, a new file starts with
  one single-atom frame per element (``config_type=IsolatedAtom``).
* ``clusters.xyz``: the sparse atomic environments (``write_clusters = true``).
* ``radial-basis-kernel*.csv``: the radial basis functions (``export_radial_basis = true``).
* ``zbl-potential.csv``: the ZBL potential pair energies (``zbl_export_pot = true``).
* ``pktool-statistics.csv``, ``pktool-error-percentile.csv``: statistics of the stand-alone tool.

.. note::

   This page is still being written.
