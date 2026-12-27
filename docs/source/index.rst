.. toctree::
   :maxdepth: 2
   :caption: Getting started
   :hidden:

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide
   :hidden:

   guide/concepts
   Input file <guide/input>
   guide/output
   guide/restarts
   guide/performance
   guide/pktool

.. toctree::
   :maxdepth: 2
   :caption: Models
   :hidden:

   models/xflare

.. toctree::
   :maxdepth: 2
   :caption: Tools
   :hidden:

   tools/radial_basis

.. toctree::
   :maxdepth: 2
   :caption: Host interface
   :hidden:

   Introduction <interface/index>
   interface/workflow
   interface/conventions
   Parameters <interface/parameters>
   interface/api
   interface/fortran
   interface/examples
   interface/cp2k

.. toctree::
   :maxdepth: 2
   :caption: Developer guide
   :hidden:

   development/layout
   development/building
   development/contributing

.. toctree::
   :maxdepth: 1
   :caption: Reference
   :hidden:

   reference/cpp_api
   reference/changelog
   reference/citing
   reference/license


Overview
========

.. button-link:: https://github.com/brehm-group/prokyon
   :color: primary
   :shadow:
   :class: pk-btn-small

   :octicon:`mark-github;1.2em` Prokyon on GitHub

Prokyon is a free and open-source C++ library for on-the-fly machine learning of
interatomic potentials. It runs inside an existing atomistic simulation program, the
*host*, such as CP2K. While the host runs a molecular dynamics simulation, Prokyon learns
a potential from the host's *ab initio* (for example DFT) forces and energies.
Once the potential is reliable, it replaces most of the expensive reference
calculations.


The on-the-fly learning loop
----------------------------

In every step of the simulation, the host sends the atom positions to Prokyon. Prokyon
then decides whether the model can be trusted for this configuration:

.. figure:: _static/images/otf-workflow.svg
   :alt: On-the-fly learning loop. The host updates the atomic positions. Prokyon checks
         whether it is confident. If not, the host runs a reference force calculation and
         Prokyon updates its model; if so, Prokyon predicts the forces. Either way, the host
         solves Newton's equations of motion and the loop repeats.
   :width: 80%
   :align: center

   The on-the-fly learning loop. The steps inside the dashed box run in Prokyon, the others
   in the host.

* **ML step.** The model is confident. Prokyon predicts the forces, the energy and
  optionally the stress tensor, and the host uses them to propagate the system.
* **Reference step.** The model is not confident enough, or it is still in its requested initial reference steps.
  The host runs its own calculation and sends the results to Prokyon, which adds the
  configuration to its training set and updates the model.

How often reference steps happen is set by the trigger settings (``ref_trigger``,
``ref_thresh``, ``ref_interval``; see :doc:`guide/input`). As the model learns, reference
steps become rare.


The xFLARE model
----------------

Prokyon currently provides one model, **xFLARE**: a highly optimized and extended
implementation of the `FLARE <https://github.com/mir-group/flare>`_ model.

* Atomic environments are described by **atomic cluster expansion (ACE)** descriptors
  (B1, B2 and B3 variants), with Chebyshev or Agnesi-transformed radial bases and several
  smooth cutoff functions.
* Energies, forces and stresses are learned with **sparse Gaussian process regression**
  using normalized dot-product (NDP) kernels. Several kernels, each with its own
  descriptor, can be combined.
* The sparse set of atomic environments grows from the uncertain atomic environments of each
  reference frame and is capped by **CUR** sparsification.
* A **frame cap** limits the number of reference frames kept, and with it the memory and time
  needed for training in long runs.
* The model's **uncertainty** of each atom drives the decision between ML and reference steps.
* A **ZBL** nuclear repulsion term is added to the model at very short atomic distances.
* The kernel hyperparameters are optimized automatically after selected reference steps.

See :doc:`models/xflare` for details.


Using Prokyon
-------------

**Inside a host code**
   The host links the Prokyon library and calls its C interface. Fortran hosts call it
   through the module ``prokyon``. This is the main use case; see :doc:`interface/index`.

**Stand-alone executable**
   The ``prokyon.omp`` executable replays existing position and force trajectories
   through the same learning loop. Use it to test settings, to benchmark the model, or to
   select a diverse subset of frames from a trajectory. See :doc:`guide/pktool`.

**As a C++ library**
   The classes behind the interface can also be used directly from C++; see
   :doc:`reference/cpp_api`.


Units
-----

Prokyon works in :math:`\mathrm{Å}` and :math:`\mathrm{kJ\,mol^{-1}}` throughout:

* positions and cell vectors in :math:`\mathrm{Å}`;
* energies in :math:`\mathrm{kJ\,mol^{-1}}`;
* forces in :math:`\mathrm{kJ\,mol^{-1}\,Å^{-1}}`;
* stress in :math:`\mathrm{kJ\,mol^{-1}\,Å^{-3}}`.

Hosts convert their own units at the interface; see :doc:`interface/conventions`.


Files written
-------------

All file names get the prefix ``<base name>-`` when the host sets a base name.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - File
     - Content
   * - ``prokyon.log``
     - Log file with all screen output.
   * - ``prokyon.restart``
     - The reference frames of the current model, to continue a run.
   * - ``prokyon.state``
     - Model state needed for exact restarts.
   * - ``prokyon-statistics.csv``
     - Timings, uncertainties, errors and model size of every step.
   * - ``structures.xyz``
     - Every reference frame as extended XYZ (unless ``write_archive = false``).
   * - ``clusters.xyz``
     - The sparse atomic environments (with ``write_clusters = true``).

See :doc:`guide/output` for the full list.


Authors
-------

Prokyon is developed by Omid Shayestehpour, Hossam Elgabarty, Robert Schade, Christian Dressler
and Martin Brehm at Paderborn University, Germany.

* **Contact:** see the `homepage of the Brehm group <https://brehm-research.de/>`_.
* **Bug reports and questions:** `GitHub issues <https://github.com/brehm-group/prokyon/issues>`_.

