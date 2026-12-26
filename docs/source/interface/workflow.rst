Call sequence
=============

This page walks through the calls a host makes, in order. Prokyon checks the order: a call
made in the wrong phase returns ``PK_ERR_INVALID_CALL`` (−3) and prints an error message
saying what is missing. All functions are documented in :doc:`api`.

Most settings can be set once only. A second call returns ``PK_ERR_INVALID_CALL``.


1. Library
----------

.. code-block:: c

   prokyon_initialize();
   prokyon_create_instance( &inst );

:c:func:`prokyon_initialize` sets up the library. Call it once, before any other function.
A second call returns an error, unless :c:func:`prokyon_finalize` was called in between.

:c:func:`prokyon_create_instance` creates an instance and returns its ID in ``inst``. An
instance holds one system and one model. Every other call takes the instance ID. IDs start
at 1. Most hosts need a single instance.


2. Instance settings
--------------------

These calls go between :c:func:`prokyon_create_instance` and
:c:func:`prokyon_initialize_instance`. All are optional.

.. code-block:: c

   prokyon_set_host_is_cp2k( inst );           /* CP2K only */
   prokyon_set_max_threads( inst, nthreads );
   prokyon_set_printlevel( inst, level );
   prokyon_set_console_color( inst, 0 );
   prokyon_set_basename( inst, "project" );
   prokyon_set_logfile_name( inst, "project-prokyon.log" );
   prokyon_set_input_file_name( inst, "prokyon.inp" );
   prokyon_set_restart_file_name( inst, "project-prokyon.restart" );
   prokyon_set_restart( inst, 0 );

   prokyon_initialize_instance( inst );

* :c:func:`prokyon_set_host_is_cp2k` switches the screen output to line buffers that the
  host reads (see :ref:`output-buffers`). Other hosts leave it out; Prokyon then prints to
  ``stdout`` and ``stderr``.
* :c:func:`prokyon_set_basename` sets the prefix of all output files, for example
  ``project-prokyon.log``. The log and restart file names can be overridden one by one.
* :c:func:`prokyon_set_input_file_name` names a Prokyon input file (see :doc:`../guide/input`).
  Its ``<xFlare>`` section is passed to the model when the model is selected. A missing file
  only gives a warning. Without an input file, the model uses its defaults and the values
  the host sets (see :doc:`parameters`).
* :c:func:`prokyon_set_max_threads` and :c:func:`prokyon_set_restart` override the
  ``max_threads`` and ``restart`` keys of the input file.
* :c:func:`prokyon_set_max_memory` limits the memory Prokyon uses. Recommended if the host or a
  job limit leaves Prokyon less than 75% of the installed memory (see :ref:`memory-limit`).

:c:func:`prokyon_initialize_instance` opens the log file, prints the banner and reads the
input file. After this call, the instance settings are fixed.


3. System
---------

.. code-block:: c

   prokyon_set_atom_count( inst, natoms );
   prokyon_set_atom_labels( inst, natoms, labels );
   prokyon_set_periodicity( inst, 1, 1, 1 );
   prokyon_set_frozen_atoms( inst, nfrozen, frozen_idx );               /* optional */
   prokyon_set_isolated_atom_energies( inst, natoms, atom_energies );   /* optional */

* The atom count comes first. The label count must match it.
* Labels are element symbols, one per atom, in the order the host uses for positions and
  forces. A suffix after ``_`` is dropped (``O_water`` counts as ``O``). The species are
  numbered in the order they first appear.
* :c:func:`prokyon_set_periodicity` takes 1 (periodic) or 0 for x, y and z. Call it once.
  Only systems periodic in all three directions or in none are supported. For a periodic
  system, the cell must be sent in every step.
* Frozen atoms (0-based indices) and isolated-atom energies (one per atom, in the order of
  the labels) can be set after the atom count and until the model is initialized. The model
  uses neither; the energies are written to the start of a new ``structures.xyz``.

The atom count, labels and periodicity cannot change during the run.


4. Model setup
--------------

.. code-block:: c

   prokyon_model_select( inst, "xFlare" );

   prokyon_model_setparameter_real( inst, "ref_thresh", 10.0 );   /* any parameters */

   prokyon_set_predict_energy( inst, 1 );          /* optional, default on  */
   prokyon_set_predict_stress_tensor( inst, 1 );   /* optional, default off */
   prokyon_set_energy_offset( inst, e0 );          /* optional              */

   prokyon_preview_snapshot( inst );               /* first configuration   */
   prokyon_set_cell_vectors( inst, 9, cell );
   prokyon_send_positions( inst, 3*natoms, pos );

   prokyon_model_initialize( inst );

* ``"xFlare"`` is currently the only model. The name is not case-sensitive.
* Model parameters (see :doc:`parameters`) and the three switches below can only be set
  between :c:func:`prokyon_model_select` and :c:func:`prokyon_model_initialize`.
* Energy prediction is on by default. With it off, reference energies are ignored and
  :c:func:`prokyon_receive_predicted_energy` returns an error.
* Stress prediction is off by default. It needs a build with ``PK_XFLARE_STRESS`` (the
  default) and a periodic system, set before.
* The energy offset is subtracted from the reference energies before training and added
  back to the predictions. Set it when the host sends total energies. Without it, Prokyon
  derives one from the first trained frame and prints its value.
* A preview snapshot sends a first configuration before the model is built. The model uses
  it to estimate the memory per reference frame (see :ref:`memory-limit`), and its closest
  atom distances to adapt the ZBL bond lengths. Send the cell and positions right after
  :c:func:`prokyon_preview_snapshot`. The preview is not trained on. It is **required** with the
  default ``frame_cap = -1``, also on a restart; without it, the initialization fails.

:c:func:`prokyon_model_initialize` builds the model. With restart on, it also reads the
restart file and rebuilds the model from its frames.


5. Run: one step
----------------

In every step of the simulation, the host sends one configuration, a *snapshot*:

.. code-block:: c

   prokyon_next_snapshot( inst );
   prokyon_set_cell_vectors( inst, 9, cell );       /* periodic systems */
   prokyon_send_positions( inst, 3*natoms, pos );
   prokyon_set_step_number( inst, step );           /* optional */
   prokyon_load_snapshot( inst );

   prokyon_receive_can_predict( inst, &can_predict );

   if (can_predict) {
       /* ML step */
       prokyon_predict( inst );
       prokyon_receive_predicted_forces( inst, 3*natoms, forces );
       prokyon_receive_predicted_energy( inst, &energy );
       prokyon_receive_predicted_stress_tensor( inst, 9, stress );   /* if stress is on */
   } else {
       /* reference step: the host runs its own calculation first */
       prokyon_send_ref_forces( inst, 3*natoms, ref_forces );
       prokyon_send_ref_energy( inst, ref_energy );                  /* optional */
       prokyon_send_ref_stress_tensor( inst, 9, ref_stress );        /* optional */
       prokyon_train_on_snapshot( inst );
   }

The rules:

* :c:func:`prokyon_next_snapshot` starts a new snapshot. Call it once per step.
* The cell and the positions are set once per snapshot, in either order. The cell is required
  for a periodic system and ignored for a non-periodic one, so a host can always send it.
  :c:func:`prokyon_set_cell_ortho` is a shortcut for orthorhombic cells.
* :c:func:`prokyon_set_step_number` is optional; it labels the snapshot with the host's step
  number in the output. Without it, Prokyon uses its own running number. Call it before
  :c:func:`prokyon_load_snapshot`.
* :c:func:`prokyon_load_snapshot` checks the snapshot and computes its descriptors. It warns
  if two atoms are closer than :math:`{0.6\,\mathrm{Å}}`.
* :c:func:`prokyon_receive_can_predict` sets ``can_predict`` to 1 if the model is confident
  for this snapshot, and to 0 if the host should do a reference calculation. It returns 0
  before the first training and during the first ``ref_initial`` steps. With
  ``train = false``, it always returns 1.
* On a reference step, the forces are required; the energy and the stress tensor are
  optional. Send them after :c:func:`prokyon_load_snapshot` and before
  :c:func:`prokyon_train_on_snapshot`.
* :c:func:`prokyon_predict` may also be called on a reference step, before training, for
  example to log the prediction error. It needs a model that has been trained at least
  once.

The host decides what to do with the answer. It may, for example, force a reference step
at regular intervals by ignoring ``can_predict``.


6. Teardown
-----------

.. code-block:: c

   prokyon_destroy_instance( inst );
   prokyon_finalize();

Destroy each instance, then finalize the library. Destroying the instance brings
``prokyon.state`` up to date, writes the timing report to the log, and closes the log file.


Restarting a run
----------------

During a run, Prokyon writes ``prokyon.restart`` and ``prokyon.state`` (with the base-name
prefix) after each reference step. To continue a run, call ``prokyon_set_restart( inst, 1 )``
before :c:func:`prokyon_initialize_instance`, or set ``restart = true`` in the input file.
:c:func:`prokyon_model_initialize` then rebuilds the model from the restart file, and the run
continues where it stopped. The host keeps the same atoms in the same order.
