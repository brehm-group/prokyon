API reference
=============

All functions are declared in ``src/interface/pk_interface.h``. They return ``0`` on success
and a negative error code otherwise (see :doc:`conventions`). The errors listed below are
the specific ones; every function that takes an instance ID also returns
``PK_ERR_INVALID_PARAMETER`` for an unknown ID and ``PK_ERR_INVALID_CALL`` before
:c:func:`prokyon_initialize` or for a destroyed instance.

Array arguments come with their entry count (see :ref:`interface-arrays`).


Library
-------

.. c:function:: int prokyon_initialize()

   Initializes the library. Call it once, before any other function.

   :returns: ``PK_ERR_INVALID_CALL`` if the library is already initialized.

.. c:function:: int prokyon_finalize()

   Releases the library. Call it once at the end, after destroying all instances.

.. c:function:: int prokyon_get_banner_linecount()

   Optional. Can be called at any time, also before :c:func:`prokyon_initialize`.

   :returns: the number of lines of the Prokyon banner.

.. c:function:: int prokyon_get_banner_line( const int idx, int *pnbuflen, char *pbuf )

   Optional. Copies one line of the Prokyon banner, without newline and terminated by
   ``'\0'``, to ``pbuf``, so that a host can print the banner in its own output. Can be called
   at any time, also before :c:func:`prokyon_initialize`.

   :param idx: line index, starting at 0.
   :param pnbuflen: on input, the size of ``pbuf``; on output, the length of the line
      without the terminating ``'\0'``.
   :returns: ``PK_ERR_INVALID_PARAMETER`` if ``idx`` is out of range;
      ``PK_ERR_BUFFER_TOO_SMALL`` if the line does not fit.


Instances
---------

.. c:function:: int prokyon_create_instance( int *pinstance )

   Creates a new instance.

   :param pinstance: receives the instance ID (1, 2, …), needed in every later call.

.. c:function:: int prokyon_initialize_instance( const int instance )

   Initializes the instance after its settings (below) have been made. Opens the log file,
   prints the banner and reads the input file, if one was named. A missing input file only
   gives a warning.

   :returns: ``PK_ERR_INVALID_FILE_FORMAT`` if the input file cannot be read.

.. c:function:: int prokyon_destroy_instance( const int instance )

   Writes the final state and the timing report, releases the model and closes the log file.
   The instance ID is invalid afterwards.


Instance settings
-----------------

These functions are called between :c:func:`prokyon_create_instance` and
:c:func:`prokyon_initialize_instance`. All are optional. Unless noted, each can be called
once; a second call, or a call after the initialization, returns ``PK_ERR_INVALID_CALL``.

.. c:function:: int prokyon_set_host_is_cp2k( const int instance )

   Tells Prokyon that it runs inside CP2K. Prokyon then writes its screen output to line
   buffers instead of the screen (see :ref:`output-buffers`).

.. c:function:: int prokyon_set_max_threads( const int instance, const int i )

   Sets the number of OpenMP threads Prokyon uses inside its calls. It overrides
   ``max_threads`` from the input file; a value below 1 leaves the choice to the input file.
   Has no effect, apart from a warning, in builds without OpenMP.

.. c:function:: int prokyon_set_max_memory( const int instance, const double gib )

   Sets a memory limit in GiB, from which the xFLARE model derives the maximum number of
   reference frames when ``frame_cap = -1`` (the default); with any other ``frame_cap``, the
   limit is ignored with a warning. It overrides ``max_memory`` from the input file; 0 means
   no limit is set. It can be called more than once before the initialization, and the last
   value counts. See :ref:`memory-limit`.

   :returns: ``PK_ERR_INVALID_PARAMETER`` for a negative value. A limit that is too small is
      reported by :c:func:`prokyon_model_initialize`.

.. c:function:: int prokyon_set_printlevel( const int instance, const int i )

   Sets the amount of screen output: 0 = silent, 1 = low, 2 = medium, 3 = high,
   4 = debug. These are the same levels as CP2K's print levels.

.. c:function:: int prokyon_set_console_color( const int instance, const int i )

   Allows (``i`` ≠ 0) or forbids (``i`` = 0) ANSI colors in the screen output.

.. c:function:: int prokyon_set_basename( const int instance, const char *s )

   Sets the base name of all output files. With base name ``project``, the log file is
   ``project-prokyon.log``, the restart file ``project-prokyon.restart``, and so on.

.. c:function:: int prokyon_set_logfile_name( const int instance, const char *s )

   Sets the log file name, overriding the base name for this file.

.. c:function:: int prokyon_set_input_file_name( const int instance, const char *s )

   Names the Prokyon input file (see :doc:`../guide/input`). Without it, Prokyon reads no
   input file.

.. c:function:: int prokyon_set_restart_file_name( const int instance, const char *s )

   Sets the restart file name, overriding the base name for this file.

.. c:function:: int prokyon_set_restart( const int instance, const int i )

   1 = continue from the restart file, 0 = fresh run. It overrides ``restart`` from the input
   file; a value below 0 leaves the choice to the input file.


Screen output buffers
---------------------

Used only after :c:func:`prokyon_set_host_is_cp2k`. See :ref:`output-buffers` for the loop
that empties the buffers.

.. c:function:: int prokyon_get_output_linecount_info( const int instance )
                int prokyon_get_output_linecount_warning( const int instance )
                int prokyon_get_output_linecount_error( const int instance )

   :returns: the number of lines in the information, warning or error buffer (≥ 0), or a
      negative error code for an invalid instance.

.. c:function:: int prokyon_get_next_output_line_info( const int instance, int *pnbuflen, char *pbuf )
                int prokyon_get_next_output_line_warning( const int instance, int *pnbuflen, char *pbuf )
                int prokyon_get_next_output_line_error( const int instance, int *pnbuflen, char *pbuf )

   Takes the oldest line out of the buffer and copies it, without newline and terminated by
   ``'\0'``, to ``pbuf``.

   :param pnbuflen: on input, the size of ``pbuf``; on output, the length of the line
      without the terminating ``'\0'``.
   :returns: ``PK_ERR_INVALID_CALL`` if the buffer is empty; ``PK_ERR_BUFFER_TOO_SMALL`` if
      the line does not fit, in which case the line stays in the buffer.


System
------

Called after :c:func:`prokyon_initialize_instance`, before the model is selected.

.. c:function:: int prokyon_set_atom_count( const int instance, const int count )

   Sets the number of atoms. Call it before :c:func:`prokyon_set_atom_labels`.

.. c:function:: int prokyon_set_atom_labels( const int instance, const int nlabels, const char **labels )

   Sets the element symbol of each atom, as an array of ``nlabels`` C strings, in the order
   of the positions and forces. A part after ``_`` is ignored.

   :returns: ``PK_ERR_INVALID_CALL`` if the atom count is not set;
      ``PK_ERR_INVALID_PARAMETER`` if ``nlabels`` differs from the atom count.

.. c:function:: int prokyon_set_periodicity( const int instance, const int px, const int py, const int pz )

   Sets whether the system is periodic in x, y and z: 1 = periodic, 0 = not periodic. Only
   systems periodic in all three directions or in none are supported. Call it once. For a
   periodic system, the cell must be sent with every snapshot.

   :returns: ``PK_ERR_NOT_SUPPORTED`` for one or two periodic directions;
      ``PK_ERR_INVALID_CALL`` if the periodicity was already set.

.. c:function:: int prokyon_set_frozen_atoms( const int instance, const int nidx, const int *pidx )

   Optional. Sets the frozen atoms by their 0-based indices, after the atom count. A second
   call replaces the list; ``nidx = 0`` means no frozen atoms, and ``pidx`` may then be
   ``NULL``. The list is stored, but the model does not use it yet.

   :returns: ``PK_ERR_INVALID_PARAMETER`` if ``nidx`` is negative or an index is out of
      range, in which case the old list is kept; ``PK_ERR_INVALID_CALL`` after
      :c:func:`prokyon_model_initialize`.

.. c:function:: int prokyon_set_isolated_atom_energies( const int instance, const int nval, const double *pval )

   Optional. Sets the energies of the isolated atoms in :math:`\mathrm{kJ\,mol^{-1}}`, one
   value per atom in the order of the labels, after the atom count. A second call replaces
   the values.

   The model does not use them. A new ``structures.xyz`` starts with one single-atom frame
   per element that holds this energy, for training other potentials on the file. If the
   atoms of an element have different energies, their average is written, with a warning.

   :returns: ``PK_ERR_INVALID_PARAMETER`` if ``nval`` differs from the atom count or a value
      is not finite; ``PK_ERR_INVALID_CALL`` if the atom count is not set, or after
      :c:func:`prokyon_model_initialize`.


Model setup
-----------

.. c:function:: int prokyon_model_select( const int instance, const char *model )

   Selects the model. ``"xFlare"`` is the only model at present (not case-sensitive). The
   ``<xFlare>`` section of the input file, if any, is passed to the model here.

   :returns: ``PK_ERR_INVALID_PARAMETER`` for an unknown model, or if the input file has
      more than one ``<xFlare>`` section; ``PK_ERR_INVALID_CALL`` if a model was already
      selected.

The following functions are called between :c:func:`prokyon_model_select` and
:c:func:`prokyon_model_initialize`. Called after the initialization, they return
``PK_ERR_INVALID_CALL``. See :doc:`parameters` for the parameter names.

.. c:function:: int prokyon_model_setparameter_int( const int instance, const char *parmname, const int parmval )
                int prokyon_model_setparameter_real( const int instance, const char *parmname, const double parmval )
                int prokyon_model_setparameter_bool( const int instance, const char *parmname, const int parmval )
                int prokyon_model_setparameter_flag( const int instance, const char *parmname, const char *parmval )
                int prokyon_model_setparameter_string( const int instance, const char *parmname, const char *parmval )

   Sets one model parameter with one value. For the boolean setter, 0 is false and any other
   value is true.

   :returns: ``PK_ERR_INVALID_PARAMETER`` for an unknown name or a wrong value type;
      ``PK_ERR_INVALID_CALL`` while a parameter block is open.

.. c:function:: int prokyon_model_setparameter_intarray( const int instance, const char *parmname, const int nentries, const int *parray )
                int prokyon_model_setparameter_realarray( const int instance, const char *parmname, const int nentries, const double *parray )

   Sets one model parameter with an array of ``nentries`` values (at least 1).

.. c:function:: int prokyon_model_setparameter( const int instance, const char *parmname )

   Sets a parameter without a value. No xFLARE parameter takes this form at present.

.. c:function:: int prokyon_model_setparameter_block_begin( const int instance, const char *parmname )
                int prokyon_model_setparameter_block_int( const int instance, const int value )
                int prokyon_model_setparameter_block_real( const int instance, const double value )
                int prokyon_model_setparameter_block_bool( const int instance, const int value )
                int prokyon_model_setparameter_block_flag( const int instance, const char *pvalue )
                int prokyon_model_setparameter_block_string( const int instance, const char *pvalue )
                int prokyon_model_setparameter_block_intarray( const int instance, const int nentries, const int *parray )
                int prokyon_model_setparameter_block_realarray( const int instance, const int nentries, const double *parray )
                int prokyon_model_setparameter_block_end( const int instance )

   Sets a parameter from several values: ``_block_begin`` with the name, one call per value,
   then ``_block_end``, which applies the parameter. Every xFLARE parameter takes exactly one
   value, so the single-value setters are enough for xFLARE.

.. c:function:: int prokyon_model_setparameter_inline( const int instance, const char *str )

   Not implemented yet.

   :returns: ``PK_ERR_NOT_IMPLEMENTED``.

.. c:function:: int prokyon_set_predict_energy( const int instance, const int i )

   Switches energy training and prediction on (``i`` ≠ 0, the default) or off.

.. c:function:: int prokyon_set_predict_stress_tensor( const int instance, const int i )

   Switches stress training and prediction on (``i`` ≠ 0) or off (the default). Needs a
   build with ``PK_XFLARE_STRESS`` and a periodic system. The input file key
   ``predict_stress`` is only for the stand-alone tool; it does not turn off what the host
   requests.

   :returns: ``PK_ERR_INVALID_CALL`` if the system is not periodic, or the periodicity was
      not set yet.

.. c:function:: int prokyon_set_energy_offset( const int instance, const double e0 )

   Sets the energy offset in :math:`\mathrm{kJ\,mol^{-1}}`. It is subtracted from the reference energies before
   training and added back to the predicted energies. Without it, the first trained frame
   sets the offset.

.. c:function:: int prokyon_preview_snapshot( const int instance )

   Starts a preview snapshot: a first configuration that the model sees before it is
   initialized. Send its cell and positions after this call. The model uses it to estimate
   the memory per reference frame (see :ref:`memory-limit`), and adapts the ZBL bond lengths
   to the closest atom distances in it. The preview is not trained on.

   Required with ``frame_cap = -1`` (the default), also on a restart; optional otherwise.

.. c:function:: int prokyon_model_initialize( const int instance )

   Builds the model from the input file, the host parameters and the defaults. With restart
   on, it also reads the restart file and rebuilds the trained model.

   :returns: ``PK_ERR_INVALID_CALL`` if ``frame_cap = -1`` and there is no preview snapshot
      with positions and, for a periodic system, a cell; ``PK_ERR_INVALID_FILE_FORMAT`` for an
      invalid setting, or a memory limit that is too small.


Snapshots
---------

.. c:function:: int prokyon_next_snapshot( const int instance )

   Starts a new snapshot. Call it once per step, before sending the cell and positions.

.. c:function:: int prokyon_set_cell_vectors( const int instance, const int nval, const double *pval )

   Sets the cell of the current snapshot: the three cell vectors a, b, c in :math:`\mathrm{Å}`, as
   ``nval = 9`` values ``ax, ay, az, bx, by, bz, cx, cy, cz``. Required for periodic systems,
   once per snapshot, so the cell can change from step to step (NpT). Ignored for
   non-periodic systems, so a host can always send its cell.

   :returns: ``PK_ERR_INVALID_PARAMETER`` if ``nval`` ≠ 9, or the cell is singular or not
      finite; ``PK_ERR_INVALID_CALL`` if no snapshot was started, the periodicity was not set,
      or the cell was already set for this snapshot.

.. c:function:: int prokyon_set_cell_ortho( const int instance, const double px, const double py, const double pz )

   Same as :c:func:`prokyon_set_cell_vectors` for an orthorhombic cell with edge lengths
   ``px``, ``py``, ``pz`` in :math:`\mathrm{Å}`.

.. c:function:: int prokyon_send_positions( const int instance, const int npos, const double *ppos )

   Sets the atom positions of the current snapshot in :math:`\mathrm{Å}`, as ``npos = 3 × N`` values
   ``x1, y1, z1, x2, …``. Once per snapshot.

   :returns: ``PK_ERR_INVALID_PARAMETER`` if ``npos`` ≠ 3 × atom count;
      ``PK_ERR_INVALID_CALL`` if no snapshot was started or the positions were already set.

.. c:function:: int prokyon_set_step_number( const int instance, const int nstep )

   Optional. Labels the current snapshot with the host's step number. Call it before
   :c:func:`prokyon_load_snapshot`.

.. c:function:: int prokyon_load_snapshot( const int instance )

   Finishes the snapshot and loads it into the model, which computes its descriptors.
   Warns if two atoms are closer than :math:`{0.6\,\mathrm{Å}}`.

   :returns: ``PK_ERR_INVALID_CALL`` if the model is not initialized, the positions are
      missing, the cell is missing for a periodic system, a position is not finite, or the
      snapshot was already loaded.

.. c:function:: int prokyon_receive_can_predict( const int instance, int *nres )

   Asks whether the model is confident for the loaded snapshot. Computes the model's
   uncertainties, but not the prediction itself.

   :param nres: receives 1 if the model can predict this snapshot, 0 if the host should run
      a reference calculation. It is 0 before any training and in the first ``ref_initial``
      steps, and always 1 with ``train = false``.


Reference steps
---------------

Called after :c:func:`prokyon_load_snapshot`, when the host has done its own calculation.

.. c:function:: int prokyon_send_ref_forces( const int instance, const int nfrc, const double *pfrc )

   Sends the reference forces in :math:`\mathrm{kJ\,mol^{-1}\,Å^{-1}}`, as ``nfrc = 3 × N`` values. Required before
   :c:func:`prokyon_train_on_snapshot`. Warns once if a component is very large.

   :returns: ``PK_ERR_INVALID_PARAMETER`` for a size mismatch or non-finite values;
      ``PK_ERR_INVALID_CALL`` if the forces were already sent for this snapshot.

.. c:function:: int prokyon_send_ref_energy( const int instance, const double ener )

   Optional. Sends the reference energy of the system in :math:`\mathrm{kJ\,mol^{-1}}`. Used only with energy
   prediction on.

.. c:function:: int prokyon_send_ref_stress_tensor( const int instance, const int nstress, const double *pstress )

   Optional. Sends the reference stress tensor in :math:`\mathrm{kJ\,mol^{-1}\,Å^{-3}}`, as ``nstress = 9`` values in
   row-major order, positive under compression, without the kinetic part. It is stored in
   the restart and archive files, and trained on when stress prediction is on.

.. c:function:: int prokyon_train_on_snapshot( const int instance )

   Adds the snapshot to the training set and updates the model. Also runs the
   hyperparameter optimization when one is due, and writes the restart and state files.

   :returns: ``PK_ERR_INVALID_CALL`` if no snapshot is loaded or the reference forces are
      missing.


Prediction
----------

.. c:function:: int prokyon_predict( const int instance )

   Predicts the forces, the energy and, if switched on, the stress tensor of the loaded
   snapshot. It can also be called on a reference step, before training.

   :returns: ``PK_ERR_INVALID_CALL`` if no snapshot is loaded or the model was never trained.

.. c:function:: int prokyon_receive_predicted_forces( const int instance, const int nfrc, double *pfrc )

   Copies the predicted forces in :math:`\mathrm{kJ\,mol^{-1}\,Å^{-1}}` to ``pfrc``, ``nfrc = 3 × N`` values.

   :returns: ``PK_ERR_INVALID_CALL`` if :c:func:`prokyon_predict` was not called for this
      snapshot; ``PK_ERR_INTERNAL`` if a predicted force is not finite.

.. c:function:: int prokyon_receive_predicted_energy( const int instance, double *penergy )

   Returns the predicted energy in :math:`\mathrm{kJ\,mol^{-1}}`, including the energy offset.

   :returns: ``PK_ERR_INVALID_CALL`` without a prediction, or with energy prediction off.

.. c:function:: int prokyon_receive_predicted_stress_tensor( const int instance, const int nstress, double *pstress )

   Copies the predicted stress tensor to ``pstress``, in the units and sign convention of
   :c:func:`prokyon_send_ref_stress_tensor`. Warns once if the model has no stress labels yet;
   the stress is then not trained.

   :returns: ``PK_ERR_INVALID_CALL`` without a prediction, or with stress prediction off.


Model status
------------

See :ref:`interface-querystatus` for the names.

.. c:function:: int prokyon_model_querystatus_int( const int instance, const char *parmname, const int idx, int *parmval )
                int prokyon_model_querystatus_real( const int instance, const char *parmname, const int idx, double *parmval )

   Returns one integer or real status value.

.. c:function:: int prokyon_model_querystatus_string( const int instance, const char *parmname, const int idx, int *pnbuflen, char *pbuf )

   Copies a status string to ``pbuf``.

   :param pnbuflen: on input, the size of ``pbuf``; on output, the string length without
      ``'\0'``.
   :returns: ``PK_ERR_BUFFER_TOO_SMALL`` if the string does not fit.

.. c:function:: int prokyon_model_querystatus_intarray( const int instance, const char *parmname, const int idx, int *pnentries, int *pdata )

   Copies an integer array to ``pdata``.

   :param pnentries: on input, the size of ``pdata``; on output, the number of entries.
   :returns: ``PK_ERR_BUFFER_TOO_SMALL`` if the array does not fit.

.. c:function:: int prokyon_model_querystatus_stringarray( const int instance, const char *parmname, const int idx, int *pnentries, const int *pnbuflen, char **pbuf )

   Copies an array of strings to the buffers ``pbuf[0]``, ``pbuf[1]``, ….

   :param pnentries: on input, the number of buffers; on output, the number of strings.
   :param pnbuflen: the size of each buffer; not changed.
   :returns: ``PK_ERR_BUFFER_TOO_SMALL`` if there are more strings than buffers, or a string
      does not fit.
