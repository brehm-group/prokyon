Model parameters and status
===========================

Where the settings come from
----------------------------

The xFLARE model reads its settings from three sources, in this order of precedence:

1. values the host sets through the interface;
2. the ``<xFlare>`` section of the Prokyon input file, if the host named one with
   :c:func:`prokyon_set_input_file_name`;
3. the built-in defaults.

The meaning and default of every setting are given in :doc:`../guide/input`. A host can
therefore leave all settings to an input file, set everything itself, or offer its users a
few common settings in its own input and pass them on.

The model reads the settings when :c:func:`prokyon_model_initialize` is called. Host values
are accepted only between :c:func:`prokyon_model_select` and
:c:func:`prokyon_model_initialize`; afterwards the setters return ``PK_ERR_INVALID_CALL``.

Parameter names are not case-sensitive. An unknown name, or a value of the wrong type,
returns ``PK_ERR_INVALID_PARAMETER`` and changes nothing.


Setter functions
----------------

There is one setter per value type:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Value
   * - :c:func:`prokyon_model_setparameter_int`
     - Integer.
   * - :c:func:`prokyon_model_setparameter_real`
     - Real number. Real parameters also accept an integer.
   * - :c:func:`prokyon_model_setparameter_bool`
     - Boolean: 0 = false, any other value = true.
   * - :c:func:`prokyon_model_setparameter_flag`
     - A keyword from a fixed list, such as ``B2`` or ``Cholesky``.
   * - :c:func:`prokyon_model_setparameter_string`
     - Free text. No xFLARE parameter takes a string at present; keywords use the flag setter.
   * - :c:func:`prokyon_model_setparameter_intarray`
     - Array of integers, at least one entry.
   * - :c:func:`prokyon_model_setparameter_realarray`
     - Array of real numbers, at least one entry.

:c:func:`prokyon_model_setparameter` (a parameter without a value) and the block functions
(:c:func:`prokyon_model_setparameter_block_begin`, one ``_block_*`` call per value,
:c:func:`prokyon_model_setparameter_block_end`) form a parameter from several values. Every
xFLARE parameter currently takes exactly one value, so they are not needed for xFLARE.
:c:func:`prokyon_model_setparameter_inline` is not implemented yet.

Example:

.. code-block:: c

   prokyon_model_setparameter_flag( inst, "ref_trigger", "rms_local" );
   prokyon_model_setparameter_real( inst, "ref_thresh", 10.0 );
   prokyon_model_setparameter_int ( inst, "ref_initial", 2 );
   prokyon_model_setparameter_bool( inst, "write_archive", 0 );

   int opt[ 2 ] = { 5, 20 };
   prokyon_model_setparameter_intarray( inst, "optimize_hyps", 2, opt );


Kernels and descriptors
-----------------------

The xFLARE model consists of one or more kernels, each with exactly one descriptor (in the
input file: ``<Kernel>`` sections, each with one ``<Descriptor>`` section).

* The ``Kernel`` flag adds a kernel of the given type (``NDP``).
* The ``Descriptor`` flag sets the descriptor of the last kernel (``B1``, ``B2``,
  ``B2_Simple``, ``B2_Norm`` or ``B3``).
* Per-kernel and per-descriptor parameters go to the **last** kernel and its descriptor.
  Without any kernel, the first such call creates one.

If neither the host nor the input file defines a kernel, the model uses two: a B2 and a B1.
A single per-kernel value from the host, such as ``cutoff``, already creates a kernel, so the
model then has only this one (B2 by default). To change a value and keep both kernels, send
both, as in the example below.

The first ``Kernel`` or ``Descriptor`` call from the host replaces all kernels of the input
file, with a warning. So send ``Kernel`` and ``Descriptor`` first: if the host has already
set per-kernel values before its first ``Kernel`` or ``Descriptor`` call, that call is refused
with ``PK_ERR_INVALID_CALL``, because it would discard them.

If the host only sets per-kernel values without ``Kernel``, the kernels of the input file
stay, and only the last one gets the new values.

Two kernels, a B2 and a B1:

.. code-block:: c

   prokyon_model_setparameter_flag( inst, "Kernel", "NDP" );
   prokyon_model_setparameter_flag( inst, "Descriptor", "B2" );
   prokyon_model_setparameter_real( inst, "cutoff", 4.0 );
   prokyon_model_setparameter_int ( inst, "nbas_rad", 8 );

   prokyon_model_setparameter_flag( inst, "Kernel", "NDP" );
   prokyon_model_setparameter_flag( inst, "Descriptor", "B1" );
   prokyon_model_setparameter_real( inst, "cutoff", 7.0 );


Parameters a host can set
-------------------------

"Section" says where the value goes: the model, the last kernel, or the descriptor of the
last kernel. Where the input-file key differs from the host name, it is given in
parentheses.

.. list-table::
   :header-rows: 1
   :widths: 30 25 15 30

   * - Name
     - Type
     - Section
     - Note
   * - ``Kernel``
     - flag
     - model
     - Adds a kernel.
   * - ``Descriptor``
     - flag
     - kernel
     - Descriptor of the last kernel.
   * - ``cutoff``
     - real or real array
     - descriptor
     - Array for ``cutoff_mode`` central, neighbor or pairs.
   * - ``cutoff_mode``
     - flag
     - descriptor
     -
   * - ``cutoff_function``
     - flag
     - descriptor
     -
   * - ``cutoff_polynomial_expo``
     - int
     - descriptor
     -
   * - ``cutoff_rh_alpha``
     - real
     - descriptor
     -
   * - ``cutoff_rh_k``
     - real
     - descriptor
     -
   * - ``nbas_rad``
     - int or int array
     - descriptor
     - Array for ``nbas_rad_mode = neighbor``.
   * - ``nbas_rad_mode``
     - flag
     - descriptor
     -
   * - ``radial_basis``
     - flag
     - descriptor
     -
   * - ``agnesi_p``, ``agnesi_q``
     - real
     - descriptor
     -
   * - ``lmax``
     - int
     - descriptor
     -
   * - ``kernel_pow``
     - int
     - kernel
     - (``power``)
   * - ``kernel_sigma``
     - real
     - kernel
     - (``sigma``)
   * - ``env_selector``
     - flag
     - kernel
     -
   * - ``env_thresh``
     - real
     - kernel
     -
   * - ``env_add_max``
     - int
     - kernel
     -
   * - ``env_buffer``
     - int
     - kernel
     -
   * - ``nenvs_avg``, ``nenvs_min``
     - int
     - kernel
     -
   * - ``noise_e``, ``noise_f``, ``noise_s``
     - real
     - model
     -
   * - ``optimize_hyps``
     - int or int array
     - model
     -
   * - ``ref_trigger``
     - flag
     - model
     -
   * - ``ref_initial``
     - int
     - model
     -
   * - ``ref_thresh``, ``ref_interval``, ``ref_exponent``
     - real
     - model
     -
   * - ``ref_history``
     - int
     - model
     -
   * - ``train``
     - bool
     - model
     - False: only predict, with the model from the restart file. Needs restart on.
   * - ``high_err_nenvs``
     - int
     - model
     -
   * - ``high_err_thresh``
     - real
     - model
     -
   * - ``sparse_method``, ``scoring_matrix``, ``scoring_method``
     - flag
     - model
     -
   * - ``frame_cap``
     - int
     - model
     - Maximum number of reference frames: -1 = automatic, 0 = no cap, otherwise at least 2.
       See :ref:`memory-limit`.
   * - ``frame_buffer``
     - int
     - model
     - Frames above ``frame_cap`` that trigger the removal.
   * - ``frame_cap_method``
     - flag
     - model
     - ``scaled_local`` or ``fewest_envs``.
   * - ``frame_cap_root``
     - int
     - model
     - Only for ``scaled_local``.
   * - ``solver_method``
     - flag
     - model
     -
   * - ``write_archive``, ``write_clusters``
     - bool
     - model
     -
   * - ``zbl_repulsion``
     - bool
     - model
     -
   * - ``zbl_alpha``
     - real
     - model
     -
   * - ``zbl_bond_length_matrix``
     - real array
     - model
     - n × n values in row order, n = number of species.
   * - ``zbl_bond_length_pair_X_Y``
     - real
     - model
     - The species pair is part of the name, e.g. ``zbl_bond_length_pair_O_H``.

The energy offset, energy prediction and stress prediction have their own functions:
:c:func:`prokyon_set_energy_offset`, :c:func:`prokyon_set_predict_energy` and
:c:func:`prokyon_set_predict_stress_tensor`.

Input-file settings without a host setter (for example ``archive_unit``,
``export_radial_basis`` and ``zbl_export_pot``) can still be set in the input file. The
``predict_stress`` key is only for the stand-alone tool: with a host, the call to
:c:func:`prokyon_set_predict_stress_tensor` decides.


.. _memory-limit:

Memory limit and frame cap
--------------------------

The memory Prokyon needs grows with the number of reference frames it keeps. ``frame_cap``
limits this number. With the default, ``frame_cap = -1``, Prokyon sets it at
:c:func:`prokyon_model_initialize`:

* With a memory limit (:c:func:`prokyon_set_max_memory`, or ``max_memory`` in the input file),
  it is the largest number of frames for which the estimated peak memory stays below the
  limit.
* Without one, all kept frames together have about 200,000 atoms, but the estimate may not
  exceed 75% of the installed memory.

The estimate needs a configuration with typical neighbor counts, so the host has to send a
preview snapshot with positions and, for a periodic system, a cell. Without one,
:c:func:`prokyon_model_initialize` returns ``PK_ERR_INVALID_CALL``. If the memory limit is too
small for 2 frames plus ``frame_buffer``, it returns ``PK_ERR_INVALID_FILE_FORMAT``, and the
error message names the memory needed.

The estimate covers Prokyon only, not the memory of the host. With ``frame_cap`` set to 0 or a
number of frames, the memory limit is ignored and the preview snapshot is optional.

The log section "Memory and Reference Frames" shows the resulting frame cap and how it was
chosen.


.. _interface-querystatus:

Querying the model status
-------------------------

The ``prokyon_model_querystatus_*`` functions return information about the model, for
example to print in the host's own output. The ``idx`` argument is used only where noted;
pass 0 otherwise.

.. list-table::
   :header-rows: 1
   :widths: 25 18 57

   * - Name
     - Function
     - Value
   * - ``Kernel_Count``
     - ``_int``
     - Number of kernels.
   * - ``Species_Count``
     - ``_int``
     - Number of species.
   * - ``Frame_Count``
     - ``_int``
     - Number of reference frames in the model; 0 before any training.
   * - ``HypOptCount``
     - ``_int``
     - Hyperparameter optimizations done so far.
   * - ``Stress_Label_Count``
     - ``_int``
     - Number of stress labels in the training set (6 per frame with a stress tensor).
   * - ``t_load``, ``t_predict``, ``t_train``
     - ``_real``
     - Time of the last load, prediction and training call, in seconds.
   * - ``memory_max``
     - ``_real``
     - Peak memory in bytes; −1 without ``PK_MEMLOG``.
   * - ``unc_maxloc``
     - ``_real``
     - Largest local uncertainty of the last snapshot.
   * - ``err_mae``, ``err_rmse``, ``err_max``
     - ``_real``
     - Force errors of the last reference step, the prediction against the reference, in
       :math:`\mathrm{kJ\,mol^{-1}\,Å^{-1}}`; −1 for the first frame, which has no prediction.
   * - ``err_rmse_s``
     - ``_real``
     - Stress error (RMSE over the 9 components) of the last reference step, in
       :math:`\mathrm{kJ\,mol^{-1}\,Å^{-3}}`; −1 if there is none.
   * - ``err_delta_p``
     - ``_real``
     - Pressure error of the last reference step, predicted minus reference, in
       :math:`\mathrm{kJ\,mol^{-1}\,Å^{-3}}`. Valid only if ``err_rmse_s`` is not −1.
   * - ``Model_Name``
     - ``_string``
     - Name of the model.
   * - ``Env_Count``
     - ``_intarray``
     - Sparse environments per species, for kernel ``idx``; summed over all kernels for ``idx < 0``.
       Zeros before any training.
   * - ``Species_Labels``
     - ``_stringarray``
     - Species names, in the order Prokyon numbers them.

For the string and array queries, the host passes its buffer size and gets the actual length
back (see :doc:`api`).
