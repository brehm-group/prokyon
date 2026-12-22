Input file reference
====================

Prokyon reads its settings from a text input file: ``input.inp`` in the working directory
for the stand-alone tool, or the file a host names with
:c:func:`prokyon_set_input_file_name`. Settings a host sets through the interface take
precedence over the input file (see :doc:`../interface/parameters`).

The format:

* ``key = value``, one per line. ``#`` starts a comment.
* Lists in braces: ``cutoff = { 4.0, 3.5 }``; a matrix as a list of lists.
* Strings in double quotes: ``traj_pos = "pos.xyz"``. Flag values such as ``B2`` or ``CUR`` are written without quotes.
* Booleans: ``true`` or ``false``.
* Sections are enclosed in tags: ``<xFlare>`` … ``</xFlare>``. Sections can be nested.

The file has three levels:

* top-level keys: ``max_threads``, ``max_memory`` and ``restart``;
* ``<PKTool>``: settings of the stand-alone tool only (see :doc:`pktool`);
* ``<xFlare>``: the model settings, with one ``<Kernel>`` section per kernel and one
  ``<Descriptor>`` section in each kernel.

Every key is optional. The example below lists every setting with its default value and
meaning; it is the file ``docs/configs/input.inp`` in the source tree.

.. literalinclude:: ../../configs/input.inp
   :language: prokyon
   :tab-width: 4
