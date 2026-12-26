Conventions
===========

Return codes
------------

Every interface function returns an ``int``. It is ``0`` (``PK_SUCCESS``) on success and
a negative error code otherwise. Results are always passed back through pointer arguments,
never through the return value.

The only exceptions are the three ``prokyon_get_output_linecount_*`` functions, which return
the number of buffered lines (see :ref:`output-buffers`), and
:c:func:`prokyon_get_banner_linecount`.

.. list-table::
   :header-rows: 1
   :widths: 10 35 55
   :class: first-column-center

   * - Code
     - Name
     - Typical cause
   * - ``0``
     - ``PK_SUCCESS``
     -
   * - ``-1``
     - ``PK_ERR_UNKNOWN``
     -
   * - ``-2``
     - ``PK_ERR_GENERIC``
     -
   * - ``-3``
     - ``PK_ERR_INVALID_CALL``
     - Call in the wrong phase, a value set twice, a missing earlier call.
   * - ``-4``
     - ``PK_ERR_INVALID_PARAMETER``
     - ``NULL`` pointer, wrong array size, unknown name, invalid instance ID.
   * - ``-5``
     - ``PK_ERR_NOT_IMPLEMENTED``
     - :c:func:`prokyon_model_setparameter_inline`.
   * - ``-6``
     - ``PK_ERR_NOT_SUPPORTED``
     - A system periodic in only one or two directions.
   * - ``-7``
     - ``PK_ERR_INTERNAL``
     - For example non-finite predicted forces.
   * - ``-8``
     - ``PK_ERR_OUT_OF_MEMORY``
     -
   * - ``-9``
     - ``PK_ERR_FILE_NOT_FOUND``
     -
   * - ``-10``
     - ``PK_ERR_ACCESS_DENIED``
     -
   * - ``-11``
     - ``PK_ERR_INVALID_FILE_FORMAT``
     - Input or restart file that cannot be read, invalid setting, memory limit too small.
   * - ``-12``
     - ``PK_ERR_BUFFER_TOO_SMALL``
     - A string or array buffer is too short for the result.
   * - ``-13``
     - ``PK_ERR_END_OF_FILE``
     -

On every error, Prokyon also prints a message that names the function and the reason.
Check every return value; the host should stop on an error rather than continue with
missing data.

.. warning::

   For a few internal errors, Prokyon aborts the whole program instead of returning a
   code. This is meant for states that should never happen.


.. _interface-arrays:

Arrays
------

Every function that sends or receives an array takes the number of entries as an extra
argument, even where Prokyon knows the size. Prokyon checks it and refuses a mismatch with
``PK_ERR_INVALID_PARAMETER``, so it never reads or writes past the end of the host's buffer.

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Array
     - Entries
     - Layout
   * - Positions, forces
     - 3 × N
     - ``x1, y1, z1, x2, y2, z2, …`` in the order of the atom labels.
   * - Cell vectors
     - 9
     - ``ax, ay, az, bx, by, bz, cx, cy, cz``: the three cell vectors, one after the other.
   * - Stress tensor
     - 9
     - Row-major: ``xx, xy, xz, yx, yy, yz, zx, zy, zz``.

Fortran arrays declared as ``REAL(C_DOUBLE) :: pos(3, natoms)`` already have the right layout.


Units
-----

Prokyon uses :math:`\mathrm{Å}` and :math:`\mathrm{kJ\,mol^{-1}}` in all interface calls:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Quantity
     - Unit
     - From atomic units, multiply by
   * - Positions, cell vectors
     - :math:`\mathrm{Å}`
     - 0.52917721092 (:math:`\mathrm{Bohr} \rightarrow \mathrm{Å}`)
   * - Energy
     - :math:`\mathrm{kJ\,mol^{-1}}`
     - 2625.4995 (:math:`\mathrm{Hartree} \rightarrow \mathrm{kJ\,mol^{-1}}`)
   * - Forces
     - :math:`\mathrm{kJ\,mol^{-1}\,Å^{-1}}`
     - 4961.4750 (:math:`\mathrm{Hartree\,Bohr^{-1}} \rightarrow \mathrm{kJ\,mol^{-1}\,Å^{-1}}`)
   * - Stress tensor
     - :math:`\mathrm{kJ\,mol^{-1}\,Å^{-3}}`
     - 17717.749 (:math:`\mathrm{Hartree\,Bohr^{-3}} \rightarrow \mathrm{kJ\,mol^{-1}\,Å^{-3}}`)

The factors follow the constants Prokyon uses internally (``src/core/pk_tools.h``). Other
useful factors: :math:`{1\,\mathrm{bar}} = 6.02214 \times {10^{-5}\,\mathrm{kJ\,mol^{-1}\,Å^{-3}}}`,
and :math:`{1\,\mathrm{GPa}} = {0.602214\,\mathrm{kJ\,mol^{-1}\,Å^{-3}}}`.

The stress tensor is positive under compression, so its trace divided by 3 is the
pressure. It contains only the potential (virial) part, without the kinetic contribution.

Energies are total energies of the system. Prokyon subtracts an energy offset before
training (see :c:func:`prokyon_set_energy_offset`).


Atom labels
-----------

Labels are passed as an array of C strings, one per atom. Each label is an element symbol
such as ``"O"`` or ``"Na"``. A part after an underscore is ignored, so ``"O_1"`` and
``"O_2"`` are the same species. Labels that are not element symbols are accepted as
species names. The ZBL repulsion needs the element, though: it is skipped for such species,
with a warning.


Threads
-------

Prokyon uses OpenMP (and OpenBLAS, if linked) inside its calls. With
:c:func:`prokyon_set_max_threads`, the host sets the thread count Prokyon uses. On entry to
every interface call, Prokyon saves the host's OpenMP (and OpenBLAS) thread count and sets
its own; on return, it restores the host's value. The host's own threading is therefore
not affected.

Without :c:func:`prokyon_set_max_threads`, Prokyon uses ``max_threads`` from the input file,
and otherwise the global OpenMP setting.

Call Prokyon from one thread at a time. Prokyon does not use MPI; an MPI host calls it
from one rank.


.. _output-buffers:

Screen output
-------------

By default, Prokyon prints to ``stdout`` and ``stderr`` and writes everything to its log
file as well.

A host that must not have other code write to the screen (CP2K) calls
:c:func:`prokyon_set_host_is_cp2k`. Prokyon then keeps its screen output in three line
buffers, for information, warnings and errors, and the host prints them itself. After each
Prokyon call, the host empties the buffers:

.. code-block:: c

   char line[ 1024 ];
   int n = prokyon_get_output_linecount_info( inst );
   for (int i = 0; i < n; i++) {
       int len = sizeof( line );          /* in: buffer size */
       if (prokyon_get_next_output_line_info( inst, &len, line ) != 0)
           break;
       host_print( line );                /* out: len = line length */
   }
   /* the same for _warning and _error */

* Each line is returned without the newline, terminated by ``'\0'``.
* ``*pnbuflen`` is the buffer size on input, and the line length (without ``'\0'``) on output.
* If the buffer is too small, the call returns ``PK_ERR_BUFFER_TOO_SMALL`` and keeps the
  line in the buffer, so the host can retry with a larger buffer.
* :c:func:`prokyon_get_next_output_line_info` returns ``PK_ERR_INVALID_CALL`` when the buffer is
  empty.

The log file is written in both modes.


Call tracing
------------

At print level 4 (debug, see :c:func:`prokyon_set_printlevel`), the interface calls write their
name, their arguments and the arrays they send or receive, such as all positions and forces, to
the log file. The calls that fetch the screen output and the banner are not traced. This helps
while developing a host interface or to find out where a run hangs, but makes the log long: it
adds more than 100 bytes per atom in every step.
