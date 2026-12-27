!#########################################################################
!#####       ______               _                                 ######
!#####       | ___ \             | |                                ######
!#####       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ######
!#####       |  __/ | '__| / _ \ | |/ /| | | | / _ \ | '_ \         ######
!#####       | |    | |   | (_) ||   < | |_| || (_) || | | |        ######
!#####       |_|    |_|    \___/ |_|\_\ \__, | \___/ |_| |_|        ######
!#####                                   __/ |                      ######
!#####    On-the-fly Machine Learning   |___/                       ######
!#####        Force Field Library                                   ######
!#####                                                              ######
!#####    https://prokyon-lib.org/                                  ######
!#####                                                              ######
!#####    (c) Omid Shayestehpour, Hossam Elgabarty,                 ######
!#####        Robert Schade, Christian Dressler, Martin Brehm       ######
!#####        2024 - 2026                                           ######
!#####        Paderborn University, Germany                         ######
!#####                                                              ######
!#####    Free software under MIT license                           ######
!#####                                                              ######
!#########################################################################


! Fortran interfaces of all functions in pk_interface.h, which also describes the call sequence.
! The two files have to be kept in step.
!
! Unless stated otherwise, the functions return 0 on success and a negative error code otherwise.
! Strings passed to Prokyon have to end with C_NULL_CHAR.

MODULE prokyon

   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_CHAR, C_DOUBLE, C_INT, C_PTR

   IMPLICIT NONE

   ! A host takes the kinds from ISO_C_BINDING
   PRIVATE :: C_CHAR, C_DOUBLE, C_INT, C_PTR

   INTERFACE

      !=============================================================
      ! Library and instance lifecycle
      !=============================================================

      FUNCTION prokyon_initialize() &
         RESULT(rc) BIND(C, NAME="prokyon_initialize")
         IMPORT :: C_INT
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_initialize

      FUNCTION prokyon_finalize() &
         RESULT(rc) BIND(C, NAME="prokyon_finalize")
         IMPORT :: C_INT
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_finalize

      FUNCTION prokyon_create_instance(pinstance) &
         RESULT(rc) BIND(C, NAME="prokyon_create_instance")
         IMPORT :: C_INT
         INTEGER(C_INT), INTENT(OUT) :: pinstance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_create_instance

      FUNCTION prokyon_initialize_instance(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_initialize_instance")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_initialize_instance

      FUNCTION prokyon_destroy_instance(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_destroy_instance")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_destroy_instance

      !=============================================================
      ! General configuration
      !=============================================================

      FUNCTION prokyon_set_host_is_cp2k(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_set_host_is_cp2k")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_host_is_cp2k

      FUNCTION prokyon_set_max_threads(instance, i) &
         RESULT(rc) BIND(C, NAME="prokyon_set_max_threads")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, i
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_max_threads

      FUNCTION prokyon_set_max_memory(instance, gib) &
         RESULT(rc) BIND(C, NAME="prokyon_set_max_memory")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance
         REAL(C_DOUBLE), VALUE :: gib
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_max_memory

      FUNCTION prokyon_set_printlevel(instance, i) &
         RESULT(rc) BIND(C, NAME="prokyon_set_printlevel")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, i
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_printlevel

      FUNCTION prokyon_set_console_color(instance, i) &
         RESULT(rc) BIND(C, NAME="prokyon_set_console_color")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, i
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_console_color

      FUNCTION prokyon_set_basename(instance, s) &
         RESULT(rc) BIND(C, NAME="prokyon_set_basename")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: s(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_basename

      FUNCTION prokyon_set_logfile_name(instance, s) &
         RESULT(rc) BIND(C, NAME="prokyon_set_logfile_name")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: s(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_logfile_name

      FUNCTION prokyon_set_input_file_name(instance, s) &
         RESULT(rc) BIND(C, NAME="prokyon_set_input_file_name")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: s(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_input_file_name

      FUNCTION prokyon_set_restart_file_name(instance, s) &
         RESULT(rc) BIND(C, NAME="prokyon_set_restart_file_name")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: s(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_restart_file_name

      FUNCTION prokyon_set_restart(instance, do_restart) &
         RESULT(rc) BIND(C, NAME="prokyon_set_restart")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, do_restart
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_restart

      FUNCTION prokyon_set_predict_energy(instance, i) &
         RESULT(rc) BIND(C, NAME="prokyon_set_predict_energy")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, i
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_predict_energy

      FUNCTION prokyon_set_predict_stress_tensor(instance, i) &
         RESULT(rc) BIND(C, NAME="prokyon_set_predict_stress_tensor")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, i
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_predict_stress_tensor

      FUNCTION prokyon_set_energy_offset(instance, eo) &
         RESULT(rc) BIND(C, NAME="prokyon_set_energy_offset")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance
         REAL(C_DOUBLE), VALUE :: eo
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_energy_offset

      !=============================================================
      ! Atoms, periodicity, and simulation cell
      !=============================================================

      FUNCTION prokyon_set_atom_count(instance, count) &
         RESULT(rc) BIND(C, NAME="prokyon_set_atom_count")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, count
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_atom_count

      ! pplabels: C_LOC() of one null-terminated string per atom
      FUNCTION prokyon_set_atom_labels(instance, nlabels, pplabels) &
         RESULT(rc) BIND(C, NAME="prokyon_set_atom_labels")
         IMPORT :: C_INT, C_PTR
         INTEGER(C_INT), VALUE :: instance, nlabels
         TYPE(C_PTR), INTENT(IN) :: pplabels(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_atom_labels

      FUNCTION prokyon_set_periodicity(instance, px, py, pz) &
         RESULT(rc) BIND(C, NAME="prokyon_set_periodicity")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, px, py, pz
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_periodicity

      ! pidx: atom indices starting from 0
      FUNCTION prokyon_set_frozen_atoms(instance, nidx, pidx) &
         RESULT(rc) BIND(C, NAME="prokyon_set_frozen_atoms")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, nidx
         INTEGER(C_INT), INTENT(IN) :: pidx(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_frozen_atoms

      FUNCTION prokyon_set_isolated_atom_energies(instance, nval, pval) &
         RESULT(rc) BIND(C, NAME="prokyon_set_isolated_atom_energies")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, nval
         REAL(C_DOUBLE), INTENT(IN) :: pval(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_isolated_atom_energies

      FUNCTION prokyon_next_snapshot(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_next_snapshot")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_next_snapshot

      FUNCTION prokyon_preview_snapshot(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_preview_snapshot")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_preview_snapshot

      FUNCTION prokyon_load_snapshot(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_load_snapshot")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_load_snapshot

      FUNCTION prokyon_set_cell_vectors(instance, nval, pval) &
         RESULT(rc) BIND(C, NAME="prokyon_set_cell_vectors")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, nval
         REAL(C_DOUBLE), INTENT(IN) :: pval(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_cell_vectors

      FUNCTION prokyon_set_cell_ortho(instance, px, py, pz) &
         RESULT(rc) BIND(C, NAME="prokyon_set_cell_ortho")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance
         REAL(C_DOUBLE), VALUE :: px, py, pz
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_cell_ortho

      !=============================================================
      ! Positions, reference data, and predictions
      !=============================================================

      FUNCTION prokyon_set_step_number(instance, step) &
         RESULT(rc) BIND(C, NAME="prokyon_set_step_number")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, step
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_set_step_number

      FUNCTION prokyon_send_positions(instance, npos, ppos) &
         RESULT(rc) BIND(C, NAME="prokyon_send_positions")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, npos
         REAL(C_DOUBLE), INTENT(IN) :: ppos(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_send_positions

      FUNCTION prokyon_send_ref_energy(instance, ener) &
         RESULT(rc) BIND(C, NAME="prokyon_send_ref_energy")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance
         REAL(C_DOUBLE), VALUE :: ener
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_send_ref_energy

      FUNCTION prokyon_send_ref_forces(instance, nfrc, pfrc) &
         RESULT(rc) BIND(C, NAME="prokyon_send_ref_forces")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, nfrc
         REAL(C_DOUBLE), INTENT(IN) :: pfrc(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_send_ref_forces

      FUNCTION prokyon_send_ref_stress_tensor(instance, nstress, pstress) &
         RESULT(rc) BIND(C, NAME="prokyon_send_ref_stress_tensor")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, nstress
         REAL(C_DOUBLE), INTENT(IN) :: pstress(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_send_ref_stress_tensor

      FUNCTION prokyon_train_on_snapshot(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_train_on_snapshot")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_train_on_snapshot

      ! nres: 1 = yes, 0 = no; an int in C, so not LOGICAL(C_BOOL)
      FUNCTION prokyon_receive_can_predict(instance, nres) &
         RESULT(rc) BIND(C, NAME="prokyon_receive_can_predict")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT), INTENT(OUT) :: nres
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_receive_can_predict

      FUNCTION prokyon_predict(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_predict")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_predict

      FUNCTION prokyon_receive_predicted_forces(instance, nfrc, pfrc) &
         RESULT(rc) BIND(C, NAME="prokyon_receive_predicted_forces")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, nfrc
         REAL(C_DOUBLE), INTENT(OUT) :: pfrc(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_receive_predicted_forces

      FUNCTION prokyon_receive_predicted_energy(instance, penergy) &
         RESULT(rc) BIND(C, NAME="prokyon_receive_predicted_energy")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance
         REAL(C_DOUBLE), INTENT(OUT) :: penergy
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_receive_predicted_energy

      FUNCTION prokyon_receive_predicted_stress_tensor(instance, nstrs, pstrs) &
         RESULT(rc) BIND(C, NAME="prokyon_receive_predicted_stress_tensor")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, nstrs
         REAL(C_DOUBLE), INTENT(OUT) :: pstrs(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_receive_predicted_stress_tensor

      !=============================================================
      ! Model selection and initialization
      !=============================================================

      FUNCTION prokyon_model_select(instance, model) &
         RESULT(rc) BIND(C, NAME="prokyon_model_select")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: model(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_select

      FUNCTION prokyon_model_initialize(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_model_initialize")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_initialize

      !=============================================================
      ! Model parameters
      !=============================================================

      FUNCTION prokyon_model_setparameter_inline(instance, str) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_inline")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: str(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_inline

      FUNCTION prokyon_model_setparameter(instance, parmname) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter

      FUNCTION prokyon_model_setparameter_int(instance, parmname, parmval) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_int")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance, parmval
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_int

      FUNCTION prokyon_model_setparameter_real(instance, parmname, parmval) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_real")
         IMPORT :: C_INT, C_CHAR, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         REAL(C_DOUBLE), VALUE :: parmval
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_real

      FUNCTION prokyon_model_setparameter_string(instance, parmname, parmval) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_string")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*), parmval(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_string

      FUNCTION prokyon_model_setparameter_flag(instance, parmname, parmval) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_flag")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*), parmval(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_flag

      FUNCTION prokyon_model_setparameter_bool(instance, parmname, parmval) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_bool")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance, parmval
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_bool

      FUNCTION prokyon_model_setparameter_intarray(instance, parmname, nentries, parray) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_intarray")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance, nentries
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT), INTENT(IN) :: parray(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_intarray

      FUNCTION prokyon_model_setparameter_realarray(instance, parmname, nentries, parray) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_realarray")
         IMPORT :: C_INT, C_CHAR, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, nentries
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         REAL(C_DOUBLE), INTENT(IN) :: parray(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_realarray

      !=============================================================
      ! Model parameters with several values: begin, one call per value, end
      !=============================================================

      FUNCTION prokyon_model_setparameter_block_begin(instance, parmname) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_begin")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_begin

      FUNCTION prokyon_model_setparameter_block_int(instance, val) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_int")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, val
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_int

      FUNCTION prokyon_model_setparameter_block_real(instance, val) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_real")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance
         REAL(C_DOUBLE), VALUE :: val
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_real

      FUNCTION prokyon_model_setparameter_block_string(instance, pvalue) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_string")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: pvalue(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_string

      FUNCTION prokyon_model_setparameter_block_flag(instance, pvalue) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_flag")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: pvalue(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_flag

      FUNCTION prokyon_model_setparameter_block_bool(instance, val) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_bool")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, val
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_bool

      FUNCTION prokyon_model_setparameter_block_intarray(instance, nentries, parray) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_intarray")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance, nentries
         INTEGER(C_INT), INTENT(IN) :: parray(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_intarray

      FUNCTION prokyon_model_setparameter_block_realarray(instance, nentries, parray) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_realarray")
         IMPORT :: C_INT, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, nentries
         REAL(C_DOUBLE), INTENT(IN) :: parray(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_realarray

      FUNCTION prokyon_model_setparameter_block_end(instance) &
         RESULT(rc) BIND(C, NAME="prokyon_model_setparameter_block_end")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_setparameter_block_end

      !=============================================================
      ! Status queries
      ! idx starts from 0; pnbuflen / pnentries: size of the buffer in, length / count out
      !=============================================================

      FUNCTION prokyon_model_querystatus_int(instance, parmname, idx, parmval) &
         RESULT(rc) BIND(C, NAME="prokyon_model_querystatus_int")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance, idx
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT) :: parmval
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_querystatus_int

      FUNCTION prokyon_model_querystatus_real(instance, parmname, idx, parmval) &
         RESULT(rc) BIND(C, NAME="prokyon_model_querystatus_real")
         IMPORT :: C_INT, C_CHAR, C_DOUBLE
         INTEGER(C_INT), VALUE :: instance, idx
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         REAL(C_DOUBLE) :: parmval
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_querystatus_real

      FUNCTION prokyon_model_querystatus_string(instance, parmname, idx, pnbuflen, pbuf) &
         RESULT(rc) BIND(C, NAME="prokyon_model_querystatus_string")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance, idx
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT) :: pnbuflen
         CHARACTER(KIND=C_CHAR) :: pbuf(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_querystatus_string

      FUNCTION prokyon_model_querystatus_intarray(instance, parmname, idx, pnentries, pdata) &
         RESULT(rc) BIND(C, NAME="prokyon_model_querystatus_intarray")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance, idx
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT) :: pnentries
         INTEGER(C_INT) :: pdata(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_querystatus_intarray

      ! pnbuflen: the size of each string buffer, stays unchanged; pbuf: C_LOC() of one buffer per string
      FUNCTION prokyon_model_querystatus_stringarray(instance, parmname, idx, pnentries, pnbuflen, pbuf) &
         RESULT(rc) BIND(C, NAME="prokyon_model_querystatus_stringarray")
         IMPORT :: C_INT, C_CHAR, C_PTR
         INTEGER(C_INT), VALUE :: instance, idx
         CHARACTER(KIND=C_CHAR), INTENT(IN) :: parmname(*)
         INTEGER(C_INT), INTENT(INOUT) :: pnentries
         INTEGER(C_INT), INTENT(IN) :: pnbuflen(*)
         TYPE(C_PTR), INTENT(IN) :: pbuf(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_model_querystatus_stringarray

      !=============================================================
      ! Banner and buffered messages
      ! The linecount functions return the number of lines, not an error code
      ! pnbuflen: size of pbuf in, length of the line out
      !=============================================================

      FUNCTION prokyon_get_banner_linecount() &
         RESULT(nlines) BIND(C, NAME="prokyon_get_banner_linecount")
         IMPORT :: C_INT
         INTEGER(C_INT) :: nlines
      END FUNCTION prokyon_get_banner_linecount

      FUNCTION prokyon_get_banner_line(idx, pnbuflen, pbuf) &
         RESULT(rc) BIND(C, NAME="prokyon_get_banner_line")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: idx
         INTEGER(C_INT), INTENT(INOUT) :: pnbuflen
         CHARACTER(KIND=C_CHAR), INTENT(OUT) :: pbuf(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_get_banner_line

      FUNCTION prokyon_get_output_linecount_info(instance) &
         RESULT(nlines) BIND(C, NAME="prokyon_get_output_linecount_info")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: nlines
      END FUNCTION prokyon_get_output_linecount_info

      FUNCTION prokyon_get_next_output_line_info(instance, pnbuflen, pbuf) &
         RESULT(rc) BIND(C, NAME="prokyon_get_next_output_line_info")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT), INTENT(INOUT) :: pnbuflen
         CHARACTER(KIND=C_CHAR), INTENT(OUT) :: pbuf(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_get_next_output_line_info

      FUNCTION prokyon_get_output_linecount_warning(instance) &
         RESULT(nlines) BIND(C, NAME="prokyon_get_output_linecount_warning")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: nlines
      END FUNCTION prokyon_get_output_linecount_warning

      FUNCTION prokyon_get_next_output_line_warning(instance, pnbuflen, pbuf) &
         RESULT(rc) BIND(C, NAME="prokyon_get_next_output_line_warning")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT), INTENT(INOUT) :: pnbuflen
         CHARACTER(KIND=C_CHAR), INTENT(OUT) :: pbuf(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_get_next_output_line_warning

      FUNCTION prokyon_get_output_linecount_error(instance) &
         RESULT(nlines) BIND(C, NAME="prokyon_get_output_linecount_error")
         IMPORT :: C_INT
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT) :: nlines
      END FUNCTION prokyon_get_output_linecount_error

      FUNCTION prokyon_get_next_output_line_error(instance, pnbuflen, pbuf) &
         RESULT(rc) BIND(C, NAME="prokyon_get_next_output_line_error")
         IMPORT :: C_INT, C_CHAR
         INTEGER(C_INT), VALUE :: instance
         INTEGER(C_INT), INTENT(INOUT) :: pnbuflen
         CHARACTER(KIND=C_CHAR), INTENT(OUT) :: pbuf(*)
         INTEGER(C_INT) :: rc
      END FUNCTION prokyon_get_next_output_line_error

   END INTERFACE

END MODULE prokyon
