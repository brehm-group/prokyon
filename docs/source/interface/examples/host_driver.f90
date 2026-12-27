! Minimal Fortran host driver for the Prokyon C interface.
! The host_* routines stand for the host program's own code.

SUBROUTINE run_prokyon(natoms, labels, nsteps)

   USE, INTRINSIC :: ISO_C_BINDING
   USE prokyon   ! The interfaces of all Prokyon functions
   IMPLICIT NONE

   INTEGER, INTENT(IN) :: natoms, nsteps
   CHARACTER(LEN=*), INTENT(IN) :: labels(natoms)

   ! Labels as C strings: one null-terminated character array per atom
   CHARACTER(KIND=C_CHAR), TARGET :: clabels(8, natoms)
   TYPE(C_PTR) :: plabels(natoms)

   ! (3, natoms) in Fortran order is x1, y1, z1, x2, ... in memory
   REAL(C_DOUBLE) :: pos(3, natoms), frc(3, natoms), cell(9), energy, e0

   ! Every integer passed to Prokyon is INTEGER(C_INT), also with a larger default integer kind
   INTEGER(C_INT) :: inst, can_predict, n, n3, step
   INTEGER :: i, j

   n = INT(natoms, C_INT)
   n3 = 3*n

   DO i = 1, natoms
      clabels(:, i) = C_NULL_CHAR
      DO j = 1, MIN(LEN_TRIM(labels(i)), 7)
         clabels(j, i) = labels(i)(j:j)
      END DO
      plabels(i) = C_LOC(clabels(1, i))
   END DO

   ! 1. Library and instance
   CALL pk_check(prokyon_initialize(), "prokyon_initialize")
   CALL pk_check(prokyon_create_instance(inst), "prokyon_create_instance")

   ! 2. Instance settings; every string ends with C_NULL_CHAR
   CALL pk_check(prokyon_set_basename(inst, "h2o"//C_NULL_CHAR), "prokyon_set_basename")
   CALL pk_check(prokyon_set_restart(inst, 0_C_INT), "prokyon_set_restart")
   CALL pk_check(prokyon_initialize_instance(inst), "prokyon_initialize_instance")

   ! 3. System
   CALL pk_check(prokyon_set_atom_count(inst, n), "prokyon_set_atom_count")
   CALL pk_check(prokyon_set_atom_labels(inst, n, plabels), "prokyon_set_atom_labels")
   CALL pk_check(prokyon_set_periodicity(inst, 1_C_INT, 1_C_INT, 1_C_INT), "prokyon_set_periodicity")

   ! 4. Model
   CALL pk_check(prokyon_model_select(inst, "xFlare"//C_NULL_CHAR), "prokyon_model_select")
   CALL pk_check(prokyon_model_setparameter_flag(inst, "ref_trigger"//C_NULL_CHAR, "rms_local"//C_NULL_CHAR), &
                 "prokyon_model_setparameter_flag")
   CALL pk_check(prokyon_model_setparameter_real(inst, "ref_thresh"//C_NULL_CHAR, 10.0_C_DOUBLE), &
                 "prokyon_model_setparameter_real")
   CALL pk_check(prokyon_model_setparameter_int(inst, "ref_initial"//C_NULL_CHAR, 2_C_INT), &
                 "prokyon_model_setparameter_int")

   ! Subtracted from the reference energies, so the model learns small numbers (kJ/mol)
   CALL host_energy_offset(e0)
   CALL pk_check(prokyon_set_energy_offset(inst, e0), "prokyon_set_energy_offset")

   ! Required by the automatic frame cap: the model estimates its memory use from a first configuration
   CALL host_get_configuration(0_C_INT, pos, cell)
   CALL pk_check(prokyon_preview_snapshot(inst), "prokyon_preview_snapshot")
   CALL pk_check(prokyon_set_cell_vectors(inst, 9_C_INT, cell), "prokyon_set_cell_vectors")
   CALL pk_check(prokyon_send_positions(inst, n3, pos), "prokyon_send_positions")

   CALL pk_check(prokyon_model_initialize(inst), "prokyon_model_initialize")

   ! 5. Run
   DO step = 0_C_INT, INT(nsteps, C_INT) - 1_C_INT

      CALL host_get_configuration(step, pos, cell)

      CALL pk_check(prokyon_next_snapshot(inst), "prokyon_next_snapshot")
      CALL pk_check(prokyon_set_cell_vectors(inst, 9_C_INT, cell), "prokyon_set_cell_vectors")
      CALL pk_check(prokyon_send_positions(inst, n3, pos), "prokyon_send_positions")
      CALL pk_check(prokyon_set_step_number(inst, step), "prokyon_set_step_number")
      CALL pk_check(prokyon_load_snapshot(inst), "prokyon_load_snapshot")

      CALL pk_check(prokyon_receive_can_predict(inst, can_predict), "prokyon_receive_can_predict")

      IF (can_predict /= 0) THEN
         ! ML step
         CALL pk_check(prokyon_predict(inst), "prokyon_predict")
         CALL pk_check(prokyon_receive_predicted_forces(inst, n3, frc), "prokyon_receive_predicted_forces")
         CALL pk_check(prokyon_receive_predicted_energy(inst, energy), "prokyon_receive_predicted_energy")
      ELSE
         ! Reference step: forces in kJ/mol/Angstrom, energy in kJ/mol
         CALL host_reference_calculation(step, frc, energy)
         CALL pk_check(prokyon_send_ref_forces(inst, n3, frc), "prokyon_send_ref_forces")
         CALL pk_check(prokyon_send_ref_energy(inst, energy), "prokyon_send_ref_energy")
         CALL pk_check(prokyon_train_on_snapshot(inst), "prokyon_train_on_snapshot")
      END IF

      CALL host_use_forces(step, frc, energy, can_predict)

   END DO

   ! 6. Teardown
   CALL pk_check(prokyon_destroy_instance(inst), "prokyon_destroy_instance")
   CALL pk_check(prokyon_finalize(), "prokyon_finalize")

CONTAINS

   ! Stops the program if a Prokyon call failed
   SUBROUTINE pk_check(ret, name)
      INTEGER(C_INT), INTENT(IN) :: ret
      CHARACTER(LEN=*), INTENT(IN) :: name
      IF (ret /= 0) THEN
         WRITE (*, '(A, A, I0)') name, " failed with code ", ret
         STOP 1
      END IF
   END SUBROUTINE pk_check

END SUBROUTINE run_prokyon
