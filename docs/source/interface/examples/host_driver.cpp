// Minimal host driver for the Prokyon C interface.
// The host_* functions stand for the host program's own code.

#include <cstdio>
#include <vector>

#include "pk_interface.h"


// Provided by the host program
int         host_atom_count();
const char *host_atom_label( int i );
double      host_energy_offset();  // kJ/mol, close to the system's total energy
void        host_get_configuration( int step, double *pos, double *cell );  // Angstrom
void        host_reference_calculation( int step, double *frc, double *energy );  // kJ/mol/Angstrom, kJ/mol
void        host_use_forces( int step, const double *frc, double energy, bool predicted );


#define PK_CHECK( call )                                                   \
	do {                                                                   \
		const int ret_ = (call);                                           \
		if (ret_ != 0) {                                                   \
			fprintf( stderr, "%s failed with code %d.\n", #call, ret_ );   \
			return 1;                                                      \
		}                                                                  \
	} while (0)


int run_prokyon( int nsteps ) {

	const int natoms = host_atom_count();

	std::vector<const char*> labels( natoms );
	for (int i = 0; i < natoms; i++)
		labels[ i ] = host_atom_label( i );

	std::vector<double> pos( 3*natoms ), frc( 3*natoms );
	double cell[ 9 ], energy;
	int inst, can_predict;


	// 1. Library and instance
	PK_CHECK( prokyon_initialize() );
	PK_CHECK( prokyon_create_instance( &inst ) );

	// 2. Instance settings
	PK_CHECK( prokyon_set_basename( inst, "h2o" ) );
	PK_CHECK( prokyon_set_restart( inst, 0 ) );
	PK_CHECK( prokyon_initialize_instance( inst ) );

	// 3. System
	PK_CHECK( prokyon_set_atom_count( inst, natoms ) );
	PK_CHECK( prokyon_set_atom_labels( inst, natoms, labels.data() ) );
	PK_CHECK( prokyon_set_periodicity( inst, 1, 1, 1 ) );

	// 4. Model
	PK_CHECK( prokyon_model_select( inst, "xFlare" ) );
	PK_CHECK( prokyon_model_setparameter_flag( inst, "ref_trigger", "rms_local" ) );
	PK_CHECK( prokyon_model_setparameter_real( inst, "ref_thresh", 10.0 ) );
	PK_CHECK( prokyon_model_setparameter_int( inst, "ref_initial", 2 ) );

	// Subtracted from the reference energies, so the model learns small numbers
	PK_CHECK( prokyon_set_energy_offset( inst, host_energy_offset() ) );

	// Required by the automatic frame cap: the model estimates its memory use from a first configuration
	host_get_configuration( 0, pos.data(), cell );
	PK_CHECK( prokyon_preview_snapshot( inst ) );
	PK_CHECK( prokyon_set_cell_vectors( inst, 9, cell ) );
	PK_CHECK( prokyon_send_positions( inst, 3*natoms, pos.data() ) );

	PK_CHECK( prokyon_model_initialize( inst ) );


	// 5. Run
	for (int step = 0; step < nsteps; step++) {

		host_get_configuration( step, pos.data(), cell );

		PK_CHECK( prokyon_next_snapshot( inst ) );
		PK_CHECK( prokyon_set_cell_vectors( inst, 9, cell ) );
		PK_CHECK( prokyon_send_positions( inst, 3*natoms, pos.data() ) );
		PK_CHECK( prokyon_set_step_number( inst, step ) );
		PK_CHECK( prokyon_load_snapshot( inst ) );

		PK_CHECK( prokyon_receive_can_predict( inst, &can_predict ) );

		if (can_predict) {

			// ML step
			PK_CHECK( prokyon_predict( inst ) );
			PK_CHECK( prokyon_receive_predicted_forces( inst, 3*natoms, frc.data() ) );
			PK_CHECK( prokyon_receive_predicted_energy( inst, &energy ) );

		} else {

			// Reference step
			host_reference_calculation( step, frc.data(), &energy );

			PK_CHECK( prokyon_send_ref_forces( inst, 3*natoms, frc.data() ) );
			PK_CHECK( prokyon_send_ref_energy( inst, energy ) );
			PK_CHECK( prokyon_train_on_snapshot( inst ) );
		}

		host_use_forces( step, frc.data(), energy, can_predict != 0 );
	}


	// 6. Teardown
	PK_CHECK( prokyon_destroy_instance( inst ) );
	PK_CHECK( prokyon_finalize() );

	return 0;
}
