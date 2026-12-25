/*########################################################################
######       ______               _                                 ######
######       | ___ \             | |                                ######
######       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ######
######       |  __/ | '__| / _ \ | |/ /| | | | / _ \ | '_ \         ######
######       | |    | |   | (_) ||   < | |_| || (_) || | | |        ######
######       |_|    |_|    \___/ |_|\_\ \__, | \___/ |_| |_|        ######
######                                   __/ |                      ######
######    On-the-fly Machine Learning   |___/                       ######
######        Force Field Library                                   ######
######                                                              ######
######    https://prokyon-lib.org/                                  ######
######                                                              ######
######    (c) Omid Shayestehpour, Hossam Elgabarty,                 ######
######        Robert Schade, Christian Dressler, Martin Brehm       ######
######        2024 - 2026                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software under MIT license                           ######
######                                                              ######
########################################################################*/


//>>>HEADER


// This file must always be the first include
#include "../pk_config.h"


const char *GetRevisionInfo_pk_interface( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_interface() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_interface.h"

#include "../core/pk_tools.h"
#include "../core/pk_misc.h"
#include "../core/pk_instance.h"
#include "../core/pk_system.h"
#include "../core/pk_model.h"

#include <stdio.h>



// The C Interface


// Prints all interface function calls together with all sent/received data in the log file
#define PK_DEBUG_INTERFACE



/*

Here is my proposed protocol for communication between CP2K and Prokyon:

(*) All interface functions return "int". They return 0 on success, or otherwise on error.
    Actual "values" are never communicated via function return value, this is reserved
    for error checking.

(*) When CP2K detects the presence of an input section requiring Prokyon,
    it should call "prokyon_initialize()" once (only once!) in the beginning.

(*) At the very end, when CP2K is leaving, it should call "prokyon_finalize()"
    once if "prokyon_initialize()" had been called before.

(*) Directly after this, it should call "prokyon_create_instance()" to create a new instance
    and store the returned instance id - it will be needed in every call from now on. After creating
    the instance, it should call "prokyon_set_host_is_cp2k()" to let Prokyon know that it is CP2K.
    All settings (host, thread count, print level, colors, base/log/input/restart file names)
    go between "prokyon_create_instance()" and "prokyon_initialize_instance()".

(*) At the very end, before calling "prokyon_finalize()", each created instance should be released
    via calling "prokyon_destroy_instance()".

(*) Before using Prokyon for the first time, CP2K should first communicate the
    total atom count via calling "prokyon_set_atom_count()", and then the atom labels
    via calling "prokyon_set_atom_labels()"

(*) All interface functions which work on arrays (both directions: both sending and receiving)
    take the array base pointer as first argument, and the entry count as
    second argument. This is even the case when the expected entry count is already
    known. It is a safeguard to avoid reading/writing from/to uninitialized memory.

(*) After the atoms have been communicated, CP2K should tell Prokyon which directions
    are periodic by calling "prokyon_set_periodicity()" with three integer arguments
    (1=periodic, 0=non-periodic) for X, Y, and Z direction. In case of periodic systems,
    a call to "prokyon_set_cell_vectors()" should follow. For now, we only implement
    fully periodic systems, where we can send all nine cell vector components to this method.

(*) In each time step, CP2K calls "prokyon_send_positions()" to tell Prokyon the current positions.

(*) Then, CP2K calls "prokyon_receive_can_predict()" to query if Prokyon can reliably predict
    this frame (1=yes, 0=no).

(*) If no, CP2K does the QM calculation and sends the reference forces and energy to Prokyon
    via calling "prokyon_send_ref_forces()" and "prokyon_send_ref_energy()".

(*) If yes, CP2K calls "prokyon_predict()", and subsequently receives the predicted forces
    and energy via calling "prokyon_receive_predicted_forces()" and "prokyon_receive_predicted_energy()".

*/





#define PK_INTERFACE_CHECK_INIT( FNAME )                                             \
		if (gpk_iPKInitialized < 2) {                                                \
			pkprintf_err( "\n%s: Error: Prokyon is not initialized.\n", FNAME );     \
			pkprintf_err( "You need to call \"prokyon_initialize()\" first.\n\n" );  \
			return PK_ERR_INVALID_CALL;                                              \
		}



#define PK_INTERFACE_CHECK_INIT_EARLY( FNAME )                                       \
		if (gpk_iPKInitialized < 1) {                                                \
			pkprintf_err( "\n%s: Error: Prokyon is not initialized.\n", FNAME );     \
			pkprintf_err( "You need to call \"prokyon_initialize()\" first.\n\n" );  \
			return PK_ERR_INVALID_CALL;                                              \
		}



#define PK_INTERFACE_CHECK_INSTANCE( FNAME, INSTID )                                                        \
		if (gpk_iPKInitialized < 2) {                                                                       \
			pkprintf_err( "\n%s: Error: Prokyon is not initialized.\n", FNAME );                            \
			pkprintf_err( "You need to call \"prokyon_initialize()\" first.\n\n" );                         \
			return PK_ERR_INVALID_CALL;                                                                     \
		}                                                                                                   \
		if ((INSTID < 1) || (INSTID > (int)gpk_oaPKInstances.size())) {                                     \
			pkprintf_err( "\n%s: Error: Invalid instance ID: %d.\n\n", FNAME, INSTID );                     \
			return PK_ERR_INVALID_PARAMETER;                                                                \
		}                                                                                                   \
		if (gpk_oaPKInstances[ INSTID-1 ] == NULL) {                                                        \
			pkprintf_err( "\n%s: Error: Instance with ID %d is already released.\n\n", FNAME, INSTID );     \
			return PK_ERR_INVALID_CALL;                                                                     \
		}                                                                                                   \
		if (!gpk_oaPKInstances[ INSTID-1 ]->IsInitialized()) {                                              \
			pkprintf_err( "\n%s: Error: Instance with ID %d is not initialized.\n\n", FNAME, INSTID );      \
			return PK_ERR_INVALID_CALL;                                                                     \
		}



#define PK_INTERFACE_GET_INSTANCE( FNAME, INSTID, PINST )                                                   \
		if (gpk_iPKInitialized < 2) {                                                                       \
			pkprintf_err( "\n%s: Error: Prokyon is not initialized.\n", FNAME );                            \
			pkprintf_err( "You need to call \"prokyon_initialize()\" first.\n\n" );                         \
			return PK_ERR_INVALID_CALL;                                                                     \
		}                                                                                                   \
		if ((INSTID < 1) || (INSTID > (int)gpk_oaPKInstances.size())) {                                     \
			pkprintf_err( "\n%s: Error: Invalid instance ID: %d.\n\n", FNAME, INSTID );                     \
			return PK_ERR_INVALID_PARAMETER;                                                                \
		}                                                                                                   \
		if (gpk_oaPKInstances[ INSTID-1 ] == NULL) {                                                        \
			pkprintf_err( "\n%s: Error: Instance with ID %d is already released.\n\n", FNAME, INSTID );     \
			return PK_ERR_INVALID_CALL;                                                                     \
		}                                                                                                   \
		if (!gpk_oaPKInstances[ INSTID-1 ]->IsInitialized()) {                                              \
			pkprintf_err( "\n%s: Error: Instance with ID %d is not initialized.\n\n", FNAME, INSTID );      \
			return PK_ERR_INVALID_CALL;                                                                     \
		}                                                                                                   \
        PINST = gpk_oaPKInstances[ INSTID-1 ];



#define PK_INTERFACE_GET_INSTANCE_NOINIT( FNAME, INSTID, PINST )                                            \
		if (gpk_iPKInitialized < 1) {                                                                       \
			pkprintf_err( "\n%s: Error: Prokyon is not initialized.\n", FNAME );                            \
			pkprintf_err( "You need to call \"prokyon_initialize()\" first.\n\n" );                         \
			return PK_ERR_INVALID_CALL;                                                                     \
		}                                                                                                   \
		if ((INSTID < 1) || (INSTID > (int)gpk_oaPKInstances.size())) {                                     \
			pkprintf_err( "\n%s: Error: Invalid instance ID: %d.\n\n", FNAME, INSTID );                     \
			return PK_ERR_INVALID_PARAMETER;                                                                \
		}                                                                                                   \
		if (gpk_oaPKInstances[ INSTID-1 ] == NULL) {                                                        \
			pkprintf_err( "\n%s: Error: Instance with ID %d is already released.\n\n", FNAME, INSTID );     \
			return PK_ERR_INVALID_CALL;                                                                     \
		}                                                                                                   \
        PINST = gpk_oaPKInstances[ INSTID-1 ];



// After PK_INTERFACE_GET_INSTANCE(), in every function that calls PINST->Model()
#define PK_INTERFACE_CHECK_MODEL( FNAME, PINST )                                                            \
		if (PINST->Model() == NULL) {                                                                       \
			pkprintf_err( "\n%s: Error: No model was selected.\n", FNAME );                                 \
			pkprintf_err( "You need to call \"prokyon_model_select()\" first.\n\n" );                       \
			return PK_ERR_INVALID_CALL;                                                                     \
		}





extern "C" int prokyon_initialize() {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_initialize() >>>\n" );
	#endif

	// No Prokyon instance exists here yet.
	// So no log file / output settings are available here.

	if (gpk_iPKInitialized != 0) {
		pkprintf_err( "\nprokyon_initialize(): Error: Prokyon is already initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	const int ret = InitializeProkyon_Early();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_initialize(): Error: Could not initialize the Prokyon library (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_initialize() <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_finalize() {

	PK_INTERFACE_CHECK_INIT( "prokyon_finalize()" );

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_finalize() <<<\n" );
	#endif

	const int ret = FinalizeProkyon();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_finalize(): Error: Could not finalize the Prokyon library (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_finalize <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_create_instance( int *pinstance ) {

	// Level 2 is only reached inside the first instance's initialization
	PK_INTERFACE_CHECK_INIT_EARLY( "prokyon_create_instance()" );

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_create_instance() >>>\n" );
	#endif

	if (pinstance == NULL) {
		pkprintf_err( "\nprokyon_create_instance(): Error: pinstance == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	const int ret = CreateProkyonInstance( &pi );

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_create_instance(): Error: Could not create Prokyon instance (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	*pinstance = pi->m_iInstanceID;

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "    Return value: %d\n", *pinstance );
		pkprintf_onlylog( "<<< prokyon_create_instance <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_initialize_instance( const int instance ) {

	PK_INTERFACE_CHECK_INIT_EARLY( "prokyon_initialize_instance()" );

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_initialize_instance( %d ) <<<\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_initialize_instance()", instance, pi );

	pi->HostToProkyon();

	const bool first = (gpk_oaPKInstances.size() == 1);

	const int ret = pi->InitializeInstance( first );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_initialize_instance(): Error: Could not initialize Prokyon instance (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_initialize_instance <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_destroy_instance( const int instance ) {

	PK_INTERFACE_CHECK_INIT( "prokyon_destroy_instance()" );

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_destroy_instance( %d ) <<<\n", instance );
	#endif

	PK_INTERFACE_CHECK_INSTANCE( "prokyon_destroy_instance()", instance );

	const int ret = DestroyProkyonInstance( instance );

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_destroy_instance(): Error: Could not destroy Prokyon instance (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_destroy_instance <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_max_threads( const int instance, const int i ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_max_threads( %d, %d ) <<<\n", instance, i );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_max_threads()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetMaxThreadCount( i );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_max_threads(): Error: Could not set max thread count (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_max_memory( const int instance, const double gib ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_max_memory( %d, %f ) <<<\n", instance, gib );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_max_memory()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetMaxMemory( gib );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_max_memory(): Error: Could not set max memory (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_printlevel( const int instance, const int i ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_printlevel( %d, %d ) <<<\n", instance, i );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_printlevel()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetPrintLevel( i );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_printlevel(): Error: Could not set print level (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_console_color( const int instance, const int i ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_console_color( %d, %d ) <<<\n", instance, i );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_console_color()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetUseConsoleColor( (i != 0) );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_console_color(): Error: Could not set console color (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_basename( const int instance, const char *s ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_basename( %d, \"%s\" ) <<<\n", instance, s );
	#endif

	if (s == NULL) {
		pkprintf_err( "\nprokyon_set_basename(): Error: s == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_basename()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetBaseName( s );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_basename(): Error: Could not set base name (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_logfile_name( const int instance, const char *s ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_logfile_name( %d, \"%s\" ) <<<\n", instance, s );
	#endif

	if (s == NULL) {
		pkprintf_err( "\nprokyon_set_logfile_name(): Error: s == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_logfile_name()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetLogFileName( s );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_logfile_name(): Error: Could not set log file name (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_input_file_name( const int instance, const char *s ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_input_file_name( %d, \"%s\" ) <<<\n", instance, s );
	#endif

	if (s == NULL) {
		pkprintf_err( "\nprokyon_set_input_file_name(): Error: s == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_input_file_name()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetInputFileName( s );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_input_file_name(): Error: Could not set input file name (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_restart_file_name( const int instance, const char *s ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_restart_file_name( %d, \"%s\" ) <<<\n", instance, s );
	#endif

	if (s == NULL) {
		pkprintf_err( "\nprokyon_set_restart_file_name(): Error: s == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_restart_file_name()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetRestartFileName( s );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_restart_file_name(): Error: Could not set restart file name (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_restart( const int instance, const int i ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_restart( %d, %d ) <<<\n", instance, i );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_restart()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetRestart( i );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_restart(): Error: Could not set restart status (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_host_is_cp2k( const int instance ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_host_is_cp2k( %d ) <<<\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE_NOINIT( "prokyon_set_host_is_cp2k()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetHostSoftware( PK_HOST_CP2K );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_host_is_cp2k(): Error: Could not set host (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




extern "C" int prokyon_set_predict_energy( const int instance, const int i ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_predict_energy( %d, %d ) >>>\n", instance, i );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_predict_energy()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetPredictEnergy( i != 0 );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_predict_energy(): Error: Could not set energy prediction (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_predict_energy <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_predict_stress_tensor( const int instance, const int i ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_predict_stress_tensor( %d, %d ) >>>\n", instance, i );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_predict_stress_tensor()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetPredictStressTensor( i != 0 );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_predict_stress_tensor(): Error: Could not set stress tensor prediction (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_predict_stress_tensor <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_energy_offset( const int instance, const double e0 ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_energy_offset( %d, %f ) >>>\n", instance, e0 );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_energy_offset()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetEnergyOffset( e0 );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_energy_offset(): Error: Could not set energy offset (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_energy_offset <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_atom_count( const int instance, const int count ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_atom_count( %d, %d ) >>>\n", instance, count );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_atom_count()", instance, pi );

	pi->HostToProkyon();

	CPKSystem *sys = pi->GetSystem();

	sys->SetAtomCount( count );

	pi->ProkyonToHost();

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_atom_count <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_atom_labels( const int instance, const int nlabels, const char **pplabels ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_atom_labels( %d, %d, %p ) >>>\n", instance, nlabels, (void*)pplabels );
		for (int z=0;z<nlabels;z++)
			pkprintf_onlylog( "   %6d.) \"%s\"\n", z+1, pplabels[ z ] );
	#endif

	if (pplabels == NULL) {
		pkprintf_err( "\nprokyon_set_atom_labels(): Error: pplabels == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_atom_labels()", instance, pi );

	CPKSystem *sys = pi->GetSystem();

	if (sys->GetAtomCount() == 0) {
		pi->pkiprintf_err( "\nprokyon_set_atom_labels(): Error: Atom count needs to be set before.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (nlabels != sys->GetAtomCount()) {
		pi->pkiprintf_err( "\nprokyon_set_atom_labels(): Error: Label count mismatch: %d != %d.\n\n",
			nlabels, sys->GetAtomCount() );
		return PK_ERR_INVALID_PARAMETER;
	}

	std::vector<std::string> tsa;

	tsa.resize( sys->GetAtomCount() );

	for (int z=0;z<sys->GetAtomCount();z++)
		tsa[ z ] = pplabels[ z ];

	pi->HostToProkyon();

	sys->SetAtomLabels( tsa );
	sys->BuildAtomTypes();

	pi->ProkyonToHost();

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_atom_labels <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_periodicity( const int instance, const int px, const int py, const int pz ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_periodicity( %d, %d, %d, %d ) >>>\n", instance, px, py, pz );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_periodicity()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetPeriodicity( px, py, pz );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_periodicity(): Error: Could not set periodicity (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_periodicity <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_next_snapshot( const int instance ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_next_snapshot( %d ) >>>\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_next_snapshot()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->NextSnapshot();

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_next_snapshot(): Error: Could not initialize next snapshot (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_next_snapshot <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_preview_snapshot( const int instance ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_preview_snapshot( %d ) >>>\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_preview_snapshot()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->PreviewSnapshot();

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_preview_snapshot(): Error: Could not initialize preview snapshot (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_preview_snapshot <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_cell_vectors( const int instance, const int nval, const double *pval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_cell_vectors( %d, %d, %p ) >>>\n", instance, nval, (void*)pval );
		for (int z=0;z<nval;z++)
			pkprintf_onlylog( "   %2d.)  %12.9f\n", z+1, pval[ z ] );
	#endif

	if (pval == NULL) {
		pkprintf_err( "\nprokyon_set_cell_vectors(): Error: pval == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (nval != 9) {
		pkprintf_err( "\nprokyon_set_cell_vectors(): Error: nval != 9.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_cell_vectors()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetCellVectors(
		CPKVector3( pval[ 0 ], pval[ 1 ], pval[ 2 ] ),
		CPKVector3( pval[ 3 ], pval[ 4 ], pval[ 5 ] ),
		CPKVector3( pval[ 6 ], pval[ 7 ], pval[ 8 ] )
	);

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_cell_vectors(): Error: Could not set cell vectors (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_cell_vectors <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_cell_ortho( const int instance, const double px, const double py, const double pz ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_cell_ortho( %d, %.16E, %.16E, %.16E ) >>>\n", instance, px, py, pz );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_cell_ortho()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetCellOrtho( px, py, pz );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_cell_ortho(): Error: Could not set cell vectors (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_cell_ortho <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_send_positions( const int instance, const int npos, const double *ppos ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_send_positions( %d, %d, %p ) >>>\n", instance, npos, (void*)ppos );
		for (int z=0;z<npos/3;z++)
			pkprintf_onlylog( "   %6d.)  %12.9f  %12.9f  %12.9f\n", z+1, ppos[ z*3 ], ppos[ z*3+1 ], ppos[ z*3+2 ] );
	#endif

	if (ppos == NULL) {
		pkprintf_err( "\nprokyon_send_positions(): Error: ppos == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_send_positions()", instance, pi );

	if (npos != pi->GetSystem()->GetAtomCount()*3) {
		pi->pkiprintf_err( "\nprokyon_send_positions(): Error: Array size mismatch: %d != %d.\n\n",
			npos, pi->GetSystem()->GetAtomCount()*3 );
		return PK_ERR_INVALID_PARAMETER;
	}

	std::vector<CPKVector3> tv( npos/3 );

	for (int z=0;z<npos/3;z++)
		tv[ z ] = CPKVector3( ppos[ z*3 ], ppos[ z*3+1], ppos[ z*3+2 ] );

	pi->HostToProkyon();

	const int ret = pi->SetPositions( tv );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_send_positions(): Error: Could not set positions (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_send_positions <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_step_number( const int instance, const int nstep ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_step_number( %d, %d ) >>>\n", instance, nstep );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_step_number()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetHostStepNumber( nstep );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_step_number(): Error: Could not set step number (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_step_number <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_frozen_atoms( const int instance, const int nidx, const int *pidx ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_frozen_atoms( %d, %d, %p ) >>>\n", instance, nidx, (void*)pidx );
		if (pidx != NULL)
			for (int z=0;z<nidx;z++)
				pkprintf_onlylog( "   %6d.)  %6d\n", z+1, pidx[ z ] );
	#endif

	if (nidx < 0) {
		pkprintf_err( "\nprokyon_set_frozen_atoms(): Error: Invalid index count %d.\n\n", nidx );
		return PK_ERR_INVALID_PARAMETER;
	}

	// nidx = 0 means no frozen atoms, pidx is not read then
	if ((pidx == NULL) && (nidx > 0)) {
		pkprintf_err( "\nprokyon_set_frozen_atoms(): Error: pidx == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_frozen_atoms()", instance, pi );

	std::vector<int> tia( nidx );

	for (int z=0;z<nidx;z++)
		tia[ z ] = pidx[ z ];

	pi->HostToProkyon();

	const int ret = pi->SetFrozenAtoms( tia );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_frozen_atoms(): Error: Could not set frozen atoms (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_frozen_atoms <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_set_isolated_atom_energies( const int instance, const int nval, const double *pval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_set_isolated_atom_energies( %d, %d, %p ) >>>\n", instance, nval, (void*)pval );
		if (pval != NULL)
			for (int z=0;z<nval;z++)
				pkprintf_onlylog( "   %6d.)  %.6f\n", z+1, pval[ z ] );
	#endif

	if (pval == NULL) {
		pkprintf_err( "\nprokyon_set_isolated_atom_energies(): Error: pval == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (nval < 1) {
		pkprintf_err( "\nprokyon_set_isolated_atom_energies(): Error: Invalid value count %d.\n\n", nval );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_set_isolated_atom_energies()", instance, pi );

	std::vector<double> tfa( nval );

	for (int z=0;z<nval;z++)
		tfa[ z ] = pval[ z ];

	pi->HostToProkyon();

	const int ret = pi->SetIsolatedAtomEnergies( tfa );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_set_isolated_atom_energies(): Error: Could not set isolated-atom energies (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_set_isolated_atom_energies <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_send_ref_energy( const int instance, const double ener ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_send_ref_energy( %d, %.12f ) <<<\n", instance, ener );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_send_ref_energy()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SetReferenceEnergy( ener );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_send_ref_energy(): Error: Could not set reference energy (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_send_ref_energy <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_send_ref_forces( const int instance, const int nfrc, const double *pfrc ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_send_ref_forces( %d, %d, %p ) >>>\n", instance, nfrc, (void*)pfrc );
		for (int z=0;z<nfrc/3;z++)
			pkprintf_onlylog( "   %6d.)  %12.9f  %12.9f  %12.9f\n", z+1, pfrc[ z*3 ], pfrc[ z*3+1 ], pfrc[ z*3+2 ] );
	#endif

	if (pfrc == NULL) {
		pkprintf_err( "\nprokyon_send_ref_forces(): Error: pfrc == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_send_ref_forces()", instance, pi );

	if (nfrc != pi->GetSystem()->GetAtomCount()*3) {
		pi->pkiprintf_err( "\nprokyon_send_ref_forces(): Error: Array size mismatch: %d != %d.\n\n",
			nfrc, pi->GetSystem()->GetAtomCount()*3 );
		return PK_ERR_INVALID_PARAMETER;
	}

	std::vector<CPKVector3> tv( nfrc/3 );

	for (int z=0;z<nfrc/3;z++)
		tv[ z ] = CPKVector3( pfrc[ z*3 ], pfrc[ z*3+1], pfrc[ z*3+2 ] );

	pi->HostToProkyon();

	const int ret = pi->SetReferenceForces( tv );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_send_ref_forces(): Error: Could not set reference forces (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_send_ref_forces <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_send_ref_stress_tensor( const int instance, const int nstress, const double *pstress ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_send_ref_stress_tensor( %d, %d, %p ) >>>\n", instance, nstress, (void*)pstress );
		for (int z=0;z<nstress;z++)
			pkprintf_onlylog( "   %6d.)  %12.9f\n", z+1, pstress[ z ] );
	#endif

	if (pstress == NULL) {
		pkprintf_err( "\nprokyon_send_ref_stress_tensor(): Error: pstress == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_send_ref_stress_tensor()", instance, pi );

	if (nstress != 9) {
		pi->pkiprintf_err( "\nprokyon_send_ref_stress_tensor(): Error: Array size mismatch: %d != 9.\n\n",
			nstress );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKMatrix3 tm;

	tm( 0, 0 ) = pstress[ 0 ];
	tm( 0, 1 ) = pstress[ 1 ];
	tm( 0, 2 ) = pstress[ 2 ];
	tm( 1, 0 ) = pstress[ 3 ];
	tm( 1, 1 ) = pstress[ 4 ];
	tm( 1, 2 ) = pstress[ 5 ];
	tm( 2, 0 ) = pstress[ 6 ];
	tm( 2, 1 ) = pstress[ 7 ];
	tm( 2, 2 ) = pstress[ 8 ];

	pi->HostToProkyon();

	const int ret = pi->SetReferenceStressTensor( tm );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_send_ref_stress_tensor(): Error: Could not set reference stress tensor (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_send_ref_stress_tensor <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_receive_can_predict( const int instance, int *nres ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_receive_can_predict( %d ) >>>\n", instance );
	#endif

	if (nres == NULL) {
		pkprintf_err( "\nprokyon_receive_can_predict(): Error: nres == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_receive_can_predict()", instance, pi );

	pi->HostToProkyon();

	int ti;

	const int ret = pi->ReceiveCanPredict( ti );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_receive_can_predict(): Error: Could not query prediction status (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	*nres = ti;

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "    Return value: %d\n", *nres );
		pkprintf_onlylog( "<<< prokyon_receive_can_predict <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_predict( const int instance ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_predict( %d ) >>>\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_predict()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->Predict();

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_predict(): Error: Could not perform prediction (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_predict <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_load_snapshot( const int instance ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_load_snapshot( %d ) >>>\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_load_snapshot()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->LoadSnapshot();

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_load_snapshot(): Error: Could not load snapshot (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_load_snapshot <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_train_on_snapshot( const int instance ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_train_on_snapshot( %d ) >>>\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_train_on_snapshot()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->TrainOnSnapshot();

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_train_on_snapshot(): Error: Could not train on snapshot (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_train_on_snapshot <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_receive_predicted_forces( const int instance, const int nfrc, double *pfrc ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_receive_predicted_forces( %d, %d, %p ) >>>\n", instance, nfrc, (void*)pfrc );
	#endif

	if (pfrc == NULL) {
		pkprintf_err( "\nprokyon_receive_predicted_forces(): Error: pfrc == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_receive_predicted_forces()", instance, pi );

	if (nfrc != pi->GetSystem()->GetAtomCount()*3) {
		pi->pkiprintf_err( "\nprokyon_receive_predicted_forces(): Error: Force buffer size mismatch: %d != %d.\n\n",
			nfrc, pi->GetSystem()->GetAtomCount()*3 );
		return PK_ERR_INVALID_PARAMETER;
	}

	std::vector<CPKVector3> tva;

	pi->HostToProkyon();

	const int ret = pi->ReceivePredictedForces( tva );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_receive_predicted_forces(): Error: Could not receive predicted forces (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	for (int z=0;z<nfrc/3;z++) {
		pfrc[ z*3   ] = tva[ z ][ 0 ];
		pfrc[ z*3+1 ] = tva[ z ][ 1 ];
		pfrc[ z*3+2 ] = tva[ z ][ 2 ];
	}

	#ifdef PK_DEBUG_INTERFACE
		for (int z=0;z<nfrc/3;z++)
			pkprintf_onlylog( "   %6d.)  %12.9f  %12.9f  %12.9f\n", z+1, pfrc[ z*3 ], pfrc[ z*3+1 ], pfrc[ z*3+2 ] );
		pkprintf_onlylog( "<<< prokyon_receive_predicted_forces <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_receive_predicted_stress_tensor( const int instance, const int nstress, double *pstress ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_receive_predicted_stress_tensor( %d, %d, %p ) >>>\n", instance, nstress, (void*)pstress );
	#endif

	if (pstress == NULL) {
		pkprintf_err( "\nprokyon_receive_predicted_stress_tensor(): Error: pstress == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_receive_predicted_stress_tensor()", instance, pi );

	if (nstress != 9) {
		pi->pkiprintf_err( "\nprokyon_receive_predicted_stress_tensor(): Error: Stress tensor buffer size mismatch: %d != 9.\n\n",
			nstress  );
		return PK_ERR_INVALID_PARAMETER;
	}

	pi->HostToProkyon();

	CPKMatrix3 tm;

	const int ret = pi->ReceivePredictedStressTensor( tm );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_receive_predicted_stress_tensor(): Error: Could not receive predicted stress tensor (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	pstress[ 0 ] = tm( 0, 0 );
	pstress[ 1 ] = tm( 0, 1 );
	pstress[ 2 ] = tm( 0, 2 );
	pstress[ 3 ] = tm( 1, 0 );
	pstress[ 4 ] = tm( 1, 1 );
	pstress[ 5 ] = tm( 1, 2 );
	pstress[ 6 ] = tm( 2, 0 );
	pstress[ 7 ] = tm( 2, 1 );
	pstress[ 8 ] = tm( 2, 2 );

	#ifdef PK_DEBUG_INTERFACE
		for (int z=0;z<nstress;z++)
			pkprintf_onlylog( "   %6d.)  %12.9f\n", z+1, pstress[ z ] );
		pkprintf_onlylog( "<<< prokyon_receive_predicted_stress_tensor <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_receive_predicted_energy( const int instance, double *penergy ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_receive_predicted_energy( %d ) >>>\n", instance );
	#endif

	if (penergy == NULL) {
		pkprintf_err( "\nprokyon_receive_predicted_energy(): Error: penergy == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_receive_predicted_energy()", instance, pi );

	pi->HostToProkyon();

	double tf;

	const int ret = pi->ReceivePredictedEnergy( tf );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_receive_predicted_energy(): Error: Could not receive predicted energy (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	*penergy = tf;

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "    Return value: %.12f\n", *penergy );
		pkprintf_onlylog( "<<< prokyon_receive_predicted_energy <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_select( const int instance, const char *model ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_select( %d, \"%s\" ) >>>\n", instance, model );
	#endif

	if (model == NULL) {
		pkprintf_err( "\nprokyon_model_select(): Error: model == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_select()", instance, pi );

	pi->HostToProkyon();

	const int ret = pi->SelectModel( model );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_select(): Error: Could not select model (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_select <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_inline( const int instance, const char *str ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_inline( %d, \"%s\" ) >>>\n", instance, str );
	#endif

	if (str == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_inline(): Error: str == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_inline()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_inline()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Inline( str );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_inline(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_inline <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter( const int instance, const char *parmname ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter( %d, \"%s\" ) >>>\n", instance, parmname );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter( parmname );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_int( const int instance, const char *parmname, const int parmval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_int( %d, \"%s\", %d ) >>>\n", instance, parmname, parmval );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_int(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_int()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_int()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Int( parmname, parmval );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_int(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_int <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_real( const int instance, const char *parmname, const double parmval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_real( %d, \"%s\", %.16E ) >>>\n", instance, parmname, parmval );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_real(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_real()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_real()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Real( parmname, parmval );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_real(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_real <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_string( const int instance, const char *parmname, const char *parmval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_string( %d, \"%s\", \"%s\" ) >>>\n", instance, parmname, parmval );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_string(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (parmval == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_string(): Error: parmval == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_string()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_string()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_String( parmname, parmval );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_string(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_string <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_flag( const int instance, const char *parmname, const char *parmval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_flag( %d, \"%s\", \"%s\" ) >>>\n", instance, parmname, parmval );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_flag(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (parmval == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_flag(): Error: parmval == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_flag()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_flag()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Flag( parmname, parmval );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_flag(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_flag <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_bool( const int instance, const char *parmname, const int parmval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_bool( %d, \"%s\", %d ) >>>\n", instance, parmname, parmval );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_bool(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_bool()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_bool()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Bool( parmname, (parmval != 0) );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_bool(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_bool <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_intarray( const int instance, const char *parmname, const int nentries, const int *parray ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_intarray( %d, \"%s\", %d, %p ) >>>\n",
			instance, parmname, nentries, (void*)parray );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_intarray(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (parray == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_intarray(): Error: parray == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (nentries < 1) {
		pkprintf_err( "\nprokyon_model_setparameter_intarray(): Error: nentries < 1 (%d).\n\n", nentries );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_intarray()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_intarray()", pi );

	std::vector<int> ta( nentries );

	for (int z=0;z<nentries;z++)
		ta[ z ] = parray[ z ];

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_IntArray( parmname, ta );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_intarray(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_intarray <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_realarray( const int instance, const char *parmname, const int nentries, const double *parray ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_realarray( %d, \"%s\", %d, %p ) >>>\n",
			instance, parmname, nentries, (void*)parray );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_realarray(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (parray == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_realarray(): Error: parray == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (nentries < 1) {
		pkprintf_err( "\nprokyon_model_setparameter_realarray(): Error: nentries < 1 (%d).\n\n", nentries );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_realarray()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_realarray()", pi );

	std::vector<double> ta( nentries );

	for (int z=0;z<nentries;z++)
		ta[ z ] = parray[ z ];

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_RealArray( parmname, ta );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_realarray(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_realarray <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_begin( const int instance, const char *parmname ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_begin( %d, \"%s\" ) >>>\n", instance, parmname );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_block_begin(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_begin()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_begin()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_Begin( parmname );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_begin(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_begin <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_int( const int instance, const int value ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_int( %d, %d ) >>>\n", instance, value );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_int()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_int()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_Int( value );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_int(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_int <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_real( const int instance, const double value ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_real( %d, %.16E ) >>>\n", instance, value );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_real()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_real()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_Real( value );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_real(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_real <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_string( const int instance, const char *pvalue ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_string( %d, \"%s\" ) >>>\n", instance, pvalue );
	#endif

	if (pvalue == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_block_string(): Error: pvalue == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_string()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_string()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_String( pvalue );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_string(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_string <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_flag( const int instance, const char *pvalue ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_flag( %d, \"%s\" ) >>>\n", instance, pvalue );
	#endif

	if (pvalue == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_block_flag(): Error: pvalue == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_flag()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_flag()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_Flag( pvalue );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_flag(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_flag <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_bool( const int instance, const int value ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_bool( %d, %d ) >>>\n", instance, value );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_bool()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_bool()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_Bool( value );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_bool(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_bool <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_intarray( const int instance, const int nentries, const int *parray ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_intarray( %d, %d, %p ) >>>\n",
			instance, nentries, (void*)parray );
	#endif

	if (parray == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_block_intarray(): Error: parray == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (nentries < 1) {
		pkprintf_err( "\nprokyon_model_setparameter_block_intarray(): Error: nentries < 1 (%d).\n\n", nentries );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_intarray()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_intarray()", pi );

	std::vector<int> ta( nentries );

	for (int z=0;z<nentries;z++)
		ta[ z ] = parray[ z ];

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_IntArray( ta );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_intarray(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_intarray <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_realarray( const int instance, const int nentries, const double *parray ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_realarray( %d, %d, %p ) >>>\n",
			instance, nentries, (void*)parray );
	#endif

	if (parray == NULL) {
		pkprintf_err( "\nprokyon_model_setparameter_block_realarray(): Error: parray == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (nentries < 1) {
		pkprintf_err( "\nprokyon_model_setparameter_block_realarray(): Error: nentries < 1 (%d).\n\n", nentries );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_realarray()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_realarray()", pi );

	std::vector<double> ta( nentries );

	for (int z=0;z<nentries;z++)
		ta[ z ] = parray[ z ];

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_RealArray( ta );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_realarray(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_realarray <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_setparameter_block_end( const int instance ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_setparameter_block_end( %d ) >>>\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_setparameter_block_end()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_setparameter_block_end()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->SetModelParameter_Block_End();

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_setparameter_block_end(): Error: Could not set parameter (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_setparameter_block_end <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_initialize( const int instance ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_initialize( %d ) >>>\n", instance );
	#endif

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_initialize()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_initialize()", pi );

	pi->HostToProkyon();

	const int ret = pi->Model()->InitializeModel();

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_initialize(): Error: Could not initialize model (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_initialize <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_querystatus_int( const int instance, const char *parmname, const int idx, int *parmval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_querystatus_int( %d, \"%s\", %d, %p ) >>>\n",
			instance, parmname, idx, (void*)parmval );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_int(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (parmval == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_int(): Error: parmval == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_querystatus_int()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_querystatus_int()", pi );

	pi->HostToProkyon();

	int ti;

	const int ret = pi->Model()->QueryModelStatus_Int( parmname, idx, ti );

	pi->ProkyonToHost();

	*parmval = ti;

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_querystatus_int(): Error: Could not query model status (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_querystatus_int <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_querystatus_real( const int instance, const char *parmname, const int idx, double *parmval ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_querystatus_real( %d, \"%s\", %d, %p ) >>>\n",
			instance, parmname, idx, (void*)parmval );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_real(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (parmval == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_real(): Error: parmval == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_querystatus_real()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_querystatus_real()", pi );

	pi->HostToProkyon();

	double tf;

	const int ret = pi->Model()->QueryModelStatus_Real( parmname, idx, tf );

	pi->ProkyonToHost();

	*parmval = tf;

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_querystatus_real(): Error: Could not query model status (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_querystatus_real <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_querystatus_string( const int instance, const char *parmname, const int idx, int *pnbuflen, char *pbuf ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_querystatus_string( %d, \"%s\", %d, %p, %p ) >>>\n",
			instance, parmname, idx, (void*)pnbuflen, (void*)pbuf );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_string(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (pnbuflen == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_string(): Error: pnbuflen == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (pbuf == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_string(): Error: pbuf == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_querystatus_string()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_querystatus_string()", pi );

	pi->HostToProkyon();

	std::string ts;

	const int ret = pi->Model()->QueryModelStatus_String( parmname, idx, ts );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_querystatus_string(): Error: Could not query model status (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	if ((int)ts.length()+1 > *pnbuflen) {
		pkprintf_err( "\nprokyon_model_querystatus_string(): Error: Destination buffer too short (%d < " PK_PF_ST ").\n\n",
			*pnbuflen, ts.length()+1 );
		return PK_ERR_BUFFER_TOO_SMALL;
	}

	strcpy( pbuf, ts.c_str() );

	*pnbuflen = (int)ts.length();

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_querystatus_string <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_querystatus_intarray( const int instance, const char *parmname, const int idx, int *pnentries, int *pdata ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_querystatus_intarray( %d, \"%s\", %d, %p, %p ) >>>\n",
			instance, parmname, idx, (void*)pnentries, (void*)pdata );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_intarray(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (pnentries == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_intarray(): Error: pnentries == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (pdata == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_intarray(): Error: pnbuflen == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_querystatus_intarray()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_querystatus_intarray()", pi );

	pi->HostToProkyon();

	std::vector<int> tia;

	const int ret = pi->Model()->QueryModelStatus_IntArray( parmname, idx, tia );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_querystatus_intarray(): Error: Could not query model status (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	if ((int)tia.size() > *pnentries) {
		pkprintf_err( "\nprokyon_model_querystatus_intarray(): Error: Have " PK_PF_ST " integers, but supplied buffer only takes %d.\n\n",
			tia.size(), *pnentries );
		return PK_ERR_BUFFER_TOO_SMALL;
	}

	for (int z=0;z<(int)tia.size();z++)
		pdata[ z ] = tia[ z ];

	// Return actual number of array entries
	*pnentries = (int)tia.size();

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_querystatus_intarray <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_model_querystatus_stringarray( const int instance, const char *parmname, const int idx, int *pnentries, const int *pnbuflen, char **pbuf ) {

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( ">>> prokyon_model_querystatus_stringarray( %d, \"%s\", %d, %p, %p, %p ) >>>\n",
			instance, parmname, idx, (void*)pnentries, (void*)pnbuflen, (void*)pbuf );
	#endif

	if (parmname == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_stringarray(): Error: parmname == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (pnentries == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_stringarray(): Error: pnentries == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (pnbuflen == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_stringarray(): Error: pnbuflen == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (pbuf == NULL) {
		pkprintf_err( "\nprokyon_model_querystatus_stringarray(): Error: pbuf == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_model_querystatus_stringarray()", instance, pi );
	PK_INTERFACE_CHECK_MODEL( "prokyon_model_querystatus_stringarray()", pi );

	pi->HostToProkyon();

	std::vector<std::string> tsa;

	const int ret = pi->Model()->QueryModelStatus_StringArray( parmname, idx, tsa );

	pi->ProkyonToHost();

	if (ret != PK_SUCCESS) {
		pkprintf_err( "\nprokyon_model_querystatus_stringarray(): Error: Could not query model status (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	if ((int)tsa.size() > *pnentries) {
		pkprintf_err( "\nprokyon_model_querystatus_stringarray(): Error: Have " PK_PF_ST " strings, but supplied buffer only takes %d.\n\n",
			tsa.size(), *pnentries );
		return PK_ERR_BUFFER_TOO_SMALL;
	}

	for (int z=0;z<(int)tsa.size();z++) {
		if ((int)tsa[ z ].length()+1 > *pnbuflen) {
			pkprintf_err( "\nprokyon_model_querystatus_stringarray(): Error: String %d has length " PK_PF_ST ", but buffer length is only %d.\n\n",
				z+1, tsa[ z ].length()+1, *pnbuflen );
			return PK_ERR_BUFFER_TOO_SMALL;
		}
		strcpy( pbuf[ z ], tsa[ z ].c_str() );
	}

	// Return actual number of array entries
	*pnentries = (int)tsa.size();

	#ifdef PK_DEBUG_INTERFACE
		pkprintf_onlylog( "<<< prokyon_model_querystatus_stringarray <<<\n" );
	#endif

	return PK_SUCCESS;
}




extern "C" int prokyon_get_banner_linecount() {

	return GetBannerLineCount();
}




extern "C" int prokyon_get_banner_line( const int idx, int *pnbuflen, char *pbuf ) {

	if (pnbuflen == NULL) {
		pkprintf_err( "\nprokyon_get_banner_line(): Error: pnbuflen == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (pbuf == NULL) {
		pkprintf_err( "\nprokyon_get_banner_line(): Error: pbuf == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	const char *p = GetBannerLine( idx );

	if (p == NULL) {
		pkprintf_err( "\nprokyon_get_banner_line(): Error: Line index %d out of range (0 .. %d).\n\n",
			idx, GetBannerLineCount()-1 );
		return PK_ERR_INVALID_PARAMETER;
	}

	if ((int)strlen( p )+1 > *pnbuflen) {
		pkprintf_err( "\nprokyon_get_banner_line(): Error: Destination buffer too short (%d < %d).\n\n",
			*pnbuflen, (int)strlen( p )+1 );
		return PK_ERR_BUFFER_TOO_SMALL;
	}

	strcpy( pbuf, p );

	*pnbuflen = (int)strlen( p );

	return PK_SUCCESS;
}




// No traces in the output functions below: they would add several lines to the log per fetched line


extern "C" int prokyon_get_output_linecount_info( const int instance ) {

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_get_output_linecount_info()", instance, pi );

	int ret = pi->m_oOutLineBuf_Info.GetLineCount();

	return ret;
}




extern "C" int prokyon_get_next_output_line_info( const int instance, int *pnbuflen, char *pbuf ) {

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_get_next_output_line_info()", instance, pi );

	if (pi->m_oOutLineBuf_Info.GetLineCount() == 0)
		return PK_ERR_INVALID_CALL;

	if (pi->m_oOutLineBuf_Info.GetFirstLineLength()+1 > *pnbuflen) {
		pkprintf_err( "\nprokyon_get_next_output_line_info(): Error: Destination buffer too short (%d < %d).\n\n",
			*pnbuflen, pi->m_oOutLineBuf_Info.GetFirstLineLength()+1 );
		return PK_ERR_BUFFER_TOO_SMALL;
	}

	std::string tline;

	if (!pi->m_oOutLineBuf_Info.ExtractFirstLine( tline ))
		return PK_ERR_INVALID_CALL;

	strcpy( pbuf, tline.c_str() );

	*pnbuflen = (int)tline.length();

	return PK_SUCCESS;
}




extern "C" int prokyon_get_output_linecount_warning( const int instance ) {

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_get_output_linecount_warning()", instance, pi );

	int ret = pi->m_oOutLineBuf_Warning.GetLineCount();

	return ret;
}




extern "C" int prokyon_get_next_output_line_warning( const int instance, int *pnbuflen, char *pbuf ) {

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_get_next_output_line_warning()", instance, pi );

	if (pi->m_oOutLineBuf_Warning.GetLineCount() == 0)
		return PK_ERR_INVALID_CALL;

	if (pi->m_oOutLineBuf_Warning.GetFirstLineLength()+1 > *pnbuflen) {
		pkprintf_warn( "\nprokyon_get_next_output_line_warning(): Error: Destination buffer too short (%d < %d).\n\n",
			*pnbuflen, pi->m_oOutLineBuf_Warning.GetFirstLineLength()+1 );
		return PK_ERR_BUFFER_TOO_SMALL;
	}

	std::string tline;

	if (!pi->m_oOutLineBuf_Warning.ExtractFirstLine( tline ))
		return PK_ERR_INVALID_CALL;

	strcpy( pbuf, tline.c_str() );

	*pnbuflen = (int)tline.length();

	return PK_SUCCESS;
}




extern "C" int prokyon_get_output_linecount_error( const int instance ) {

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_get_output_linecount_error()", instance, pi );

	int ret = pi->m_oOutLineBuf_Error.GetLineCount();

	return ret;
}




extern "C" int prokyon_get_next_output_line_error( const int instance, int *pnbuflen, char *pbuf ) {

	CPKInstance *pi;

	PK_INTERFACE_GET_INSTANCE( "prokyon_get_next_output_line_error()", instance, pi );

	if (pi->m_oOutLineBuf_Error.GetLineCount() == 0)
		return PK_ERR_INVALID_CALL;

	if (pi->m_oOutLineBuf_Error.GetFirstLineLength()+1 > *pnbuflen) {
		pkprintf_err( "\nprokyon_get_next_output_line_error(): Error: Destination buffer too short (%d < %d).\n\n",
			*pnbuflen, pi->m_oOutLineBuf_Error.GetFirstLineLength()+1 );
		return PK_ERR_BUFFER_TOO_SMALL;
	}

	std::string tline;

	if (!pi->m_oOutLineBuf_Error.ExtractFirstLine( tline ))
		return PK_ERR_INVALID_CALL;

	strcpy( pbuf, tline.c_str() );

	*pnbuflen = (int)tline.length();

	return PK_SUCCESS;
}






