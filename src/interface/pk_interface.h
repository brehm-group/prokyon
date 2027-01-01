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
######        2024 - 2027                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software under MIT license                           ######
######                                                              ######
########################################################################*/


//>>>HEADER


#ifndef INC__PK_INTERFACE_H
#define INC__PK_INTERFACE_H



/* This is how a typical call sequence from CP2K would look:


// Optional: the lines of the Prokyon banner, can be called at any time, also before prokyon_initialize().
// The line count is the return value; idx starts at 0; *pnbuflen: buffer size in, line length out.
prokyon_get_banner_linecount();
prokyon_get_banner_line( const int idx, int *pnbuflen, char *pbuf );

// Needs to be called first
prokyon_initialize();

// Needs to be called in second place, returns the instance ID which is always needed
prokyon_create_instance( int *pinstance );

// Tells Prokyon that it is inside CP2K
prokyon_set_host_is_cp2k( const int instance );

// Set the maximum desired thread count
prokyon_set_max_threads( const int instance, const int i );

// Optional: Memory in GiB that sizes xFlare's frame cap (frame_cap = -1)
prokyon_set_max_memory( const int instance, const double gib );

// Send the CP2K print level to Prokyon
prokyon_set_printlevel( const int instance, const int i );

// Allow console color in screen output?
prokyon_set_console_color( const int instance, const int i );

// Set project base name
prokyon_set_basename( const int instance, const char *s );

// Optional: Override log file name
prokyon_set_logfile_name( const int instance, const char *s );

// Optional: Set Prokyon input file name (e.g. given in CP2K input)
prokyon_set_input_file_name( const int instance, const char *s );

// Optional: Override restart file name
prokyon_set_restart_file_name( const int instance, const char *s );

// Shall Prokyon restart? 1=yes, 0=no
prokyon_set_restart( const int instance, int i );

// Initializes the instance after all above parameters have been set.
// This will allocate the log file and print the screen banner.
prokyon_initialize_instance( const int instance );

// With CP2K as host, the screen output is buffered: fetch it after each call from here on.
// The line count is the return value; *pnbuflen: buffer size in, line length out.
prokyon_get_output_linecount_info( const int instance );
prokyon_get_next_output_line_info( const int instance, int *pnbuflen, char *pbuf );
prokyon_get_output_linecount_warning( const int instance );
prokyon_get_next_output_line_warning( const int instance, int *pnbuflen, char *pbuf );
prokyon_get_output_linecount_error( const int instance );
prokyon_get_next_output_line_error( const int instance, int *pnbuflen, char *pbuf );


After the instance has been initialized:

// Sets the atom count (once in the beginning)
prokyon_set_atom_count( const int instance, const int count );

// Sets the atom labels (once in the beginning)
prokyon_set_atom_labels( const int instance, const int nlabels, const char **labels );

// Sets the periodicity (once in the beginning, per Cartesian direction); all three or none,
// one or two periodic directions return an error
prokyon_set_periodicity( const int instance, const int px, const int py, const int pz );

// Optional: Sets the frozen atoms, 0-based indices, after the atom count (stored, but not used by the model yet)
prokyon_set_frozen_atoms( const int instance, const int nidx, const int *pidx );

// Optional: Sets the isolated-atom energies in kJ mol^-1, one per atom in the order of the labels,
// after the atom count (written to the start of the archive file, but not used by the model)
prokyon_set_isolated_atom_energies( const int instance, const int nval, const double *pval );


Model setup:

// Choose the model (currently "xFlare")
prokyon_model_select( const int instance, const char *model );

// Set model parameters before initialization
prokyon_model_setparameter_int( const int instance, const char *parmname, int parmval );
prokyon_model_setparameter_real( const int instance, const char *parmname, double parmval );
prokyon_model_setparameter_string( const int instance, const char *parmname, const char *parmval );
prokyon_model_setparameter_flag( const int instance, const char *parmname, const char *parmval );
prokyon_model_setparameter_bool( const int instance, const char *parmname, const int parmval );
prokyon_model_setparameter_intarray( const int instance, const char *parmname, const int nentries, const int *parray );
prokyon_model_setparameter_realarray( const int instance, const char *parmname, const int nentries, const double *parray );

// A parameter without a value
prokyon_model_setparameter( const int instance, const char *parmname );

// A parameter with several values: begin, one call per value, end
prokyon_model_setparameter_block_begin( const int instance, const char *parmname );
prokyon_model_setparameter_block_int( const int instance, const int value );
prokyon_model_setparameter_block_real( const int instance, const double value );
prokyon_model_setparameter_block_string( const int instance, const char *pvalue );
prokyon_model_setparameter_block_flag( const int instance, const char *pvalue );
prokyon_model_setparameter_block_bool( const int instance, const int value );
prokyon_model_setparameter_block_intarray( const int instance, const int nentries, const int *parray );
prokyon_model_setparameter_block_realarray( const int instance, const int nentries, const double *parray );
prokyon_model_setparameter_block_end( const int instance );

// Not implemented yet, returns an error
prokyon_model_setparameter_inline( const int instance, const char *str );

// Optional, also only between model selection and initialization: energy prediction (default on),
// stress training and prediction (default off; needs a PK_XFLARE_STRESS build and a system periodic
// in all three directions, set before), and the reference energy offset (without one, the first
// trained frame sets it)
prokyon_set_predict_energy( const int instance, const int i );
prokyon_set_predict_stress_tensor( const int instance, const int i );
prokyon_set_energy_offset( const int instance, const double e0 );

// Optional: a first configuration before the initialization (send its positions and cell after this call),
// to which the model adapts the ZBL bond lengths
prokyon_preview_snapshot( const int instance );

// Initialize the model after all parameters have been set
prokyon_model_initialize( const int instance );


During the run:

// Tell Prokyon that a new configuration will follow (once per step)
prokyon_next_snapshot( const int instance );

// Set the cell parameters for the current snapshot (in each step to allow NpT);
// ignored if the periodicity was set to 0, 0, 0
prokyon_set_cell_vectors( const int instance, int nval, const double *pval );

// Same as above, just simpler for orthorhombic cells
prokyon_set_cell_ortho( const int instance, double px, double py, double pz );

// Sends the atom positions for the current snapshot
prokyon_send_positions( const int instance, int npos, const double *ppos );

// Set host step number (optional)
prokyon_set_step_number( const int instance, int nstep );

// Tell Prokyon that the snapshot is finished and can be loaded into the model
prokyon_load_snapshot( const int instance );

// Ask Prokyon if it is confident to predict this snapshot
prokyon_receive_can_predict( const int instance, int *nres );

// After reference step: Send reference forces and energy
prokyon_send_ref_forces( const int instance, int nfrc, const double *pfrc );
prokyon_send_ref_energy( const int instance, const double ener );

// Optional: Reference stress tensor, 9 values row-major in kJ mol^-1 Angstrom^-3, positive under
// compression (trace / 3 = pressure), without the kinetic part. Stored in the restart and archive files,
// trained on with stress prediction turned on
prokyon_send_ref_stress_tensor( const int instance, const int nstress, const double *pstress );

// Then train the model on this snapshot
prokyon_train_on_snapshot( const int instance );

// In case we want to predict: Do the prediction
prokyon_predict( const int instance );

// Retrieve the prediction results
prokyon_receive_predicted_forces( const int instance, int nfrc, double *pfrc );
prokyon_receive_predicted_energy( const int instance, double *penergy );

// Needs stress prediction turned on (see model setup); in the units and sign of prokyon_send_ref_stress_tensor().
// Warns once if the model has no stress labels yet: the stress is then not trained
prokyon_receive_predicted_stress_tensor( const int instance, const int nstress, double *pstress );

// Optional: Query some model stats (e.g. for display in CP2K)
prokyon_model_querystatus_int( const int instance, const char *parmname, int idx, int *parmval );
prokyon_model_querystatus_real( const int instance, const char *parmname, int idx, double *parmval );

// *pnbuflen / *pnentries: buffer size in, actual length / count out
// (for the string array, *pnbuflen is the size of each string buffer and stays unchanged)
prokyon_model_querystatus_string( const int instance, const char *parmname, const int idx, int *pnbuflen, char *pbuf );
prokyon_model_querystatus_intarray( const int instance, const char *parmname, const int idx, int *pnentries, int *pdata );
prokyon_model_querystatus_stringarray( const int instance, const char *parmname, const int idx, int *pnentries, const int *pnbuflen, char **pbuf );


After the run:

// In the end: Destroy each created instance
prokyon_destroy_instance( const int instance );

// Finally: Release global Prokyon
prokyon_finalize();

*/





// The Fortran module in prokyon.f90 declares the same functions: change both files together

extern "C" int prokyon_get_banner_linecount();
extern "C" int prokyon_get_banner_line( const int idx, int *pnbuflen, char *pbuf );

extern "C" int prokyon_initialize();
extern "C" int prokyon_finalize();

extern "C" int prokyon_create_instance( int *pinstance );
extern "C" int prokyon_destroy_instance( const int instance );

extern "C" int prokyon_set_host_is_cp2k( const int instance );

extern "C" int prokyon_set_max_threads( const int instance, const int i );
extern "C" int prokyon_set_max_memory( const int instance, const double gib );
extern "C" int prokyon_set_printlevel( const int instance, const int i );
extern "C" int prokyon_set_console_color( const int instance, const int i );
extern "C" int prokyon_set_basename( const int instance, const char *s );
extern "C" int prokyon_set_logfile_name( const int instance, const char *s );
extern "C" int prokyon_set_input_file_name( const int instance, const char *s );
extern "C" int prokyon_set_restart_file_name( const int instance, const char *s );
extern "C" int prokyon_set_restart( const int instance, const int i );

extern "C" int prokyon_initialize_instance( const int instance );

extern "C" int prokyon_set_atom_count( const int instance, const int count );
extern "C" int prokyon_set_atom_labels( const int instance, const int nlabels, const char **pplabels );
extern "C" int prokyon_set_periodicity( const int instance, const int px, const int py, const int pz );
extern "C" int prokyon_set_isolated_atom_energies( const int instance, const int nval, const double *pval );

extern "C" int prokyon_set_predict_energy( const int instance, const int i );
extern "C" int prokyon_set_predict_stress_tensor( const int instance, const int i );
extern "C" int prokyon_set_energy_offset( const int instance, const double e0 );

extern "C" int prokyon_next_snapshot( const int instance );
extern "C" int prokyon_preview_snapshot( const int instance );
extern "C" int prokyon_set_cell_vectors( const int instance, const int nval, const double *pval );
extern "C" int prokyon_set_cell_ortho( const int instance, const double px, const double py, const double pz );
extern "C" int prokyon_set_frozen_atoms( const int instance, const int nidx, const int *pidx );
extern "C" int prokyon_send_positions( const int instance, const int npos, const double *ppos );
extern "C" int prokyon_set_step_number( const int instance, const int nstep );

extern "C" int prokyon_load_snapshot( const int instance );

extern "C" int prokyon_send_ref_forces( const int instance, const int nfrc, const double *pfrc );
extern "C" int prokyon_send_ref_stress_tensor( const int instance, const int nstress, const double *pstress );
extern "C" int prokyon_send_ref_energy( const int instance, const double ener );

extern "C" int prokyon_train_on_snapshot( const int instance );

extern "C" int prokyon_receive_can_predict( const int instance, int *nres );
extern "C" int prokyon_predict( const int instance );

extern "C" int prokyon_receive_predicted_forces( const int instance, const int nfrc, double *pfrc );
extern "C" int prokyon_receive_predicted_stress_tensor( const int instance, const int nstress, double *pstress );
extern "C" int prokyon_receive_predicted_energy( const int instance, double *penergy );


extern "C" int prokyon_model_select( const int instance, const char *model );
extern "C" int prokyon_model_initialize( const int instance );

extern "C" int prokyon_model_setparameter_inline( const int instance, const char *str );

extern "C" int prokyon_model_setparameter( const int instance, const char *parmname );
extern "C" int prokyon_model_setparameter_int( const int instance, const char *parmname, const int parmval );
extern "C" int prokyon_model_setparameter_real( const int instance, const char *parmname, const double parmval );
extern "C" int prokyon_model_setparameter_string( const int instance, const char *parmname, const char *parmval );
extern "C" int prokyon_model_setparameter_flag( const int instance, const char *parmname, const char *parmval );
extern "C" int prokyon_model_setparameter_bool( const int instance, const char *parmname, const int parmval );
extern "C" int prokyon_model_setparameter_intarray( const int instance, const char *parmname, const int nentries, const int *parray );
extern "C" int prokyon_model_setparameter_realarray( const int instance, const char *parmname, const int nentries, const double *parray );

extern "C" int prokyon_model_setparameter_block_begin( const int instance, const char *parmname );
extern "C" int prokyon_model_setparameter_block_int( const int instance, const int value );
extern "C" int prokyon_model_setparameter_block_real( const int instance, const double value );
extern "C" int prokyon_model_setparameter_block_string( const int instance, const char *pvalue );
extern "C" int prokyon_model_setparameter_block_flag( const int instance, const char *pvalue );
extern "C" int prokyon_model_setparameter_block_bool( const int instance, const int value );
extern "C" int prokyon_model_setparameter_block_intarray( const int instance, const int nentries, const int *parray );
extern "C" int prokyon_model_setparameter_block_realarray( const int instance, const int nentries, const double *parray );
extern "C" int prokyon_model_setparameter_block_end( const int instance );


extern "C" int prokyon_model_querystatus_int( const int instance, const char *parmname, const int idx, int *parmval );
extern "C" int prokyon_model_querystatus_real( const int instance, const char *parmname, const int idx, double *parmval );
extern "C" int prokyon_model_querystatus_string( const int instance, const char *parmname, const int idx, int *pnbuflen, char *pbuf );
extern "C" int prokyon_model_querystatus_intarray( const int instance, const char *parmname, const int idx, int *pnentries, int *pdata );
extern "C" int prokyon_model_querystatus_stringarray( const int instance, const char *parmname, const int idx, int *pnentries, const int *pnbuflen, char **pbuf );


extern "C" int prokyon_get_output_linecount_info( const int instance );
extern "C" int prokyon_get_next_output_line_info( const int instance, int *pnbuflen, char *pbuf );
extern "C" int prokyon_get_output_linecount_warning( const int instance );
extern "C" int prokyon_get_next_output_line_warning( const int instance, int *pnbuflen, char *pbuf );
extern "C" int prokyon_get_output_linecount_error( const int instance );
extern "C" int prokyon_get_next_output_line_error( const int instance, int *pnbuflen, char *pbuf );


#endif


