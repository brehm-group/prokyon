

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include <algorithm> // Random shuffle
#include <random> // Random shuffle using 'std::shuffle'
#include <chrono>
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <numeric> // Iota
#include <assert.h>
#define _USE_MATH_DEFINES
#include <math.h>
#include "sparse_gp.h"



/*
SparseGP::SparseGP() {
}
*/



SparseGP::SparseGP( std::vector<Kernel*> kernels, double energy_noise, double force_noise, double stress_noise ) {

	new_restart = false;
	n_kernels = 0;
	n_energy_labels = 0;
	n_force_labels = 0;
	n_stress_labels = 0;
	n_sparse = 0;
	n_labels = 0;
	n_strucs = 0;
	frame_id_counter = 0;
	CUR_method = 1; // default: Kuu-based CUR
	CUR_seq_scores = true; // default: sequential scoring
	CUR_buffer_threshold = 400;
	avg_env_per_type = 0; // per-type cap (0 = flat cap at min_env_per_type)
	min_env_per_type = 500; // floor for the per-type cap
	eps_floor = 1.0e-10; // regularizer for the CUR diag-inverse scores
	tie_rel_tol = 1.0e-2; // CUR score tie tolerance (relative)
	Kuu_jitter = 1.0e-8; // default value
	m_fEnergyUnitFactor = 1.0;
	label_count = std::vector<int>( 1, 0 );
	//CUR_buffer.clear(); // not needed

	this->kernels = kernels;
	n_kernels = (int)kernels.size();

	// Count hyperparameters.
	int n_hyps = 0;
	for (int i = 0; i < (int)kernels.size(); i++)
		n_hyps += (int)kernels[ i ]->kernel_hyperparameters.size();

	// Set the kernel hyperparameters.
	hyperparameters = std::vector<double>( n_hyps + 3, 0 );
	std::vector<double> hyps_curr;
	int hyp_counter = 0;
	for (int i = 0; i < (int)kernels.size(); i++) {
		hyps_curr = kernels[ i ]->kernel_hyperparameters;
		for (int j = 0; j < (int)hyps_curr.size(); j++) {
			hyperparameters[ hyp_counter ] = hyps_curr[ j ];
			hyp_counter++;
		}
	}

	// Set the noise hyperparameters.
	hyperparameters[ n_hyps     ] = energy_noise;
	hyperparameters[ n_hyps + 1 ] = force_noise;
	hyperparameters[ n_hyps + 2 ] = stress_noise;

	this->energy_noise = energy_noise;
	this->force_noise  = force_noise;
	this->stress_noise = stress_noise;

	// Initialize kernel lists.
	for (int i = 0; i < (int)kernels.size(); i++) {
		Kuu_kernels.push_back( CPKMatrixD( (CPKMemLogID)PK_MEMLOG_MAT_SGP_Kuu_kernels ) );
		Kuf_kernels.push_back( CPKMatrixD( (CPKMemLogID)PK_MEMLOG_MAT_SGP_Kuf_kernels ) );
	}

	#ifdef PK_MEMLOG
		Kuu.SetID( PK_MEMLOG_MAT_SGP_Kuu );
		Kuf.SetID( PK_MEMLOG_MAT_SGP_Kuf );
		Kuu_inverse.SetID( PK_MEMLOG_MAT_SGP_Kuu_inverse );
		R_inv.SetID( PK_MEMLOG_MAT_SGP_R_inv );
		L_inv.SetID( PK_MEMLOG_MAT_SGP_L_inv );
		Sigma.SetID( PK_MEMLOG_MAT_SGP_Sigma );
	#endif
}



void SparseGP::initialize_sparse_descriptors( const Structure & structure ) {

	if (sparse_descriptors.size() != 0)
		return;

	//Also initialize CUR_buffer
	CUR_buffer.resize( structure.descriptors.size() );

	for (int i = 0; i < (int)structure.descriptors.size(); i++) {
		ClusterDescriptor empty_descriptor;
		empty_descriptor.initialize_cluster( structure.descriptors[ i ].n_types, structure.descriptors[ i ].n_descriptors );
		sparse_descriptors.push_back( empty_descriptor );
		std::vector<std::vector<int> > empty_indices;
		sparse_indices.push_back( empty_indices );

		for (int j=0; j<(int)CUR_buffer.size(); j++)
			if (structure.descriptors[ i ].n_types > (int)CUR_buffer[ j ].size())
				CUR_buffer[ j ].resize( structure.descriptors[ i ].n_types );
	}
	//cumulative_envs_count.resize(structure.descriptors.size());
}



std::vector<std::vector<int> > SparseGP::sort_clusters_by_uncertainty(
		const Structure & structure, std::vector<CPKVectorD> & variances
	) {

	// Compute cluster uncertainties.
	variances = compute_cluster_uncertainties( structure );

	std::vector<std::vector<int> > sorted_indices;

	for (int i = 0; i < n_kernels; i++) {
		// Sort cluster indices by decreasing uncertainty.
		std::vector<int> indices( variances[ i ].GetDim() );
		iota( indices.begin(), indices.end(), 0 );
		CPKVectorD v = variances[ i ];
		stable_sort( indices.begin(), indices.end(), [&v]( int i1, int i2 ) { return v(i1) > v(i2); } );
		sorted_indices.push_back( indices );
	}

	return sorted_indices;
}



std::vector<std::vector<int> > SparseGP::sort_clusters_by_uncertainty( const Structure & structure ) {

	// Compute cluster uncertainties.
	std::vector<CPKVectorD> variances = compute_cluster_uncertainties( structure );

	std::vector<std::vector<int> > sorted_indices;

	for (int i = 0; i < n_kernels; i++) {
		// Sort cluster indices by decreasing uncertainty.
		std::vector<int> indices( variances[ i ].GetDim() );
		iota( indices.begin(), indices.end(), 0 );
		CPKVectorD v = variances[ i ];
		stable_sort( indices.begin(), indices.end(), [&v]( int i1, int i2 ) { return v(i1) > v(i2); } );
		sorted_indices.push_back( indices );
	}

	return sorted_indices;
}



std::vector<CPKVectorD> SparseGP::compute_cluster_uncertainties( const Structure & structure ) {

	// TODO: this only computes the energy-energy variance, and the Sigma matrix is not considered?

	if (L_inv.GetRows() != Kuu.GetRows()) {
		pkprintf_err( "\nSparseGP::compute_cluster_uncertainties(): Error: L_inv must be up to date to evaluate uncertainties. Please call update_matrices_QR and try again.\n\n" );
		PKABORT;
	}

	// Create cluster descriptors.
	std::vector<ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < (int)structure.descriptors.size(); i++)
		cluster_descriptors.push_back( ClusterDescriptor( structure.descriptors[ i ] ) );

	// Compute cluster uncertainties.
	std::vector<CPKVectorD> K_self, Q_self, variances;
	std::vector<CPKMatrixD> sparse_kernels;
	int sparse_count = 0;

	for (int i = 0; i < n_kernels; i++) {

		K_self.push_back( kernels[ i ]->envs_envs( cluster_descriptors[ i ], cluster_descriptors[ i ], kernels[ i ]->kernel_hyperparameters ).GetDiagonalVector() );

		sparse_kernels.push_back( kernels[ i ]->envs_envs( cluster_descriptors[ i ], sparse_descriptors[ i ], kernels[ i ]->kernel_hyperparameters ) );

		const int n_clusters = sparse_descriptors[ i ].n_clusters;
		const CPKMatrixD L_inverse_block = L_inv.GetBlock( sparse_count, sparse_count, n_clusters, n_clusters );
		sparse_count += n_clusters;

		const CPKMatrixD Q1 = PK_MatMatMul_NT( L_inverse_block, sparse_kernels[ i ] );
		Q_self.push_back( PK_MatMatMul_TN( Q1, Q1 ).GetDiagonalVector() );

		variances.push_back( PK_VecDiff( K_self[ i ], Q_self[ i ] ) ); // it is sorted by clusters, not the original atomic order

		// TODO: If the environment is empty, the assigned uncertainty should be set to zero.
	}

	return variances;
}



void SparseGP::add_specific_environments( const Structure& structure, const std::vector<int> atoms, bool cur, bool no_kernel_update ) {

	PK_TIMER_START_2( FLARE_add_specific_envs );

	initialize_sparse_descriptors( structure );

	m_iaEnvsAdded = std::vector<unsigned int>( structure.noa, 0 );

	// Gather clusters with central atom in the given list.
	std::vector<std::vector<std::vector<int> > > indices_1;

	for (int i = 0; i < n_kernels; i++) {

		//TODO allow different atoms for different kernels
		sparse_indices[ i ].push_back( atoms ); // for each kernel the added atoms are the same

		const int n_types = structure.descriptors[ i ].n_types;
		std::vector<std::vector<int> > indices_2;
		for (int j = 0; j < n_types; j++) {
			const int n_clusters = structure.descriptors[ i ].n_clusters_by_type[ j ];

			//WARNING assuming all kernels have same n_type
			CUR_buffer[ i ][ j ] += n_clusters;

			std::vector<int> indices_3;
			for (int k = 0; k < n_clusters; k++) { // loop over clusters with a given central atom type
				const int atom_index_1 = structure.descriptors[ i ].atom_indices[ j ][ k ];
				for (int l = 0; l < (int)atoms.size(); l++) {
					const int atom_index_2 = atoms[ l ];
					if (atom_index_1 == atom_index_2)
						indices_3.push_back( k );
				}
			}
			indices_2.push_back( indices_3 );
		}
		indices_1.push_back( indices_2 ); // loop over kernels
	}

	// Create cluster descriptors.
	std::vector<ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < n_kernels; i++)
		cluster_descriptors.push_back( ClusterDescriptor( structure.descriptors[ i ], indices_1[ i ] ) );

	// Update Kuu and Kuf.
	if (!no_kernel_update) {
		update_Kuu( cluster_descriptors );
		update_Kuf( cluster_descriptors );
	}

	// Store sparse environments.
	for (int i = 0; i < n_kernels; i++) {
		sparse_descriptors[ i ].add_clusters_by_type( structure.descriptors[ i ], indices_1[ i ] );

		// Set restart bit
		for (int k = 0; k < (int)atoms.size(); k++) {
			bit_set_inplace( m_iaEnvsAdded[ atoms[ k ] ], i + 1 );
			/*
			const int cluster_val = atoms[ k ];
			for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
				const int ccount    = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && ( cluster_val < ccount_p1 )) {
					const int val        = cluster_val - ccount;
					const int atom_index = structure.descriptors[ i ].atom_indices[ j ][ val ];
					//added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i + 1 );
					break;
				}
			}*/
		}
		//sparse_indices[ i ].push_back( added_indices );
	}

	// check CUR buffer size
	if (cur) {
		int CUR_buffer_count = 0;
		for (std::size_t i = 0; i < CUR_buffer.size(); i++)
			CUR_buffer_count += std::accumulate( CUR_buffer[ i ].begin(), CUR_buffer[ i ].end(), 0 );

		if (CUR_buffer_count < CUR_buffer_threshold) {
			cur = false;
			pkprintf( "CUR: buffer limit not reached, skipping sparsification.\n" );
		} else {
			pkprintf( "CUR: buffer is full, running sparsification...\n" );
		}
	}

	// CUR sparsification
	if (cur)
		run_CUR();
	else {
		stack_Kuu();
		stack_Kuf();
	}

	PK_TIMER_STOP_2( FLARE_add_specific_envs );
}



// void SparseGP::add_restart_sparse_set( const Structure & structure, const std::vector<int> atoms,
//                                        std::vector<ClusterDescriptor> cluster_descriptors ) {
//
// 	PK_TIMER_START_2( FLARE_add_specific_envs );
//
// 	initialize_sparse_descriptors( structure );
//
// 	// Gather clusters with central atom in the given list.
// 	std::vector<std::vector<std::vector<int> > > indices_1;
//
// 	for (int i = 0; i < n_kernels; i++) {
//
// 		sparse_indices[i].push_back( atoms ); // for each kernel the added atoms are the same
//
// 		const int n_types = structure.descriptors[ i ].n_types;
// 		std::vector<std::vector<int> > indices_2;
// 		for (int j = 0; j < n_types; j++) {
// 			const int n_clusters = structure.descriptors[ i ].n_clusters_by_type[ j ];
// 			std::vector<int> indices_3;
// 			for (int k = 0; k < n_clusters; k++) {
// 				const int atom_index_1 = structure.descriptors[ i ].atom_indices[ j ][ k ];
// 				for (int l = 0; l < (int)atoms.size(); l++) {
// 					const int atom_index_2 = atoms[ l ];
// 					if (atom_index_1 == atom_index_2)
// 						indices_3.push_back( k );
// 				}
// 			}
// 			indices_2.push_back( indices_3 );
// 		}
// 		indices_1.push_back( indices_2 );
// 	}
//
// 	// push cluster descriptors.
// 	for (int i = 0; i < n_kernels; i++)
// 		cluster_descriptors.push_back( ClusterDescriptor( structure.descriptors[ i ], indices_1[ i ] ) );
//
// 	update_Kuu( cluster_descriptors );
// 	stack_Kuu();
//
// 	// Store sparse environments.
// 	for (int i = 0; i < n_kernels; i++)
// 		sparse_descriptors[ i ].add_clusters_by_type( structure.descriptors[ i ], indices_1[ i ] );
//
// 	PK_TIMER_STOP_2( FLARE_add_specific_envs );
// }



/**
 * @brief Adds the most uncertain environments from a structure to the sparse set.
 *
 * Sorts environments by uncertainty and adds them up to n_added per kernel,
 * provided their variance exceeds the kernel-specific threshold.
 *
 * @param structure   The training structure to select environments from.
 * @param n_added     Maximum number of uncertain environments to add per kernel.
 * @param thresholds  Minimum uncertainty variance to accept an environment (per kernel).
 * @param cur         Whether to attempt CUR sparsification.
 */
void SparseGP::add_uncertain_environments( const Structure& structure, const std::vector<int>& n_added, const std::vector<double> & thresholds, bool cur ) {

	PK_TIMER_START_2( FLARE_add_uncertain_envs );

	if ((int)n_added.size() != n_kernels) {
		pkprintf_err( "\nSparseGP::add_uncertain_environments(): Error: n_added must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	if ((int)thresholds.size() != n_kernels) {
		pkprintf_err( "\nSparseGP::add_uncertain_environments(): Error: thresholds must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	m_iaEnvsAdded = std::vector<unsigned int>( structure.noa, 0 );

	initialize_sparse_descriptors( structure );

	// Compute cluster uncertainties.
	std::vector<CPKVectorD> variances( n_kernels );
	const std::vector<std::vector<int> > sorted_indices = sort_clusters_by_uncertainty( structure, variances );

	std::vector<std::vector<int> > n_sorted_indices;

	for (int i = 0; i < n_kernels; i++) {

		StableSortVector( variances[ i ], true );

		// Take the first N indices.
		int n_curr = n_added[ i ];
		if ((n_curr > (int)sorted_indices[ i ].size()) || ( n_curr == 0 ))
			n_curr = (int)sorted_indices[ i ].size();

		std::vector<int> n_indices;

		for (int j = 0; j < n_curr; j++) {
			// only accept envs with variances > threshold
			if (variances[ i ]( j ) < thresholds[ i ])
				break;
			n_indices.push_back( sorted_indices[ i ][ j ] );
		}
		n_sorted_indices.push_back( n_indices );
	}

	// Create cluster descriptors.
	std::vector<ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < n_kernels; i++)
		cluster_descriptors.push_back( ClusterDescriptor( structure.descriptors[ i ], n_sorted_indices[ i ] ) );

	// Update Kuu and Kuf.
	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );

	// Only perform CUR if new sparse envs are added
	if (cur) {
		cur = false;
		for (int i = 0; i < (int)n_sorted_indices.size(); i++) {
			if (n_sorted_indices[ i ].size() > 0) {
				cur = true;
				break;
			}
		}
	}

	// Store sparse environments.
	for (int i = 0; i < n_kernels; i++) {

		sparse_descriptors[ i ].add_clusters( structure.descriptors[ i ], n_sorted_indices[ i ] );

		// std::vector<int> cumul_count( sparse_descriptors[ i ].n_types, 0 );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)n_sorted_indices[ i ].size(); k++) {
			const int cluster_val = n_sorted_indices[ i ][ k ];
			for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
				const int ccount    = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && ( cluster_val < ccount_p1 )) {
					CUR_buffer[ i ][ j ] += 1;
					const int val        = cluster_val - ccount;
					const int atom_index = structure.descriptors[ i ].atom_indices[ j ][ val ];
					// cumul_count[ j ]++;
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i + 1 );
					break;
				}
			}
		}

		sparse_indices[ i ].push_back( added_indices );

		// store cumulative sparse env per type count
		// if (cumulative_envs_count[ i ].size() == 0)
		// 	cumulative_envs_count[ i ].push_back( cumul_count );
		// else {
		// 	for (int itp = 0; itp < (int)cumul_count.size(); itp++)
		// 		cumul_count[ itp ] += cumulative_envs_count[ i ].back()[ itp ];
		//
		// 	cumulative_envs_count[ i ].push_back( cumul_count );
		// }
	}

	// for (int i =0; i < (int)CUR_buffer.size(); i++) {
	// 	std::cout << "CUR buffer size for kernel " << i ;
	// 	for (int j=0; j < (int)CUR_buffer[i].size(); j++)
	// 		std::cout << " " << CUR_buffer[i][j];
	// 	std::cout << std::endl;
	// }


	// check CUR buffer size
	if (cur) {
		int CUR_buffer_count = 0;
		for (std::size_t i = 0; i < CUR_buffer.size(); i++)
			CUR_buffer_count += std::accumulate( CUR_buffer[ i ].begin(), CUR_buffer[ i ].end(), 0 );

		if (CUR_buffer_count < CUR_buffer_threshold) {
			cur = false;
			pkprintf( "CUR: buffer limit not reached, skipping sparsification.\n" );
		} else {
			pkprintf( "CUR: buffer is full, running sparsification...\n" );
		}
	}

	// CUR sparsification
	if (cur)
		run_CUR();
	else {
		stack_Kuu();
		stack_Kuf();
	}

	PK_TIMER_STOP_2( FLARE_add_uncertain_envs );
}



void SparseGP::add_uncertain_environments( const Structure& structure, const std::vector<int>& n_added, bool cur ) {

	PK_TIMER_START_2( FLARE_add_uncertain_envs );

	if ((int)n_added.size() != n_kernels) {
		pkprintf_err( "\nSparseGP::add_uncertain_environments(): Error: n_added must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	m_iaEnvsAdded = std::vector<unsigned int>( structure.noa, 0 );

	initialize_sparse_descriptors( structure );

	// Compute cluster uncertainties.
	const std::vector<std::vector<int> > sorted_indices = sort_clusters_by_uncertainty( structure );

	std::vector<std::vector<int> > n_sorted_indices;

	for (int i = 0; i < n_kernels; i++) {
		// Take the first N indices.
		int n_curr = n_added[ i ];
		if (n_curr > (int)sorted_indices[ i ].size())
			n_curr = (int)sorted_indices[ i ].size();
		std::vector<int> n_indices( n_curr );
		for (int j = 0; j < n_curr; j++)
			n_indices[ j ] = sorted_indices[ i ][ j ];
		n_sorted_indices.push_back( n_indices );
	}

	// Create cluster descriptors.
	std::vector<ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < n_kernels; i++)
		cluster_descriptors.push_back( ClusterDescriptor( structure.descriptors[ i ], n_sorted_indices[ i ] ) );

	// Update Kuu and Kuf.
	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );

	// Store sparse environments.
	for (int i = 0; i < n_kernels; i++) {

		sparse_descriptors[ i ].add_clusters( structure.descriptors[ i ], n_sorted_indices[ i ] );

		std::vector<int> cumul_count( sparse_descriptors[ i ].n_types, 0 );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)n_sorted_indices[ i ].size(); k++) {
			const int cluster_val = n_sorted_indices[ i ][ k ];
			for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
				const int ccount    = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && ( cluster_val < ccount_p1 )) {
					CUR_buffer[ i ][ j ] += 1;
					const int val        = cluster_val - ccount;
					const int atom_index = structure.descriptors[ i ].atom_indices[ j ][ val ];
					cumul_count[ j ]++;
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i + 1 );
					break;
				}
			}
		}

		sparse_indices[ i ].push_back( added_indices );

		// store cumulative sparse env per type count
		// if (cumulative_envs_count[ i ].size() == 0)
		// 	cumulative_envs_count[ i ].push_back( cumul_count );
		// else {
		// 	for (int itp = 0; itp < (int)cumul_count.size(); itp++)
		// 		cumul_count[ itp ] += cumulative_envs_count[ i ].back()[ itp ];
		//
		// 	cumulative_envs_count[ i ].push_back( cumul_count );
		// }
	}

	// Only perform CUR if new sparse envs are added
	if (cur) {
		cur = false;
		for (int i = 0; i < (int)n_sorted_indices.size(); i++) {
			if (n_sorted_indices[ i ].size() > 0) {
				cur = true;
				break;
			}
		}
	}

	// check CUR buffer size
	if (cur) {
		int CUR_buffer_count = 0;
		for (std::size_t i = 0; i < CUR_buffer.size(); i++)
			CUR_buffer_count += std::accumulate( CUR_buffer[ i ].begin(), CUR_buffer[ i ].end(), 0 );

		if (CUR_buffer_count < CUR_buffer_threshold) {
			cur = false;
			pkprintf( "CUR: buffer limit not reached, skipping sparsification.\n" );
		} else {
			pkprintf( "CUR: buffer is full, running sparsification...\n" );
		}
	}


	// CUR sparsification
	if (cur)
		run_CUR();
	else {
		stack_Kuu();
		stack_Kuf();
	}

	PK_TIMER_STOP_2( FLARE_add_uncertain_envs );
}



/**
 * @brief Adds a mixed set of sparse environments from a structure.
 *
 * Adds environments whose central atom is in the given list
 * (e.g., highest-error atoms), then adds the most uncertain
 * environments with variance above a specified threshold,
 * up to n_added per kernel, skipping any environment already
 * covered by the given list.
 *
 * @param structure   The training structure to select environments from.
 * @param n_added     Maximum number of uncertain environments to add per kernel.
 * @param thresholds  Minimum uncertainty variance to accept an environment (per kernel).
 * @param atoms       Atom indices to add unconditionally (e.g., highest-error atoms).
 * @param cur         Whether to attempt CUR sparsification.
 *
 * @details A single Kuu/Kuf update and CUR/stack is performed after
 * both set of environments have been added.
 */
void SparseGP::add_mix_environments(
		const Structure& structure,
		const std::vector<int>& n_added,
		const std::vector<double>& thresholds,
		const std::vector<int>& atoms,
		bool cur
	) {

	PK_TIMER_START_2( FLARE_add_mix_envs );

	if ((int)n_added.size() != n_kernels) {
		pkprintf_err( "\nSparseGP::add_mix_environments(): Error: n_added must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	if ((int)thresholds.size() != n_kernels) {
		pkprintf_err( "\nSparseGP::add_mix_environments(): Error: thresholds must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	m_iaEnvsAdded = std::vector<unsigned int>( structure.noa, 0 );

	initialize_sparse_descriptors( structure );

	// -------------------------------------------------------------------------
	// Collect environments with central atom in the given list
	// -------------------------------------------------------------------------
	std::vector<std::vector<std::vector<int> > > specified_indices;

	for (int i = 0; i < n_kernels; i++) {
		const int n_types = structure.descriptors[ i ].n_types;
		std::vector<std::vector<int> > indices_2;
		for (int j = 0; j < n_types; j++) {
			const int n_clusters = structure.descriptors[ i ].n_clusters_by_type[ j ];
			std::vector<int> indices_3;
			for (int k = 0; k < n_clusters; k++) { // loop over clusters with a given central atom type
				const int atom_index_1 = structure.descriptors[ i ].atom_indices[ j ][ k ];
				for (int l = 0; l < (int)atoms.size(); l++) {
					if (atom_index_1 == atoms[ l ]) {
						indices_3.push_back( k );
						break;
					}
				}
			}
			indices_2.push_back( indices_3 );
		}
		specified_indices.push_back( indices_2 );
	}

	// -------------------------------------------------------------------------
	// Collect uncertain environments,
	// skipping the ones with central atom in the given list
	// -------------------------------------------------------------------------
	std::vector<CPKVectorD> variances( n_kernels );
	const std::vector<std::vector<int> > sorted_indices = sort_clusters_by_uncertainty( structure, variances );

	std::vector<std::vector<int> > uncertain_indices;

	for (int i = 0; i < n_kernels; i++) {

		StableSortVector( variances[ i ], true );

		int n_curr = n_added[ i ];
		if ((n_curr > (int)sorted_indices[ i ].size()) || (n_curr == 0))
			n_curr = (int)sorted_indices[ i ].size();

		std::vector<int> n_indices;

		for (int j = 0; j < n_curr; j++) {
			// Only accept envs with variances larger than threshold
			if (variances[ i ]( j ) < thresholds[ i ])
				break;

			const int candidate = sorted_indices[ i ][ j ];

			// Find the central atom index of added uncertain env
			int atom_index = -1;
			for (int t = 0; t < structure.descriptors[ i ].n_types && atom_index < 0; t++) {
				const int ccount    = structure.descriptors[ i ].cumulative_type_count[ t ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ t + 1 ];
				if (candidate >= ccount && candidate < ccount_p1)
					atom_index = structure.descriptors[ i ].atom_indices[ t ][ candidate - ccount ];
			}

			// Skip if already included by the given list
			bool included = false;
			for (int k = 0; k < (int)atoms.size(); k++) {
				if (atoms[ k ] == atom_index) {
					included = true;
					break;
				}
			}
			if (!included)
				n_indices.push_back( candidate );
		}
		uncertain_indices.push_back( n_indices );
	}

	// -------------------------------------------------------------------------
	// Merge both given and uncertain set of envs and do Kuu/Kuf update
	// -------------------------------------------------------------------------
	std::vector<ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < n_kernels; i++) {
		// Combine given and uncertain indices
		std::vector<std::vector<int> > combined = specified_indices[ i ];
		for (int j = 0; j < (int)combined.size(); j++) {
			for (int k = 0; k < (int)uncertain_indices[ i ].size(); k++) {
				const int cluster_val = uncertain_indices[ i ][ k ];
				const int ccount    = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if (cluster_val >= ccount && cluster_val < ccount_p1)
					combined[ j ].push_back( cluster_val - ccount );
			}
		}
		cluster_descriptors.push_back( ClusterDescriptor( structure.descriptors[ i ], combined ) );
	}

	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );

	// -------------------------------------------------------------------------
	// Store sparse environments and update bookkeeping
	// -------------------------------------------------------------------------
	for (int i = 0; i < n_kernels; i++) {

		sparse_descriptors[ i ].add_clusters_by_type( structure.descriptors[ i ], specified_indices[ i ] );
		sparse_descriptors[ i ].add_clusters( structure.descriptors[ i ], uncertain_indices[ i ] );

		std::vector<int> added_indices;

		// Recover the atom indices from `specified_indices` for this kernel
		for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
			for (int k = 0; k < (int)specified_indices[ i ][ j ].size(); k++) {
				int rel_index  = specified_indices[ i ][ j ][ k ];
				int atom_index = structure.descriptors[ i ].atom_indices[ j ][ rel_index ];
				added_indices.push_back( atom_index );
				CUR_buffer[ i ][ j ] += 1; // Include the given envs in CUR_buffer?
			}
		}

		// Find the atom indices of added uncertain envs
		for (int k = 0; k < (int)uncertain_indices[ i ].size(); k++) {
			const int cluster_val = uncertain_indices[ i ][ k ];
			for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
				const int ccount    = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
					const int atom_index = structure.descriptors[ i ].atom_indices[ j ][ cluster_val - ccount ];
					added_indices.push_back( atom_index );
					CUR_buffer[ i ][ j ] += 1;
					break;
				}
			}
		}

		for (int k = 0; k < (int)added_indices.size(); k++)
			bit_set_inplace( m_iaEnvsAdded[ added_indices[ k ] ], i + 1 );

		sparse_indices[ i ].push_back( added_indices );
	}

	// -------------------------------------------------------------------------
	// CUR sparsification
	// -------------------------------------------------------------------------
	if (cur) {
		int CUR_buffer_count = 0;
		for (std::size_t i = 0; i < CUR_buffer.size(); i++)
			CUR_buffer_count += std::accumulate( CUR_buffer[ i ].begin(), CUR_buffer[ i ].end(), 0 );

		if (CUR_buffer_count < CUR_buffer_threshold) {
			cur = false;
			pkprintf( "CUR: buffer limit not reached, skipping sparsification.\n" );
		} else {
			pkprintf( "CUR: buffer is full, running sparsification...\n" );
		}
	}

	if (cur)
		run_CUR();
	else {
		stack_Kuu();
		stack_Kuf();
	}

	PK_TIMER_STOP_2( FLARE_add_mix_envs );
}



void SparseGP::add_random_environments( const Structure & structure, const std::vector<int> & n_added, bool cur ) {

	PK_TIMER_START_2( FLARE_add_random_envs );

	m_iaEnvsAdded = std::vector<unsigned int>( structure.noa, 0 );

	initialize_sparse_descriptors( structure );

	// Initialize the random number generator
	std::random_device rd;
	std::mt19937 g(rd());

	// Randomly select environments without replacement.
	std::vector<std::vector<int> > envs1;
	for (int i = 0; i < (int)structure.descriptors.size(); i++) { // NOTE: n_kernels might be diff from descriptors number
		std::vector<int> envs2;
		const int n_clusters = structure.descriptors[ i ].n_clusters;
		std::vector<int> clusters( n_clusters );
		std::iota( clusters.begin(), clusters.end(), 0 );
		//std::random_shuffle( clusters.begin(), clusters.end() );
		std::shuffle( clusters.begin(), clusters.end(), g ); // Pass the generator 'g' to std::shuffle
		int n_curr = n_added[ i ];
		if (n_curr > n_clusters)
			n_curr = n_clusters;
		for (int k = 0; k < n_curr; k++)
			envs2.push_back( clusters[ k ] );
		envs1.push_back( envs2 );
	}

	// Create cluster descriptors.
	std::vector<ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < (int)structure.descriptors.size(); i++)
		cluster_descriptors.push_back( ClusterDescriptor( structure.descriptors[ i ], envs1[ i ] ) );

	// Update Kuu and Kuf.
	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );

	// Store sparse environments.
	for (int i = 0; i < n_kernels; i++) {

		sparse_descriptors[ i ].add_clusters( structure.descriptors[ i ], envs1[ i ] );

		std::vector<int> cumul_count( sparse_descriptors[ i ].n_types, 0 );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)envs1[ i ].size(); k++) {
			const int cluster_val = envs1[ i ][ k ];
			for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
				const int ccount = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
					CUR_buffer[ i ][ j ] += 1;
					const int val = cluster_val - ccount;
					const int atom_index = structure.descriptors[ i ].atom_indices[ j ][ val ];
					cumul_count[ j ]++;
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i+1 );
					break;
				}
			}
		}

		sparse_indices[ i ].push_back( added_indices );

		// store cumulative sparse env per type count
		// if (cumulative_envs_count[ i ].size() == 0)
		// 	cumulative_envs_count[ i ].push_back( cumul_count );
		// else {
		// 	for (int itp=0; itp < (int)cumul_count.size(); itp++)
		// 		cumul_count[ itp ] += cumulative_envs_count[ i ].back()[ itp ];
		//
		// 	cumulative_envs_count[ i ].push_back( cumul_count );
		// }
	}

	// check CUR buffer size
	if (cur) {
		int CUR_buffer_count = 0;
		for (std::size_t i = 0; i < CUR_buffer.size(); i++)
			CUR_buffer_count += std::accumulate( CUR_buffer[ i ].begin(), CUR_buffer[ i ].end(), 0 );

		if (CUR_buffer_count < CUR_buffer_threshold) {
			cur = false;
			pkprintf( "CUR: buffer limit not reached, skipping sparsification.\n" );
		} else {
			pkprintf( "CUR: buffer is full, running sparsification...\n" );
		}
	}

	// CUR sparsification
	if (cur)
		run_CUR();
	else {
		stack_Kuu();
		stack_Kuf();
	}

	PK_TIMER_STOP_2( FLARE_add_random_envs );
}



void SparseGP::add_all_environments( const Structure & structure, bool cur ) {

	PK_TIMER_START_2( FLARE_add_all_envs );

	unsigned int ti = 0;

	for (int i = 0; i < n_kernels; i++)
		bit_set_inplace( ti, i+1 );

	m_iaEnvsAdded = std::vector<unsigned int>( structure.noa, ti );

	initialize_sparse_descriptors( structure );

	// Create cluster descriptors.
	std::vector<ClusterDescriptor> cluster_descriptors;

	for (int i = 0; i < (int)structure.descriptors.size(); i++) {
		ClusterDescriptor cluster_descriptor = ClusterDescriptor( structure.descriptors[ i ] );
		cluster_descriptors.push_back( cluster_descriptor );
	}

	// Update Kuu and Kuf.
	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );

	// Store sparse environments.
	std::vector<int> added_indices;
	for (int j = 0; j < structure.noa; j++)
		added_indices.push_back( j );

	for (int i = 0; i < n_kernels; i++) {
		sparse_descriptors[ i ].add_all_clusters( structure.descriptors[ i ] );
		sparse_indices[ i ].push_back( added_indices );

		// Increment the CUR buffer (all clusters of every type are added)
		const int n_types = structure.descriptors[ i ].n_types;
		for (int j = 0; j < n_types; j++)
			CUR_buffer[ i ][ j ] += structure.descriptors[ i ].n_clusters_by_type[ j ];
	}

	// check CUR buffer size
	if (cur) {
		int CUR_buffer_count = 0;
		for (std::size_t i = 0; i < CUR_buffer.size(); i++)
			CUR_buffer_count += std::accumulate( CUR_buffer[ i ].begin(), CUR_buffer[ i ].end(), 0 );

		if (CUR_buffer_count < CUR_buffer_threshold) {
			cur = false;
			pkprintf( "CUR: buffer limit not reached, skipping sparsification.\n" );
		} else {
			pkprintf( "CUR: buffer is full, running sparsification...\n" );
		}
	}

	// CUR sparsification
	if (cur)
		run_CUR();
	else {
		stack_Kuu();
		stack_Kuf();
	}

	PK_TIMER_STOP_2( FLARE_add_all_envs );
}



void SparseGP::update_Kuu( const std::vector<ClusterDescriptor> & cluster_descriptors ) {

	PK_TIMER_START_2( FLARE_update_Kuu );

	// Update Kuu matrices.
	for (int i = 0; i < n_kernels; i++) {

		const CPKMatrixD prev_block = kernels[ i ]->envs_envs( sparse_descriptors [ i ], cluster_descriptors[ i ], kernels[ i ]->kernel_hyperparameters );
		const CPKMatrixD self_block = kernels[ i ]->envs_envs( cluster_descriptors[ i ], cluster_descriptors[ i ], kernels[ i ]->kernel_hyperparameters );

		const int n_sparse = sparse_descriptors [ i ].n_clusters;
		const int n_envs   = cluster_descriptors[ i ].n_clusters;
		const int n_types  = cluster_descriptors[ i ].n_types;

		CPKMatrixD kern_mat = CPKMatrixD::Zero( n_sparse + n_envs, n_sparse + n_envs );

		int n1 = 0; // Sparse descriptor counter 1
		int n2 = 0; // Cluster descriptor counter 1

		// TODO: Generalize to allow comparisons across types.
		for (int j = 0; j < n_types; j++) {

			int n3 = 0; // Sparse descriptor counter 2
			int n4 = 0; // Cluster descriptor counter 2
			const int n5 = sparse_descriptors [ i ].n_clusters_by_type[ j ];
			const int n6 = cluster_descriptors[ i ].n_clusters_by_type[ j ];

			for (int k = 0; k < n_types; k++) {
				const int n7 = sparse_descriptors [ i ].n_clusters_by_type[ k ];
				const int n8 = cluster_descriptors[ i ].n_clusters_by_type[ k ];

				// This can be optimized by merging the "GetBlock()" into "AssignBlock()" below...
				const CPKMatrixD prev_vals_1 = prev_block.GetBlock( n1, n4, n5, n8 );
				const CPKMatrixD prev_vals_2 = prev_block.GetBlock( n3, n2, n7, n6 );
				const CPKMatrixD self_vals   = self_block.GetBlock( n2, n4, n6, n8 );

				kern_mat.AssignBlock( Kuu_kernels[ i ],        n5, n7, n1, n3, n1 + n2,      n3 + n4      );
				kern_mat.AssignBlock( prev_vals_1,             n5, n8,  0,  0, n1 + n2,      n3 + n4 + n7 );
				kern_mat.AssignBlock( prev_vals_2.Transpose(), n6, n7,  0,  0, n1 + n2 + n5, n3 + n4      );
				kern_mat.AssignBlock( self_vals,               n6, n8,  0,  0, n1 + n2 + n5, n3 + n4 + n7 );

				n3 += n7;
				n4 += n8;
			}

			n1 += n5;
			n2 += n6;
		}

		Kuu_kernels[ i ] = kern_mat;

		// Update sparse count.
		this->n_sparse += n_envs;

	}

	PK_TIMER_STOP_2( FLARE_update_Kuu );
}



void SparseGP::update_Kuf( const std::vector<ClusterDescriptor> & cluster_descriptors ) {

	PK_TIMER_START_2( FLARE_update_Kuf );

	// Compute kernels between new sparse environments and training structures.
	//pkprintf( "update_Kuf n_kernels  %d \n", n_kernels );
	for (int i = 0; i < n_kernels; i++) {

		const int n_sparse = sparse_descriptors[ i ].n_clusters;
		const int n_envs  = cluster_descriptors[ i ].n_clusters;
		const int n_types = cluster_descriptors[ i ].n_types;

		// Precompute indices.
		std::vector<int> inds( n_types + 1, 0 );
		int counter = 0;

		//pkprintf( "update_Kuf n_types %d\n", n_types );
		for (int j = 0; j < n_types; j++) {
			const int t1 = sparse_descriptors [ i ].n_clusters_by_type[ j ];
			const int t2 = cluster_descriptors[ i ].n_clusters_by_type[ j ];
			counter += t1 + t2;
			inds[ j + 1 ] = counter;
		}

		CPKMatrixD kern_mat = CPKMatrixD::Zero( n_sparse + n_envs, n_labels );

//PK_PRAGMA_OMP( "omp parallel for" )
		//pkprintf( "update_Kuf n_strucs  %d\n", n_strucs );
		for (int j = 0; j < n_strucs; j++) {

			const int n_atoms = training_structures[ j ]->noa;
			const CPKMatrixD envs_struc_kernels = kernels[ i ]->envs_struc( cluster_descriptors[ i ],
				training_structures[ j ]->descriptors[ i ], kernels[ i ]->kernel_hyperparameters );

			int n1 = 0; // Sparse descriptor count
			int n2 = 0; // Cluster descriptor count

			for (int k = 0; k < n_types; k++) {

				int current_count = 0;
				const int u_ind = inds[ k ];
				const int n3 = sparse_descriptors [ i ].n_clusters_by_type[ k ];
				const int n4 = cluster_descriptors[ i ].n_clusters_by_type[ k ];

				if (training_structures[ j ]->energy.GetDim() != 0) {
					kern_mat.AssignBlock( Kuf_kernels[ i ],   n3, 1, n1, label_count[ j ], u_ind,      label_count[ j ] );
					kern_mat.AssignBlock( envs_struc_kernels, n4, 1, n2, 0,                u_ind + n3, label_count[ j ] );
					current_count++;
				}

				if (training_structures[ j ]->forces.GetDim() != 0) {

					const std::vector<int> atom_indices = training_atom_indices[ j ];

					for (int a = 0; a < (int)atom_indices.size(); a++) {  // Allow adding a subset of force labels
						kern_mat.AssignBlock( Kuf_kernels[ i ],   n3, 3, n1, label_count[ j ] + current_count, u_ind,      label_count[ j ] + current_count );
						kern_mat.AssignBlock( envs_struc_kernels, n4, 3, n2, atom_indices[ a ] * 3 + 1,        u_ind + n3, label_count[ j ] + current_count );
						current_count += 3;
					}
				}

				if (training_structures[j]->stresses.GetDim() != 0) {
					kern_mat.AssignBlock( Kuf_kernels[ i ],   n3, 6, n1, label_count[ j ] + current_count, u_ind,      label_count[ j ] + current_count );
					kern_mat.AssignBlock( envs_struc_kernels, n4, 6, n2, n_atoms * 3 + 1,                  u_ind + n3, label_count[ j ] + current_count );
				}

				n1 += n3;
				n2 += n4;
			}
		}

		Kuf_kernels[ i ] = kern_mat;
	}

	PK_TIMER_STOP_2( FLARE_update_Kuf );
}



void SparseGP::add_training_structure(
		const Structure & structure, const std::vector<int> atom_indices,
		double rel_e_noise, double rel_f_noise, double rel_s_noise,
		bool no_kernel_update
	) {

	PK_TIMER_START_2( FLARE_add_training_structure );

	// Allow adding a subset of force labels
	initialize_sparse_descriptors( structure );

	const int n_atoms = structure.noa;
	const int n_energy = structure.energy.GetDim();
	int n_force = 0;
	std::vector<int> atoms;
	if (atom_indices[ 0 ] == -1) { // add all atoms
		n_force = structure.forces.GetDim();
		for (int i = 0; i < n_atoms; i++)
			atoms.push_back( i );
	} else {
		atoms = atom_indices;
		n_force = (int)atoms.size() * 3;
	}
	training_atom_indices.push_back( atoms );
	const int n_stress = structure.stresses.GetDim();
	const int n_struc_labels = n_energy + n_force + n_stress;

	// Update labels
	label_count.resize( training_structures.size() + 2 );
	label_count[ training_structures.size() + 1 ] = n_labels + n_struc_labels;
	y.ConservativeResize( n_labels + n_struc_labels );

	y.AssignSegment( structure.energy,   n_energy, 0, n_labels );
	y.AssignSegment( structure.stresses, n_stress, 0, n_labels + n_energy + n_force );

	for (int a = 0; a < (int)atoms.size(); a++)
		y.AssignSegment( structure.forces, 3, atoms[ a ] * 3, n_labels + n_energy + a * 3 );

	// Update noise
	noise_vector.ConservativeResize( n_labels + n_struc_labels );
	noise_vector.AssignSegment( CPKVectorD::Constant( n_energy, 1.0 / (energy_noise * energy_noise * rel_e_noise * rel_e_noise) ), n_energy, 0, n_labels );
	noise_vector.AssignSegment( CPKVectorD::Constant( n_force,  1.0 / (force_noise  * force_noise  * rel_f_noise * rel_f_noise) ), n_force,  0, n_labels + n_energy );
	noise_vector.AssignSegment( CPKVectorD::Constant( n_stress, 1.0 / (stress_noise * stress_noise * rel_s_noise * rel_s_noise) ), n_stress, 0, n_labels + n_energy + n_force );

	// Save "1" vector for energy, force and stress noise, for likelihood gradient calculation
	e_noise_one.ConservativeResize( n_labels + n_struc_labels );
	f_noise_one.ConservativeResize( n_labels + n_struc_labels );
	s_noise_one.ConservativeResize( n_labels + n_struc_labels );

	e_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
	f_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
	s_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );

	e_noise_one.AssignSegment( CPKVectorD::Constant( n_energy, 1.0 / (rel_e_noise * rel_e_noise) ), n_energy, 0, n_labels );
	f_noise_one.AssignSegment( CPKVectorD::Constant( n_force,  1.0 / (rel_f_noise * rel_f_noise) ), n_force,  0, n_labels + n_energy );
	s_noise_one.AssignSegment( CPKVectorD::Constant( n_stress, 1.0 / (rel_s_noise * rel_s_noise) ), n_stress, 0, n_labels + n_energy + n_force );

	inv_e_noise_one.ConservativeResize( n_labels + n_struc_labels );
	inv_f_noise_one.ConservativeResize( n_labels + n_struc_labels );
	inv_s_noise_one.ConservativeResize( n_labels + n_struc_labels );

	inv_e_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
	inv_f_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
	inv_s_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );

	inv_e_noise_one.AssignSegment( CPKVectorD::Constant( n_energy, rel_e_noise * rel_e_noise ), n_energy, 0, n_labels );
	inv_f_noise_one.AssignSegment( CPKVectorD::Constant( n_force,  rel_f_noise * rel_f_noise ), n_force,  0, n_labels + n_energy );
	inv_s_noise_one.AssignSegment( CPKVectorD::Constant( n_stress, rel_s_noise * rel_s_noise ), n_stress, 0, n_labels + n_energy + n_force );

	// Store training structure
	training_structures.push_back( &structure );
	ref_frame_ids.push_back( frame_id_counter++ ); // stable frame id that survives frame removals
	n_strucs++;


	// Update Kuf kernels
	if (!no_kernel_update) {
		CPKMatrixD envs_struc_kernels;

		for (int i = 0; i < n_kernels; i++) {

			const int n_sparse = sparse_descriptors[ i ].n_clusters;

			envs_struc_kernels = kernels[ i ]->envs_struc( sparse_descriptors[ i ], structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters );

			Kuf_kernels[ i ].ConservativeResize( n_sparse, n_labels + n_struc_labels );
			Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_energy, 0, 0, 0, n_labels );
			Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_stress, 0, 1 + n_atoms * 3, 0, n_labels + n_energy + n_force );

			// Only add forces from `atoms`
			// TODO does this work?
			for (int a = 0; a < (int)atoms.size(); a++)
				// if n_energy=0, we can not use n_energy but 1
				Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, 3, 0, 1 + atoms[ a ] * 3, 0, n_labels + n_energy + a * 3 );
		}

	// Update label count
	n_energy_labels += n_energy;
	n_force_labels  += n_force;
	n_stress_labels += n_stress;
	n_labels += n_struc_labels;


	// Update Kuf
	stack_Kuf();
	}
	else {
		n_energy_labels += n_energy;
		n_force_labels  += n_force;
		n_stress_labels += n_stress;
		n_labels += n_struc_labels;
	}

	PK_TIMER_STOP_2( FLARE_add_training_structure );
}



// void SparseGP::add_restart_training_structure(
// 		const Structure & structure, const std::vector<int> atom_indices,
// 		double rel_e_noise, double rel_f_noise, double rel_s_noise
// ) {
//
// 	PK_TIMER_START_2( FLARE_add_training_structure );
//
// 	// Allow adding a subset of force labels
// 	initialize_sparse_descriptors( structure );
//
// 	const int n_atoms = structure.noa;
// 	const int n_energy = structure.energy.GetDim();
// 	int n_force = 0;
// 	std::vector<int> atoms;
// 	if (atom_indices[ 0 ] == -1) { // add all atoms
// 		n_force = structure.forces.GetDim();
// 		for (int i = 0; i < n_atoms; i++)
// 			atoms.push_back( i );
// 	} else {
// 		atoms = atom_indices;
// 		n_force = (int)atoms.size() * 3;
// 	}
// 	training_atom_indices.push_back( atoms );
// 	const int n_stress = structure.stresses.GetDim();
// 	const int n_struc_labels = n_energy + n_force + n_stress;
//
// 	// Update labels.
// 	label_count.resize( training_structures.size() + 2 );
// 	label_count[ training_structures.size() + 1 ] = n_labels + n_struc_labels;
// 	y.ConservativeResize( n_labels + n_struc_labels );
//
// 	y.AssignSegment( structure.energy,   n_energy, 0, n_labels );
// 	y.AssignSegment( structure.stresses, n_stress, 0, n_labels + n_energy + n_force );
//
// 	for (int a = 0; a < (int)atoms.size(); a++)
// 		y.AssignSegment( structure.forces, 3, atoms[ a ] * 3, n_labels + n_energy + a * 3 );
//
// 	// Update noise.
// 	noise_vector.ConservativeResize( n_labels + n_struc_labels );
// 	noise_vector.AssignSegment( CPKVectorD::Constant( n_energy, 1.0 / (energy_noise * energy_noise * rel_e_noise * rel_e_noise) ), n_energy, 0, n_labels );
// 	noise_vector.AssignSegment( CPKVectorD::Constant( n_force,  1.0 / (force_noise  * force_noise  * rel_f_noise * rel_f_noise) ), n_force,  0, n_labels + n_energy );
// 	noise_vector.AssignSegment( CPKVectorD::Constant( n_stress, 1.0 / (stress_noise * stress_noise * rel_s_noise * rel_s_noise) ), n_stress, 0, n_labels + n_energy + n_force );
//
// 	// Save "1" vector for energy, force and stress noise, for likelihood gradient calculation
// 	e_noise_one.ConservativeResize( n_labels + n_struc_labels );
// 	f_noise_one.ConservativeResize( n_labels + n_struc_labels );
// 	s_noise_one.ConservativeResize( n_labels + n_struc_labels );
//
// 	e_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
// 	f_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
// 	s_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
//
// 	e_noise_one.AssignSegment( CPKVectorD::Constant( n_energy, 1.0 / (rel_e_noise * rel_e_noise) ), n_energy, 0, n_labels );
// 	f_noise_one.AssignSegment( CPKVectorD::Constant( n_force,  1.0 / (rel_f_noise * rel_f_noise) ), n_force,  0, n_labels + n_energy );
// 	s_noise_one.AssignSegment( CPKVectorD::Constant( n_stress, 1.0 / (rel_s_noise * rel_s_noise) ), n_stress, 0, n_labels + n_energy + n_force );
//
// 	inv_e_noise_one.ConservativeResize( n_labels + n_struc_labels );
// 	inv_f_noise_one.ConservativeResize( n_labels + n_struc_labels );
// 	inv_s_noise_one.ConservativeResize( n_labels + n_struc_labels );
//
// 	inv_e_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
// 	inv_f_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
// 	inv_s_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
//
// 	inv_e_noise_one.AssignSegment( CPKVectorD::Constant( n_energy, rel_e_noise * rel_e_noise ), n_energy, 0, n_labels );
// 	inv_f_noise_one.AssignSegment( CPKVectorD::Constant( n_force,  rel_f_noise * rel_f_noise ), n_force,  0, n_labels + n_energy );
// 	inv_s_noise_one.AssignSegment( CPKVectorD::Constant( n_stress, rel_s_noise * rel_s_noise ), n_stress, 0, n_labels + n_energy + n_force );
//
// 	// Update label count.
// 	n_energy_labels += n_energy;
// 	n_force_labels  += n_force;
// 	n_stress_labels += n_stress;
// 	n_labels += n_struc_labels;
//
// 	// Store training structure.
// 	training_structures.push_back( &structure );
// 	n_strucs++;
//
// 	PK_TIMER_STOP_2( FLARE_add_training_structure );
// }



void SparseGP::stack_Kuu() {

	PK_TIMER_START_2( FLARE_stack_Kuu );

	// Update Kuu.
	Kuu = CPKMatrixD::Zero( n_sparse, n_sparse );
	int count = 0;

	for (int i = 0; i < (int)Kuu_kernels.size(); i++) {

		const int size = Kuu_kernels[ i ].GetRows();

		Kuu.AssignBlock( Kuu_kernels[ i ], size, size, 0, 0, count, count );
		count += size;
	}

	PK_TIMER_STOP_2( FLARE_stack_Kuu );
}



void SparseGP::stack_Kuf() {

	PK_TIMER_START_2( FLARE_stack_Kuf );

	// Update Kuf kernels.
	Kuf = CPKMatrixD::Zero( n_sparse, n_labels );
	int count = 0;

	for (int i = 0; i < (int)Kuf_kernels.size(); i++) {

		const int size = Kuf_kernels[ i ].GetRows();

		Kuf.AssignBlock( Kuf_kernels[ i ], size, n_labels, 0, 0, count, 0 );
		count += size;
	}

	PK_TIMER_STOP_2( FLARE_stack_Kuf );
}



void SparseGP::update_matrices_QR( bool silent ) {

	PK_TIMER_START_2( FLARE_update_matrices_QR );

	// Store square root of noise vector.
	CPKVectorD noise_vector_sqrt( noise_vector.GetDim() );

	for (int z=0;z<noise_vector.GetDim();z++)
		noise_vector_sqrt( z ) = sqrt( noise_vector( z ) );

	// Get the inverse of Kuu from Cholesky decomposition.
	const CPKMatrixD Kuu_eye = CPKMatrixD::Identity( Kuu.GetRows(), Kuu.GetCols() );

	// Cholesky decompose Kuu.
	//Eigen::LLT<CPKMatrixD> chol( Kuu + Kuu_jitter * CPKMatrixD::Identity(Kuu.GetRows(), Kuu.GetCols()));
	//L_inv = chol.matrixL().solve(Kuu_eye);

	CPKMatrixD L;

	PK_Cholesky_Solve( PK_MatAdd( Kuu, PK_MatScale( Kuu_jitter, CPKMatrixD::Identity( Kuu.GetRows(), Kuu.GetCols() ) ) ),
		L, Kuu_eye, L_inv );

	L_diag = L_inv.GetDiagonalVector();
	Kuu_inverse = PK_MatMatMul_TN( L_inv, L_inv );

	// Form A matrix.
	//CPKMatrixD A = CPKMatrixD::Zero(Kuf.GetCols() + Kuu.GetCols(), Kuu.GetCols());
	//A.block(0, 0, Kuf.GetCols(), Kuu.GetCols()) = noise_vector_sqrt.asDiagonal() * Kuf.transpose();
	//A.block(Kuf.GetCols(), 0, Kuu.GetCols(), Kuu.GetCols()) = chol.matrixL().transpose();

	CPKMatrixD A;
	PK_Form_A_Matrix( A, Kuu, Kuf, noise_vector_sqrt, L );

	// Form b vector.
	CPKVectorD b = CPKVectorD::Zero( Kuf.GetCols() + Kuu.GetCols() );
	//b.AssignSegment( PK_MatVecMul( noise_vector_sqrt.ToDiagonalMatrix(), y ), Kuf.GetCols(), 0, 0 );
	b.AssignSegment( PK_VecVecCWMul( noise_vector_sqrt, y ), Kuf.GetCols(), 0, 0 );

	// QR decompose A.
	//Eigen::HouseholderQR<CPKMatrixD> qr(A);
	//CPKVectorD Q_b = qr.householderQ().transpose() * b;
	//R_inv = qr.matrixQR().block(0, 0, Kuu.GetCols(), Kuu.GetCols()).triangularView<Eigen::Upper>().solve(Kuu_eye);

	CPKVectorD Q_b;
	PK_QR_Stuff( A, b, Q_b, Kuu_eye, R_inv, silent );

	R_inv_diag = R_inv.GetDiagonalVector();

	//R_inv_diag.Print( 16 );

	alpha = PK_MatVecMul( R_inv, Q_b.GetSegment( 0, R_inv.GetCols() ) );
	Sigma = PK_MatMatMul_NT( R_inv, R_inv );

	/*
	y.Print( 20, "debug.txt", "y", 1.0 );
	noise_vector_sqrt.Print( 20, "debug.txt", "noise_vector_sqrt", 1.0 );
	Kuu.Print( 20, 20, "debug.txt", "Kuu", 1.0 );
	Kuf.Print( 20, 20, "debug.txt", "Kuf", 1.0 );
	L_inv.Print( 20, 20, "debug.txt", "L_inv", 1.0 );
	A.Print( 20, 20, "debug.txt", "A", 1.0 );
	R_inv.Print( 20, 20, "debug.txt", "R_inv", 1.0 );
	b.Print( 20, "debug.txt", "b", 1.0 );
	Q_b.Print( 20, "debug.txt", "Q_b", 1.0 );
	alpha.Print( 20, "debug.txt", "alpha", 1.0 );
	Sigma.Print( 20, 20, "debug.txt", "Sigma", 1.0 );
	*/

	PK_TIMER_STOP_2( FLARE_update_matrices_QR );
}



void SparseGP::update_matrices_QR2( bool silent ) {

	PK_TIMER_START_2( FLARE_update_matrices_QR2 );

	// Store square root of noise vector.
	CPKVectorD noise_vector_sqrt( noise_vector.GetDim() );

	for (int z=0;z<noise_vector.GetDim();z++)
		noise_vector_sqrt( z ) = sqrt( noise_vector( z ) );

	// Get the inverse of Kuu from Cholesky decomposition.
	const CPKMatrixD Kuu_eye = CPKMatrixD::Identity( Kuu.GetRows(), Kuu.GetCols() );

	// Cholesky decompose Kuu.
	//Eigen::LLT<CPKMatrixD> chol( Kuu + Kuu_jitter * CPKMatrixD::Identity(Kuu.GetRows(), Kuu.GetCols()));
	//L_inv = chol.matrixL().solve(Kuu_eye);

	CPKMatrixD L;

	PK_Cholesky_Solve( PK_MatAdd( Kuu, PK_MatScale( Kuu_jitter, CPKMatrixD::Identity( Kuu.GetRows(), Kuu.GetCols() ) ) ), L, Kuu_eye, L_inv );

	L_diag = L_inv.GetDiagonalVector();
	Kuu_inverse = PK_MatMatMul_TN( L_inv, L_inv );
	PK_QR_Stuff2( Kuu, Kuf, noise_vector,y, alpha, Sigma, R_inv_diag, silent );
	//R_inv_diag.Print( 16 );

	/*
	// New "Direct" QR decomposition
	//CPKMatrixD mykernel_1 = PK_MatMatMatMul(Kuf, noise_vector.ToDiagonalMatrix(), Kuf.Transpose());
	//std::cout << mykernel_1.GetRows() << " " << mykernel_1.GetCols() << std::cout;
	//CPKMatrixD mykernel = PK_MatAdd(Kuu, mykernel_1);
	CPKMatrixD mykernel = PK_MatAdd(Kuu, PK_MatMatMatMul(Kuf, noise_vector.ToDiagonalMatrix(), Kuf.Transpose()));
	CPKVectorD Q_b;
	CPKVectorD b = PK_MatVecMul(noise_vector.ToDiagonalMatrix(), y);
	b = PK_MatVecMul(Kuf, b);
	PK_QR_Stuff2( mykernel, b, Q_b, Kuu_eye, R_inv );
	R_inv_diag = R_inv.GetDiagonalVector();

	alpha = PK_MatVecMul( R_inv, Q_b );
	Sigma = PK_MatMatMul_NT( R_inv, R_inv );
	*/

	PK_TIMER_STOP_2( FLARE_update_matrices_QR2 );
}



void SparseGP::predict_mean( Structure & test_structure ) {

	PK_TIMER_START_2( FLARE_predict_mean );

	if (L_inv.GetRows() != Kuu.GetRows()) {
		pkprintf_err( "\nSparseGP::predict_mean(): Error: L_inv must be up to date to make predictions. Please call update_matrices_QR and try again.\n\n" );
		PKABORT;
	}

	const int n_atoms = test_structure.noa;
	const int n_out = 1 + 3 * n_atoms + 6;

	CPKMatrixD kernel_mat = CPKMatrixD::Zero( n_sparse, n_out );
	int count = 0;

	for (int i = 0; i < (int)Kuu_kernels.size(); i++) {

		const int size = Kuu_kernels[ i ].GetRows();

		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters ),
			size, n_out, 0, 0, count, 0 );

		count += size;
	}

	test_structure.mean_efs = PK_MatVecMul_T( kernel_mat, alpha );

	PK_TIMER_STOP_2( FLARE_predict_mean );
}



void SparseGP::predict_local_uncertainties( Structure & test_structure ) {

	PK_TIMER_START_2( FLARE_predict_local_uncert );

	if (L_inv.GetRows() != Kuu.GetRows()) {
		pkprintf_err( "\nSparseGP::predict_local_uncertainties(): Error: L_inv must be up to date to make predictions. Please call update_matrices_QR and try again.\n\n" );
		PKABORT;
	}

	const int n_atoms = test_structure.noa;
	const int n_out = 1 + 3 * n_atoms + 6;

	CPKMatrixD kernel_mat = CPKMatrixD::Zero( n_sparse, n_out );
	int count = 0;

	for (int i = 0; i < (int)Kuu_kernels.size(); i++) {

		const int size = Kuu_kernels[ i ].GetRows();

		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters),
			size, n_out, 0, 0, count, 0 );

		count += size;
	}

	test_structure.mean_efs = PK_MatVecMul_T( kernel_mat, alpha );

	const std::vector<CPKVectorD> local_uncertainties = compute_cluster_uncertainties( test_structure );
	test_structure.local_uncertainties = local_uncertainties;

	PK_TIMER_STOP_2( FLARE_predict_local_uncert );
}



void SparseGP::predict_SOR( Structure & test_structure ) {

	PK_TIMER_START_2( FLARE_predict_SOR );

	if (L_inv.GetRows() != Kuu.GetRows()) {
		pkprintf_err( "\nSparseGP::predict_SOR(): Error: L_inv must be up to date to make predictions. Please call update_matrices_QR and try again.\n\n" );
		PKABORT;
	}

	const int n_atoms = test_structure.noa;
	const int n_out = 1 + 3 * n_atoms + 6;

	CPKMatrixD kernel_mat = CPKMatrixD::Zero( n_sparse, n_out );
	int count = 0;

	for (int i = 0; i < (int)Kuu_kernels.size(); i++) {

		const int size = Kuu_kernels[ i ].GetRows();

		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters ),
			size, n_out, 0, 0, count, 0 );

		count += size;
	}

	test_structure.mean_efs = PK_MatVecMul_T( kernel_mat, alpha );

	const CPKMatrixD variance_sqrt = PK_MatMatMul_TN( kernel_mat, R_inv );

	// test_structure.variance_efs = PK_MatMatMul_NT( variance_sqrt, variance_sqrt ).GetDiagonalVector();
	test_structure.variance_efs = PK_MatMatMul_NT_Diag( variance_sqrt, variance_sqrt ); // This should be faster

	PK_TIMER_STOP_2( FLARE_predict_SOR );
}



void SparseGP::predict_multiple( Structure & test_structure, bool mean, bool local, bool sor ) {

	PK_TIMER_START_2( FLARE_predict_multiple );

	if (L_inv.GetRows() != Kuu.GetRows()) {
		pkprintf_err( "\nSparseGP::predict_multiple(): Error: L_inv must be up to date to make predictions. Please call update_matrices_QR and try again.\n\n" );
		PKABORT;
	}

	const int n_atoms = test_structure.noa;
	const int n_out = 1 + 3 * n_atoms + 6;

	CPKMatrixD kernel_mat = CPKMatrixD::Zero( n_sparse, n_out );
	int count = 0;

	for (int i = 0; i < (int)Kuu_kernels.size(); i++) {

		const int size = Kuu_kernels[ i ].GetRows();

		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters),
			size, n_out, 0, 0, count, 0 );

		count += size;
	}

	if (mean)
		test_structure.mean_efs = PK_MatVecMul_T( kernel_mat, alpha );

	if (local) {
		const std::vector<CPKVectorD> local_uncertainties = compute_cluster_uncertainties( test_structure );
		test_structure.local_uncertainties = local_uncertainties;
	}

	if (sor) {
		const CPKMatrixD variance_sqrt = PK_MatMatMul_TN( kernel_mat, R_inv );
		// test_structure.variance_efs = PK_MatMatMul_NT( variance_sqrt, variance_sqrt ).GetDiagonalVector();
		test_structure.variance_efs = PK_MatMatMul_NT_Diag( variance_sqrt, variance_sqrt );
	}

	PK_TIMER_STOP_2( FLARE_predict_multiple );
}



void SparseGP::predict_DTC( Structure & test_structure ) {

	PK_TIMER_START_2( FLARE_predict_DTC );

	if (L_inv.GetRows() != Kuu.GetRows()) {
		pkprintf_err( "\nSparseGP::predict_DTC(): Error: L_inv must be up to date to make predictions. Please call update_matrices_QR and try again.\n\n" );
		PKABORT;
	}

	const int n_atoms = test_structure.noa;
	const int n_out = 1 + 3 * n_atoms + 6;

	CPKMatrixD kernel_mat = CPKMatrixD::Zero( n_sparse, n_out );
	int count = 0;

	for (int i = 0; i < (int)Kuu_kernels.size(); i++) {

		const int size = Kuu_kernels[ i ].GetRows();

		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters ),
			size, n_out, 0, 0, count, 0 );

		count += size;
	}

	test_structure.mean_efs = PK_MatVecMul_T( kernel_mat, alpha );

	// Compute variances.
	CPKVectorD K_self = CPKVectorD::Zero( n_out );

	for (int i = 0; i < n_kernels; i++)
		K_self = PK_VecAdd( K_self, kernels[ i ]->self_kernel_struc( test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters ) );

	// const CPKVectorD Q_self = PK_MatMatMatMul_TNN( kernel_mat, Kuu_inverse, kernel_mat ).GetDiagonalVector();
	// Q_self = diag( kernel_mat^T * Kuu_inverse * kernel_mat )
	const CPKVectorD Q_self = PK_MatMatMul_TN_Diag( kernel_mat, PK_MatMatMul( Kuu_inverse, kernel_mat ) );

	// const CPKVectorD V_SOR = PK_MatMatMatMul_TNN( kernel_mat, Sigma, kernel_mat ).GetDiagonalVector();
	// V_SOR = diag( kernel_mat^T * Sigma * kernel_mat )
	const CPKVectorD V_SOR = PK_MatMatMul_TN_Diag( kernel_mat, PK_MatMatMul( Sigma, kernel_mat ) );

	test_structure.variance_efs = PK_VecAdd( PK_VecDiff( K_self, Q_self ), V_SOR );

	PK_TIMER_STOP_2( FLARE_predict_DTC );
}



void SparseGP::compute_likelihood_stable() {

	PK_TIMER_START_2( FLARE_compute_lkh_stable );
	pkprintf( "function called\n" );
	// Compute inverse of Qff from Sigma.
	//const CPKMatrixD noise_diag = noise_vector.ToDiagonalMatrix();

	/*
	pkprintf( "@ Debug Likelihood\n" );
	pkprintf( "@ y = " );
	for (int z=0;z<10;z++)
		pkprintf( "  %f", y(z) );
	pkprintf( "  ..." );
	for (int z=0;z<10;z++)
		pkprintf( "  %f", y( z+y.GetDim()-10 ) );
	pkprintf( "\n" );
	const CPKVectorD tv = PK_MatVecMul_T( Kuf, alpha );
	pkprintf( "@ tv = " );
	for (int z=0;z<10;z++)
		pkprintf( "  %f", tv(z) );
	pkprintf( "  ..." );
	for (int z=0;z<10;z++)
		pkprintf( "  %f", tv( z+tv.GetDim()-10 ) );
	pkprintf( "\n" );
	pkprintf( "@ noise = " );
	for (int z=0;z<10;z++)
		pkprintf( "  %f", noise_vector(z) );
	pkprintf( "  ..." );
	for (int z=0;z<10;z++)
		pkprintf( "  %f", noise_vector( z+noise_vector.GetDim()-10 ) );
	pkprintf( "\n" );
	*/

	/*
	pkprintf( "@ DotP (%d):\n", y.GetDim() );
	const CPKVectorD tv2 = PK_MatVecMul( noise_diag, PK_VecDiff( y, PK_MatVecMul_T( Kuf, alpha ) ) );
	for (int z=0;z<y.GetDim();z++)
		pkprintf( " + %12.3f  ( = %12.3f * %12.3f )\n", y(z)*tv2(z), y(z), tv2(z) );
	*/

	//data_fit = -(1.0 / 2.0) * PK_DotP( y, PK_MatVecMul( noise_diag, PK_VecDiff( y, PK_MatVecMul_T( Kuf, alpha ) ) ) );
	data_fit = -(1.0 / 2.0) * PK_DotP( y, PK_VecVecCWMul( noise_vector, PK_VecDiff( y, PK_MatVecMul_T( Kuf, alpha ) ) ) ) / SQR( m_fEnergyUnitFactor );

	constant_term = -(1.0 / 2.0) * n_labels * log( 2.0 * M_PI );

	// Compute complexity penalty.
	double noise_det = 0;
	for (int i = 0; i < noise_vector.GetDim(); i++)
		noise_det += log( noise_vector( i ) );

	double Kuu_inv_det = 0;
	for (int i = 0; i < L_diag.GetDim(); i++)
		Kuu_inv_det -= 2.0 * log( abs( L_diag( i ) ) );

	double sigma_inv_det = 0;
	for (int i = 0; i < R_inv_diag.GetDim(); i++)
		sigma_inv_det += 2.0 * log( abs( R_inv_diag( i ) ) );

	complexity_penalty = (1.0 / 2.0) * (noise_det + Kuu_inv_det + sigma_inv_det);

	//pkprintf( "@ compute_likelihood_stable() Components: %f  %f  %f\n",
	//	complexity_penalty, data_fit, constant_term );

	//pkprintf( "like comp data %f %f\n", complexity_penalty, data_fit );
	//pkprintf( "noise_det Kuu_inv_det sigma_inv_det %f %f %f\n", noise_det, Kuu_inv_det, sigma_inv_det );

	log_marginal_likelihood = complexity_penalty + data_fit + constant_term;

	PK_TIMER_STOP_2( FLARE_compute_lkh_stable );
}



double SparseGP::compute_likelihood_gradient_stable( bool precomputed_KnK ) {

	PK_TIMER_START_2( FLARE_compute_lkh_grad_stable );

	// Compute training data fitting loss
	const CPKVectorD K_alpha = PK_MatVecMul_T( Kuf, alpha );
	const CPKVectorD y_K_alpha = PK_VecDiff( y, K_alpha );

	data_fit = -(1.0 / 2.0) * PK_DotP( y, PK_VecVecCWMul( noise_vector, y_K_alpha ) ) / SQR( m_fEnergyUnitFactor );

	constant_term = -(1.0 / 2.0) * n_labels * log( 2.0 * M_PI );

	// Compute complexity penalty.
	double noise_det = 0;
	for (int i = 0; i < noise_vector.GetDim(); i++)
		noise_det += log( noise_vector( i ) );

	assert( L_diag.GetDim() == R_inv_diag.GetDim() );
	double Kuu_inv_det = 0;
	double sigma_inv_det = 0;

	//std::cout << "Sigma: " << Sigma.GetCols() << std::endl;
//PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < L_diag.GetDim(); i++) {
		Kuu_inv_det -= 2.0 * log( abs( L_diag( i ) ) );
		sigma_inv_det += 2.0 * log( abs( R_inv_diag( i ) ) );
	}

	//const CPKMatrixD Sigma_eye = CPKMatrixD::Identity( Sigma.GetRows(), Sigma.GetCols() );
	//       // QR decompose A.
	////Eigen::HouseholderQR<CPKMatrixD> qr(A);
	//		//CPKVectorD Q_b = qr.householderQ().transpose() * b;
	//		//R_inv = qr.matrixQR().block(0, 0, Kuu.GetCols(), Kuu.GetCols()).triangularView<Eigen::Upper>().solve(Kuu_eye);
	//
	//	CPKVectorD Q_b;
	//	PK_QR_Stuff( A, b, Q_b, Sigma_eye, R_inv);

	complexity_penalty = (1.0 / 2.0) * (noise_det + Kuu_inv_det + sigma_inv_det);
	log_marginal_likelihood = complexity_penalty + data_fit + constant_term;

	// Compute Kuu and Kuf matrices and gradients.
	const int n_hyps_total = (int)hyperparameters.size();

	std::vector<CPKMatrixD> Kuu_grad, Kuf_grad, Kuu_grads, Kuf_grads;

	int n_hyps, hyp_index = 0;
	std::vector<double> hyps_curr;

	int count = 0;
	CPKVectorD complexity_grad = CPKVectorD::Zero( n_hyps_total );
	CPKVectorD datafit_grad = CPKVectorD::Zero( n_hyps_total );
	likelihood_gradient = CPKVectorD::Zero( n_hyps_total );

	for (int i = 0; i < n_kernels; i++) {

		n_hyps = (int)kernels[i]->kernel_hyperparameters.size();

		hyps_curr = std::vector<double>( n_hyps );
		for (int z=0;z<n_hyps;z++)
			hyps_curr[ z ] = hyperparameters[ hyp_index + z ];

		const int size = Kuu_kernels[i].GetRows();

		Kuu_grad = kernels[i]->Kuu_grad( sparse_descriptors[ i ], Kuu_kernels[ i ], hyps_curr );
		if (!precomputed_KnK)
			Kuf_grad = kernels[ i ]->Kuf_grad( sparse_descriptors[ i ], training_structures, i, Kuf_kernels[ i ], hyps_curr );

		CPKMatrixD Kuu_i = Kuu_grad[ 0 ];

		for (int j = 0; j < n_hyps; j++) {

			Kuu_grads.push_back( CPKMatrixD::Zero( n_sparse, n_sparse ) );

			Kuu_grads[ hyp_index + j ].AssignBlock( Kuu_grad[ j + 1 ], size, size, 0, 0, count, count );

			if (!precomputed_KnK) {
				Kuf_grads.push_back( CPKMatrixD::Zero( n_sparse, n_labels ) );
				Kuf_grads[ hyp_index + j ].AssignBlock( Kuf_grad[ j + 1 ], size, n_labels, 0, 0, count, 0 );
			}

			// Compute Pi matrix and save as an intermediate variable for derivative of complexity
			CPKMatrixD dK_noise_K;
			if (precomputed_KnK) {
				dK_noise_K = compute_dKnK( i );
			} else {
				//const CPKMatrixD noise_diag = noise_vector.ToDiagonalMatrix();
				//dK_noise_K = PK_MatMatMatMul_NNT( Kuf_grads[ hyp_index + j ], noise_diag, Kuf );
				dK_noise_K = PK_MatDiagMatMul_NNT( Kuf_grads[ hyp_index + j ], noise_vector, Kuf );
			}

			const CPKMatrixD Pi_mat = PK_MatAdd( dK_noise_K, PK_MatAdd( dK_noise_K.Transpose(), Kuu_grads[ hyp_index + j ] ) );

			// Derivative of complexity over sigma
			// TODO: the 2nd term is not very stable numerically, because dK_noise_K is very large, and Kuu_grads is small
			complexity_grad( hyp_index + j ) += 1.0/2.0 * PK_MatMatMul( Kuu_i.Inverse(), Kuu_grad[ j + 1 ] ).Trace() - 1.0/2.0 * PK_MatMatMul( Pi_mat, Sigma ).Trace();

			// Derivative of data_fit over sigma
			CPKVectorD dK_alpha;
			if (precomputed_KnK) {
				CPKMatrixD dKuf = CPKMatrixD::Zero( n_sparse, n_labels );
				dKuf.AssignBlock( Kuf, size, n_labels, count, 0, count, 0 );
				dK_alpha = PK_VecScale( (2.0 / hyps_curr[ j ]), PK_MatVecMul_T( dKuf, alpha ) );
			} else
				dK_alpha = PK_MatVecMul_T( Kuf_grads[ hyp_index + j ], alpha );

			datafit_grad( hyp_index + j ) += PK_DotP( dK_alpha, PK_VecVecCWMul( noise_vector, y_K_alpha) ) / SQR( m_fEnergyUnitFactor );
			datafit_grad( hyp_index + j ) += -1.0/2.0 * PK_DotP( alpha, PK_MatVecMul( Kuu_grads[ hyp_index + j ] , alpha ) ) / SQR( m_fEnergyUnitFactor );

			//pkprintf( "@ %d %f %f\n", hyp_index + j, complexity_grad( hyp_index + j ), datafit_grad( hyp_index + j ) );
			likelihood_gradient( hyp_index + j ) += complexity_grad( hyp_index + j ) + datafit_grad( hyp_index + j );
		}

		count += size;
		hyp_index += n_hyps;
	}

	//pkprintf( "@@ %d\n", hyp_index );

	// Derivative of complexity over noise
	const double en3 = energy_noise * energy_noise * energy_noise;
	const double fn3 = force_noise  * force_noise  * force_noise;
	const double sn3 = stress_noise * stress_noise * stress_noise;

	compute_KnK( precomputed_KnK );
	complexity_grad( hyp_index     ) = - n_energy_labels / energy_noise + PK_MatMatMul( KnK_e, Sigma ).Trace() / en3;
	complexity_grad( hyp_index + 1 ) = - n_force_labels  / force_noise  + PK_MatMatMul( KnK_f, Sigma ).Trace() / fn3;
	complexity_grad( hyp_index + 2 ) = - n_stress_labels / stress_noise + PK_MatMatMul( KnK_s, Sigma ).Trace() / sn3;

	// Derivative of data_fit over noise
	datafit_grad( hyp_index     ) = PK_DotP( y_K_alpha, PK_VecVecCWMul( e_noise_one, y_K_alpha ) );
	datafit_grad( hyp_index     ) /= en3 * SQR( m_fEnergyUnitFactor );
	datafit_grad( hyp_index + 1 ) = PK_DotP( y_K_alpha, PK_VecVecCWMul( f_noise_one, y_K_alpha ) );
	datafit_grad( hyp_index + 1 ) /= fn3 * SQR( m_fEnergyUnitFactor );
	datafit_grad( hyp_index + 2 ) = PK_DotP( y_K_alpha, PK_VecVecCWMul( s_noise_one, y_K_alpha ) );
	datafit_grad( hyp_index + 2 ) /= sn3 * SQR( m_fEnergyUnitFactor );

	likelihood_gradient( hyp_index     ) += complexity_grad( hyp_index     ) + datafit_grad( hyp_index     );
	likelihood_gradient( hyp_index + 1 ) += complexity_grad( hyp_index + 1 ) + datafit_grad( hyp_index + 1 );
	likelihood_gradient( hyp_index + 2 ) += complexity_grad( hyp_index + 2 ) + datafit_grad( hyp_index + 2 );

	PK_TIMER_STOP_2( FLARE_compute_lkh_grad_stable );

	return log_marginal_likelihood;
}



void SparseGP::precompute_KnK() {

	// For NormalizedDotProduct kernel, since the signal variance is just a prefactor, we can
	// save some intermediate matrices without the prefactor. Here we save
	// Kuf * energy_noise_vector_one * Kfu / sig^4
	Kuf_e_noise_Kfu.clear();
	Kuf_f_noise_Kfu.clear();
	Kuf_s_noise_Kfu.clear();

	for (int i = 0; i < n_kernels; i++) {

		const std::vector<double> hyps_i = kernels[ i ]->kernel_hyperparameters;
		assert( hyps_i.size() == 1 );

		for (int j = 0; j < n_kernels; j++) {

			const std::vector<double> hyps_j = kernels[ j ]->kernel_hyperparameters;
			assert( hyps_j.size() == 1 );

			const double sig4 = hyps_i[ 0 ] * hyps_i[ 0 ] * hyps_j[ 0 ] * hyps_j[ 0 ];

			//Kuf_e_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatMatMatMul_NNT( Kuf_kernels[ i ], e_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
			//Kuf_f_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatMatMatMul_NNT( Kuf_kernels[ i ], f_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
			//Kuf_s_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatMatMatMul_NNT( Kuf_kernels[ i ], s_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
			Kuf_e_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatDiagMatMul_NNT( Kuf_kernels[ i ], e_noise_one, Kuf_kernels[ j ] ) ) );
			Kuf_f_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatDiagMatMul_NNT( Kuf_kernels[ i ], f_noise_one, Kuf_kernels[ j ] ) ) );
			Kuf_s_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatDiagMatMul_NNT( Kuf_kernels[ i ], s_noise_one, Kuf_kernels[ j ] ) ) );
		}
	}
}



void SparseGP::compute_KnK( bool precomputed ) {

	// Compute Kuf * noise_vector * Kfu separately for energy, force and stress noises
	if (precomputed) {

		KnK_e = CPKMatrixD::Zero( n_sparse, n_sparse );
		KnK_f = CPKMatrixD::Zero( n_sparse, n_sparse );
		KnK_s = CPKMatrixD::Zero( n_sparse, n_sparse );

		int count_i = 0, count_ij = 0;

		for (int i = 0; i < n_kernels; i++) {

			const std::vector<double> hyps_i = kernels[ i ]->kernel_hyperparameters;
			assert( hyps_i.size() == 1 );
			const int size_i = Kuu_kernels[ i ].GetRows();
			int count_j = 0;

			for (int j = 0; j < n_kernels; j++) {

				const std::vector<double> hyps_j = kernels[ j ]->kernel_hyperparameters;
				assert( hyps_j.size() == 1 );
				const int size_j = Kuu_kernels[ j ].GetRows();

				const double sig4 = hyps_i[ 0 ] * hyps_i[ 0 ] * hyps_j[ 0 ] * hyps_j[ 0 ];

				KnK_e.AssignBlock( PK_MatScale( sig4, Kuf_e_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
				KnK_f.AssignBlock( PK_MatScale( sig4, Kuf_f_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
				KnK_s.AssignBlock( PK_MatScale( sig4, Kuf_s_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );

				count_ij += 1;
				count_j += size_j;
			}

			count_i += size_i;
		}

	} else {

		//KnK_e = PK_MatMatMatMul_NNT( Kuf, e_noise_one.ToDiagonalMatrix(), Kuf );
		//KnK_f = PK_MatMatMatMul_NNT( Kuf, f_noise_one.ToDiagonalMatrix(), Kuf );
		//KnK_s = PK_MatMatMatMul_NNT( Kuf, s_noise_one.ToDiagonalMatrix(), Kuf );
		KnK_e = PK_MatDiagMatMul_NNT( Kuf, e_noise_one );
		KnK_f = PK_MatDiagMatMul_NNT( Kuf, f_noise_one );
		KnK_s = PK_MatDiagMatMul_NNT( Kuf, s_noise_one );
	}
}



CPKMatrixD SparseGP::compute_dKnK( int i ) {

	CPKMatrixD dKnK = CPKMatrixD::Zero( n_sparse, n_sparse );

	int count_ij = i * n_kernels;
	std::vector<double> hyps_i = kernels[ i ]->kernel_hyperparameters;
	assert( hyps_i.size() == 1 );

	int count_i = 0;
	for (int r = 0; r < i; r++)
		count_i += Kuu_kernels[ r ].GetRows();

	const int size_i = Kuu_kernels[ i ].GetRows();

	int count_j = 0;

	for (int j = 0; j < n_kernels; j++) {

		const std::vector<double> hyps_j = kernels[ j ]->kernel_hyperparameters;
		assert( hyps_j.size() == 1 );
		const int size_j = Kuu_kernels[ j ].GetRows();

		const double sig3 = 2.0 * hyps_i[ 0 ] * hyps_j[ 0 ] * hyps_j[ 0 ];
		const double sig3e = sig3 / (energy_noise * energy_noise);
		const double sig3f = sig3 / (force_noise  * force_noise );
		const double sig3s = sig3 / (stress_noise * stress_noise);

		dKnK.AddBlock( PK_MatScale( sig3e, Kuf_e_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
		dKnK.AddBlock( PK_MatScale( sig3f, Kuf_f_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
		dKnK.AddBlock( PK_MatScale( sig3s, Kuf_s_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );

		count_ij++;
		count_j += size_j;
	}

	return dKnK;
}



void SparseGP::compute_likelihood() {

	pkprintf_err( "\nSparseGP::compute_likelihood(): Currently not implemented.\n\n" );
	PKABORT;

/*	if (n_labels == 0) {
		pkprintf_err( PK_COL_PINK, "\nSparseGP::compute_likelihood(): Warning: The likelihood is being computed without any labels in the training set. The result won't be meaningful.\n\n" );
		return;
	}

	// Construct noise vector.
	//CPKVectorD noise = 1.0 / noise_vector.array();
	CPKVectorD noise( noise_vector.GetDim() );
	for (int z=0;z<noise_vector.GetDim();z++)
			noise(z) = 1.0 / noise_vector(z);

	//CPKMatrixD Qff_plus_lambda =
	//    Kuf.transpose() * Kuu_inverse * Kuf +
	//    noise.asDiagonal() * CPKMatrixD::Identity(n_labels, n_labels);

	CPKMatrixD Qff_plus_lambda = PK_MatAdd(
			PK_MatMatMatMul_TNN( Kuf, Kuu_inverse, Kuf ),
			PK_MatMatMul( noise.ToDiagonalMatrix(), CPKMatrixD::Identity(n_labels, n_labels) ) );

	// Decompose the matrix. Use QR decomposition instead of LLT/LDLT because Qff
	// becomes nonpositive when the training set is large.
	Eigen::ColPivHouseholderQR<CPKMatrixD> qr(Qff_plus_lambda);
	CPKVectorD Q_inv_y = qr.solve(y);
	CPKMatrixD qr_mat = qr.matrixQR();
	// Compute the complexity penalty.
	complexity_penalty = 0;
	for (int i = 0; i < qr_mat.GetRows(); i++) {
		complexity_penalty += -log(abs(qr_mat(i, i)));
	}
	complexity_penalty /= 2;

	double half = 1.0 / 2.0;
	//data_fit = -half * y.transpose() * Q_inv_y;
	data_fit = -half * PK_DotP( y, Q_inv_y );
	constant_term = -half * n_labels * log(2 * M_PI);
	log_marginal_likelihood = complexity_penalty + data_fit + constant_term;*/
}



double SparseGP::compute_likelihood_gradient( const std::vector<double> & hyperparameters ) {

	UNUSED(hyperparameters);

	pkprintf_err( "\nSparseGP::compute_likelihood_gradient(): Currently not implemented.\n\n" );
	PKABORT;

/*	// Compute Kuu and Kuf matrices and gradients.
	int n_hyps_total = (int)hyperparameters.size();

	CPKMatrixD Kuu_mat = CPKMatrixD::Zero(n_sparse, n_sparse);
	CPKMatrixD Kuf_mat = CPKMatrixD::Zero(n_sparse, n_labels);

	std::vector<CPKMatrixD> Kuu_grad, Kuf_grad, Kuu_grads, Kuf_grads;

	int n_hyps, hyp_index = 0, grad_index = 0;
	std::vector<double> hyps_curr;

	int count = 0;
	for (int i = 0; i < n_kernels; i++) {
		n_hyps = (int)kernels[i]->kernel_hyperparameters.size();
		hyps_curr = hyperparameters.GetSegment( hyp_index, n_hyps );
		int size = Kuu_kernels[i].GetRows();

		Kuu_grad = kernels[i]->Kuu_grad(sparse_descriptors[i], Kuu_kernels[i], hyps_curr);
		Kuf_grad = kernels[i]->Kuf_grad(sparse_descriptors[i], training_structures,
										i, Kuf_kernels[i], hyps_curr);

		//Kuu_mat.block(count, count, size, size) = Kuu_grad[0];
		//Kuf_mat.block(count, 0, size, n_labels) = Kuf_grad[0];
		Kuu_mat.AssignBlock( Kuu_grad[0], size, size, 0, 0, count, count );
		Kuf_mat.AssignBlock( Kuf_grad[0], size, n_labels, 0, 0, count, 0 );

		for (int j = 0; j < n_hyps; j++) {
			Kuu_grads.push_back(CPKMatrixD::Zero(n_sparse, n_sparse));
			Kuf_grads.push_back(CPKMatrixD::Zero(n_sparse, n_labels));

			//Kuu_grads[hyp_index + j].block(count, count, size, size) = Kuu_grad[j + 1];
			//Kuf_grads[hyp_index + j].block(count, 0, size, n_labels) = Kuf_grad[j + 1];
			Kuu_grads[hyp_index + j].AssignBlock( Kuu_grad[j + 1], size, size, 0, 0, count, count );
			Kuf_grads[hyp_index + j].AssignBlock( Kuf_grad[j + 1], size, n_labels, 0, 0, count, 0 );
		}

		count += size;
		hyp_index += n_hyps;
	}

	//CPKMatrixD Kuu_inverse = (Kuu_mat + Kuu_jitter * CPKMatrixD::Identity(Kuu.GetRows(), Kuu.GetCols())).inverse();
	CPKMatrixD Kuu_inverse = PK_MatAdd( Kuu_mat, PK_MatScale( Kuu_jitter, CPKMatrixD::Identity(Kuu.GetRows(), Kuu.GetCols())).Inverse() );

	// Construct updated noise vector and gradients.
	double sigma_e = hyperparameters[hyp_index];
	double sigma_f = hyperparameters[hyp_index + 1];
	double sigma_s = hyperparameters[hyp_index + 2];

	CPKVectorD noise_vec = PK_VecAdd(
			PK_VecScale( sigma_e * sigma_e, inv_e_noise_one ),
			PK_VecScale( sigma_f * sigma_f, inv_f_noise_one ),
			PK_VecScale( sigma_s * sigma_s, inv_s_noise_one ) );
	CPKVectorD e_noise_grad = PK_VecScale( 2 * sigma_e, inv_e_noise_one );
	CPKVectorD f_noise_grad = PK_VecScale( 2 * sigma_f, inv_f_noise_one );
	CPKVectorD s_noise_grad = PK_VecScale( 2 * sigma_s, inv_s_noise_one );

	// Compute Qff and Qff grads.
	//CPKMatrixD Qff_plus_lambda =
	//    Kuf_mat.transpose() * Kuu_inverse * Kuf_mat +
	//    noise_vec.asDiagonal() * CPKMatrixD::Identity(n_labels, n_labels);
	CPKMatrixD Qff_plus_lambda =
			PK_MatAdd(
					PK_MatMatMatMul_TNN( Kuf_mat, Kuu_inverse, Kuf_mat ),
					PK_MatMatMul( noise_vec.ToDiagonalMatrix(), CPKMatrixD::Identity(n_labels, n_labels) )
			);

	std::vector<CPKMatrixD> Qff_grads;
	grad_index = 0;
	for (int i = 0; i < n_kernels; i++) {
		n_hyps = (int)kernels[i]->kernel_hyperparameters.size();
		for (int j = 0; j < n_hyps; j++) {
	//   Qff_grads.push_back(
	//       Kuf_grads[grad_index].transpose() * Kuu_inverse * Kuf_mat -
	//       Kuf_mat.transpose() * Kuu_inverse * Kuu_grads[grad_index] *
	//           Kuu_inverse * Kuf_mat +
	//       Kuf_mat.transpose() * Kuu_inverse * Kuf_grads[grad_index]);
			Qff_grads.push_back(
					PK_MatDiff(
							PK_MatMatMatMul_TNN( Kuf_grads[grad_index], Kuu_inverse, Kuf_mat ),
							PK_MatAdd(
									PK_MatMatMatMatMatMul_TNNNN( Kuf_mat, Kuu_inverse, Kuu_grads[grad_index], Kuu_inverse, Kuf_mat ),
									PK_MatMatMatMul_TNN( Kuf_mat, Kuu_inverse, Kuf_grads[grad_index])
							)
					)
			);

			grad_index++;
		}
	}

	Qff_grads.push_back( PK_MatMatMul( e_noise_grad.ToDiagonalMatrix(), CPKMatrixD::Identity(n_labels, n_labels) ) );
	Qff_grads.push_back( PK_MatMatMul( f_noise_grad.ToDiagonalMatrix(), CPKMatrixD::Identity(n_labels, n_labels) ) );
	Qff_grads.push_back( PK_MatMatMul( s_noise_grad.ToDiagonalMatrix(), CPKMatrixD::Identity(n_labels, n_labels) ) );

	// Perform LU decomposition inplace and compute the inverse.
	Eigen::PartialPivLU<Eigen::Ref<CPKMatrixD> > lu(Qff_plus_lambda);
	CPKMatrixD Qff_inverse = lu.inverse();

	// Compute log determinant from the diagonal of U.
	complexity_penalty = 0;
#PK_PRAGMA_OMP( "omp parallel for reduction(+:complexity_penalty)" )
	for (int i = 0; i < Qff_plus_lambda.GetRows(); i++) {
		complexity_penalty += -log(abs(Qff_plus_lambda(i, i)));
	}
	complexity_penalty /= 2;

	// Compute log marginal likelihood.
	CPKVectorD Q_inv_y = PK_MatVecMul( Qff_inverse, y );
	//data_fit = -(1.0 / 2.0) * PK_MatVecMul( y.Transpose(), Q_inv_y )( 0 );
	data_fit = -(1.0 / 2.0) * PK_DotP( y, Q_inv_y );
	constant_term = -n_labels * log(2 * M_PI) / 2;
	log_marginal_likelihood = complexity_penalty + data_fit + constant_term;

	// Compute likelihood gradient.
	likelihood_gradient = CPKVectorD::Zero(n_hyps_total);
	CPKMatrixD Qff_inv_grad;
	for (int i = 0; i < n_hyps_total; i++) {
		Qff_inv_grad = PK_MatMatMul( Qff_inverse, Qff_grads[i] );
		double complexity_grad = - Qff_inv_grad.Trace();
		//double datafit_grad = PK_MatVecMul( y.Transpose(), PK_MatVecMul( Qff_inv_grad, Q_inv_y ) )( 0 );
		double datafit_grad = PK_DotP( y, PK_MatVecMul( Qff_inv_grad, Q_inv_y ) );
		likelihood_gradient(i) = (complexity_grad + datafit_grad) / 2.0;
	}

	return log_marginal_likelihood;*/
}



void SparseGP::set_hyperparameters( std::vector<double> hyps ) {

	// Reset Kuu and Kuf matrices.
	int n_hyps, hyp_index = 0;
	std::vector<double> new_hyps;
	std::vector<CPKMatrixD> Kuu_grad, Kuf_grad;

	for (int i = 0; i < n_kernels; i++) {

		n_hyps = (int)kernels[ i ]->kernel_hyperparameters.size();
		new_hyps = std::vector<double>( n_hyps );
		for (int z=0;z<n_hyps;z++)
			new_hyps[ z ] = hyps[ hyp_index + z ];

		Kuu_grad = kernels[ i ]->Kuu_grad( sparse_descriptors[ i ], Kuu_kernels[ i ], new_hyps );
		Kuf_grad = kernels[ i ]->Kuf_grad( sparse_descriptors[ i ], training_structures, i, Kuf_kernels[ i ], new_hyps );

		Kuu_kernels[ i ] = Kuu_grad[ 0 ];
		Kuf_kernels[ i ] = Kuf_grad[ 0 ];

		kernels[ i ]->set_hyperparameters( new_hyps );
		hyp_index += n_hyps;
	}

	stack_Kuu();
	stack_Kuf();

	hyperparameters = hyps;
	energy_noise    = hyps[ hyp_index     ];
	force_noise     = hyps[ hyp_index + 1 ];
	stress_noise    = hyps[ hyp_index + 2 ];

	noise_vector = PK_VecAdd(
			PK_VecScale( 1.0 / (energy_noise * energy_noise), e_noise_one ),
			PK_VecScale( 1.0 / (force_noise  * force_noise) , f_noise_one ),
			PK_VecScale( 1.0 / (stress_noise * stress_noise), s_noise_one ) );

	// Update remaining matrices.
	//update_matrices_QR( true /* silent */ );
	// This is now the responsibility of the caller!
}



void SparseGP::write_mapping_coefficients( std::string file_name, std::string contributor, int kernel_index ) {

	// Compute mapping coefficients.
	CPKMatrixD mapping_coeffs = kernels[ kernel_index ]->compute_mapping_coefficients( *this, kernel_index );

	// Make beta file.
	std::ofstream coeff_file;
	coeff_file.open( file_name );

	// Record the date.
	time_t now = std::time( 0 );
	std::string t( ctime( &now ) );
	coeff_file << "DATE: ";
	coeff_file << t.substr( 0, t.length() - 1 ) << " ";

	// Record the contributor.
	coeff_file << "CONTRIBUTOR: ";
	coeff_file << contributor << "\n";

	// Write the kernel power
	kernels[kernel_index]->write_info(coeff_file);

	// Write descriptor information to file.
	int coeff_size = mapping_coeffs.GetRowVector( 0 ).GetDim();
	training_structures[ 0 ]->descriptor_calculators[ kernel_index ]->write_to_file( coeff_file, coeff_size );

	// Write beta vectors to file.
	coeff_file << std::scientific << std::setprecision(16);

	int count = 0;

	for (int i = 0; i < mapping_coeffs.GetRows(); i++) {

		CPKVectorD coeff_vals = mapping_coeffs.GetRowVector(i);

		// Start a new line for each beta.
		if (count != 0)
			coeff_file << "\n";

		for (int j = 0; j < coeff_vals.GetDim(); j++) {
			double coeff_val = coeff_vals( j );

			// Pad with 2 spaces if positive, 1 if negative.
			if (coeff_val > 0)
				coeff_file << "  ";
			else
				coeff_file << " ";

			coeff_file << coeff_vals( j );
			count++;

			// New line if 5 numbers have been added.
			if (count == 5) {
				count = 0;
				coeff_file << "\n";
			}
		}
	}

	coeff_file.close();
}



void SparseGP::write_varmap_coefficients( std::string file_name, std::string contributor, int kernel_index ) {

	// TODO: merge this function with write_mapping_coeff,
	// add an option in the function above for mapping "mean" or "var"

	// Compute mapping coefficients.
	CPKMatrixD varmap_coeffs = kernels[kernel_index]->compute_varmap_coefficients( *this, kernel_index );

	// Make beta file.
	std::ofstream coeff_file;
	coeff_file.open(file_name);

	// Record the date.
	time_t now = std::time(0);
	std::string t(ctime(&now));
	coeff_file << "DATE: ";
	coeff_file << t.substr(0, t.length() - 1) << " ";

	// Record the contributor.
	coeff_file << "CONTRIBUTOR: ";
	coeff_file << contributor << "\n";

	// Record the hyps
	coeff_file << hyperparameters.size() << "\n";
	coeff_file << std::scientific << std::setprecision(16);
	for (int i = 0; i < (int)hyperparameters.size(); i++)
		coeff_file << hyperparameters[i] << " ";
	coeff_file << "\n" << kernels[kernel_index]->kernel_name << "\n";

	// Write descriptor information to file.
	int coeff_size = varmap_coeffs.GetRowVector(0).GetDim();
	training_structures[0]->descriptor_calculators[kernel_index]->write_to_file(coeff_file, coeff_size);

	// Write beta vectors to file.
	coeff_file << std::scientific << std::setprecision(16);

	int count = 0;

	for (int i = 0; i < varmap_coeffs.GetRows(); i++) {

		CPKVectorD coeff_vals = varmap_coeffs.GetRowVector(i);

		// Start a new line for each beta.
		if (count != 0) {
			coeff_file << "\n";
			count = 0;
		}

		for (int j = 0; j < coeff_vals.GetDim(); j++) {
			double coeff_val = coeff_vals(j);

			// Pad with 2 spaces if positive, 1 if negative.
			if (coeff_val > 0)
				coeff_file << "  ";
			else
				coeff_file << " ";

			//coeff_file << coeff_vals[j];
			coeff_file << coeff_vals(j);
			count++;

			// New line if 5 numbers have been added.
			if (count == 5) {
				count = 0;
				coeff_file << "\n";
			}
		}
	}

	coeff_file.close();
}



void SparseGP::write_L_inverse( std::string file_name, std::string contributor ) {

	// Make beta file.
	std::ofstream coeff_file;
	coeff_file.open(file_name);

	// Record file name
	coeff_file << "L_inverse_block file ";

	// Record the date.
	time_t now = std::time(0);
	std::string t(ctime(&now));
	coeff_file << "DATE: ";
	coeff_file << t.substr(0, t.length() - 1) << " ";

	// Record the contributor.
	coeff_file << "CONTRIBUTOR: ";
	coeff_file << contributor << "\n";

	// Write the kernel power
	// TODO: support multiple kernels
	kernels[0]->write_info( coeff_file );

	// Record the hyps
	coeff_file << hyperparameters.size() << "\n";
	coeff_file << std::scientific << std::setprecision( 16 );
	for (int i = 0; i < (int)hyperparameters.size(); i++)
		coeff_file << hyperparameters[i] << " ";
	coeff_file << "\n";

	int sparse_count = 0;

	for (int i = 0; i < n_kernels; i++) {

		//  sparse_descriptors[i].descriptors[s];
		training_structures[0]->descriptor_calculators[i]->write_to_file( coeff_file, n_kernels );

		coeff_file << std::scientific << std::setprecision( 16 );

		// write the lower triangular part of L_inv_block
		const int n_clusters = sparse_descriptors[i].n_clusters;
		CPKMatrixD L_inverse_block = L_inv.GetBlock( sparse_count, sparse_count, n_clusters, n_clusters );
		sparse_count += n_clusters;

		coeff_file << n_clusters << "\n";
		int count = 1;
		for (int j = 0; j < n_clusters; j++) {
			for (int k = 0; k <= j; k++) {
				coeff_file << L_inverse_block(j, k) << " ";

				// Change line after writing 5 numbers
				if (count % 5 == 0) coeff_file << "\n";
				count++;
			}
		}
		if (count % 5 != 0) coeff_file << "\n";

	}

	coeff_file.close();
}



void SparseGP::write_sparse_descriptors( std::string file_name, std::string contributor ) {

	double empty_thresh = 1.0e-8;

	// Make beta file.
	std::ofstream coeff_file;
	coeff_file.open(file_name);

	// Record file name
	coeff_file << "sparse_descriptors file ";

	// Record the date.
	time_t now = std::time(0);
	std::string t(ctime(&now));
	coeff_file << "DATE: ";
	coeff_file << t.substr(0, t.length() - 1) << " ";

	// Record the contributor.
	coeff_file << "CONTRIBUTOR: ";
	coeff_file << contributor << "\n";

	coeff_file << std::scientific << std::setprecision(16);

	// Record the number of kernels
	coeff_file << n_kernels << "\n";

	for (int i = 0; i < n_kernels; i++) {

		int n_types = sparse_descriptors[i].n_types;
		int n_clusters = sparse_descriptors[i].n_clusters;

		coeff_file << i << " " << n_clusters << " " << n_types << "\n";

		int count = 1;

		for (int s = 0; s < n_types; s++) {

			const int n_clusters_by_type = sparse_descriptors[i].n_clusters_by_type[s];
			const int n_descriptors = sparse_descriptors[i].n_descriptors;

			coeff_file << n_clusters_by_type << "\n";
			for (int j = 0; j < n_clusters_by_type; j++) {
				for (int k = 0; k < n_descriptors; k++) {
					if (sparse_descriptors[i].descriptor_norms[s](j) < empty_thresh) {
						coeff_file << 0.0 << " ";
					} else {
						if (kernels[i]->kernel_name.find("NormalizedDotProduct") != std::string::npos)
							coeff_file << sparse_descriptors[i].descriptors[s](j, k) / sparse_descriptors[i].descriptor_norms[s](j) << " ";
						else
							coeff_file << sparse_descriptors[i].descriptors[s](j, k) << " ";
					}

					// Change line after writing 5 numbers
					if (count % 5 == 0) coeff_file << "\n";
					count++;
				}
			}
			if (count % 5 != 1) coeff_file << "\n";
		}

	}

	coeff_file.close();
}



/**
 * @brief CUR sparsification to discard sparse envs that are highly correlated
 * with the weakest Kuu eigenvectors (i.e. with eigvals < cutoff).
 *
 * Computing a sparse environment (j) score by its squared projection onto the
 * eigendirections with an eigenvalue < cutoff:
 *     scores[j] = Σ_{i : λ_i < cutoff} eigvecs(j, i)².
 * The criterion is the complement (1 − ℓ_j) of the rank-k leverage score ℓ_j used
 * for column selection in CUR approximation; ranking is equivalent to selecting
 * the lowest-leverage environments.
 *
 * This version uses the block-diagonal shape of Kuu.
 *
 * @param max_n   Maximum number of sparse envs to discard.
 * @param cutoff  Only consider correlations with eigenvectors with eigenvalues lower than this cutoff.
 */
void SparseGP::CUR_Kuu_legacy( const int max_n, const double cutoff ) {

	PK_TIMER_START_2( FLARE_CUR_K );

	removed_frames.clear();

	std::vector<int> n_discard( Kuu_kernels.size(), 0 );

	for (int ikernel = 0; ikernel < (int)Kuu_kernels.size(); ikernel++) {

		CPKVectorD eigvals = CPKVectorD::Zero( Kuu_kernels[ ikernel ].GetRows() );
		CPKMatrixD eigvecs = CPKMatrixD::Zero( Kuu_kernels[ ikernel ].GetRows(), Kuu_kernels[ ikernel ].GetCols() );

		for (int itp = 0; itp < (int)sparse_descriptors[ ikernel ].n_types; itp++) {

			const int type_size   = sparse_descriptors[ ikernel ].n_clusters_by_type[ itp ];
			const int type_offset = sparse_descriptors[ ikernel ].cumulative_type_count[ itp ];

			// Skip this species if it has no environments!
			// This prevents Eigen from crashing on a 0x0 matrix in PK_SelfAdjointEigenSolver!
			if (type_size == 0)
				continue;

			CPKVectorD type_eigvals;
			CPKMatrixD type_eigvecs;

			const CPKMatrixD type_block = Kuu_kernels[ ikernel ].GetBlock( type_offset, type_offset, type_size, type_size );

			PK_SelfAdjointEigenSolver( type_block, type_eigvecs, type_eigvals );

			eigvecs.AssignBlock( type_eigvecs, type_size, type_size, 0, 0, type_offset, type_offset );
			eigvals.AssignSegment( type_eigvals, type_eigvals.GetDim(), 0, type_offset );
		}

		// Test with diagonalization of full Kuu
		// PK_SelfAdjointEigenSolver( Kuu_kernels[ ikernel ], eigvecs, eigvals );

		int low_count = 0;
		std::vector<double> scores( eigvecs.GetRows(), 0.0 );
		for (int i = 0; i < eigvals.GetDim(); i++) {
			if (eigvals( i ) < cutoff) {
				if ((eigvals( i ) < 0.0) && ( fabs( eigvals( i ) ) > 1.0e-8 )) {
					pkprintf_err( "A severe error has occurred in CUR...\n" );
					pkprintf_err( "The Kuu kernel has negative eigenvalues, this should not happen and signals a bug!\n" );
					pkprintf_err( "Please report this issue to the developers.\n" );
					PKABORT;
				}
				low_count++;
				for (int j = 0; j < (int)scores.size(); j++)
					scores[ j ] += eigvecs( j, i ) * eigvecs( j, i );
			}
		}

		n_discard[ ikernel ] = std::min( low_count, max_n );

		std::vector<int> id_discard;

		if (n_discard[ ikernel ] > 0) {

			std::vector<std::pair<int, double> > sorted_scores;
			sorted_scores.reserve( scores.size() );
			for (int i = 0; i < (int)scores.size(); i++)
				sorted_scores.push_back( { i, scores[ i ] } );

			std::sort( sorted_scores.begin(), sorted_scores.end(), []( const std::pair<int, double>& a, const std::pair<int, double>& b ) {
				return a.second > b.second;
			} );

			for (int i = 0; i < n_discard[ ikernel ]; i++)
				id_discard.push_back( sorted_scores[ i ].first );

			std::sort( id_discard.begin(), id_discard.end() );

			remove_sparse_envs( id_discard, ikernel );

		} else {
			pkprintf( "CUR: no redundant environment to discarded!\n");
		}
	}

	// Drop any earlier frame that now contributes no sparse environment
	// in any kernel, the just-added last frame is never removed.
	// Their label columns are then sliced out of Kuf.
	std::vector<int> empty_frames;
	for (int istr = 0; istr < n_strucs - 1; istr++) {
		bool empty = true;
		for (int k = 0; k < n_kernels; k++)
			if (!sparse_indices[ k ][ istr ].empty()) {
				empty = false;
				break;
			}
		if (empty)
			empty_frames.push_back( istr );
	}
	if (!empty_frames.empty()) {
		// Print the original reference ids before remove_reference_strucs shifts them
		pkprintf( "CUR: removed reference frame(s) contributing no sparse environments, at index:" );
		for (int i = 0; i < (int)empty_frames.size(); i++)
			pkprintf( "  %d", ref_frame_ids[ empty_frames[ i ] ] );
		pkprintf( "\n" );

		remove_reference_strucs( empty_frames );
	}

	stack_Kuu();
	stack_Kuf();

	PK_TIMER_STOP_2( FLARE_CUR_K );
}



/**
 * @brief CUR sparsification: prunes the sparse set by ridge-leverage scores,
 * diag((M+εI)⁻¹), keeping the highest-leverage environments per atom type.
 * The actual CUR factors are never formed — only the selection step is used.
 *
 * This version uses the block-diagonal shape of Kuu (scores are computed per type-block).
 * In the sequential path the survivors are re-scored after each removal (sequential greedy
 * selection via rank-one downdates of the block inverse).
 */
void SparseGP::CUR_Kuu() {

	PK_TIMER_START_2( FLARE_CUR_K );

	// Reset removed_frames here
	removed_frames.clear();

	for (int ikernel = 0; ikernel < (int)Kuu_kernels.size(); ikernel++) {

		// Skip the factorization if no type is over its cap!
		const std::vector<int> caps = CUR_type_caps( ikernel );
		bool cap_exceeded = false;
		for (int t = 0; t < sparse_descriptors[ ikernel ].n_types; t++)
			if (sparse_descriptors[ ikernel ].n_clusters_by_type[ t ] > caps[ t ]) {
				cap_exceeded = true;
				break;
			}
		if (!cap_exceeded) {
			pkprintf( "CUR: upper limits of sparse environments are not reached for kernel %d\n", ikernel );
			continue;
		}

		// Env ids to discard (for sequential scoring)
		std::vector<int> id_discard;

		// Redundancy scores per env (for one-shot scoring):
		// scores[j] = Σ_i 1/(λ_i + ε) [v_i v_iᵀ]_{jj} = Σ_i v_i(j)² / (λ_i + ε) = [ (Kuu + εI)⁻¹ ]_{jj},
		// where v_i is the i-th eigenvector, λ_i the corresponding eigenvalue, and v_i(j) denotes the j-th component of v_i.
		// Higher score -> more redundant.
		// Scores are computed block-by-block (Kuu is block-diagonal by type).
		std::vector<double> scores( CUR_seq_scores ? 0 : Kuu_kernels[ ikernel ].GetRows(), 0.0 );

		for (int itp = 0; itp < (int)sparse_descriptors[ ikernel ].n_types; itp++) {

			const int type_size   = sparse_descriptors[ ikernel ].n_clusters_by_type[ itp ];
			const int type_offset = sparse_descriptors[ ikernel ].cumulative_type_count[ itp ];

			// Skip a type that is not over its cap: it loses no envs, so its scores are never used
			if (type_size <= caps[ itp ])
				continue;

			const CPKMatrixD type_block = Kuu_kernels[ ikernel ].GetBlock( type_offset, type_offset, type_size, type_size );

			// `eps` regularizes the near-zero directions, which is what the score is dominated by,
			// so it must scale with the block's largest eigenvalue (λ_max).
			// PK_MatMaxAbsRowSum gives an upper bound on λ_max.
			const double scale = PK_MatMaxAbsRowSum( type_block );
			const double eps   = (scale > 0.0) ? eps_floor * scale : 1.0;

			if (CUR_seq_scores) {

				// --- Sequential path: greedy selection with rank-one downdates ---
				// The survivors are re-scored after each removal, so groups of near-identical envs
				// lose exactly the right number of them (one-shot scoring cannot see that removing
				// one env from a group makes the remaining ones more unique/less redundant).
				const std::vector<int> block_ids = PK_SeqDiagInverseDiscard( type_block, eps,
					std::vector<int>( type_size, 0 ), std::vector<int>( 1, caps[ itp ] ), tie_rel_tol );

				for (int i = 0; i < (int)block_ids.size(); i++)
					id_discard.push_back( type_offset + block_ids[ i ] );

			} else {

				// --- Old path: score this block via a full eigendecomposition ---
				// scores[j] = Σ_i v_i(j)² / (λ_i + ε),    v_i(j) = eigvecs(j, i).
				// CPKVectorD type_eigvals;
				// CPKMatrixD type_eigvecs;
				// PK_SelfAdjointEigenSolver( type_block, type_eigvecs, type_eigvals );
				// for (int i = 0; i < type_size; i++) {
				// 	const double w = 1.0 / (std::max( type_eigvals( i ), 0.0 ) + eps);
				// 	for (int j = 0; j < type_size; j++)
				// 		scores[ type_offset + j ] += type_eigvecs( j, i ) * type_eigvecs( j, i ) * w;
				// }

				// --- One-shot path: Cholesky diag-inverse ---
				// (Kuu_block + εI) = LLᵀ -> scores[j] = [ (Kuu_block + εI)⁻¹ ]_{jj} = Σ_k (L⁻¹)²_{kj} = ‖column j of L⁻¹‖²
				// A non-PSD block aborts inside PK_DiagInverseSPD.
				const CPKVectorD block_scores = PK_DiagInverseSPD( type_block, eps );

				for (int j = 0; j < type_size; j++)
					scores[ type_offset + j ] = block_scores( j );
			}
		}

		// Prune this kernel's sparse set to the per-type caps (slices Kuu/Kuf, updates bookkeeping)
		if (CUR_seq_scores)
			remove_sparse_envs( id_discard, ikernel );
		else
			cap_sparse_envs( ikernel, scores, caps );
	}

	// Drop any earlier frame that now contributes no sparse environment
	// in any kernel, the just-added last frame is never removed.
	// Their label columns are then sliced out of Kuf.
	std::vector<int> empty_frames;
	for (int istr = 0; istr < n_strucs - 1; istr++) {
		bool empty = true;
		for (int k = 0; k < n_kernels; k++)
			if (!sparse_indices[ k ][ istr ].empty()) {
				empty = false;
				break;
			}
		if (empty)
			empty_frames.push_back( istr );
	}
	if (!empty_frames.empty()) {
		// Print the original reference ids before remove_reference_strucs shifts them
		pkprintf( "CUR: removed reference frame(s) contributing no sparse environments, at index:" );
		for (int i = 0; i < (int)empty_frames.size(); i++)
			pkprintf( "  %d", ref_frame_ids[ empty_frames[ i ] ] );
		pkprintf( "\n" );

		remove_reference_strucs( empty_frames );
	}

	stack_Kuu();
	stack_Kuf();

	PK_TIMER_STOP_2( FLARE_CUR_K );
}



/**
 * @brief CUR variant that prunes the sparse set using the eigenvalues of
 * the Kuf rows (the data-side Gram matrix).
 *
 * For each kernel it forms the dense, noise-weighted block
 *     KnK = Kuf · diag(1/σ²) · Kfu,
 * which is the data-dependent term of the sparse-GP posterior precision. Its entries contract
 * information from the descriptors (and descriptor derivatives) of the reference structures,
 * weighted by 1/σ², so unlike Kuu it sees the energy/force/stress information carried by Kuf,
 * with those channels balanced by their noise.
 * It then prunes each over-cap atom type down to its cap, dropping first the envs the
 * (noise-weighted) training data barely constrains (the highest diag((KnK+εI)⁻¹) scores).
 * KnK is not block-diagonal by type (labels couple all species), so a single Cholesky per
 * kernel gives the per-env redundancy scores.
 */
void SparseGP::CUR_KnK() {

	PK_TIMER_START_2( FLARE_CUR_K );

	// Reset removed_frames here
	removed_frames.clear();

	for (int ikernel = 0; ikernel < (int)Kuf_kernels.size(); ikernel++) {

		// Skip a kernel with no sparse envs!
		if (Kuf_kernels[ ikernel ].GetRows() == 0)
			continue;

		// Skip the factorization if no type is over its cap!
		const std::vector<int> caps = CUR_type_caps( ikernel );
		bool cap_exceeded = false;
		for (int t = 0; t < sparse_descriptors[ ikernel ].n_types; t++)
			if (sparse_descriptors[ ikernel ].n_clusters_by_type[ t ] > caps[ t ]) {
				cap_exceeded = true;
				break;
			}
		if (!cap_exceeded) {
			pkprintf( "CUR: upper limits of sparse environments are not reached for kernel %d\n", ikernel );
			continue;
		}

		// Noise-weighted Gram matrix of the Kuf rows for this kernel:
		// KnK = Kuf * diag(noise_vector) * Kfu  (n_sparse x n_sparse)
		const CPKMatrixD KnK = PK_MatDiagMatMul_NNT( Kuf_kernels[ ikernel ], noise_vector );

		// Redundancy scores = diag((KnK + εI)⁻¹), the diagonal of the regularized inverse.
		// `eps` is scaled by an upper bound on λ_max.
		// A non-PSD KnK aborts inside PK_DiagInverseSPD.
		const double scale = PK_MatMaxAbsRowSum( KnK );
		if (scale <= 0.0)
			continue; // degenerate
		const double eps = eps_floor * scale;

		// --- Sequential path: greedy selection with rank-one downdates ---
		if (CUR_seq_scores) {

			// Map each env (cumulative id) to its type
			std::vector<int> env_type( KnK.GetRows(), -1 );
			for (int t = 0; t < sparse_descriptors[ ikernel ].n_types; t++) {
				const int t_offset = sparse_descriptors[ ikernel ].cumulative_type_count[ t ];
				const int t_size   = sparse_descriptors[ ikernel ].n_clusters_by_type[ t ];
				for (int e = t_offset; e < t_offset + t_size; e++)
					env_type[ e ] = t;
			}

			const std::vector<int> id_discard = PK_SeqDiagInverseDiscard( KnK, eps, env_type, caps, tie_rel_tol );

			// Slice the discarded envs out of Kuu/Kuf and update the bookkeeping
			remove_sparse_envs( id_discard, ikernel );
			continue;
		}

		// --- Old path: score via a full eigendecomposition ---
		// CPKVectorD eigvals;
		// CPKMatrixD eigvecs;
		// PK_SelfAdjointEigenSolver( KnK, eigvecs, eigvals );
		// std::vector<double> scores( eigvecs.GetRows(), 0.0 );
		// for (int i = 0; i < eigvals.GetDim(); i++) {
		// 	const double w = 1.0 / (std::max( eigvals( i ), 0.0 ) + eps);
		// 	for (int j = 0; j < (int)scores.size(); j++)
		// 		scores[ j ] += eigvecs( j, i ) * eigvecs( j, i ) * w;
		// }

		// --- One-shot path: Cholesky diag-inverse ---
		const CPKVectorD diag_inv = PK_DiagInverseSPD( KnK, eps );
		std::vector<double> scores( diag_inv.GetDim() );
		for (int i = 0; i < diag_inv.GetDim(); i++)
			scores[ i ] = diag_inv( i );

		// Prune this kernel's sparse set to the per-type caps (slices Kuu/Kuf, updates bookkeeping)
		cap_sparse_envs( ikernel, scores, caps );
	}

	// Drop any earlier frame that now contributes no sparse environment in any kernel
	std::vector<int> empty_frames;
	for (int istr = 0; istr < n_strucs - 1; istr++) {
		bool empty = true;
		for (int k = 0; k < n_kernels; k++)
			if (!sparse_indices[ k ][ istr ].empty()) {
				empty = false;
				break;
			}
		if (empty)
			empty_frames.push_back( istr );
	}
	if (!empty_frames.empty()) {
		pkprintf( "CUR: removed reference frame(s) contributing no sparse environments, at index:" );
		for (int i = 0; i < (int)empty_frames.size(); i++)
			pkprintf( "  %d", ref_frame_ids[ empty_frames[ i ] ] );
		pkprintf( "\n" );

		remove_reference_strucs( empty_frames );
	}

	stack_Kuu();
	stack_Kuf();

	PK_TIMER_STOP_2( FLARE_CUR_K );
}



/**
 * @brief CUR variant that prunes the sparse set using the additive combination of Kuu and KnK,
 * (optionally via a trace-normalized additive combination).
 *
 * Kuu is the prior-precision term (pairwise descriptor similarity among the sparse
 * environments alone); KnK is the data-precision term. Their sum Kuu + KnK is
 * the sparse-GP posterior precision (inverse covariance of the posterior over
 * the model parameters).
 *
 * Alternatively, each term can be first scaled to unit trace and then added:
 *     M = Kuu / tr(Kuu) + KnK / tr(KnK).
 * M is a symmetric PSD matrix; a single Cholesky per kernel gives the per-env redundancy
 * scores diag((M+εI)⁻¹). Envs redundant under the prior (Kuu) and unconstrained by the data
 * (KnK) score highest and are dropped first when a type is over its cap.
 */
void SparseGP::CUR_Kuu_KnK() {

	PK_TIMER_START_2( FLARE_CUR_K );

	// Reset removed_frames here
	removed_frames.clear();

	for (int ikernel = 0; ikernel < (int)Kuf_kernels.size(); ikernel++) {

		// Skip a kernel with no sparse envs!
		if (Kuf_kernels[ ikernel ].GetRows() == 0)
			continue;

		// Skip the factorization if no type is over its cap!
		const std::vector<int> caps = CUR_type_caps( ikernel );
		bool cap_exceeded = false;
		for (int t = 0; t < sparse_descriptors[ ikernel ].n_types; t++)
			if (sparse_descriptors[ ikernel ].n_clusters_by_type[ t ] > caps[ t ]) {
				cap_exceeded = true;
				break;
			}
		if (!cap_exceeded) {
			pkprintf( "CUR: upper limits of sparse environments are not reached for kernel %d\n", ikernel );
			continue;
		}

		const CPKMatrixD KnK = PK_MatDiagMatMul_NNT( Kuf_kernels[ ikernel ], noise_vector );
		const CPKMatrixD   M = PK_MatAdd( Kuu_kernels[ ikernel ], KnK ); // M = Kuu + KnK

		// Trace-normalized additive combination of Kuu and KnK: M = Kuu / tr(Kuu) + KnK / tr(KnK)
		// const double tr_Kuu = Kuu_kernels[ ikernel ].Trace();
		// const double tr_KnK = KnK.Trace();
		// const double sc_Kuu = (tr_Kuu > 0.0) ? 1.0 / tr_Kuu : 0.0;
		// const double sc_KnK = (tr_KnK > 0.0) ? 1.0 / tr_KnK : 0.0;
		// const CPKMatrixD  M = PK_MatAdd( PK_MatScale( sc_Kuu, Kuu_kernels[ ikernel ] ),
		//                                  PK_MatScale( sc_KnK, KnK ) );

		// Redundancy scores = diag((M + εI)⁻¹), the diagonal of the regularized inverse.
		// `eps` is scaled by an upper bound on λ_max.
		// A non-PSD M aborts inside PK_DiagInverseSPD.
		const double scale = PK_MatMaxAbsRowSum( M );
		if (scale <= 0.0)
			continue;
		const double eps = eps_floor * scale;

		// --- Sequential path: greedy selection with rank-one downdates ---
		if (CUR_seq_scores) {

			// Map each env (cumulative id) to its type
			std::vector<int> env_type( M.GetRows(), -1 );
			for (int t = 0; t < sparse_descriptors[ ikernel ].n_types; t++) {
				const int t_offset = sparse_descriptors[ ikernel ].cumulative_type_count[ t ];
				const int t_size   = sparse_descriptors[ ikernel ].n_clusters_by_type[ t ];
				for (int e = t_offset; e < t_offset + t_size; e++)
					env_type[ e ] = t;
			}

			const std::vector<int> id_discard = PK_SeqDiagInverseDiscard( M, eps, env_type, caps, tie_rel_tol );

			// Slice the discarded envs out of Kuu/Kuf and update the bookkeeping
			remove_sparse_envs( id_discard, ikernel );
			continue;
		}

		// --- One-shot path: Cholesky diag-inverse ---
		const CPKVectorD diag_inv = PK_DiagInverseSPD( M, eps );
		std::vector<double> scores( diag_inv.GetDim() );
		for (int i = 0; i < diag_inv.GetDim(); i++)
			scores[ i ] = diag_inv( i );

		// Prune this kernel's sparse set to the per-type caps (slices Kuu/Kuf, updates bookkeeping)
		cap_sparse_envs( ikernel, scores, caps );
	}

	// Drop any earlier frame that now contributes no sparse environment in any kernel
	std::vector<int> empty_frames;
	for (int istr = 0; istr < n_strucs - 1; istr++) {
		bool empty = true;
		for (int k = 0; k < n_kernels; k++)
			if (!sparse_indices[ k ][ istr ].empty()) {
				empty = false;
				break;
			}
		if (empty)
			empty_frames.push_back( istr );
	}
	if (!empty_frames.empty()) {
		pkprintf( "CUR: removed reference frame(s) contributing no sparse environments, at index:" );
		for (int i = 0; i < (int)empty_frames.size(); i++)
			pkprintf( "  %d", ref_frame_ids[ empty_frames[ i ] ] );
		pkprintf( "\n" );

		remove_reference_strucs( empty_frames );
	}

	stack_Kuu();
	stack_Kuf();

	PK_TIMER_STOP_2( FLARE_CUR_K );
}



/**
 * @brief Dispatch CUR sparsification to the selected method.
 *
 * `CUR_method` selects the scoring matrix used to rank redundancy of sparse environments.
 */
void SparseGP::run_CUR() {
	if (CUR_method == 3)
		CUR_Kuu_KnK();
	else if (CUR_method == 2)
		CUR_KnK();
	else if (CUR_method == 1)
		CUR_Kuu();
}



/**
 * @brief Per-type sparse-env caps for one kernel.
 *
 * With avg_env_per_type == 0 every type is capped at min_env_per_type. Otherwise the
 * cap is mean-anchored by the system composition (sqrt, floored):
 *     S_avg  = mean_t sqrt(N_t),
 *     cap[t] = max( min_env_per_type, round( avg_env_per_type * sqrt(N_t) / S_avg ) ),
 * with N_t = counts_per_type[t]. An average-abundance type keeps ~avg_env_per_type;
 * more/less abundant types keep proportionally more/less.
 * Falls back to a uniform cap[t] = avg_env_per_type when the counts_per_type size does not
 * match the descriptor's type count.
 *
 * @param ikernel  Kernel id.
 * @return         Per-type caps, size sparse_descriptors[ikernel].n_types.
 */
std::vector<int> SparseGP::CUR_type_caps( const int ikernel ) {

	const int n_types = sparse_descriptors[ ikernel ].n_types;

	// avg_env_per_type == 0: cap at the floor for every type
	if (avg_env_per_type == 0)
		return std::vector<int>( n_types, min_env_per_type );

	std::vector<int> cap( n_types, avg_env_per_type );

	if ((int)counts_per_type.size() == n_types) {
		double s_sum = 0.0;
		for (int t = 0; t < n_types; t++)
			s_sum += sqrt( (double)std::max( counts_per_type[ t ], 0 ) );
		const double s_avg = s_sum / n_types;
		if (s_avg > 0.0) {
			for (int t = 0; t < n_types; t++) {
				const double c = avg_env_per_type * sqrt( (double)std::max( counts_per_type[ t ], 0 ) ) / s_avg;
				cap[ t ] = std::max( min_env_per_type, (int)lround( c ) );
			}
		}
	}

	return cap;
}



/**
 * @brief Prune one kernel's sparse set down to the per-type caps.
 *
 * For each atom type over its cap, discards the highest-score (most-redundant) envs of that type
 * first until it is at cap[t], then slices those envs out of Kuu/Kuf, updates the bookkeeping,
 * and resets the CUR buffer for this kernel (via remove_sparse_envs).
 *
 * Envs whose scores agree to within `tie_rel_tol` (relative) are treated as one tie group
 * and discarded oldest-first, retaining the most recently added env (which is the most likely
 * to resemble the configurations the simulation explores next). The preference is confined to
 * the tie group, so recency can only override score differences up to tie_rel_tol * 100%.
 *
 * @param ikernel  Kernel id.
 * @param scores   Per-env graded redundancy scores (higher = more removable; cumulative env id).
 * @param caps     Per-type caps from CUR_type_caps (size n_types).
 */
void SparseGP::cap_sparse_envs( const int ikernel, const std::vector<double> & scores, const std::vector<int> & caps ) {

	const int n_env   = (int)scores.size(); // number of sparse envs for this kernel
	const int n_types = sparse_descriptors[ ikernel ].n_types;

	if (n_env == 0 || n_types == 0)
		return;

	// Rank all envs by graded score, descending (highest = most redundant / removable).
	// Duplicate envs should have degenerate scores, so ties are broken by ascending env id
	// to keep the discarded set reproducible.
	std::vector<std::pair<int, double> > sorted_scores; // pairs (env_id, score)
	sorted_scores.reserve( n_env );
	for (int e = 0; e < n_env; e++)
		sorted_scores.push_back( { e, scores[ e ] } );

	std::sort( sorted_scores.begin(), sorted_scores.end(), []( const std::pair<int, double>& a, const std::pair<int, double>& b ) {
		if (a.second != b.second)
			return a.second > b.second;
		return a.first < b.first;
	} );

	// Group ties: a group runs while a score stays within tie_rel_tol of the group leader.
	// Within a group, ascending env id puts the older envs first in the discard order,
	// extending the exact-tie rule above to scores that differ only by tie_rel_tol.
	std::size_t lead = 0;
	for (std::size_t i = 1; i <= sorted_scores.size(); i++) {
		const bool in_group = (i < sorted_scores.size()) &&
			(sorted_scores[ lead ].second - sorted_scores[ i ].second <= tie_rel_tol * sorted_scores[ lead ].second);
		if (!in_group) {
			if (i - lead > 1)
				std::sort( sorted_scores.begin() + lead, sorted_scores.begin() + i,
					[]( const std::pair<int, double>& a, const std::pair<int, double>& b ) {
						return a.first < b.first;
					} );
			lead = i;
		}
	}

	// Map each env (cumulative id) to its type
	std::vector<int> env_type( n_env, -1 );
	for (int t = 0; t < n_types; t++) {
		const int t_offset = sparse_descriptors[ ikernel ].cumulative_type_count[ t ];
		const int t_size = sparse_descriptors[ ikernel ].n_clusters_by_type[ t ];
		for (int e = t_offset; e < t_offset + t_size; e++)
			env_type[ e ] = t;
	}

	// Current per-type populations; walk the ranking (highest score first) and drop over-cap envs
	std::vector<int> survivors( n_types, 0 );
	for (int e = 0; e < n_env; e++) {
		if (env_type[ e ] < 0) {
			pkprintf_err( "\nSparseGP::cap_sparse_envs(): Error: environment %d was not assigned a type, this signals a bug!\n\n", e );
			PKABORT;
		}
		survivors[ env_type[ e ] ]++;
	}

	std::vector<char> discard( n_env, 0 ); // per-env flags
	for (int i = 0; i < n_env; i++) {
		const int e = sorted_scores[ i ].first;
		const int t = env_type[ e ];
		if (survivors[ t ] > caps[ t ]) {
			discard[ e ] = 1;
			survivors[ t ]--;
		}
	}

	// Collect the discarded ids in ascending order (as `remove_sparse_envs` expects)
	std::vector<int> id_discard;
	for (int e = 0; e < n_env; e++)
		if (discard[ e ])
			id_discard.push_back( e );

	// Slice the discarded envs out of Kuu/Kuf and update the bookkeeping
	remove_sparse_envs( id_discard, ikernel );
}



/**
 * @brief Remove the given sparse envs from one kernel: slice them out of Kuu/Kuf, kick them
 * out of all relevant data structures in SparseGP, and reset the CUR buffer for this kernel.
 *
 * Given a sorted list of cumulative Kuu column ids to discard, slices those rows/columns out
 * of Kuu_kernels/Kuf_kernels, then kicks the envs out of every per-kernel bookkeeping
 * structure.
 *
 * @param id_discard  Identity of to-be-discarded sparse envs (cumulative i.e., column id of Kuu), ascending.
 * @param ikernel     Kernel id.
 *
 * @details The bookkeeping envs are to be removed in reverse order, to prevent the ids
 * from shifting as we progressively remove them.
 */
void SparseGP::remove_sparse_envs( const std::vector<int>& id_discard, const int ikernel ) {

	if (id_discard.empty())
		return;

	// Complementary keep-list for slicing Kuu and Kuf
	int idx = 0;
	int lastval = 0;
	std::vector<int> id_keep( Kuu_kernels[ ikernel ].GetCols() - (int)id_discard.size() );
	for (int icol = 0; icol < Kuu_kernels[ ikernel ].GetCols(); icol++) {
		if ((idx < (int)id_discard.size()) && ( icol == id_discard[ idx ] )) {
			idx++;
			continue;
		}
		id_keep[ lastval ] = icol;
		lastval++;
	}

	// Slice Kuu and Kuf
	Kuu_kernels[ ikernel ] = PK_MatKeepRowsCols( Kuu_kernels[ ikernel ], id_keep, id_keep );
	Kuf_kernels[ ikernel ] = PK_MatKeepRows( Kuf_kernels[ ikernel ], id_keep );

	// Steps that need the old counts, do first
	// std::vector<int> id_species( id_discard.size(), -1 ); // NOTE to be filled in _reverse_ order!
	std::vector<int> n_removed_by_type( sparse_descriptors[ ikernel ].n_types, 0 );

	int species = (int)sparse_descriptors[ ikernel ].cumulative_type_count.size() - 1;

	for (int id = (int)id_discard.size() - 1; id >= 0; id--) {
		while (id_discard[ id ] < sparse_descriptors[ ikernel ].cumulative_type_count[ species ])
			species--;
		n_removed_by_type[ species ]++;
	}

	std::vector<std::vector<int> > id_discard_by_type( sparse_descriptors[ ikernel ].n_types );
	for (int i = 0; i < (int)n_removed_by_type.size(); i++) {
		const int n_removed = std::accumulate( n_removed_by_type.begin(), n_removed_by_type.begin() + i, 0 );
		for (int j = n_removed; j < n_removed + n_removed_by_type[ i ]; j++)
			id_discard_by_type[ i ].push_back( id_discard[ j ] );
	}

	std::vector<std::vector<int> > id_keep_by_type( sparse_descriptors[ ikernel ].n_types );
	for (int itp = 0; itp < sparse_descriptors[ ikernel ].n_types; itp++) {
		int i_discard         = 0;
		const int cumul_count = sparse_descriptors[ ikernel ].cumulative_type_count[ itp ];
		for (int ival = cumul_count; ival < cumul_count + sparse_descriptors[ ikernel ].n_clusters_by_type[ itp ]; ival++) {
			if (id_discard_by_type[ itp ].size() > 0) {
				if ((i_discard < (int)id_discard_by_type[ itp ].size()) && ( ival == id_discard_by_type[ itp ][ i_discard ] )) {
					i_discard++;
					continue;
				}
			}
			id_keep_by_type[ itp ].push_back( ival - sparse_descriptors[ ikernel ].cumulative_type_count[ itp ] );
		}
	}


	//for (int i =0; i < (int)id_discard_by_type.size(); i++) {
	//	pkprintf( "Discard type %d", i );
	//	for (int j=0; j < (int)id_discard_by_type[ i ].size(); j++)
	//		pkprintf( " %d", id_discard_by_type[ i ][ j ] );
	//	pkprintf( "\n" );
	//}


	// Decrement count in sparse_descriptors[ikernel].n_clusters_by_type[ispecies count]
	for (int i = 0; i < (int)sparse_descriptors[ ikernel ].n_clusters_by_type.size(); i++)
		sparse_descriptors[ ikernel ].n_clusters_by_type[ i ] -= n_removed_by_type[ i ];

	pkprintf( "CUR: number of discarded environments per species for kernel %d: ", ikernel );
	//pkprintf( "CUR: New cluster counts Kernel %d: ", ikernel );
	//pkprintf( "CUR: New cluster counts Kernel %s: ", (training_structures[ 0 ])->descriptor_calculators[ ikernel ]->descriptor_name.c_str());
	for (int i = 0; i < (int)sparse_descriptors[ ikernel ].n_clusters_by_type.size(); i++)
		//pkprintf( "  %d", sparse_descriptors[ ikernel ].n_clusters_by_type[ i ] );
		pkprintf( "  %d", n_removed_by_type[ i ] );

	//pkprintf( "  ,  Kuu: %d x %d", Kuu_kernels[ ikernel ].GetRows(), Kuu_kernels[ ikernel ].GetCols() );
	pkprintf( "\n" );

	for (int itp = 0; itp < sparse_descriptors[ ikernel ].n_types; itp++) {

		// Delete rows in sparse_descriptors[ikernel].descriptors[ispecies]
		sparse_descriptors[ ikernel ].descriptors[ itp ] = PK_MatKeepRows( sparse_descriptors[ ikernel ].descriptors[ itp ], id_keep_by_type[ itp ] );

		// Kick out entries in sparse_descriptors[ikernel].descriptor_norms[ispecies][entry]
		sparse_descriptors[ ikernel ].descriptor_norms[ itp ] = PK_VecKeepVals( sparse_descriptors[ ikernel ].descriptor_norms[ itp ], id_keep_by_type[ itp ] );

		// Kick out entries in sparse_descriptors[ikernel].cutoff_values[ispecies][entry]
		const CPKVectorD tempV2 = PK_VecKeepVals( sparse_descriptors[ ikernel ].cutoff_values[ itp ], id_keep_by_type[ itp ] );
		sparse_descriptors[ ikernel ].cutoff_values[ itp ] = tempV2;
	}

	// Build cumulative type count from sparse_indices
	// NOTE This holds the cumulative count up to and _including_ the current structure
	std::vector<std::vector<int> > cum_type_count;

	for (int istr = 0; istr < (int)sparse_indices[ ikernel ].size(); istr++) {

		std::vector<int> counts( id_discard_by_type.size(), 0 );
		for (int ienv = 0; ienv < (int)sparse_indices[ ikernel ][ istr ].size(); ienv++)
			counts[ training_structures[ istr ]->species[ sparse_indices[ ikernel ][ istr ][ ienv ] ] ]++;
		if (istr == 0)
			cum_type_count.push_back( counts );
		else {
			for (int i = 0; i < (int)counts.size(); i++)
				counts[ i ] += cum_type_count.back()[ i ];
			cum_type_count.push_back( counts );
		}

		//pkprintf( "frame %d cum counts:", istr );
		//for (int i=0; i < counts.size(); i++)
		//	pkprintf( " %d", counts[i] );
		//pkprintf( "\n" );
	}

	// find last structure that contributes envs
	//int last_contributing_str = (int)sparse_indices[ ikernel ].size()-1;
	//for (auto it = sparse_indices[ikernel].rbegin(); it != sparse_indices[ikernel].rend() ;++it) {
	//	if (it->size() == 0)
	//		continue;
	//	else {
	//		std::cout << it->size() << endl;
	//		last_contributing_str = it.base() - sparse_indices[ikernel].begin() -1;
	//		break;
	//	}
	//}

	// Clean SparseGP::sparse_indices
	for (int itp = 0; itp < (int)id_discard_by_type.size(); itp++) {

		const int cum_count = sparse_descriptors[ ikernel ].cumulative_type_count[ itp ];

		// std::cout << "IDs of type " << itp << " to be discarded:" << endl;
		// for (int i=0; i < (int)id_discard_by_type[itp].size(); i++)
		//     std::cout << " " << id_discard_by_type[itp][i];
		//  std::cout << std::endl;

		for (int j = (int)id_discard_by_type[ itp ].size() - 1; j >= 0; j--) {
			const int id_discard = id_discard_by_type[ itp ][ j ] - cum_count;
			for (int istr = 0; istr < (int)sparse_indices[ ikernel ].size(); istr++) {
				if (id_discard < cum_type_count[ istr ][ itp ]) {
					int order_by_type_in_str = 0;
					if (istr == 0)
						order_by_type_in_str = id_discard;
					else
						order_by_type_in_str = id_discard - cum_type_count[ istr - 1 ][ itp ];

					int found        = -1;
					int index_in_str = -1;
					for (int i = 0; i < (int)sparse_indices[ ikernel ][ istr ].size(); i++) {
						if (training_structures[ istr ]->species[ sparse_indices[ ikernel ][ istr ][ i ] ] == itp) {
							found++;
							if (found == order_by_type_in_str) {
								index_in_str = sparse_indices[ ikernel ][ istr ][ i ];
								break;
							}
						}
					}

					// For the last structure, clean up m_iaEnvsAdded here.
					// The previous structures have to be cleaned at a higher level function call, as the data is not available here
					if (istr == (int)sparse_indices[ ikernel ].size() - 1) {
						//std::cout << "In frame " << istr << " cluster " << index_in_str  << " is discarded with " << m_iaEnvsAdded[index_in_str] << " -> ";
						m_iaEnvsAdded[ index_in_str ] = bit_set_to( m_iaEnvsAdded[ index_in_str ], ikernel + 1, 0 );
						//std::cout << m_iaEnvsAdded[index_in_str] << endl;
					}

					std::vector<int>::iterator it = find( sparse_indices[ ikernel ][ istr ].begin(), sparse_indices[ ikernel ][ istr ].end(), index_in_str );
					if (it != sparse_indices[ ikernel ][ istr ].end())
						sparse_indices[ ikernel ][ istr ].erase( it );

					if (!new_restart)
						if (istr < (int)sparse_indices[ ikernel ].size() - 1) // Need to write a new restart
							new_restart = true;

					break;
				}
			}
		}
	}


	// Decrement counts in sparse_descriptors[ikernel].cumulative_type_count[ispecies count]
	// Should be done last, only before n_clusters and n_sparse
	for (int i = 1; i < (int)sparse_descriptors[ ikernel ].cumulative_type_count.size(); i++)
		for (int j = i - 1; j >= 0; j--)
			sparse_descriptors[ ikernel ].cumulative_type_count[ i ] -= n_removed_by_type[ j ];

	//std::cout << "After CUR cum:";
	//for (int i=0; i < (int)sparse_descriptors[ ikernel ].cumulative_type_count.size(); i++) {
	//	std::cout << " " << sparse_descriptors[ ikernel ].cumulative_type_count[i];
	//}
	//std::cout << endl;

	// Decrement sparse_descriptors[].n_clusters
	sparse_descriptors[ ikernel ].n_clusters -= (int)id_discard.size();

	// Modify SparseGP::n_sparse
	n_sparse -= (int)id_discard.size();

	// reset CUR_buffer for this kernel
	std::fill( CUR_buffer[ ikernel ].begin(), CUR_buffer[ ikernel ].end(), 0 );


	// std::vector<int> structure_n_sparse( training_structures.size(), 0 );
	// cumulative_training_type_count = *(new std::vector<std::vector<std::vector<int> > >( sparse_descriptors.size() ) );
	// cumulative_training_type_count[ ikernel ] = *(new std::vector<std::vector<int> >( training_structures.size() ) );
	//
	//   for (int itp=0; itp < sparse_descriptors[ ikernel ].n_types; itp++)
	// 	cumulative_training_type_count[ ikernel ][ 0 ].push_back( 0 );
	//
	//   for (int i=0; i < (int)training_structures.size()-1; i++)
	//       for (int j=0; j < (int)training_structures[ i ]->descriptors.size() ; j++)
	//           for (int k=0; k < (int)training_structures[ i ]->descriptors[ j ].atom_indices.size(); k++)
	//               cumulative_training_type_count[ ikernel ][ i+1 ].push_back( cumulative_training_type_count[ ikernel ][ i ][ k ] + (int)training_structures[ i ]->descriptors[ j ].atom_indices[ k ].size() );
}



/**
 * @brief Remove training structures (frames) that no longer contribute any
 * sparse environment, dropping their label columns from Kuf and all their
 * per-structure bookkeeping.
 *
 * Identification is the caller's job (`CUR_K*`), this function just executes the
 * removal for the given frame ids. It slices only label columns (and entries of
 * the label vectors), the sparse rows (`n_sparse`) are untouched. The removed
 * ids are stored in `removed_frames` so higher-level code can mirror the removal
 * in its own structure list, and `new_restart` is set so the restart file is
 * rewritten without these frames.
 *
 * @param id_discard  Ascending list of training-structure indices to remove.
 */
void SparseGP::remove_reference_strucs( const std::vector<int> & id_discard ) {

	if (id_discard.empty())
		return;

	// Label columns to keep: all columns not inside any removed frame's
	// [ label_count[ istr ], label_count[ istr+1 ] ) block
	std::vector<bool> drop( n_labels, false );
	for (int i = 0; i < (int)id_discard.size(); i++) {
		const int istr = id_discard[ i ];
		for (int col = label_count[ istr ]; col < label_count[ istr + 1 ]; col++)
			drop[ col ] = true;
	}

	std::vector<int> keep;
	keep.reserve( n_labels );
	for (int col = 0; col < n_labels; col++)
		if (!drop[ col ])
			keep.push_back( col );

	// Slice the label columns out of every per-kernel Kuf block,
	// and out of the label-indexed vectors (shared across kernels)
	for (int k = 0; k < n_kernels; k++)
		Kuf_kernels[ k ] = PK_MatKeepCols( Kuf_kernels[ k ], keep );

	y               = PK_VecKeepVals( y,               keep );
	noise_vector    = PK_VecKeepVals( noise_vector,    keep );
	e_noise_one     = PK_VecKeepVals( e_noise_one,     keep );
	f_noise_one     = PK_VecKeepVals( f_noise_one,     keep );
	s_noise_one     = PK_VecKeepVals( s_noise_one,     keep );
	inv_e_noise_one = PK_VecKeepVals( inv_e_noise_one, keep );
	inv_f_noise_one = PK_VecKeepVals( inv_f_noise_one, keep );
	inv_s_noise_one = PK_VecKeepVals( inv_s_noise_one, keep );

	// Decrement the running label-count totals by each removed frame's contribution.
	// The frame's full label width w = label_count[istr+1] - label_count[istr] is
	// the source of truth. Energy/stress dims come from the structure, the force
	// labels count is calculated as w - ne - ns so n_labels/n_force_labels stay
	// in sync with the sliced columns even for frames added with a subset of atoms
	// (where forces.GetDim() != the number of force labels actually added).
	for (int i = 0; i < (int)id_discard.size(); i++) {
		const int istr = id_discard[ i ];
		const int w  = label_count[ istr + 1 ] - label_count[ istr ];
		const int ne = training_structures[ istr ]->energy.GetDim();
		const int ns = training_structures[ istr ]->stresses.GetDim();
		n_energy_labels -= ne;
		n_force_labels  -= (w - ne - ns);
		n_stress_labels -= ns;
		n_labels        -= w;
	}

	// Rebuild label_count as the prefix-sum over the surviving frames
	std::vector<int> new_label_count;
	new_label_count.reserve( (int)label_count.size() - (int)id_discard.size() );
	new_label_count.push_back( 0 );
	int i = 0;
	for (int j = 0; j < n_strucs; j++) {
		if ((i < (int)id_discard.size()) && (j == id_discard[ i ])) {
			i++;
			continue;
		}
		new_label_count.push_back( new_label_count.back() + (label_count[ j + 1 ] - label_count[ j ]) );
	}
	label_count = new_label_count;

	// Erase the per-structure bookkeeping in descending order so the indices
	// of not-yet-removed frames stay valid
	for (int i = (int)id_discard.size() - 1; i >= 0; i--) {
		const int istr = id_discard[ i ];
		training_structures.erase( training_structures.begin() + istr );
		training_atom_indices.erase( training_atom_indices.begin() + istr );
		ref_frame_ids.erase( ref_frame_ids.begin() + istr );
		for (int k = 0; k < n_kernels; k++)
			sparse_indices[ k ].erase( sparse_indices[ k ].begin() + istr );
	}
	n_strucs -= (int)id_discard.size();

	// Hand the removed ids to the caller and request a restart rewrite
	removed_frames = id_discard;
	new_restart = true;
}


// END  #ifdef PK_BUILD_xxx
#endif



