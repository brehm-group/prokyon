/*######################################################################
######               _____   _       ___    _____   _____         ######
######              |  ___| | |     / _ \  | ___ \ |  ___|        ######
######       __  __ | |_    | |    / /_\ \ | |_/ / | |__          ######
######       \ \/ / |  _|   | |    |  _  | |    /  |  __|         ######
######        >  <  | |     | |__  | | | | | |\ \  | |___         ######
######       /_/\_\ \_|     \____| \_| |_/ \_| \_| \____/         ######
######                                                            ######
######         Machine Learning for Atomistic Simulation          ######
######         using Sparse Gaussian Process Regression           ######
######                                                            ######
######    (c) Omid Shayestehpour, Hossam Elgabarty,               ######
######        Robert Schade, Christian Dressler, Martin Brehm     ######
######        2024 - 2026                                         ######
######        Paderborn University, Germany                       ######
######                                                            ######
######    https://prokyon-lib.org/xflare                          ######
######                                                            ######
######    Free software under MIT license                         ######
######                                                            ######
######    This code is based on the original FLARE library        ######
######    from J. Vandermause and B. Kozinsky, see                ######
######                                                            ######
######      https://mir-group.github.io/flare/                    ######
######      Nat. Commun. 2022, 13(1), 5183.                       ######
######                                                            ######
######################################################################*/


//>>>HEADER


// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_XFLARE
#define PK_COMPILATION_LANG_CPP
#include "../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE


#include "sparse_gp.h"
#include "kernels/normalized_dot_product.h"

#include <algorithm>
#include <chrono>
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <numeric> // Iota
//#include <assert.h>
//#define _USE_MATH_DEFINES
#include <math.h>





CXF_SparseGP::CXF_SparseGP( CPKInstance & inst, std::vector<CXF_Kernel*> kernels,
		std::vector<CXF_Descriptor*> descriptors, double energy_noise,
		double force_noise, double stress_noise ) : m_IN( inst ), m_LA( inst.m_LA ),
		m_Kuu(                 inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Kuu ),
		//m_Kuf(                 inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Kuf ),
		//m_KnK_e(               inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Other ),
		//m_KnK_f(               inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Other ),
		//m_KnK_s(               inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Other ),
		//m_Sigma(               inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Sigma ),
		//m_Kuu_inverse(         inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Kuu_inverse ),
		m_R_inv(               inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_R_inv ),
		m_L_inv(               inst, (CPKMemLogID)PK_MEMLOG_MAT_SGP_L_inv ),
		m_alpha(               inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_R_inv_diag(          inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_L_diag(              inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_noise_vector(        inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_y(                   inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_e_noise_one(         inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_f_noise_one(         inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_s_noise_one(         inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_inv_e_noise_one(     inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_inv_f_noise_one(     inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_inv_s_noise_one(     inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_likelihood_gradient( inst, (CPKMemLogID)PK_MEMLOG_VEC_SGP_Other ),
		m_kernels( kernels ),
		m_oaDescriptors( descriptors ),
	#ifdef PK_NDP_FAST_BRANCH
		m_fast_pred( inst ),
		// The default of the "branch" key, which code building the GP directly (e.g. the unit tests) never reads
		m_bBranchLoadFast( true ), m_bBranchPredMeanFast( true ),
		m_bBranchPredVarFast( true ), m_bBranchTrainFast( true )
	#else
		m_bBranchLoadFast( false ), m_bBranchPredMeanFast( false ),
		m_bBranchPredVarFast( false ), m_bBranchTrainFast( false )
	#endif
{

	m_new_restart = false;
	m_n_kernels = 0;
	m_n_energy_labels = 0;
	m_n_force_labels = 0;
	m_n_stress_labels = 0;
	m_n_sparse = 0;
	m_n_labels = 0;
	m_n_labels_dropped = 0;
	m_n_labels_dropped_last = 0;
	m_n_labels_cached = 0;
	m_n_strucs = 0;
	m_frame_id_counter = 0;
	m_CUR_method = XFLARE_CUR_KUU; // default: Kuu-based CUR
	m_CUR_seq_scores = true; // default: sequential scoring
	m_eps_floor = 1.0e-10; // regularizer for the CUR diag-inverse scores
	m_tie_rel_tol = 1.0e-2; // CUR score tie tolerance (relative)
	m_frame_cap = 0; // default: no frame cap
	m_frame_buffer = 20;
	m_frame_cap_method = XFLARE_FRAME_CAP_SCALED_LOCAL;
	m_frame_cap_root = 4;
	m_frame_tie_rel_tol = 1.0e-2; // frame score tie tolerance (relative), to be tested
	m_alpha_refine_steps = 5; // default value
	m_Kuu_jitter = 2.5e-9; // default value (1e-8 absolute at sigma = 2)
	m_label_count = std::vector<int>( 1, 0 );

	m_n_kernels = (int)kernels.size();

	m_CUR_buffer_threshold.assign( m_n_kernels, 400 );
	m_avg_env_per_type.assign( m_n_kernels, 0 ); // per-type cap (0 = flat cap at min_env_per_type)
	m_min_env_per_type.assign( m_n_kernels, 500 ); // floor for the per-type cap

	// Count hyperparameters.
	int n_hyps = 0;
	for (int i = 0; i < (int)kernels.size(); i++)
		n_hyps += (int)kernels[ i ]->m_kernel_hyperparameters.size();

	// Set the kernel hyperparameters.
	m_hyperparameters = std::vector<double>( n_hyps + 3, 0 );
	std::vector<double> hyps_curr;
	int hyp_counter = 0;
	for (int i = 0; i < (int)kernels.size(); i++) {
		hyps_curr = kernels[ i ]->m_kernel_hyperparameters;
		for (int j = 0; j < (int)hyps_curr.size(); j++) {
			m_hyperparameters[ hyp_counter ] = hyps_curr[ j ];
			hyp_counter++;
		}
	}

	// Set the noise hyperparameters.
	m_hyperparameters[ n_hyps     ] = energy_noise;
	m_hyperparameters[ n_hyps + 1 ] = force_noise;
	m_hyperparameters[ n_hyps + 2 ] = stress_noise;

	m_energy_noise = energy_noise;
	m_force_noise  = force_noise;
	m_stress_noise = stress_noise;

	// Initialize kernel lists.
	for (int i = 0; i < (int)kernels.size(); i++) {
		m_Kuu_kernels.push_back( CPKLAMatrixD( m_IN, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Kuu_kernels ) );
		m_Kuf_kernels.push_back( CPKLAMatrixD( m_IN, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Kuf_kernels ) );
	}
}




void CXF_SparseGP::initialize_sparse_descriptors( const CXF_Structure & structure ) {

	// Every add_*_environments() walks structure.descriptors[ i ], sparse_descriptors[ i ],
	// CUR_buffer[ i ] and kernels[ i ] with the same index i < n_kernels, so the two counts
	// have to match.
	if ((int)structure.m_descriptors.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::initialize_sparse_descriptors(): Error: The structure carries %d descriptor(s), but the model has %d kernel(s).\n\n",
			(int)structure.m_descriptors.size(), m_n_kernels );
		PKABORT;
	}

	if (m_sparse_descriptors.size() != 0)
		return;

	// Also initialize CUR_buffer
	m_CUR_buffer.resize( structure.m_descriptors.size() );

	for (int i = 0; i < (int)structure.m_descriptors.size(); i++) {
		CXF_ClusterDescriptor empty_descriptor( m_IN );
		empty_descriptor.initialize_cluster( structure.m_descriptors[ i ].m_n_types,
			structure.m_descriptors[ i ].m_n_descriptors );
		m_sparse_descriptors.push_back( empty_descriptor );
		std::vector<std::vector<int> > empty_indices;
		m_sparse_indices.push_back( empty_indices );

		for (int j=0; j<(int)m_CUR_buffer.size(); j++)
			if (structure.m_descriptors[ i ].m_n_types > (int)m_CUR_buffer[ j ].size())
				m_CUR_buffer[ j ].resize( structure.m_descriptors[ i ].m_n_types );
	}
	//cumulative_envs_count.resize( structure.descriptors.size() );
}




std::vector<std::vector<int> > CXF_SparseGP::sort_clusters_by_uncertainty(
		const CXF_Structure & structure, std::vector<CPKLAVectorD> & variances
	) {

	// No longer used in new Prokyon since Selector class. Keep anyway for backward compatibility.

	// Compute cluster uncertainties.
	variances = compute_cluster_uncertainties( structure );

	std::vector<std::vector<int> > sorted_indices;

	for (int i = 0; i < m_n_kernels; i++) {
		// Sort cluster indices by decreasing uncertainty.
		std::vector<int> indices( variances[ i ].GetDim() );
		iota( indices.begin(), indices.end(), 0 );
		CPKLAVectorD v = variances[ i ];
		stable_sort( indices.begin(), indices.end(), [ &v ]( int i1, int i2 ) { return v( i1 ) > v( i2 ); } );
		sorted_indices.push_back( indices );
	}

	return sorted_indices;
}




std::vector<std::vector<int> > CXF_SparseGP::sort_clusters_by_uncertainty( const CXF_Structure & structure ) {

	// No longer used in new Prokyon since Selector class. Keep anyway for backward compatibility.

	// Compute cluster uncertainties.
	std::vector<CPKLAVectorD> variances = compute_cluster_uncertainties( structure );

	std::vector<std::vector<int> > sorted_indices;

	for (int i = 0; i < m_n_kernels; i++) {
		// Sort cluster indices by decreasing uncertainty.
		std::vector<int> indices( variances[ i ].GetDim() );
		iota( indices.begin(), indices.end(), 0 );
		CPKLAVectorD v = variances[ i ];
		stable_sort( indices.begin(), indices.end(), [ &v ]( int i1, int i2 ) { return v( i1 ) > v( i2 ); } );
		sorted_indices.push_back( indices );
	}

	return sorted_indices;
}




std::vector<CPKLAVectorD> CXF_SparseGP::compute_cluster_uncertainties( const CXF_Structure & structure ) {

	// TODO: This only computes the energy-energy variance, and the Sigma matrix is not considered?

	PK_TIMER_START_2( XFLARE_compute_cluster_uncert );

	if (m_L_inv.GetRows() != m_Kuu.GetRows()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_cluster_uncertainties(): Error: L_inv must be up to date to evaluate uncertainties. Please call update_matrices_QR and try again.\n\n" );
		PKABORT;
	}

	// Create cluster descriptors.
	std::vector<CXF_ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < m_n_kernels; i++)
		cluster_descriptors.push_back( CXF_ClusterDescriptor( m_IN, structure.m_descriptors[ i ] ) );

	// Compute cluster uncertainties.
	std::vector<CPKLAVectorD> K_self, Q_self, variances;
	std::vector<CPKLAMatrixD> sparse_kernels;
	int sparse_count = 0;

	for (int i = 0; i < m_n_kernels; i++) {

		K_self.push_back(         m_kernels[ i ]->envs_envs( cluster_descriptors[ i ],  cluster_descriptors[ i ], m_kernels[ i ]->m_kernel_hyperparameters ).GetDiagonalVector() );
		sparse_kernels.push_back( m_kernels[ i ]->envs_envs( cluster_descriptors[ i ], m_sparse_descriptors[ i ], m_kernels[ i ]->m_kernel_hyperparameters ) );

		const int n_clusters = m_sparse_descriptors[ i ].m_n_clusters;
		const CPKLAMatrixD L_inverse_block = m_L_inv.GetBlock( sparse_count, sparse_count, n_clusters, n_clusters );
		sparse_count += n_clusters;

		const CPKLAMatrixD Q1 = LA_MatMatMul_NT( L_inverse_block, sparse_kernels[ i ] );
		Q_self.push_back( LA_MatMatMul_TN_Diag( Q1, Q1 ) );

		// Normalized spilling factor: the share of the environment's own prior variance that the sparse set fails
		// to explain,  rho = ( k(a,a) - k_aU * Kuu^-1 * k_Ua ) / k(a,a),  in [0,1].
		// k(a,a) is the natural scale here and is already at hand as K_self: it absorbs sigma^2 for the normalized
		// kernels, the per-type coefficient for ICM kernel, and the descriptor magnitude for DotProduct kernel.
		CPKLAVectorD rho = CPKLAVectorD::Zero( m_IN, K_self[ i ].GetDim() );

		for (int j = 0; j < K_self[ i ].GetDim(); j++)
			if (K_self[ i ]( j ) > 0.0)
				rho( j ) = ( K_self[ i ]( j ) - Q_self[ i ]( j ) ) / K_self[ i ]( j );

		variances.push_back( rho ); // Ordered by cluster, not by the original atomic order
	}

	PK_TIMER_STOP_2( XFLARE_compute_cluster_uncert );

	return variances;
}




/**
 * @brief Adds the atom environments with a central atom in the given list to the sparse set.
 *
 * Adds, for every kernel, the clusters whose central atom appears in the given list
 * (e.g., highest-error atoms).
 *
 * @param structure         The training structure to select atom environments from.
 * @param atoms             Atom indices to add, one list per kernel (an empty list adds nothing).
 * @param cur               Whether to attempt CUR sparsification.
 * @param no_kernel_update  Skip the Kuu/Kuf update, leaving it to the caller. The sparse
 *                          descriptors are still extended, so the kernel matrices are out
 *                          of sync with them until the caller updates them.
 *
 * @note An atom is added at most once, even if it is repeated in the list, and an atom
 * that has no cluster in a given kernel's descriptor is skipped for that kernel. So the
 * number of added atom environments is not necessarily the size of the given list.
 */
void CXF_SparseGP::add_specific_environments( const CXF_Structure & structure, const std::vector<std::vector<int> > & atoms,
	bool cur, bool no_kernel_update ) {

	// Together with add_all_environments(), this is the only add_*_environments function still in use in the new Prokyon code

	PK_TIMER_START_2( XFLARE_add_specific_envs );

	if ((int)atoms.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_specific_environments(): Error: atoms must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	initialize_sparse_descriptors( structure );

	m_iaEnvsAdded = std::vector<unsigned int>( structure.m_noa, 0 );

	// Gather clusters with central atom in the given list.
	std::vector<std::vector<std::vector<int> > > indices_1;

	for (int i = 0; i < m_n_kernels; i++) {

		const int n_types = structure.m_descriptors[ i ].m_n_types;
		std::vector<std::vector<int> > indices_2;

		for (int j = 0; j < n_types; j++) {

			const int n_clusters = structure.m_descriptors[ i ].m_n_clusters_by_type[ j ];

			std::vector<int> indices_3;
			for (int k = 0; k < n_clusters; k++) { // loop over clusters with a given central atom type
				const int atom_index_1 = structure.m_descriptors[ i ].m_atom_indices[ j ][ k ];
				for (int l = 0; l < (int)atoms[ i ].size(); l++) {
					const int atom_index_2 = atoms[ i ][ l ];
					if (atom_index_1 == atom_index_2) {
						indices_3.push_back( k );
						break;
					}
				}
			}
			indices_2.push_back( indices_3 );
		}
		indices_1.push_back( indices_2 ); // loop over kernels
	}

	// Create cluster descriptors.
	std::vector<CXF_ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < m_n_kernels; i++)
		cluster_descriptors.push_back( CXF_ClusterDescriptor( m_IN, structure.m_descriptors[ i ], indices_1[ i ] ) );

	// Update Kuu and Kuf.
	if (!no_kernel_update) {
		update_Kuu( cluster_descriptors );
		update_Kuf( cluster_descriptors );
	} else {
		// Kuf is not updated, so the KnK and C_mat caches no longer match it
		KnK_cache_clear();
		C_mat_cache_clear();
	}

	// Store sparse environments.
	int n_added_total = 0;

	for (int i = 0; i < m_n_kernels; i++) {

		m_sparse_descriptors[ i ].add_clusters_by_type( structure.m_descriptors[ i ], indices_1[ i ] );

		std::vector<int> added_indices;

		// Recover the atom indices from `indices_1` for this kernel
		for (int j = 0; j < structure.m_descriptors[ i ].m_n_types; j++) {
			for (int k = 0; k < (int)indices_1[ i ][ j ].size(); k++) {
				const int rel_index  = indices_1[ i ][ j ][ k ];
				const int atom_index = structure.m_descriptors[ i ].m_atom_indices[ j ][ rel_index ];
				added_indices.push_back( atom_index );
				m_CUR_buffer[ i ][ j ] += 1;
			}
		}

		// Set restart bit
		for (int k = 0; k < (int)added_indices.size(); k++)
			bit_set_inplace( m_iaEnvsAdded[ added_indices[ k ] ], i + 1 );

		n_added_total += (int)added_indices.size();

		m_sparse_indices[ i ].push_back( added_indices );
	}

	// Only perform CUR if new sparse envs are added
	if (cur && (n_added_total == 0))
		cur = false;

	// Check the CUR buffer of each kernel
	std::vector<bool> prune_kernel;
	if (cur) {
		prune_kernel = CUR_full_buffer();
		cur = std::any_of( prune_kernel.begin(), prune_kernel.end(), []( bool full ) { return full; } );
	}

	// CUR sparsification; both branches cap the reference frames before stack_Kuu(),
	// except without a kernel update (Kuu lacks the new envs then)
	if (cur) {
		run_CUR( prune_kernel );
	} else {
		m_removed_frames.clear();
		if (!no_kernel_update)
			cap_reference_frames();
		stack_Kuu();
	}

	PK_TIMER_STOP_2( XFLARE_add_specific_envs );
}




// void SparseGP::add_restart_sparse_set( const Structure & structure, const std::vector<int> atoms,
//                                        std::vector<ClusterDescriptor> cluster_descriptors ) {
//
// 	PK_TIMER_START_2( XFLARE_add_specific_envs );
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
// 	PK_TIMER_STOP_2( XFLARE_add_specific_envs );
// }




/**
 * @brief Adds the most uncertain atom environments from a structure to the sparse set.
 *
 * Sorts atom environments by uncertainty and adds them up to n_added per kernel,
 * provided their variance exceeds the kernel-specific threshold.
 *
 * @param structure   The training structure to select atom environments from.
 * @param n_added     Maximum number of uncertain atom environments to add per kernel (0 adds all).
 * @param thresholds  Minimum uncertainty variance to accept an environment (per kernel).
 * @param cur         Whether to attempt CUR sparsification.
 */
void CXF_SparseGP::add_uncertain_environments( const CXF_Structure & structure, const std::vector<int> & n_added,
	const std::vector<double> & thresholds, bool cur ) {

	// No longer used in new Prokyon since Selector class. Keep anyway for backward compatibility.

	PK_TIMER_START_2( XFLARE_add_uncertain_envs );

	if ((int)n_added.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_uncertain_environments(): Error: n_added must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	if ((int)thresholds.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_uncertain_environments(): Error: thresholds must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	m_iaEnvsAdded = std::vector<unsigned int>( structure.m_noa, 0 );

	initialize_sparse_descriptors( structure );

	// Compute cluster uncertainties.
	//std::vector<CPKLAVectorD> variances( n_kernels );
	std::vector<CPKLAVectorD> variances;
	variances.reserve( m_n_kernels );
	for (int z=0;z<m_n_kernels;z++)
		variances.push_back( CPKLAVectorD( m_IN ) );
	const std::vector<std::vector<int> > sorted_indices = sort_clusters_by_uncertainty( structure, variances );

	std::vector<std::vector<int> > n_sorted_indices;

	for (int i = 0; i < m_n_kernels; i++) {

		LA_StableSortVector( variances[ i ], true );

		// Take the first N indices.
		int n_curr = n_added[ i ];
		if ((n_curr > (int)sorted_indices[ i ].size()) || ( n_curr == 0 ))
			n_curr = (int)sorted_indices[ i ].size();

		std::vector<int> n_indices;

		for (int j = 0; j < n_curr; j++) {
			// Reject envs with a non-positive variance. A variance == 0 is what an atom with no neighbor gets, adding
			// one would put a zero row and a zero diagonal entry into Kuu, leaving it singular apart from Kuu_jitter.
			if (variances[ i ]( j ) <= 0.0)
				break;

			// only accept envs with variances > threshold
			if (variances[ i ]( j ) < thresholds[ i ])
				break;
			n_indices.push_back( sorted_indices[ i ][ j ] );
		}
		n_sorted_indices.push_back( n_indices );
	}

	// Create cluster descriptors.
	std::vector<CXF_ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < m_n_kernels; i++)
		cluster_descriptors.push_back( CXF_ClusterDescriptor( m_IN, structure.m_descriptors[ i ], n_sorted_indices[ i ] ) );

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
	for (int i = 0; i < m_n_kernels; i++) {

		m_sparse_descriptors[ i ].add_clusters( structure.m_descriptors[ i ], n_sorted_indices[ i ] );

		// std::vector<int> cumul_count( sparse_descriptors[ i ].n_types, 0 );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)n_sorted_indices[ i ].size(); k++) {
			const int cluster_val = n_sorted_indices[ i ][ k ];
			for (int j = 0; j < structure.m_descriptors[ i ].m_n_types; j++) {
				const int ccount    = structure.m_descriptors[ i ].m_cumulative_type_count[ j ];
				const int ccount_p1 = structure.m_descriptors[ i ].m_cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && ( cluster_val < ccount_p1 )) {
					m_CUR_buffer[ i ][ j ] += 1;
					const int val        = cluster_val - ccount;
					const int atom_index = structure.m_descriptors[ i ].m_atom_indices[ j ][ val ];
					// cumul_count[ j ]++;
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i + 1 );
					break;
				}
			}
		}

		m_sparse_indices[ i ].push_back( added_indices );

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

	// for (int i = 0; i < (int)CUR_buffer.size(); i++) {
	// 	std::cout << "CUR buffer size for kernel " << i;
	// 	for (int j = 0; j < (int)CUR_buffer[ i ].size(); j++)
	// 		std::cout << " " << CUR_buffer[ i ][ j ];
	// 	std::cout << std::endl;
	// }


	// Check the CUR buffer of each kernel
	std::vector<bool> prune_kernel;
	if (cur) {
		prune_kernel = CUR_full_buffer();
		cur = std::any_of( prune_kernel.begin(), prune_kernel.end(), []( bool full ) { return full; } );
	}

	// CUR sparsification
	if (cur) {
		run_CUR( prune_kernel );
	} else {
		stack_Kuu();
	}

	PK_TIMER_STOP_2( XFLARE_add_uncertain_envs );
}




/**
 * @brief Adds the most uncertain atom environments from a structure to the sparse set.
 *
 * Sorts atom environments by uncertainty and adds the n_added most uncertain ones per kernel.
 * No uncertainty threshold is applied, so n_added is the sole selection criterion.
 *
 * @param structure  The training structure to select atom environments from.
 * @param n_added    Number of uncertain atom environments to add per kernel (0 adds none).
 * @param cur        Whether to attempt CUR sparsification.
 */
void CXF_SparseGP::add_uncertain_environments( const CXF_Structure & structure,
	const std::vector<int> & n_added, bool cur ) {

	// No longer used in new Prokyon since Selector class. Keep anyway for backward compatibility.

	PK_TIMER_START_2( XFLARE_add_uncertain_envs );

	if ((int)n_added.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_uncertain_environments(): Error: n_added must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	m_iaEnvsAdded = std::vector<unsigned int>( structure.m_noa, 0 );

	initialize_sparse_descriptors( structure );

	// Compute cluster uncertainties.
	const std::vector<std::vector<int> > sorted_indices = sort_clusters_by_uncertainty( structure );

	std::vector<std::vector<int> > n_sorted_indices;

	for (int i = 0; i < m_n_kernels; i++) {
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
	std::vector<CXF_ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < m_n_kernels; i++)
		cluster_descriptors.push_back( CXF_ClusterDescriptor( m_IN, structure.m_descriptors[ i ], n_sorted_indices[ i ] ) );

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
	for (int i = 0; i < m_n_kernels; i++) {

		m_sparse_descriptors[ i ].add_clusters( structure.m_descriptors[ i ], n_sorted_indices[ i ] );

		// std::vector<int> cumul_count( sparse_descriptors[ i ].n_types, 0 );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)n_sorted_indices[ i ].size(); k++) {
			const int cluster_val = n_sorted_indices[ i ][ k ];
			for (int j = 0; j < structure.m_descriptors[ i ].m_n_types; j++) {
				const int ccount    = structure.m_descriptors[ i ].m_cumulative_type_count[ j ];
				const int ccount_p1 = structure.m_descriptors[ i ].m_cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && ( cluster_val < ccount_p1 )) {
					m_CUR_buffer[ i ][ j ] += 1;
					const int val        = cluster_val - ccount;
					const int atom_index = structure.m_descriptors[ i ].m_atom_indices[ j ][ val ];
					// cumul_count[ j ]++;
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i + 1 );
					break;
				}
			}
		}

		m_sparse_indices[ i ].push_back( added_indices );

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

	// Check the CUR buffer of each kernel
	std::vector<bool> prune_kernel;
	if (cur) {
		prune_kernel = CUR_full_buffer();
		cur = std::any_of( prune_kernel.begin(), prune_kernel.end(), []( bool full ) { return full; } );
	}

	// CUR sparsification
	if (cur) {
		run_CUR( prune_kernel );
	} else {
		stack_Kuu();
	}

	PK_TIMER_STOP_2( XFLARE_add_uncertain_envs );
}




/**
 * @brief Adds a mixed set of sparse atom environments from a structure.
 *
 * Adds atom environments whose central atom is in the given list
 * (e.g., highest-error atoms), then adds the most uncertain atom
 * environments with variance above a specified threshold,
 * up to n_added per kernel, skipping any environment already
 * covered by the given list.
 *
 * @param structure   The training structure to select atom environments from.
 * @param n_added     Maximum number of uncertain atom environments to add per kernel (0 adds all).
 * @param thresholds  Minimum uncertainty variance to accept an environment (per kernel).
 * @param atoms       Atom indices to add unconditionally (e.g., highest-error atoms), one list per kernel.
 * @param cur         Whether to attempt CUR sparsification.
 *
 * @details A single Kuu/Kuf update and CUR/stack is performed after
 * both set of atom environments have been added.
 *
 * @note The uncertainties are computed against the sparse set as it stands _before_
 * the `atoms` environments are added, so the uncertain ranking does not account for
 * them beyond skipping envs that share a central atom with the given list.
 */
void CXF_SparseGP::add_mix_environments(
		const CXF_Structure & structure,
		const std::vector<int> & n_added,
		const std::vector<double> & thresholds,
		const std::vector<std::vector<int> > & atoms,
		bool cur
	) {

	// No longer used in new Prokyon since Selector class. Keep anyway for backward compatibility.

	PK_TIMER_START_2( XFLARE_add_mix_envs );

	if ((int)n_added.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_mix_environments(): Error: n_added must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	if ((int)thresholds.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_mix_environments(): Error: thresholds must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	if ((int)atoms.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_mix_environments(): Error: atoms must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	m_iaEnvsAdded = std::vector<unsigned int>( structure.m_noa, 0 );

	initialize_sparse_descriptors( structure );

	// -------------------------------------------------------------------------
	// Collect environments with central atom in the given list
	// -------------------------------------------------------------------------
	std::vector<std::vector<std::vector<int> > > specified_indices;

	for (int i = 0; i < m_n_kernels; i++) {
		const int n_types = structure.m_descriptors[ i ].m_n_types;
		std::vector<std::vector<int> > indices_2;
		for (int j = 0; j < n_types; j++) {
			const int n_clusters = structure.m_descriptors[ i ].m_n_clusters_by_type[ j ];
			std::vector<int> indices_3;
			for (int k = 0; k < n_clusters; k++) { // loop over clusters with a given central atom type
				const int atom_index_1 = structure.m_descriptors[ i ].m_atom_indices[ j ][ k ];
				for (int l = 0; l < (int)atoms[ i ].size(); l++) {
					if (atom_index_1 == atoms[ i ][ l ]) {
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
	//std::vector<CPKLAVectorD> variances( n_kernels );
	std::vector<CPKLAVectorD> variances;
	variances.reserve( m_n_kernels );
	for (int z=0;z<m_n_kernels;z++)
		variances.push_back( CPKLAVectorD( m_IN ) );
	const std::vector<std::vector<int> > sorted_indices = sort_clusters_by_uncertainty( structure, variances );

	std::vector<std::vector<int> > uncertain_indices;

	for (int i = 0; i < m_n_kernels; i++) {

		LA_StableSortVector( variances[ i ], true );

		// Maximum number of uncertain envs to accept for this kernel
		const int n_max = n_added[ i ];

		std::vector<int> n_indices;

		for (int j = 0; j < (int)sorted_indices[ i ].size(); j++) {

			// The cap only counts accepted envs, so candidates skipped below because they
			// are already covered by the given list do not consume the budget
			if ((n_max != 0) && ((int)n_indices.size() >= n_max))
				break;

			// Reject envs with a non-positive variance
			if (variances[ i ]( j ) <= 0.0)
				break;

			// Only accept envs with variances larger than threshold
			if (variances[ i ]( j ) < thresholds[ i ])
				break;

			const int candidate = sorted_indices[ i ][ j ];

			// Find the central atom index of added uncertain env
			int atom_index = -1;
			for (int t = 0; t < structure.m_descriptors[ i ].m_n_types && atom_index < 0; t++) {
				const int ccount    = structure.m_descriptors[ i ].m_cumulative_type_count[ t ];
				const int ccount_p1 = structure.m_descriptors[ i ].m_cumulative_type_count[ t + 1 ];
				if ((candidate >= ccount) && (candidate < ccount_p1))
					atom_index = structure.m_descriptors[ i ].m_atom_indices[ t ][ candidate - ccount ];
			}

			// Skip if already included by the given list
			bool included = false;
			for (int k = 0; k < (int)atoms[ i ].size(); k++) {
				if (atoms[ i ][ k ] == atom_index) {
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
	std::vector<CXF_ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < m_n_kernels; i++) {
		// Combine given and uncertain indices
		std::vector<std::vector<int> > combined = specified_indices[ i ];
		for (int j = 0; j < (int)combined.size(); j++) {
			for (int k = 0; k < (int)uncertain_indices[ i ].size(); k++) {
				const int cluster_val = uncertain_indices[ i ][ k ];
				const int ccount    = structure.m_descriptors[ i ].m_cumulative_type_count[ j ];
				const int ccount_p1 = structure.m_descriptors[ i ].m_cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && (cluster_val < ccount_p1))
					combined[ j ].push_back( cluster_val - ccount );
			}
		}
		cluster_descriptors.push_back( CXF_ClusterDescriptor( m_IN, structure.m_descriptors[ i ], combined ) );
	}

	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );

	// -------------------------------------------------------------------------
	// Store sparse environments and update bookkeeping
	// -------------------------------------------------------------------------
	int n_added_total = 0;

	for (int i = 0; i < m_n_kernels; i++) {

		m_sparse_descriptors[ i ].add_clusters_by_type( structure.m_descriptors[ i ], specified_indices[ i ] );
		m_sparse_descriptors[ i ].add_clusters( structure.m_descriptors[ i ], uncertain_indices[ i ] );

		std::vector<int> added_indices;

		// Recover the atom indices from `specified_indices` for this kernel
		for (int j = 0; j < structure.m_descriptors[ i ].m_n_types; j++) {
			for (int k = 0; k < (int)specified_indices[ i ][ j ].size(); k++) {
				const int rel_index  = specified_indices[ i ][ j ][ k ];
				const int atom_index = structure.m_descriptors[ i ].m_atom_indices[ j ][ rel_index ];
				added_indices.push_back( atom_index );
				m_CUR_buffer[ i ][ j ] += 1; // Include the given envs in CUR_buffer?
			}
		}

		// Find the atom indices of added uncertain envs
		for (int k = 0; k < (int)uncertain_indices[ i ].size(); k++) {
			const int cluster_val = uncertain_indices[ i ][ k ];
			for (int j = 0; j < structure.m_descriptors[ i ].m_n_types; j++) {
				const int ccount    = structure.m_descriptors[ i ].m_cumulative_type_count[ j ];
				const int ccount_p1 = structure.m_descriptors[ i ].m_cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
					const int atom_index = structure.m_descriptors[ i ].m_atom_indices[ j ][ cluster_val - ccount ];
					added_indices.push_back( atom_index );
					m_CUR_buffer[ i ][ j ] += 1;
					break;
				}
			}
		}

		for (int k = 0; k < (int)added_indices.size(); k++)
			bit_set_inplace( m_iaEnvsAdded[ added_indices[ k ] ], i + 1 );

		n_added_total += (int)added_indices.size();

		m_sparse_indices[ i ].push_back( added_indices );
	}

	// -------------------------------------------------------------------------
	// CUR sparsification
	// -------------------------------------------------------------------------

	// Only perform CUR if new sparse envs are added. Both `atoms` (no force error above
	// the threshold) and the uncertain set (no variance above the threshold) can be empty
	if (cur && (n_added_total == 0))
		cur = false;

	// Check the CUR buffer of each kernel
	std::vector<bool> prune_kernel;
	if (cur) {
		prune_kernel = CUR_full_buffer();
		cur = std::any_of( prune_kernel.begin(), prune_kernel.end(), []( bool full ) { return full; } );
	}

	if (cur) {
		run_CUR( prune_kernel );
	} else {
		stack_Kuu();
	}

	PK_TIMER_STOP_2( XFLARE_add_mix_envs );
}




/**
 * @brief Adds a random subset of the atom environments of a structure to the sparse set.
 *
 * Draws n_added atom environments per kernel uniformly at random and without replacement,
 * from all clusters of the structure.
 *
 * @param structure  The training structure to select atom environments from.
 * @param n_added    Number of atom environments to add per kernel (0 adds none).
 * @param cur        Whether to attempt CUR sparsification.
 *
 * @note It uses the m_oRandom member, which is reproducible across runs unless it is seeded.
 */
void CXF_SparseGP::add_random_environments( const CXF_Structure & structure,
		const std::vector<int> & n_added, bool cur ) {

	// No longer used in new Prokyon since Selector class. Keep anyway for backward compatibility.

	PK_TIMER_START_2( XFLARE_add_random_envs );

	if ((int)n_added.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_random_environments(): Error: n_added must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	m_iaEnvsAdded = std::vector<unsigned int>( structure.m_noa, 0 );

	initialize_sparse_descriptors( structure );

	// Randomly select environments without replacement.
	std::vector<std::vector<int> > envs1;
	for (int i = 0; i < m_n_kernels; i++) {
		std::vector<int> envs2;
		const int n_clusters = structure.m_descriptors[ i ].m_n_clusters;
		std::vector<int> clusters( n_clusters );
		std::iota( clusters.begin(), clusters.end(), 0 );
		RandomShuffleArray( clusters, m_oRandom ); // The project RNG, so runs stay reproducible
		int n_curr = n_added[ i ];
		if (n_curr > n_clusters)
			n_curr = n_clusters;
		for (int k = 0; k < n_curr; k++)
			envs2.push_back( clusters[ k ] );
		envs1.push_back( envs2 );
	}

	// Create cluster descriptors.
	std::vector<CXF_ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < m_n_kernels; i++)
		cluster_descriptors.push_back( CXF_ClusterDescriptor( m_IN, structure.m_descriptors[ i ], envs1[ i ] ) );

	// Update Kuu and Kuf.
	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );

	// Only perform CUR if new sparse envs are added
	if (cur) {
		cur = false;
		for (int i = 0; i < (int)envs1.size(); i++) {
			if (envs1[ i ].size() > 0) {
				cur = true;
				break;
			}
		}
	}

	// Store sparse environments.
	for (int i = 0; i < m_n_kernels; i++) {

		m_sparse_descriptors[ i ].add_clusters( structure.m_descriptors[ i ], envs1[ i ] );

		// std::vector<int> cumul_count( sparse_descriptors[ i ].n_types, 0 );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)envs1[ i ].size(); k++) {
			const int cluster_val = envs1[ i ][ k ];
			for (int j = 0; j < structure.m_descriptors[ i ].m_n_types; j++) {
				const int ccount = structure.m_descriptors[ i ].m_cumulative_type_count[ j ];
				const int ccount_p1 = structure.m_descriptors[ i ].m_cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
					m_CUR_buffer[ i ][ j ] += 1;
					const int val = cluster_val - ccount;
					const int atom_index = structure.m_descriptors[ i ].m_atom_indices[ j ][ val ];
					//cumul_count[ j ]++;
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i+1 );
					break;
				}
			}
		}

		m_sparse_indices[ i ].push_back( added_indices );

		// store cumulative sparse env per type count
		// if (cumulative_envs_count[ i ].size() == 0)
		// 	cumulative_envs_count[ i ].push_back( cumul_count );
		// else {
		// 	for (int itp = 0; itp < (int)cumul_count.size(); itp++)
		// 		cumul_count[ itp ] += cumulative_envs_count[ i ].back()[ itp ];
		// 	cumulative_envs_count[ i ].push_back( cumul_count );
		// }
	}

	// Check the CUR buffer of each kernel
	std::vector<bool> prune_kernel;
	if (cur) {
		prune_kernel = CUR_full_buffer();
		cur = std::any_of( prune_kernel.begin(), prune_kernel.end(), []( bool full ) { return full; } );
	}

	// CUR sparsification
	if (cur) {
		run_CUR( prune_kernel );
	} else {
		stack_Kuu();
	}

	PK_TIMER_STOP_2( XFLARE_add_random_envs );
}




/**
 * @brief Adds every environment of a structure to the sparse set.
 *
 * Adds all clusters of the structure, for every kernel.
 *
 * @param structure  The training structure to select atom environments from.
 * @param cur        Whether to attempt CUR sparsification.
 *
 * @note Environments are added without looking at their descriptors, so an atom with no
 * neighbor is added as well. The kernels map such an environment onto an all-zero row,
 * which leaves Kuu with a zero row and a zero diagonal entry, i.e. singular apart from
 * Kuu_jitter.
 */
void CXF_SparseGP::add_all_environments( const CXF_Structure & structure, bool cur ) {

	// Used in the new Prokyon code for the first training structure

	PK_TIMER_START_2( XFLARE_add_all_envs );

	m_iaEnvsAdded = std::vector<unsigned int>( structure.m_noa, 0 );

	initialize_sparse_descriptors( structure );

	// Create cluster descriptors.
	std::vector<CXF_ClusterDescriptor> cluster_descriptors;

	for (int i = 0; i < m_n_kernels; i++) {
		CXF_ClusterDescriptor cluster_descriptor = CXF_ClusterDescriptor( m_IN, structure.m_descriptors[ i ] );
		cluster_descriptors.push_back( cluster_descriptor );
	}

	// Update Kuu and Kuf.
	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );

	// Store sparse environments.
	for (int i = 0; i < m_n_kernels; i++) {

		m_sparse_descriptors[ i ].add_all_clusters( structure.m_descriptors[ i ] );

		std::vector<int> added_indices;

		// Recover the atom indices in the same per-type order in which add_all_clusters() just appended the clusters.
		for (int j = 0; j < structure.m_descriptors[ i ].m_n_types; j++) {
			const int n_clusters = structure.m_descriptors[ i ].m_n_clusters_by_type[ j ];
			for (int k = 0; k < n_clusters; k++) {
				const int atom_index = structure.m_descriptors[ i ].m_atom_indices[ j ][ k ];
				added_indices.push_back( atom_index );
			}
			// Increment the CUR buffer (all clusters of every type are added)
			m_CUR_buffer[ i ][ j ] += n_clusters;
		}

		// Set restart bit
		for (int k = 0; k < (int)added_indices.size(); k++)
			bit_set_inplace( m_iaEnvsAdded[ added_indices[ k ] ], i + 1 );

		m_sparse_indices[ i ].push_back( added_indices );
	}

	// Check the CUR buffer of each kernel
	std::vector<bool> prune_kernel;
	if (cur) {
		prune_kernel = CUR_full_buffer();
		cur = std::any_of( prune_kernel.begin(), prune_kernel.end(), []( bool full ) { return full; } );
	}

	// CUR sparsification; both branches cap the reference frames before stack_Kuu()
	if (cur) {
		run_CUR( prune_kernel );
	} else {
		m_removed_frames.clear();
		cap_reference_frames();
		stack_Kuu();
	}

	PK_TIMER_STOP_2( XFLARE_add_all_envs );
}




void CXF_SparseGP::update_Kuu( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors ) {

	PK_TIMER_START_2( XFLARE_update_Kuu );

	// Update Kuu matrices.
	for (int i = 0; i < m_n_kernels; i++) {

		const CPKLAMatrixD prev_block = m_kernels[ i ]->envs_envs( m_sparse_descriptors [ i ], cluster_descriptors[ i ], m_kernels[ i ]->m_kernel_hyperparameters );
		const CPKLAMatrixD self_block = m_kernels[ i ]->envs_envs(   cluster_descriptors[ i ], cluster_descriptors[ i ], m_kernels[ i ]->m_kernel_hyperparameters );

		const int n_sparse = m_sparse_descriptors [ i ].m_n_clusters;
		const int n_envs   = cluster_descriptors[ i ].m_n_clusters;
		const int n_types  = cluster_descriptors[ i ].m_n_types;

		CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, n_sparse + n_envs, n_sparse + n_envs );

		int n1 = 0; // Sparse descriptor counter 1
		int n2 = 0; // Cluster descriptor counter 1

		// TODO: Generalize to allow comparisons across types.
		for (int j = 0; j < n_types; j++) {

			int n3 = 0; // Sparse descriptor counter 2
			int n4 = 0; // Cluster descriptor counter 2
			const int n5 = m_sparse_descriptors [ i ].m_n_clusters_by_type[ j ];
			const int n6 =   cluster_descriptors[ i ].m_n_clusters_by_type[ j ];

			for (int k = 0; k < n_types; k++) {
				const int n7 = m_sparse_descriptors [ i ].m_n_clusters_by_type[ k ];
				const int n8 =   cluster_descriptors[ i ].m_n_clusters_by_type[ k ];

				// This can be optimized by merging the "GetBlock()" into "AssignBlock()" below...
				const CPKLAMatrixD prev_vals_1 = prev_block.GetBlock( n1, n4, n5, n8 );
				const CPKLAMatrixD prev_vals_2 = prev_block.GetBlock( n3, n2, n7, n6 );
				const CPKLAMatrixD self_vals   = self_block.GetBlock( n2, n4, n6, n8 );

				kern_mat.AssignBlock( m_Kuu_kernels[ i ],      n5, n7, n1, n3, n1 + n2,      n3 + n4      );
				kern_mat.AssignBlock( prev_vals_1,             n5, n8,  0,  0, n1 + n2,      n3 + n4 + n7 );
				kern_mat.AssignBlock( prev_vals_2.Transpose(), n6, n7,  0,  0, n1 + n2 + n5, n3 + n4      );
				kern_mat.AssignBlock( self_vals,               n6, n8,  0,  0, n1 + n2 + n5, n3 + n4 + n7 );

				n3 += n7;
				n4 += n8;
			}

			n1 += n5;
			n2 += n6;
		}

		m_Kuu_kernels[ i ] = kern_mat;

		// Update sparse count.
		m_n_sparse += n_envs;
	}

	PK_TIMER_STOP_2( XFLARE_update_Kuu );
}




void CXF_SparseGP::update_Kuf( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors ) {

	PK_TIMER_START_2( XFLARE_update_Kuf );

	// Compute kernels between new sparse environments and training structures
	for (int i = 0; i < m_n_kernels; i++) {

		const int n_envs  = cluster_descriptors[ i ].m_n_clusters;
		const int n_types = cluster_descriptors[ i ].m_n_types;

		// No new environments for this kernel: its Kuf stays as it is
		if (n_envs == 0)
			continue;

		// Per type, the old rows first, then the new ones
		std::vector<int> n_old( n_types ), n_new( n_types ), inds( n_types + 1, 0 );

		for (int k = 0; k < n_types; k++) {
			n_old[ k ] = m_sparse_descriptors[ i ].m_n_clusters_by_type[ k ];
			n_new[ k ] =  cluster_descriptors[ i ].m_n_clusters_by_type[ k ];
			inds[ k + 1 ] = inds[ k ] + n_old[ k ] + n_new[ k ];
		}

		// Keeps the old entries in place; the new rows are unset and filled below
		m_Kuf_kernels[ i ].InsertRows( n_old, n_new );

		#ifdef PK_NDP_FAST_BRANCH
			if (m_bBranchTrainFast && m_fast_pred.is_supported( *this ))
				m_fast_pred.prepare_adhoc_envs( *this, i, cluster_descriptors[ i ] );
		#endif

		// Fill the new rows in the label columns of every training frame
		for (int j = 0; j < m_n_strucs; j++) {

			const int n_atoms = m_training_structures[ j ]->m_noa;

			// New environments x frame j: columns E, F of every atom, S, even if the frame lacks some of these labels

			CPKLAMatrixD envs_struc_kernels( m_IN );

			#ifdef PK_NDP_FAST_BRANCH
				if (m_bBranchTrainFast && m_fast_pred.is_supported( *this ))
					envs_struc_kernels = m_fast_pred.envs_struc_adhoc(
						*this,
						i,
						cluster_descriptors[ i ],
						m_training_structures[ j ]->m_descriptors[ i ] );
				else
			#endif
					envs_struc_kernels = m_kernels[ i ]->envs_struc(
						cluster_descriptors[ i ],
						m_training_structures[ j ]->m_descriptors[ i ],
						m_kernels[ i ]->m_kernel_hyperparameters );

			// All atoms in their order: the force columns are one block
			const std::vector<int> & atom_indices = m_training_atom_indices[ j ];
			bool all_atoms = ((int)atom_indices.size() == n_atoms);
			for (int a = 0; all_atoms && (a < (int)atom_indices.size()); a++)
				if (atom_indices[ a ] != a)
					all_atoms = false;

			int n2 = 0; // Cluster descriptor count

			// Copy the new environments type by type, as envs_struc groups them by type as well
			for (int k = 0; k < n_types; k++) {

				// First row of the new environments of type k, first label column of frame j
				const int dst_r = inds[ k ] + n_old[ k ];
				const int n4 = n_new[ k ];
				int col = m_label_count[ j ];

				// Energy: column 0 of envs_struc
				if (m_training_structures[ j ]->m_energy.GetDim() != 0) {
					m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n4, 1, n2, 0, dst_r, col );
					col++;
				}

				// Forces: 3 columns per training atom, from column 1 + 3 * atom of envs_struc
				if (m_training_structures[ j ]->m_forces.GetDim() != 0) {
					if (all_atoms) {
						m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n4, 3 * n_atoms, n2, 1, dst_r, col );
						col += 3 * n_atoms;
					} else {
						for (int a = 0; a < (int)atom_indices.size(); a++) {  // Allow adding a subset of force labels
							m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n4, 3, n2, atom_indices[ a ] * 3 + 1, dst_r, col );
							col += 3;
						}
					}
				}

				// Stress: the 6 columns after the forces of all atoms
				if (m_training_structures[ j ]->m_stresses.GetDim() != 0) {
					m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n4, 6, n2, n_atoms * 3 + 1, dst_r, col );
					col += 6;
				}

				// The new rows are not zeroed, so every label column of the frame must be written
				if (col != m_label_count[ j + 1 ]) {
					m_IN.pkiprintf_err( "\nCXF_SparseGP::update_Kuf(): Error: Wrote label columns %d to %d of frame %d, but the frame has columns %d to %d. This signals a bug!\n\n",
						m_label_count[ j ], col - 1, j, m_label_count[ j ], m_label_count[ j + 1 ] - 1 );
					PKABORT;
				}

				n2 += n4;
			}

		} // END for j

		#ifdef PK_NDP_FAST_BRANCH
			if (m_bBranchTrainFast && m_fast_pred.is_supported( *this ))
				m_fast_pred.clear_adhoc_envs( i );
		#endif

	} // END for i

	// OS 18.11.2026: Original code, replaced by the in-place insert of the new rows above
/*
	// Compute kernels between new sparse environments and training structures.
	//m_IN.pkiprintf( "update_Kuf n_kernels  %d \n", n_kernels );
	for (int i = 0; i < m_n_kernels; i++) {

		const int n_sparse = m_sparse_descriptors[ i ].m_n_clusters;
		const int n_envs   =  cluster_descriptors[ i ].m_n_clusters;
		const int n_types  =  cluster_descriptors[ i ].m_n_types;

		// Precompute indices.
		std::vector<int> inds( n_types + 1, 0 );
		int counter = 0;

		//m_IN.pkiprintf( "update_Kuf n_types %d\n", n_types );
		for (int j = 0; j < n_types; j++) {
			const int t1 = m_sparse_descriptors [ i ].m_n_clusters_by_type[ j ];
			const int t2 =   cluster_descriptors[ i ].m_n_clusters_by_type[ j ];
			counter += t1 + t2;
			inds[ j + 1 ] = counter;
		}

		// OS: Unset suffices: the types cover all rows, and the E, F, S blocks of each frame cover all its label columns
		CPKLAMatrixD kern_mat = CPKLAMatrixD::Unset( m_IN, n_sparse + n_envs, m_n_labels );

//PK_PRAGMA_OMP( "omp parallel for" )
		//m_IN.pkiprintf( "update_Kuf n_strucs  %d\n", n_strucs );
		for (int j = 0; j < m_n_strucs; j++) {

			const int n_atoms = m_training_structures[ j ]->m_noa;
			const CPKLAMatrixD envs_struc_kernels = m_kernels[ i ]->envs_struc( cluster_descriptors[ i ],
				m_training_structures[ j ]->m_descriptors[ i ], m_kernels[ i ]->m_kernel_hyperparameters );

			int n1 = 0; // Sparse descriptor count
			int n2 = 0; // Cluster descriptor count

			for (int k = 0; k < n_types; k++) {

				int current_count = 0;
				const int u_ind = inds[ k ];
				const int n3 = m_sparse_descriptors [ i ].m_n_clusters_by_type[ k ];
				const int n4 =   cluster_descriptors[ i ].m_n_clusters_by_type[ k ];

				if (m_training_structures[ j ]->m_energy.GetDim() != 0) {
					kern_mat.AssignBlock( m_Kuf_kernels[ i ],   n3, 1, n1, m_label_count[ j ], u_ind,      m_label_count[ j ] );
					kern_mat.AssignBlock( envs_struc_kernels,   n4, 1, n2, 0,                  u_ind + n3, m_label_count[ j ] );
					current_count++;
				}

				if (m_training_structures[ j ]->m_forces.GetDim() != 0) {

					const std::vector<int> atom_indices = m_training_atom_indices[ j ];

					for (int a = 0; a < (int)atom_indices.size(); a++) {  // Allow adding a subset of force labels
						kern_mat.AssignBlock( m_Kuf_kernels[ i ], n3, 3, n1, m_label_count[ j ] + current_count, u_ind,      m_label_count[ j ] + current_count );
						kern_mat.AssignBlock( envs_struc_kernels, n4, 3, n2, atom_indices[ a ] * 3 + 1,          u_ind + n3, m_label_count[ j ] + current_count );
						current_count += 3;
					}
				}

				if (m_training_structures[ j ]->m_stresses.GetDim() != 0) {
					kern_mat.AssignBlock( m_Kuf_kernels[ i ], n3, 6, n1, m_label_count[ j ] + current_count, u_ind,      m_label_count[ j ] + current_count );
					kern_mat.AssignBlock( envs_struc_kernels, n4, 6, n2, n_atoms * 3 + 1,                    u_ind + n3, m_label_count[ j ] + current_count );
				}

				n1 += n3;
				n2 += n4;
			}
		}

		m_Kuf_kernels[ i ] = kern_mat;
	}
*/

	KnK_insert_envs( cluster_descriptors );
	C_mat_insert_envs( cluster_descriptors );

	//#define MB_EXPORT_HISTOGRAMS

	#ifdef MB_EXPORT_HISTOGRAMS

		// Export histogram of the largest matrices to judge their value range
		m_Kuf_kernels[ 0 ].ExportValueHistogram( "histo_kuf.csv" );
		m_training_structures.back()->m_descriptors[ 0 ].m_single_bond_force_dervs.ExportValueHistogram( "histo_sbfd.csv" );
		for (int i=0;i<(int)m_training_structures.back()->m_descriptors[ 0 ].m_descriptors.size();i++) {
			char buf[256];
			sprintf( buf, "histo_desc%d.csv", i+1 );
			m_training_structures.back()->m_descriptors[ 0 ].m_descriptors[ i ].ExportValueHistogram( buf );
		}

	#endif

	PK_TIMER_STOP_2( XFLARE_update_Kuf );
}




void CXF_SparseGP::add_training_structure(
		const CXF_Structure & structure, const std::vector<int> atom_indices,
		double rel_e_noise, double rel_f_noise, double rel_s_noise,
		bool no_kernel_update
	) {

	PK_TIMER_START_2( XFLARE_add_training_structure );

	// Allow adding a subset of force labels
	initialize_sparse_descriptors( structure );

	const int n_atoms = structure.m_noa;
	const int n_energy = structure.m_energy.GetDim();
	int n_force = 0;
	std::vector<int> atoms;
	// {-1} stands for all atoms, so an empty list is no valid input
	if (atom_indices.empty()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::add_training_structure(): Error: The list of atoms is empty (use {-1} for all atoms).\n\n" );
		PKABORT;
	}
	if (atom_indices[ 0 ] == -1) { // add all atoms
		n_force = structure.m_forces.GetDim();
		// Without forces no atom carries force labels, so n_force == 3 * atoms.size() holds for every frame
		if (n_force != 0)
			for (int i = 0; i < n_atoms; i++)
				atoms.push_back( i );
	} else {
		// Each listed atom adds 3 force labels, so the structure needs forces
		if (structure.m_forces.GetDim() == 0) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::add_training_structure(): Error: Force labels of %d listed atoms requested, but the structure has no forces.\n\n",
				(int)atom_indices.size() );
			PKABORT;
		}
		// The forces and the kernel columns of an atom are read without bounds checks
		for (int a = 0; a < (int)atom_indices.size(); a++) {
			if ((atom_indices[ a ] < 0) || (atom_indices[ a ] >= n_atoms)) {
				m_IN.pkiprintf_err( "\nCXF_SparseGP::add_training_structure(): Error: Listed atom %d is out of range (the structure has %d atoms).\n\n",
					atom_indices[ a ], n_atoms );
				PKABORT;
			}
		}
		atoms = atom_indices;
		n_force = (int)atoms.size() * 3;
	}
	m_training_atom_indices.push_back( atoms );
	const int n_stress = structure.m_stresses.GetDim();
	const int n_struc_labels = n_energy + n_force + n_stress;

	// Update labels
	m_label_count.resize( m_training_structures.size() + 2 );
	m_label_count[ m_training_structures.size() + 1 ] = m_n_labels + n_struc_labels;
	m_y.ConservativeResize( m_n_labels + n_struc_labels );

	m_y.AssignSegment( structure.m_energy,   n_energy, 0, m_n_labels );
	m_y.AssignSegment( structure.m_stresses, n_stress, 0, m_n_labels + n_energy + n_force );

	for (int a = 0; a < (int)atoms.size(); a++)
		m_y.AssignSegment( structure.m_forces, 3, atoms[ a ] * 3, m_n_labels + n_energy + a * 3 );

	// Update noise
	m_noise_vector.ConservativeResize( m_n_labels + n_struc_labels );
	m_noise_vector.AssignSegment( CPKLAVectorD::Constant( m_IN, n_energy, 1.0 / (m_energy_noise * m_energy_noise * rel_e_noise * rel_e_noise) ), n_energy, 0, m_n_labels );
	m_noise_vector.AssignSegment( CPKLAVectorD::Constant( m_IN, n_force,  1.0 / (m_force_noise  * m_force_noise  * rel_f_noise * rel_f_noise) ), n_force,  0, m_n_labels + n_energy );
	m_noise_vector.AssignSegment( CPKLAVectorD::Constant( m_IN, n_stress, 1.0 / (m_stress_noise * m_stress_noise * rel_s_noise * rel_s_noise) ), n_stress, 0, m_n_labels + n_energy + n_force );

	// Save "1" vector for energy, force and stress noise, for likelihood gradient calculation
	m_e_noise_one.ConservativeResize( m_n_labels + n_struc_labels );
	m_f_noise_one.ConservativeResize( m_n_labels + n_struc_labels );
	m_s_noise_one.ConservativeResize( m_n_labels + n_struc_labels );

	m_e_noise_one.AssignSegment( CPKLAVectorD::Zero( m_IN, n_struc_labels ), n_struc_labels, 0, m_n_labels );
	m_f_noise_one.AssignSegment( CPKLAVectorD::Zero( m_IN, n_struc_labels ), n_struc_labels, 0, m_n_labels );
	m_s_noise_one.AssignSegment( CPKLAVectorD::Zero( m_IN, n_struc_labels ), n_struc_labels, 0, m_n_labels );

	m_e_noise_one.AssignSegment( CPKLAVectorD::Constant( m_IN, n_energy, 1.0 / (rel_e_noise * rel_e_noise) ), n_energy, 0, m_n_labels );
	m_f_noise_one.AssignSegment( CPKLAVectorD::Constant( m_IN, n_force,  1.0 / (rel_f_noise * rel_f_noise) ), n_force,  0, m_n_labels + n_energy );
	m_s_noise_one.AssignSegment( CPKLAVectorD::Constant( m_IN, n_stress, 1.0 / (rel_s_noise * rel_s_noise) ), n_stress, 0, m_n_labels + n_energy + n_force );

	m_inv_e_noise_one.ConservativeResize( m_n_labels + n_struc_labels );
	m_inv_f_noise_one.ConservativeResize( m_n_labels + n_struc_labels );
	m_inv_s_noise_one.ConservativeResize( m_n_labels + n_struc_labels );

	m_inv_e_noise_one.AssignSegment( CPKLAVectorD::Zero( m_IN, n_struc_labels ), n_struc_labels, 0, m_n_labels );
	m_inv_f_noise_one.AssignSegment( CPKLAVectorD::Zero( m_IN, n_struc_labels ), n_struc_labels, 0, m_n_labels );
	m_inv_s_noise_one.AssignSegment( CPKLAVectorD::Zero( m_IN, n_struc_labels ), n_struc_labels, 0, m_n_labels );

	m_inv_e_noise_one.AssignSegment( CPKLAVectorD::Constant( m_IN, n_energy, rel_e_noise * rel_e_noise ), n_energy, 0, m_n_labels );
	m_inv_f_noise_one.AssignSegment( CPKLAVectorD::Constant( m_IN, n_force,  rel_f_noise * rel_f_noise ), n_force,  0, m_n_labels + n_energy );
	m_inv_s_noise_one.AssignSegment( CPKLAVectorD::Constant( m_IN, n_stress, rel_s_noise * rel_s_noise ), n_stress, 0, m_n_labels + n_energy + n_force );

	// Store training structure
	m_training_structures.push_back( &structure );
	m_ref_frame_ids.push_back( m_frame_id_counter++ ); // stable frame ID that survives frame removals
	m_n_strucs++;


	// Update Kuf kernels
	if (!no_kernel_update) {

		CPKLAMatrixD envs_struc_kernels( m_IN );

		// Kept from the prediction of this structure: the same envs_struc, stacked over the kernels
		#ifdef PK_NDP_FAST_BRANCH
			// Computed by the original code, so not used when the fast branch computes the training kernel
			const bool kept = has_kernel_mat( structure ) && !(m_bBranchTrainFast && m_fast_pred.is_supported( *this ));
		#else
			const bool kept = has_kernel_mat( structure );
		#endif
		const CPKLAMatrixD & src = kept ? structure.m_kernel_mat : envs_struc_kernels;
		int count = 0;

		for (int i = 0; i < m_n_kernels; i++) {

			const int n_sparse = m_sparse_descriptors[ i ].m_n_clusters;
			const int src_r = kept ? count : 0; // First row of kernel i in src
			count += n_sparse;

			if (!kept) {

				#ifdef PK_NDP_FAST_BRANCH
					// Reuses the last frame's dot products, which belong to this structure only if it was predicted
					// right before (TrainOnSnapshot() does), as the stored ones are matched by atom counts only.
					// TODO: give each structure's descriptor values a unique identifier, store it with the dot products,
					// and reuse them only when the identifiers match.
					if (m_bBranchTrainFast && m_fast_pred.is_supported( *this ))
						envs_struc_kernels = m_fast_pred.envs_struc_cached(
							*this,
							i,
							structure.m_descriptors[ i ],
							true /*reuse_dot*/ );
					else
				#endif
						envs_struc_kernels = m_kernels[ i ]->envs_struc(
							m_sparse_descriptors[ i ],
							structure.m_descriptors[ i ],
							m_kernels[ i ]->m_kernel_hyperparameters );
			}

			m_Kuf_kernels[ i ].ConservativeResize( n_sparse, m_n_labels + n_struc_labels );
			m_Kuf_kernels[ i ].AssignBlock( src, n_sparse, n_energy, src_r, 0, 0, m_n_labels );
			m_Kuf_kernels[ i ].AssignBlock( src, n_sparse, n_stress, src_r, 1 + n_atoms * 3, 0, m_n_labels + n_energy + n_force );

			// Only add forces from `atoms`.
			// envs_struc() always returns the full structure width, n_sparse x (1 + n_atoms * 3 + 6),
			// laid out as [energy | forces | stress], so the three force columns of atom `atoms[ a ]`
			// start at 1 + atoms[ a ] * 3, and land in the a-th force slot of this structure's label
			// block. The leading offset is the literal 1 and not n_energy, as that column is present
			// even when the structure carries no energy label.
			for (int a = 0; a < (int)atoms.size(); a++)
				m_Kuf_kernels[ i ].AssignBlock( src, n_sparse, 3, src_r, 1 + atoms[ a ] * 3, 0, m_n_labels + n_energy + a * 3 );
		}

		// Update label count
		m_n_energy_labels += n_energy;
		m_n_force_labels  += n_force;
		m_n_stress_labels += n_stress;
		m_n_labels += n_struc_labels;

		// The label columns of the new frame
		std::vector<int> new_cols;
		for (int col = m_n_labels - n_struc_labels; col < m_n_labels; col++)
			new_cols.push_back( col );
		KnK_update_labels( new_cols, +1.0 );
		C_mat_update_labels( new_cols, +1.0 );

	} else {

		m_n_energy_labels += n_energy;
		m_n_force_labels  += n_force;
		m_n_stress_labels += n_stress;
		m_n_labels += n_struc_labels;

		// Kuf is not updated, so the KnK and C_mat caches no longer match it
		KnK_cache_clear();
		C_mat_cache_clear();
	}

	PK_TIMER_STOP_2( XFLARE_add_training_structure );
}




// void SparseGP::add_restart_training_structure(
// 		const Structure & structure, const std::vector<int> atom_indices,
// 		double rel_e_noise, double rel_f_noise, double rel_s_noise
// ) {
//
// 	PK_TIMER_START_2( XFLARE_add_training_structure );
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
// 	noise_vector.AssignSegment( CPKLAVectorD::Constant( n_energy, 1.0 / (energy_noise * energy_noise * rel_e_noise * rel_e_noise) ), n_energy, 0, n_labels );
// 	noise_vector.AssignSegment( CPKLAVectorD::Constant( n_force,  1.0 / (force_noise  * force_noise  * rel_f_noise * rel_f_noise) ), n_force,  0, n_labels + n_energy );
// 	noise_vector.AssignSegment( CPKLAVectorD::Constant( n_stress, 1.0 / (stress_noise * stress_noise * rel_s_noise * rel_s_noise) ), n_stress, 0, n_labels + n_energy + n_force );
//
// 	// Save "1" vector for energy, force and stress noise, for likelihood gradient calculation
// 	e_noise_one.ConservativeResize( n_labels + n_struc_labels );
// 	f_noise_one.ConservativeResize( n_labels + n_struc_labels );
// 	s_noise_one.ConservativeResize( n_labels + n_struc_labels );
//
// 	e_noise_one.AssignSegment( CPKLAVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
// 	f_noise_one.AssignSegment( CPKLAVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
// 	s_noise_one.AssignSegment( CPKLAVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
//
// 	e_noise_one.AssignSegment( CPKLAVectorD::Constant( n_energy, 1.0 / (rel_e_noise * rel_e_noise) ), n_energy, 0, n_labels );
// 	f_noise_one.AssignSegment( CPKLAVectorD::Constant( n_force,  1.0 / (rel_f_noise * rel_f_noise) ), n_force,  0, n_labels + n_energy );
// 	s_noise_one.AssignSegment( CPKLAVectorD::Constant( n_stress, 1.0 / (rel_s_noise * rel_s_noise) ), n_stress, 0, n_labels + n_energy + n_force );
//
// 	inv_e_noise_one.ConservativeResize( n_labels + n_struc_labels );
// 	inv_f_noise_one.ConservativeResize( n_labels + n_struc_labels );
// 	inv_s_noise_one.ConservativeResize( n_labels + n_struc_labels );
//
// 	inv_e_noise_one.AssignSegment( CPKLAVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
// 	inv_f_noise_one.AssignSegment( CPKLAVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
// 	inv_s_noise_one.AssignSegment( CPKLAVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
//
// 	inv_e_noise_one.AssignSegment( CPKLAVectorD::Constant( n_energy, rel_e_noise * rel_e_noise ), n_energy, 0, n_labels );
// 	inv_f_noise_one.AssignSegment( CPKLAVectorD::Constant( n_force,  rel_f_noise * rel_f_noise ), n_force,  0, n_labels + n_energy );
// 	inv_s_noise_one.AssignSegment( CPKLAVectorD::Constant( n_stress, rel_s_noise * rel_s_noise ), n_stress, 0, n_labels + n_energy + n_force );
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
// 	PK_TIMER_STOP_2( XFLARE_add_training_structure );
// }




void CXF_SparseGP::stack_Kuu() {

	PK_TIMER_START_2( XFLARE_stack_Kuu );

	// Update Kuu.
	m_Kuu = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse );
	int count = 0;

	for (int i = 0; i < (int)m_Kuu_kernels.size(); i++) {

		const int size = m_Kuu_kernels[ i ].GetRows();

		m_Kuu.AssignBlock( m_Kuu_kernels[ i ], size, size, 0, 0, count, count );
		count += size;
	}

	PK_TIMER_STOP_2( XFLARE_stack_Kuu );
}




// Kuu + jitter * sigma^2 * I per kernel block, so the jitter scales with the energy unit
CPKLAMatrixD CXF_SparseGP::Kuu_jittered() const {

	CPKLAVectorD jitter( m_IN, m_Kuu.GetRows() );
	int count = 0;

	for (int i = 0; i < (int)m_Kuu_kernels.size(); i++) {

		const double sig = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
		const double val = m_Kuu_jitter * sig * sig;
		const int size = m_Kuu_kernels[ i ].GetRows();

		for (int j = 0; j < size; j++)
			jitter( count + j ) = val;

		count += size;
	}

	// Avoids to construct large temporary diagonal matrix
	//return LA_MatAdd( m_Kuu, jitter.ToDiagonalMatrix() );
	return LA_MatAddDiagonalMat( m_Kuu, jitter );
}




// Sizes of the diagonal blocks of Kuu, kernel by kernel: one per type where the kernel is exactly zero
// across types (NDP, DP, SE), else one for the whole kernel (ICM). Its Cholesky factor has the same blocks.
std::vector<int> CXF_SparseGP::Kuu_diagonal_blocks() const {

	std::vector<int> blocks;

	for (int i = 0; i < m_n_kernels; i++) {

		const int n = m_Kuu_kernels[ i ].GetRows();
		const double *K = m_Kuu_kernels[ i ].GetRawPointer_CM_Const();
		const std::vector<int> & n_types = m_sparse_descriptors[ i ].m_n_clusters_by_type;

		int n_sum = 0;
		for (int t = 0; t < (int)n_types.size(); t++)
			n_sum += n_types[ t ];

		// Each column of type t must be zero outside the rows of type t
		bool by_type = (n_sum == n);
		int first = 0;
		for (int t = 0; by_type && (t < (int)n_types.size()); t++) {
			const int last = first + n_types[ t ];
			for (int c = first; by_type && (c < last); c++) {
				const double *col = K + (size_t)c * n;
				for (int r = 0; by_type && (r < first); r++)
					by_type = (col[ r ] == 0.0);
				for (int r = last; by_type && (r < n); r++)
					by_type = (col[ r ] == 0.0);
			}
			first = last;
		}

		if (!by_type) {
			blocks.push_back( n );
			continue;
		}

		for (int t = 0; t < (int)n_types.size(); t++)
			if (n_types[ t ] > 0)
				blocks.push_back( n_types[ t ] );
	}

	return blocks;
}




#ifdef UNUSED_CODE


	void CXF_SparseGP::stack_Kuf() {

		PK_TIMER_START_2( XFLARE_stack_Kuf );

		// Update Kuf kernels.
		// When we overwrite every element below, we don't need zero initialization, right?
		//m_Kuf = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_labels );
		m_Kuf = CPKLAMatrixD::Unset( m_IN, m_n_sparse, m_n_labels );
		int count = 0;

		for (int i = 0; i < (int)m_Kuf_kernels.size(); i++) {

			const int size = m_Kuf_kernels[ i ].GetRows();

			m_Kuf.AssignBlock( m_Kuf_kernels[ i ], size, m_n_labels, 0, 0, count, 0 );
			count += size;
		}

		PK_TIMER_STOP_2( XFLARE_stack_Kuf );
	}


#endif // UNUSED_CODE




void CXF_SparseGP::update_matrices_QR( bool silent ) {

	PK_TIMER_START_2( XFLARE_update_matrices_QR );

	// Store square root of noise vector.
	CPKLAVectorD noise_vector_sqrt( m_IN, m_noise_vector.GetDim() );

	for (int z=0;z<m_noise_vector.GetDim();z++)
		noise_vector_sqrt( z ) = sqrt( m_noise_vector( z ) );

	// Get the inverse of Kuu from Cholesky decomposition.
	const CPKLAMatrixD Kuu_eye = CPKLAMatrixD::Identity( m_IN, m_Kuu.GetRows(), m_Kuu.GetCols() );

	// Cholesky decompose Kuu + jitter * sigma^2 * I.
	//Eigen::LLT<CPKLAMatrixD> chol( Kuu + Kuu_jitter * CPKLAMatrixD::Identity(Kuu.GetRows(), Kuu.GetCols()));
	//L_inv = chol.matrixL().solve(Kuu_eye);

	CPKLAMatrixD L = Kuu_jittered(); // Overwritten by its Cholesky factor
	LA_Cholesky_Solve( L, Kuu_eye, m_L_inv );

	m_L_diag = m_L_inv.GetDiagonalVector();
	// Kuu_inverse is not built here anymore. It costs ~n^3 and stores an n^2 matrix, while
	// only consumed by predict_DTC() (which now goes through the L_inv factor), and the
	// compute_likelihood*() variants (which both build their own local copy).
	//Kuu_inverse = LA_MatMatMul_TN( L_inv, L_inv );

	// Form A matrix.
	//CPKLAMatrixD A = CPKLAMatrixD::Zero(Kuf.GetCols() + Kuu.GetCols(), Kuu.GetCols());
	//A.block(0, 0, Kuf.GetCols(), Kuu.GetCols()) = noise_vector_sqrt.asDiagonal() * Kuf.transpose();
	//A.block(Kuf.GetCols(), 0, Kuu.GetCols(), Kuu.GetCols()) = chol.matrixL().transpose();

	CPKLAMatrixD A( m_IN );

	// We optimized out the m_Kuf matrix and work directly with m_Kuf_kernels instead...

	LA_Form_A_Matrix_SplitKuf( A, m_Kuu, m_Kuf_kernels, noise_vector_sqrt, L );

	const int kuf_cols = m_n_labels; // = columns of every m_Kuf_kernels block

	// Form b vector.
	CPKLAVectorD b = CPKLAVectorD::Zero( m_IN, kuf_cols + m_Kuu.GetCols() );
	//b.AssignSegment( LA_MatVecMul( noise_vector_sqrt.ToDiagonalMatrix(), y ), Kuf.GetCols(), 0, 0 );
	b.AssignSegment( LA_VecVecCWMul( noise_vector_sqrt, m_y ), kuf_cols, 0, 0 );

	// QR decompose A.
	//Eigen::HouseholderQR<CPKLAMatrixD> qr(A);
	//CPKLAVectorD Q_b = qr.householderQ().transpose() * b;
	//R_inv = qr.matrixQR().block(0, 0, Kuu.GetCols(), Kuu.GetCols()).triangularView<Eigen::Upper>().solve(Kuu_eye);

	CPKLAVectorD Q_b( m_IN );
	LA_QR_Stuff( A, b, Q_b, Kuu_eye, m_R_inv, silent );

	m_R_inv_diag = m_R_inv.GetDiagonalVector();

	//R_inv_diag.Print( 16 );

	m_alpha = LA_MatVecMul( m_R_inv, Q_b.GetSegment( 0, m_R_inv.GetCols() ) );
	//m_Sigma = LA_MatMatMul_NT( m_R_inv, m_R_inv ); // Formed in compute_likelihood_gradient_stable(), its only user

	InvalidateEnvCaches();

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

	PK_TIMER_STOP_2( XFLARE_update_matrices_QR );
}




/**
 * @brief Variant of update_matrices_QR() with the Cholesky of M = A^T A = Sigma^-1 in place of the QR of A.
 *
 * Instead of the QR of the tall matrix A, this factorizes M = A^T A = Sigma^-1 directly.
 * M << A (n_sparse × n_sparse) instead of (n_labels + n_sparse) × n_sparse,
 * but forming M squares the condition number, so update_matrices_Cholesky_C(), which never forms M,
 * serves as the fallback.
 * alpha is then refined with the residual of the tall system, which brings it to the QR level.
 *
 * @param silent     Whether to print the diagnostics.
 * @param use_cache  Whether to take Kuf D Kfu from the KnK cache, which the add/remove functions keep up to date.
 */
void CXF_SparseGP::update_matrices_Cholesky_M( bool silent, bool use_cache ) {

	PK_TIMER_START_2( XFLARE_update_matrices_Cholesky_M );

	// Get the inverse of Kuu from Cholesky decomposition.
	const CPKLAMatrixD Kuu_eye = CPKLAMatrixD::Identity( m_IN, m_Kuu.GetRows(), m_Kuu.GetCols() );

	// Cholesky decompose Kuu + jitter * sigma^2 * I.
	CPKLAMatrixD L = Kuu_jittered(); // Overwritten by its Cholesky factor
	LA_Cholesky_Solve( L, Kuu_eye, m_L_inv );

	m_L_diag = m_L_inv.GetDiagonalVector();
	//Kuu_inverse = LA_MatMatMul_TN( L_inv, L_inv ); // no need to built here anymore!

	// Form M matrix. This is A^T A of the update_matrices_QR()
	CPKLAMatrixD M( m_IN );

	// Kuf * D * Kfu from the KnK cache if the kernels allow it, the add/remove functions keep it up to date
	if (use_cache && !KnK_cache_usable())
		precompute_KnK();

	if (use_cache && KnK_cache_usable()) {

		KnK_check_sizes();

		M = Kuu_jittered();

		// First row of kernel i in M
		int count_i = 0;
		for (int i = 0; i < m_n_kernels; i++) {
			// First column of kernel j in M
			int count_j = 0;
			for (int j = 0; j < m_n_kernels; j++) {
				M.AddBlock( KnK_block( i, j ), m_Kuu_kernels[ i ].GetRows(), m_Kuu_kernels[ j ].GetRows(), 0, 0, count_i, count_j );
				count_j += m_Kuu_kernels[ j ].GetRows();
			}
			count_i += m_Kuu_kernels[ i ].GetRows();
		}

	} else {

		// We optimized out the m_Kuf matrix and work directly with m_Kuf_kernels instead...

		LA_Form_M_Matrix_SplitKuf( M, m_Kuu, m_Kuf_kernels, m_noise_vector, L );
	}

	CPKLAVectorD b( m_IN, m_n_sparse ); // = sum of the m_Kuf_kernels rows

	int row_counter = 0;
	for (int z=0;z<(int)m_Kuf_kernels.size();z++) {
		b.AssignSegment( LA_MatVecMul( m_Kuf_kernels[ z ], LA_VecVecCWMul( m_noise_vector, m_y ) ),
			m_Kuf_kernels[ z ].GetRows(), 0, row_counter );
		row_counter += m_Kuf_kernels[ z ].GetRows();
	}


	// Cholesky decompose M.
	CPKLAVectorD Q_b( m_IN );

	if (!LA_Cholesky_M_Stuff( M, b, Q_b, Kuu_eye, m_R_inv, silent )) {
		m_IN.pkiprintf_warn( "CXF_SparseGP::update_matrices_Cholesky_M(): Warning: Cholesky of Sigma^-1 failed, falling back to the Cholesky path.\n" );
		PK_TIMER_STOP_2( XFLARE_update_matrices_Cholesky_M );
		// Without the C_mat cache, which is maintained only when the Cholesky solver is configured
		update_matrices_Cholesky_C( silent, false );
		return;
	}

	m_R_inv_diag = m_R_inv.GetDiagonalVector();

	m_alpha = LA_MatVecMul( m_R_inv, Q_b );
	//m_Sigma = LA_MatMatMul_NT( m_R_inv, m_R_inv ); // Formed in compute_likelihood_gradient_stable(), its only user


	// Refine alpha with the residual of the tall system of update_matrices_QR(),
	// A^T ( b - A alpha ) = Kuf D ( y - Kfu alpha ) - L L^T alpha
	// This corrects only alpha, i.e. the mean and the predicted energies/forces/stress. R_inv keeps its
	// eps * cond2( M ) error, and with it the SOR/DTC variances and the likelihood (logdet, Sigma in the gradient).
	// Each correction estimates the error of the alpha it is applied to: stop once it is negligible,
	// and undo a step after which the corrections grew.
	// Norms are taken after R: a prediction k^T alpha moves by at most sqrt( k^T Sigma k ) * |R dalpha|,
	// and |R dalpha| shrinks monotonically down to the noise floor.

	const double alpha_norm = sqrt( LA_DotP( Q_b, Q_b ) ); // |R alpha|
	const double dalpha_norm_tol = 1.0e-9 * alpha_norm; // above the noise floor, far below what moves the predictions
	double dalpha_norm_prev = 0.0;

	CPKLAVectorD alpha_prev( m_IN );

	for (int step=0;step<m_alpha_refine_steps;step++) {

		CPKLAVectorD Kfu_alpha = CPKLAVectorD::Zero( m_IN, m_n_labels );

		int count = 0;
		for (int z=0;z<(int)m_Kuf_kernels.size();z++) {
			Kfu_alpha = LA_VecAdd( Kfu_alpha, LA_MatVecMul_T( m_Kuf_kernels[ z ], m_alpha.GetSegment( count, m_Kuf_kernels[ z ].GetRows() ) ) );
			count += m_Kuf_kernels[ z ].GetRows();
		}

		const CPKLAVectorD noise_res = LA_VecVecCWMul( m_noise_vector, LA_VecDiff( m_y, Kfu_alpha ) );

		CPKLAVectorD Kuf_noise_res( m_IN, m_n_sparse );

		count = 0;
		for (int z=0;z<(int)m_Kuf_kernels.size();z++) {
			Kuf_noise_res.AssignSegment( LA_MatVecMul( m_Kuf_kernels[ z ], noise_res ), m_Kuf_kernels[ z ].GetRows(), 0, count );
			count += m_Kuf_kernels[ z ].GetRows();
		}

		// L^T is the lower block of A
		const CPKLAVectorD r = LA_VecDiff( Kuf_noise_res, LA_MatVecMul( L, LA_MatVecMul_T( L, m_alpha ) ) );

		const CPKLAVectorD R_dalpha = LA_MatVecMul_T( m_R_inv, r );
		const CPKLAVectorD dalpha = LA_MatVecMul( m_R_inv, R_dalpha );

		const double dalpha_norm = sqrt( LA_DotP( R_dalpha, R_dalpha ) ); // |R dalpha|

		// Estimated relative error of alpha before this step, measured by how much it changes the predicted training labels
		if (!silent)
			m_IN.pkiprintf( PK_COL_GREY, "Cholesky: alpha refinement step %d, |R dalpha|/|R alpha| = %.1E\n",
				step+1, (alpha_norm > 0.0) ? (dalpha_norm / alpha_norm) : 0.0 );

		// Grew: the previous step made alpha worse, undo it
		if ((step > 0) && (dalpha_norm >= dalpha_norm_prev)) {
			// Already the first contraction: eps * cond2( M ) is near 1 or beyond
			if (step == 1)
				m_IN.pkiprintf_warn( "CXF_SparseGP::update_matrices_Cholesky_M(): Warning: Refinement of alpha did not converge, keeping the unrefined alpha.\n" );
			m_alpha = alpha_prev;
			break;
		}

		alpha_prev = m_alpha;
		m_alpha = LA_VecAdd( m_alpha, dalpha );

		if (dalpha_norm <= dalpha_norm_tol)
			break;

		dalpha_norm_prev = dalpha_norm;
	}

	InvalidateEnvCaches();

	/*
	m_IN.pkiprintf( "Cholesky: alpha^T alpha = %.12E, trace( Sigma ) = %.12E\n", LA_DotP( alpha, alpha ), Sigma.Trace() );
	alpha.Print( 20, "debug_cholesky.txt", "alpha", 1.0 );
	Sigma.Print( 20, 20, "debug_cholesky.txt", "Sigma", 1.0 );
	*/

	PK_TIMER_STOP_2( XFLARE_update_matrices_Cholesky_M );
}




/**
 * @brief Variant of update_matrices_QR() with the Cholesky of C = I + B^T B in place of the QR of A.
 *
 * Sigma^-1 = M = L C L^T is split into the Kuu factor L (Kuu + jitter = L L^T) and
 * C = L^-1 M L^-T = I + B^T B, with B = D^1/2 Kfu L^-T. M is never formed: L enters only through
 * triangular solves, and only C is factorized. C >= I, so its Cholesky fails only when rounding reaches
 * the margin of 1, near lambda_max( C ) ~ 1 / ( n^1.5 eps ), and alpha, R_inv and the logdet keep the
 * accuracy of the Householder QR.
 * GPflow's SGPR computes the same factors (its A is our B^T, its B our C):
 * https://github.com/GPflow/GPflow/blob/develop/gpflow/models/sgpr.py#L201-L207
 *
 * @param silent     Whether to print the diagnostics.
 * @param use_cache  Whether to take C from the C_mat cache, which the add/remove functions keep up to date.
 */
void CXF_SparseGP::update_matrices_Cholesky_C( bool silent, bool use_cache ) {

	PK_TIMER_START_2( XFLARE_update_matrices_Cholesky );

	if (use_cache && !C_mat_cache_usable())
		precompute_C_mat();

	// Form C = I + B^T B and c = B^T D^1/2 y = L^-1 Kuf D y.
	CPKLAMatrixD C( m_IN );
	CPKLAVectorD c( m_IN );

	if (use_cache && C_mat_cache_usable()) {

		C_mat_check_sizes();

		// Only the lower triangle of C is filled, its Cholesky reads no more
		C = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse );
		for (int k = 0; k < m_n_sparse; k++)
			C( k, k ) = 1.0;
		c = CPKLAVectorD::Zero( m_IN, m_n_sparse );

		// L^-1 from the cached factors, as B^T was whitened with them: block-diagonal, L_it^-1 / sig_i
		m_L_inv = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse );

		const double noise2[ 3 ] = { m_energy_noise * m_energy_noise, m_force_noise * m_force_noise, m_stress_noise * m_stress_noise };
		const std::vector<CPKLAVectorD> *vecs[ 3 ] = { &m_C_vec_e, &m_C_vec_f, &m_C_vec_s };

		// First row of kernel i in C
		int count_i = 0;
		for (int i = 0; i < m_n_kernels; i++) {

			const double sig_i = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
			const int size_i = m_Kuu_kernels[ i ].GetRows();

			int pos = count_i;
			for (int t = 0; t < (int)m_C_mat_L[ i ].size(); t++) {
				const int n = m_C_mat_L[ i ][ t ].GetRows();
				CPKLAMatrixD L_inv = CPKLAMatrixD::Identity( m_IN, n, n );
				LA_SolveLowerTriangularInPlace( m_C_mat_L[ i ][ t ], L_inv, 0 );
				m_L_inv.AssignBlock_Scale( L_inv, 1.0/sig_i, n, n, 0, 0, pos, pos );
				pos += n;
			}

			// First column of kernel j in C, the blocks of the lower triangle only
			int count_j = 0;
			for (int j = 0; j <= i; j++) {
				const double sig_j = m_kernels[ j ]->m_kernel_hyperparameters[ 0 ];
				const double s = sig_i * sig_j;
				const int ij = i * m_n_kernels + j;
				LA_AddBlocks_Scale( C, count_i, count_j, { &m_C_mat_e[ ij ], &m_C_mat_f[ ij ], &m_C_mat_s[ ij ] },
					{ s / noise2[ 0 ], s / noise2[ 1 ], s / noise2[ 2 ] }, j == i );
				count_j += m_Kuu_kernels[ j ].GetRows();
			}

			const CPKLAVectorD c_i = LA_VecAdd( LA_VecScale( sig_i / noise2[ 0 ], (*vecs[ 0 ])[ i ] ),
			                                    LA_VecScale( sig_i / noise2[ 1 ], (*vecs[ 1 ])[ i ] ),
			                                    LA_VecScale( sig_i / noise2[ 2 ], (*vecs[ 2 ])[ i ] ) );
			c.AssignSegment( c_i, size_i, 0, count_i );

			count_i += size_i;
		}

	} else {

		// Get the inverse of Kuu from Cholesky decomposition.
		const CPKLAMatrixD Kuu_eye = CPKLAMatrixD::Identity( m_IN, m_Kuu.GetRows(), m_Kuu.GetCols() );

		// Cholesky decompose Kuu + jitter * sigma^2 * I.
		CPKLAMatrixD L = Kuu_jittered(); // Overwritten by its Cholesky factor
		LA_Cholesky_Solve( L, Kuu_eye, m_L_inv );

		// We optimized out the m_Kuf matrix and work directly with m_Kuf_kernels instead...

		LA_Form_C_Matrix_SplitKuf( C, c, m_Kuf_kernels, m_noise_vector, m_y, L, Kuu_diagonal_blocks() );
	}

	m_L_diag = m_L_inv.GetDiagonalVector();

	// Cholesky decompose C.
	CPKLAVectorD Q_b( m_IN );
	LA_Cholesky_C_Stuff( C, c, Q_b, m_L_inv, m_R_inv, silent );

	m_R_inv_diag = m_R_inv.GetDiagonalVector();

	m_alpha = LA_MatVecMul( m_R_inv, Q_b );
	//m_Sigma = LA_MatMatMul_NT( m_R_inv, m_R_inv ); // Formed in compute_likelihood_gradient_stable(), its only user

	InvalidateEnvCaches();

	PK_TIMER_STOP_2( XFLARE_update_matrices_Cholesky );
}




void CXF_SparseGP::stack_envs_struc( const CXF_Structure & test_structure, CPKLAMatrixD & kernel_mat ) {

	if (m_sparse_descriptors.size() != m_Kuu_kernels.size()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::stack_envs_struc(): Internal error: m_sparse_descriptors.size() != m_Kuu_kernels.size() (" PK_PF_ST " != " PK_PF_ST ").\n\n",
			m_sparse_descriptors.size(), m_Kuu_kernels.size() );
		PKABORT;
	}

	const int n_atoms = test_structure.m_noa;
	const int n_out = 1 + 3 * n_atoms + 6;

	if (m_Kuu_kernels.size() == 1) {

		kernel_mat = m_kernels[ 0 ]->envs_struc(
				m_sparse_descriptors[ 0 ],
				test_structure.m_descriptors[ 0 ],
				m_kernels[ 0 ]->m_kernel_hyperparameters
			);

	} else { // More than 1 kernel

		kernel_mat = CPKLAMatrixD::Zero( m_IN, m_n_sparse, n_out );
		int count = 0;

		for (int i = 0; i < (int)m_Kuu_kernels.size(); i++) {

			const int size = m_Kuu_kernels[ i ].GetRows();

			kernel_mat.AssignBlock( m_kernels[ i ]->envs_struc(
				m_sparse_descriptors[ i ],
				test_structure.m_descriptors[ i ],
				m_kernels[ i ]->m_kernel_hyperparameters ),
				size, n_out, 0, 0, count, 0 );

			count += size;
		}
	}
}




bool CXF_SparseGP::has_kernel_mat( const CXF_Structure & structure ) const {

	if ((structure.m_kernel_mat.GetRows() != m_n_sparse) || ((int)structure.m_kernel_mat_n_sparse.size() != m_n_kernels)
			|| ((int)m_sparse_descriptors.size() != m_n_kernels))
		return false;

	for (int i = 0; i < m_n_kernels; i++) {
		if (structure.m_kernel_mat_n_sparse[ i ] != m_sparse_descriptors[ i ].m_n_clusters)
			return false;
		if (structure.m_kernel_mat_hyps[ i ] != m_kernels[ i ]->m_kernel_hyperparameters)
			return false;
	}

	return true;
}




void CXF_SparseGP::keep_kernel_mat( CXF_Structure & structure ) {

	if (has_kernel_mat( structure ))
		return;

	PK_TIMER_START_2( XFLARE_keep_kernel_mat );

	structure.m_kernel_mat.SetID( PK_MEMLOG_MAT_STRUCTURE_kernel_mat );
	stack_envs_struc( structure, structure.m_kernel_mat );

	structure.m_kernel_mat_n_sparse.resize( m_n_kernels );
	structure.m_kernel_mat_hyps.resize( m_n_kernels );

	for (int i = 0; i < m_n_kernels; i++) {
		structure.m_kernel_mat_n_sparse[ i ] = m_sparse_descriptors[ i ].m_n_clusters;
		structure.m_kernel_mat_hyps[ i ] = m_kernels[ i ]->m_kernel_hyperparameters;
	}

	PK_TIMER_STOP_2( XFLARE_keep_kernel_mat );
}




void CXF_SparseGP::free_kernel_mat( CXF_Structure & structure ) {

	structure.m_kernel_mat.Resize( 0, 0 );
	structure.m_kernel_mat_n_sparse.clear();
	structure.m_kernel_mat_hyps.clear();
}




void CXF_SparseGP::predict_mean( CXF_Structure & test_structure, bool loc_unc_already_computed ) {

	UNUSED( loc_unc_already_computed );

	PK_TIMER_START_2( XFLARE_predict_mean );

	if (m_L_inv.GetRows() != m_Kuu.GetRows()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::predict_mean(): Error: L_inv must be up to date to make predictions. Please call update_matrices_* and try again.\n\n" );
		PKABORT;
	}

	#ifdef PK_NDP_FAST_BRANCH

		// Only the fast uncertainties store the dot products that the fast mean reuses
		if (m_bBranchPredMeanFast && CXF_FastPredContext::is_supported( *this ))
			m_fast_pred.predict_mean( *this, test_structure, loc_unc_already_computed && m_bBranchPredVarFast );
		else {

	#endif

			// All other cases

			CPKLAMatrixD local_kernel_mat( m_IN );
			const CPKLAMatrixD *pkernel_mat = &test_structure.m_kernel_mat;

			if (!has_kernel_mat( test_structure )) {
				stack_envs_struc( test_structure, local_kernel_mat );
				pkernel_mat = &local_kernel_mat;
			}

			const CPKLAMatrixD & kernel_mat = *pkernel_mat;

			test_structure.m_mean_efs = LA_MatVecMul_T( kernel_mat, m_alpha );

	#ifdef PK_NDP_FAST_BRANCH
		}
	#endif

	PK_TIMER_STOP_2( XFLARE_predict_mean );
}




void CXF_SparseGP::predict_local_uncertainties( CXF_Structure & test_structure ) {

	PK_TIMER_START_2( XFLARE_predict_local_uncert );

	if (m_L_inv.GetRows() != m_Kuu.GetRows()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::predict_local_uncertainties(): Error: L_inv must be up to date to make predictions. Please call update_matrices_* and try again.\n\n" );
		PKABORT;
	}

	// Needs no kernel of the sparse set vs the structure

	#ifdef PK_NDP_FAST_BRANCH
		if (m_bBranchPredVarFast && CXF_FastPredContext::is_supported(*this))
			test_structure.m_local_uncertainties = m_fast_pred.compute_cluster_uncertainties( *this, test_structure );
		else
	#endif
			test_structure.m_local_uncertainties = compute_cluster_uncertainties( test_structure );

	PK_TIMER_STOP_2( XFLARE_predict_local_uncert );
}




void CXF_SparseGP::predict_SOR( CXF_Structure & test_structure ) {

	PK_TIMER_START_2( XFLARE_predict_SOR );

	if (m_L_inv.GetRows() != m_Kuu.GetRows()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::predict_SOR(): Error: L_inv must be up to date to make predictions. Please call update_matrices_* and try again.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD local_kernel_mat( m_IN );
	const CPKLAMatrixD *pkernel_mat = &test_structure.m_kernel_mat;

	if (!has_kernel_mat( test_structure )) {
		stack_envs_struc( test_structure, local_kernel_mat );
		pkernel_mat = &local_kernel_mat;
	}

	const CPKLAMatrixD & kernel_mat = *pkernel_mat;

	test_structure.m_mean_efs = LA_MatVecMul_T( kernel_mat, m_alpha );

	const CPKLAMatrixD variance_sqrt = LA_MatMatMul_TN( kernel_mat, m_R_inv );

	test_structure.m_variance_efs = LA_MatMatMul_NT_Diag( variance_sqrt, variance_sqrt );

	PK_TIMER_STOP_2( XFLARE_predict_SOR );
}




void CXF_SparseGP::predict_DTC( CXF_Structure & test_structure ) {

	PK_TIMER_START_2( XFLARE_predict_DTC );

	if (m_L_inv.GetRows() != m_Kuu.GetRows()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::predict_DTC(): Error: L_inv must be up to date to make predictions. Please call update_matrices_* and try again.\n\n" );
		PKABORT;
	}

	const int n_atoms = test_structure.m_noa;
	const int n_out = 1 + 3 * n_atoms + 6;

	CPKLAMatrixD local_kernel_mat( m_IN );
	const CPKLAMatrixD *pkernel_mat = &test_structure.m_kernel_mat;

	if (!has_kernel_mat( test_structure )) {
		stack_envs_struc( test_structure, local_kernel_mat );
		pkernel_mat = &local_kernel_mat;
	}

	const CPKLAMatrixD & kernel_mat = *pkernel_mat;

	test_structure.m_mean_efs = LA_MatVecMul_T( kernel_mat, m_alpha );

	// Compute variances.
	CPKLAVectorD K_self = CPKLAVectorD::Zero( m_IN, n_out );

	for (int i = 0; i < m_n_kernels; i++)
		K_self = LA_VecAdd( K_self, m_kernels[ i ]->self_kernel_struc( test_structure.m_descriptors[ i ], m_kernels[ i ]->m_kernel_hyperparameters ) );

	// Q_self = diag( kernel_mat^T * Kuu_inverse * kernel_mat )
	// Kuu_inverse = L_inv^T * L_inv, so this is the squared column norms of L_inv * kernel_mat.
	// Going through the factor costs the same but never forms Kuu_inverse.
	//const CPKLAVectorD Q_self = LA_MatMatMatMul_TNN( kernel_mat, Kuu_inverse, kernel_mat ).GetDiagonalVector();
	//const CPKLAVectorD Q_self = LA_MatMatMul_TN_Diag( kernel_mat, LA_MatMatMul( Kuu_inverse, kernel_mat ) );
	const CPKLAMatrixD Kuu_inv_sqrt = LA_MatMatMul( m_L_inv, kernel_mat );
	const CPKLAVectorD Q_self = LA_MatMatMul_TN_Diag( Kuu_inv_sqrt, Kuu_inv_sqrt );

	// V_SOR = diag( kernel_mat^T * Sigma * kernel_mat )
	// Sigma = R_inv * R_inv^T, so this is the squared row norms of kernel_mat^T * R_inv,
	// which is the form predict_SOR() already uses.
	//const CPKLAVectorD V_SOR = LA_MatMatMatMul_TNN( kernel_mat, Sigma, kernel_mat ).GetDiagonalVector();
	//const CPKLAVectorD V_SOR = LA_MatMatMul_TN_Diag( kernel_mat, LA_MatMatMul( Sigma, kernel_mat ) );
	const CPKLAMatrixD variance_sqrt = LA_MatMatMul_TN( kernel_mat, m_R_inv );
	const CPKLAVectorD V_SOR = LA_MatMatMul_NT_Diag( variance_sqrt, variance_sqrt );

	test_structure.m_variance_efs = LA_VecAdd( LA_VecDiff( K_self, Q_self ), V_SOR );

	PK_TIMER_STOP_2( XFLARE_predict_DTC );
}




void CXF_SparseGP::compute_likelihood_stable() {

	PK_TIMER_START_2( XFLARE_compute_lkh_stable );

	//m_IN.pkiprintf( "function called\n" );
	// Compute inverse of Qff from Sigma.
	//const CPKLAMatrixD noise_diag = noise_vector.ToDiagonalMatrix();

	/*
	m_IN.pkiprintf( "@ Debug Likelihood\n" );
	m_IN.pkiprintf( "@ y = " );
	for (int z=0;z<10;z++)
		m_IN.pkiprintf( "  %f", y(z) );
	m_IN.pkiprintf( "  ..." );
	for (int z=0;z<10;z++)
		m_IN.pkiprintf( "  %f", y( z+y.GetDim()-10 ) );
	m_IN.pkiprintf( "\n" );
	const CPKLAVectorD tv = LA_MatVecMul_T( Kuf, alpha );
	m_IN.pkiprintf( "@ tv = " );
	for (int z=0;z<10;z++)
		m_IN.pkiprintf( "  %f", tv(z) );
	m_IN.pkiprintf( "  ..." );
	for (int z=0;z<10;z++)
		m_IN.pkiprintf( "  %f", tv( z+tv.GetDim()-10 ) );
	m_IN.pkiprintf( "\n" );
	m_IN.pkiprintf( "@ noise = " );
	for (int z=0;z<10;z++)
		m_IN.pkiprintf( "  %f", noise_vector(z) );
	m_IN.pkiprintf( "  ..." );
	for (int z=0;z<10;z++)
		m_IN.pkiprintf( "  %f", noise_vector( z+noise_vector.GetDim()-10 ) );
	m_IN.pkiprintf( "\n" );
	*/

	/*
	m_IN.pkiprintf( "@ DotP (%d):\n", y.GetDim() );
	const CPKLAVectorD tv2 = LA_MatVecMul( noise_diag, LA_VecDiff( y, LA_MatVecMul_T( Kuf, alpha ) ) );
	for (int z=0;z<y.GetDim();z++)
		m_IN.pkiprintf( " + %12.3f  ( = %12.3f * %12.3f )\n", y(z)*tv2(z), y(z), tv2(z) );
	*/

	// We optimized out the m_Kuf matrix and work directly with m_Kuf_kernels instead...

	// Only called by the LikelihoodGradientStable unit tests now.

	CPKLAVectorD v_kuf_alpha = CPKLAVectorD::Zero( m_IN, m_n_labels ); // = columns of every m_Kuf_kernels block

	int count = 0;

	for (int z=0;z<(int)m_Kuf_kernels.size();z++) {
		v_kuf_alpha = LA_VecAdd( v_kuf_alpha, LA_MatVecMul_T( m_Kuf_kernels[ z ], m_alpha.GetSegment( count, m_Kuf_kernels[ z ].GetRows() ) ) );
		count += m_Kuf_kernels[ z ].GetRows();
	}

	//m_data_fit = -(1.0 / 2.0) * LA_DotP( m_y, LA_VecVecCWMul( m_noise_vector, LA_VecDiff( m_y, v_kuf_alpha ) ) );

	// -1/2 y^T A^-1 y as -1/2 ( r^T D r + alpha^T ( Kuu + jitter ) alpha ), r = y - Kfu alpha: second order in the error of alpha,
	// while y^T D r (above) cancels large terms and is first order in it
	const CPKLAVectorD res = LA_VecDiff( m_y, v_kuf_alpha );
	double alpha_Kuu_alpha = 0.0;
	count = 0;
	for (int i = 0; i < m_n_kernels; i++) {
		const int size = m_Kuu_kernels[ i ].GetRows();
		const double sig = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
		const CPKLAVectorD alpha_i = m_alpha.GetSegment( count, size );
		alpha_Kuu_alpha += LA_DotP( alpha_i, LA_MatVecMul( m_Kuu_kernels[ i ], alpha_i ) ) + m_Kuu_jitter * sig * sig * LA_DotP( alpha_i, alpha_i );
		count += size;
	}
	m_data_fit = -(1.0 / 2.0) * (LA_DotP( res, LA_VecVecCWMul( m_noise_vector, res ) ) + alpha_Kuu_alpha);

	m_constant_term = -(1.0 / 2.0) * m_n_labels * log( 2.0 * Pi );

	// Compute complexity penalty.
	double noise_det = 0.0;
	for (int i = 0; i < m_noise_vector.GetDim(); i++)
		noise_det += log( m_noise_vector( i ) );

	if (m_L_diag.GetDim() != m_R_inv_diag.GetDim()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_likelihood_stable(): Error: m_L_diag.GetDim() != m_R_inv_diag.GetDim() (%d vs %d).\n\n",
			m_L_diag.GetDim(), m_R_inv_diag.GetDim() );
		PKABORT;
	}

	double Kuu_inv_det = 0.0;
	for (int i = 0; i < m_L_diag.GetDim(); i++)
		Kuu_inv_det -= 2.0 * log( abs( m_L_diag( i ) ) );

	double sigma_inv_det = 0.0;
	for (int i = 0; i < m_R_inv_diag.GetDim(); i++)
		sigma_inv_det += 2.0 * log( abs( m_R_inv_diag( i ) ) );

	m_complexity_penalty = (1.0 / 2.0) * (noise_det + Kuu_inv_det + sigma_inv_det);

	//m_IN.pkiprintf( "@ compute_likelihood_stable() Components: %f  %f  %f\n",
	//	complexity_penalty, data_fit, constant_term );

	//m_IN.pkiprintf( "like comp data %f %f\n", complexity_penalty, data_fit );
	//m_IN.pkiprintf( "noise_det Kuu_inv_det sigma_inv_det %f %f %f\n", noise_det, Kuu_inv_det, sigma_inv_det );

	m_log_marginal_likelihood = m_complexity_penalty + m_data_fit + m_constant_term;

	PK_TIMER_STOP_2( XFLARE_compute_lkh_stable );
}




double CXF_SparseGP::compute_likelihood_gradient_stable() {

	PK_TIMER_START_2( XFLARE_compute_lkh_grad_stable );

	// Only when precompute_KnK() actually filled the cache
	//precomputed_KnK = precomputed_KnK && KnK_cache_usable();

	// Compute training data fitting loss

	// We optimized out the m_Kuf matrix and work directly with m_Kuf_kernels instead...

	CPKLAVectorD K_alpha = CPKLAVectorD::Zero( m_IN, m_n_labels ); // = columns of every m_Kuf_kernels block

	int count2 = 0;

	for (int z=0;z<(int)m_Kuf_kernels.size();z++) {
		K_alpha = LA_VecAdd( K_alpha, LA_MatVecMul_T( m_Kuf_kernels[ z ], m_alpha.GetSegment( count2, m_Kuf_kernels[ z ].GetRows() ) ) );
		count2 += m_Kuf_kernels[ z ].GetRows();
	}

	const CPKLAVectorD y_K_alpha = LA_VecDiff( m_y, K_alpha );

	//m_data_fit = -(1.0 / 2.0) * LA_DotP( m_y, LA_VecVecCWMul( m_noise_vector, y_K_alpha ) );

	// -1/2 y^T A^-1 y as -1/2 ( r^T D r + alpha^T ( Kuu + jitter ) alpha ), r = y - Kfu alpha: second order in the error of alpha,
	// while y^T D r (above) cancels large terms and is first order in it. The data-fit derivatives below differentiate this form.
	double alpha_Kuu_alpha = 0.0;
	int count4 = 0;
	for (int i = 0; i < m_n_kernels; i++) {
		const int size = m_Kuu_kernels[ i ].GetRows();
		const double sig = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
		const CPKLAVectorD alpha_i = m_alpha.GetSegment( count4, size );
		alpha_Kuu_alpha += LA_DotP( alpha_i, LA_MatVecMul( m_Kuu_kernels[ i ], alpha_i ) ) + m_Kuu_jitter * sig * sig * LA_DotP( alpha_i, alpha_i );
		count4 += size;
	}
	m_data_fit = -(1.0 / 2.0) * (LA_DotP( y_K_alpha, LA_VecVecCWMul( m_noise_vector, y_K_alpha ) ) + alpha_Kuu_alpha);

	m_constant_term = -(1.0 / 2.0) * m_n_labels * log( 2.0 * Pi );

	// Compute complexity penalty.
	double noise_det = 0.0;
	for (int i = 0; i < m_noise_vector.GetDim(); i++)
		noise_det += log( m_noise_vector( i ) );

	if (m_L_diag.GetDim() != m_R_inv_diag.GetDim()) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_likelihood_gradient_stable(): Error: m_L_diag.GetDim() != m_R_inv_diag.GetDim() (%d vs %d).\n\n",
			m_L_diag.GetDim(), m_R_inv_diag.GetDim() );
		PKABORT;
	}

	double Kuu_inv_det = 0.0;
	double sigma_inv_det = 0.0;

//PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < m_L_diag.GetDim(); i++) {
		Kuu_inv_det -= 2.0 * log( abs( m_L_diag( i ) ) );
		sigma_inv_det += 2.0 * log( abs( m_R_inv_diag( i ) ) );
	}

	m_complexity_penalty = (1.0 / 2.0) * (noise_det + Kuu_inv_det + sigma_inv_det);
	m_log_marginal_likelihood = m_complexity_penalty + m_data_fit + m_constant_term;

	// Posterior covariance, needed only here
	CPKLAMatrixD Sigma( m_IN, (CPKMemLogID)PK_MEMLOG_MAT_SGP_Sigma );
	Sigma = LA_MatMatMul_NT( m_R_inv, m_R_inv );

	// Compute Kuu and Kuf matrices and gradients.
	const int n_hyps_total = (int)m_hyperparameters.size();

	std::vector<CPKLAMatrixD> Kuu_grad, Kuf_grad /*, Kuf_grads*/;

	int n_hyps, hyp_index = 0;
	std::vector<double> hyps_curr;

	int count = 0;
	CPKLAVectorD complexity_grad = CPKLAVectorD::Zero( m_IN, n_hyps_total );
	CPKLAVectorD datafit_grad = CPKLAVectorD::Zero( m_IN, n_hyps_total );
	m_likelihood_gradient = CPKLAVectorD::Zero( m_IN, n_hyps_total );

	double trace_Kuu_Sigma = 0.0; // tr( ( Kuu + jitter ) Sigma ), summed over the kernels

	for (int i = 0; i < m_n_kernels; i++) {

		n_hyps = (int)m_kernels[ i ]->m_kernel_hyperparameters.size();

		hyps_curr = std::vector<double>( n_hyps );
		for (int z=0;z<n_hyps;z++)
			hyps_curr[ z ] = m_hyperparameters[ hyp_index + z ];

		const int size = m_Kuu_kernels[ i ].GetRows();

		// The likelihood factorizes Kuu + jitter * sig^2 * I, i.e. Kuu_jittered(), so the gradient differentiates that matrix
		const double sig = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
		const CPKLAMatrixD Kuu_i = LA_MatAddDiagonalMat( m_Kuu_kernels[ i ], CPKLAVectorD::Constant( m_IN, size, m_Kuu_jitter * sig * sig ) );

		// Kuu, Kuf and the jitter all scale with sig^2, which reduces the sigma derivative to
		// sig dL/dsig = alpha_i^T Kuu_i alpha_i + tr( Kuu_i Sigma_ii ) - n_i, free of the cancellations in tr( Pi_mat Sigma )
		const CPKLAVectorD alpha_i = m_alpha.GetSegment( count, size );
		const double trace_i = LA_MatMatMul( Kuu_i, Sigma.GetBlock( count, count, size, size ) ).Trace();
		trace_Kuu_Sigma += trace_i;
		complexity_grad( hyp_index ) = (trace_i - size) / sig;
		datafit_grad( hyp_index ) = LA_DotP( alpha_i, LA_MatVecMul( Kuu_i, alpha_i ) ) / sig;
		m_likelihood_gradient( hyp_index ) = complexity_grad( hyp_index ) + datafit_grad( hyp_index );

		// The other hyperparameters (SE length scale, ICM coefficients) do not enter the jitter
		if (n_hyps > 1) {
			Kuu_grad = m_kernels[ i ]->Kuu_grad( m_sparse_descriptors[ i ], m_Kuu_kernels[ i ], hyps_curr );
			Kuf_grad = m_kernels[ i ]->Kuf_grad( m_sparse_descriptors[ i ], m_training_structures, i, m_Kuf_kernels[ i ], hyps_curr );
		}

		for (int j = 1; j < n_hyps; j++) {

			CPKLAMatrixD Kuu_grad_j = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse );

			Kuu_grad_j.AssignBlock( Kuu_grad[ j + 1 ], size, size, 0, 0, count, count );

			// Compute Pi matrix and save as an intermediate variable for derivative of complexity
			//const CPKLAMatrixD noise_diag = noise_vector.ToDiagonalMatrix();
			//dK_noise_K = LA_MatMatMatMul_NNT( Kuf_grads[ hyp_index + j ], noise_diag, Kuf );
			// Only kernel i's rows are nonzero: its dKuf block times D times each Kuf block
			CPKLAMatrixD dK_noise_K = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse ); // = sum of the m_Kuf_kernels rows
			int count3 = 0;
			for (int z=0;z<(int)m_Kuf_kernels.size();z++) {
				dK_noise_K.AssignBlock( LA_MatDiagMatMul_NNT( Kuf_grad[ j + 1 ], m_noise_vector, m_Kuf_kernels[ z ] ),
					size, m_Kuf_kernels[ z ].GetRows(), 0, 0, count, count3 );
				count3 += m_Kuf_kernels[ z ].GetRows();
			}

			const CPKLAMatrixD Pi_mat = LA_MatAdd( dK_noise_K, LA_MatAdd( dK_noise_K.Transpose(), Kuu_grad_j ) );

			// Derivative of complexity over sigma
			// TODO: The 2nd term is not very stable numerically, because dK_noise_K is very large, and Kuu_grad_j is small.
			complexity_grad( hyp_index + j ) += 1.0/2.0 * LA_MatMatMul( Kuu_i.Inverse(), Kuu_grad[ j + 1 ] ).Trace() -
				1.0/2.0 * LA_MatMatMul( Pi_mat, Sigma ).Trace();

			// Derivative of data_fit over sigma
			// Only kernel i's rows of dKuf are nonzero: its block times its part of alpha
			const CPKLAVectorD dK_alpha = LA_MatVecMul_T( Kuf_grad[ j + 1 ], alpha_i );

			datafit_grad( hyp_index + j ) += LA_DotP( dK_alpha, LA_VecVecCWMul( m_noise_vector, y_K_alpha) );
			datafit_grad( hyp_index + j ) += -1.0/2.0 * LA_DotP( m_alpha, LA_MatVecMul( Kuu_grad_j , m_alpha ) );

			//m_IN.pkiprintf( "@ %d %f %f\n", hyp_index + j, complexity_grad( hyp_index + j ), datafit_grad( hyp_index + j ) );
			m_likelihood_gradient( hyp_index + j ) += complexity_grad( hyp_index + j ) + datafit_grad( hyp_index + j );
		}

		count += size;
		hyp_index += n_hyps;
	}

	//m_IN.pkiprintf( "@@ %d\n", hyp_index );

	// Derivative of complexity over noise
	const double en3 = m_energy_noise * m_energy_noise * m_energy_noise;
	const double fn3 = m_force_noise  * m_force_noise  * m_force_noise;
	const double sn3 = m_stress_noise * m_stress_noise * m_stress_noise;

	//compute_KnK( precomputed_KnK );

	//complexity_grad( hyp_index     ) = - m_n_energy_labels / m_energy_noise + LA_MatMatMul( m_KnK_e, Sigma ).Trace() / en3;
	//complexity_grad( hyp_index + 1 ) = - m_n_force_labels  / m_force_noise  + LA_MatMatMul( m_KnK_f, Sigma ).Trace() / fn3;
	//complexity_grad( hyp_index + 2 ) = - m_n_stress_labels / m_stress_noise + LA_MatMatMul( m_KnK_s, Sigma ).Trace() / sn3;

	// noise_e dL/dnoise_e = tr( Sigma Kuf D_e Kfu ) - n_e, the same for f and s.
	// The trace is the sum of the leverages of the energy rows in the A = [ D^1/2 Kfu ; L^T ] of update_matrices_QR();
	// taken as tr( KnK_e Sigma ), it lost up to ~1 where the energy labels are fitted almost exactly (leverage ~ 1).
	// The leverages of all rows sum to n_sparse, those of L^T to tr( ( Kuu + jitter ) Sigma ): the force labels take the rest
	const double lev_e = label_leverage_sum( m_e_noise_one );
	const double lev_s = label_leverage_sum( m_s_noise_one );
	const double lev_f = (m_n_force_labels > 0) ? (m_n_sparse - trace_Kuu_Sigma - lev_e - lev_s) : 0.0;

	complexity_grad( hyp_index     ) = (lev_e - m_n_energy_labels) / m_energy_noise;
	complexity_grad( hyp_index + 1 ) = (lev_f - m_n_force_labels ) / m_force_noise;
	complexity_grad( hyp_index + 2 ) = (lev_s - m_n_stress_labels) / m_stress_noise;

	// Derivative of data_fit over noise
	datafit_grad( hyp_index     ) = LA_DotP( y_K_alpha, LA_VecVecCWMul( m_e_noise_one, y_K_alpha ) );
	datafit_grad( hyp_index     ) /= en3;
	datafit_grad( hyp_index + 1 ) = LA_DotP( y_K_alpha, LA_VecVecCWMul( m_f_noise_one, y_K_alpha ) );
	datafit_grad( hyp_index + 1 ) /= fn3;
	datafit_grad( hyp_index + 2 ) = LA_DotP( y_K_alpha, LA_VecVecCWMul( m_s_noise_one, y_K_alpha ) );
	datafit_grad( hyp_index + 2 ) /= sn3;

	m_likelihood_gradient( hyp_index     ) += complexity_grad( hyp_index     ) + datafit_grad( hyp_index     );
	m_likelihood_gradient( hyp_index + 1 ) += complexity_grad( hyp_index + 1 ) + datafit_grad( hyp_index + 1 );
	m_likelihood_gradient( hyp_index + 2 ) += complexity_grad( hyp_index + 2 ) + datafit_grad( hyp_index + 2 );

	PK_TIMER_STOP_2( XFLARE_compute_lkh_grad_stable );

	return m_log_marginal_likelihood;
}




// Sum of the leverages of the labels with noise_one != 0: tr( Sigma Kuf D_sel Kfu ) = || D_sel^1/2 Kfu_sel R_inv ||_F^2.
// Kfu_sel R_inv has entries of order 1, while Kuf D_sel Kfu and Sigma have huge entries whose product cancels.
double CXF_SparseGP::label_leverage_sum( const CPKLAVectorD & noise_one ) const {

	std::vector<int> cols;
	for (int k = 0; k < m_n_labels; k++)
		if (noise_one( k ) != 0.0)
			cols.push_back( k );

	if (cols.empty())
		return 0.0;

	const int n_cols = (int)cols.size();

	// Kuf_sel, the columns of these labels, stacked over the kernels
	CPKLAMatrixD Kuf_sel = CPKLAMatrixD::Unset( m_IN, m_n_sparse, n_cols );
	int count = 0;
	for (int z=0;z<(int)m_Kuf_kernels.size();z++) {
		Kuf_sel.AssignBlock( LA_MatKeepCols( m_Kuf_kernels[ z ], cols ), m_Kuf_kernels[ z ].GetRows(), n_cols, 0, 0, count, 0 );
		count += m_Kuf_kernels[ z ].GetRows();
	}

	// Column j of R_inv^T Kuf_sel, squared, times the precision of label j
	const CPKLAMatrixD RK = LA_MatMatMul_TN( m_R_inv, Kuf_sel );
	const CPKLAVectorD col_norms = LA_MatMatMul_TN_Diag( RK, RK );

	double sum = 0.0;
	for (int j = 0; j < n_cols; j++)
		sum += m_noise_vector( cols[ j ] ) * col_norms( j );

	return sum;
}




bool CXF_SparseGP::KnK_cache_usable() const {

	// precompute_KnK() divides Kuf * N * Kfu by sig^4 and KnK_block() multiplies it back at
	// the current signal variance. That reconstructs the right matrix only when sigma is the
	// kernel's sole hyperparameter.
	for (int i = 0; i < m_n_kernels; i++)
		if (m_kernels[ i ]->m_kernel_hyperparameters.size() != 1)
			return false;

	return ((int)m_Kuf_e_noise_Kfu.size() == m_n_kernels * m_n_kernels);
}




// Every block ( i, j ) of the KnK cache must match the current sparse sets of kernels i and j.
// Called where the cache is read, not in KnK_cache_usable(): KnK_insert_envs() runs while Kuu already has the new rows.
void CXF_SparseGP::KnK_check_sizes() const {

	const std::vector<CPKLAMatrixD> *cache[ 3 ] = { &m_Kuf_e_noise_Kfu, &m_Kuf_f_noise_Kfu, &m_Kuf_s_noise_Kfu };

	for (int c = 0; c < 3; c++) {
		for (int i = 0; i < m_n_kernels; i++) {
			for (int j = 0; j < m_n_kernels; j++) {
				const CPKLAMatrixD & block = (*cache[ c ])[ i * m_n_kernels + j ];
				if ((block.GetRows() != m_Kuu_kernels[ i ].GetRows()) || (block.GetCols() != m_Kuu_kernels[ j ].GetRows())) {
					m_IN.pkiprintf_err( "\nCXF_SparseGP::KnK_check_sizes(): Error: KnK cache block (%d,%d) is %d x %d, but the sparse sets are %d x %d. This signals a bug!\n\n",
						i+1, j+1, block.GetRows(), block.GetCols(), m_Kuu_kernels[ i ].GetRows(), m_Kuu_kernels[ j ].GetRows() );
					PKABORT;
				}
			}
		}
	}
}




// Empties the KnK cache, the next Cholesky update builds it again
void CXF_SparseGP::KnK_cache_clear() {

	m_Kuf_e_noise_Kfu.clear();
	m_Kuf_f_noise_Kfu.clear();
	m_Kuf_s_noise_Kfu.clear();
}




void CXF_SparseGP::precompute_KnK() {

	// For NormalizedDotProduct kernel, since the signal variance is just a prefactor,
	// we can save some intermediate matrices without the prefactor. Here we save
	// Kuf * energy_noise_vector_one * Kfu / sig^4
	KnK_cache_clear();

	// Leave the cache empty for kernels the scheme does not apply to
	for (int i = 0; i < m_n_kernels; i++)
		if (m_kernels[ i ]->m_kernel_hyperparameters.size() != 1)
			return;

	PK_TIMER_START_2( XFLARE_precompute_KnK );

	for (int i = 0; i < m_n_kernels; i++) {

		const std::vector<double> hyps_i = m_kernels[ i ]->m_kernel_hyperparameters;

		for (int j = 0; j < m_n_kernels; j++) {

			// Blocks below the diagonal are the transposes of the ones above
			if (j < i) {
				m_Kuf_e_noise_Kfu.push_back( m_Kuf_e_noise_Kfu[ j * m_n_kernels + i ].Transpose() );
				m_Kuf_f_noise_Kfu.push_back( m_Kuf_f_noise_Kfu[ j * m_n_kernels + i ].Transpose() );
				m_Kuf_s_noise_Kfu.push_back( m_Kuf_s_noise_Kfu[ j * m_n_kernels + i ].Transpose() );
				continue;
			}

			const std::vector<double> hyps_j = m_kernels[ j ]->m_kernel_hyperparameters;

			const double sig4 = hyps_i[ 0 ] * hyps_i[ 0 ] * hyps_j[ 0 ] * hyps_j[ 0 ];

			//Kuf_e_noise_Kfu.push_back( LA_MatScale( 1.0/sig4, LA_MatMatMatMul_NNT( Kuf_kernels[ i ], e_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
			//Kuf_f_noise_Kfu.push_back( LA_MatScale( 1.0/sig4, LA_MatMatMatMul_NNT( Kuf_kernels[ i ], f_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
			//Kuf_s_noise_Kfu.push_back( LA_MatScale( 1.0/sig4, LA_MatMatMatMul_NNT( Kuf_kernels[ i ], s_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
			m_Kuf_e_noise_Kfu.push_back( LA_MatScale( 1.0/sig4, KnK_noise_product( m_Kuf_kernels[ i ], m_Kuf_kernels[ j ], m_e_noise_one ) ) );
			m_Kuf_f_noise_Kfu.push_back( LA_MatScale( 1.0/sig4, KnK_noise_product( m_Kuf_kernels[ i ], m_Kuf_kernels[ j ], m_f_noise_one ) ) );
			m_Kuf_s_noise_Kfu.push_back( LA_MatScale( 1.0/sig4, KnK_noise_product( m_Kuf_kernels[ i ], m_Kuf_kernels[ j ], m_s_noise_one ) ) );
		}
	}

	PK_TIMER_STOP_2( XFLARE_precompute_KnK );
}




#ifdef UNUSED_CODE


// compute_likelihood_gradient_stable() takes the noise traces from label_leverage_sum() instead
void CXF_SparseGP::compute_KnK( bool precomputed ) {

	// Only if the cache is valid
	precomputed = precomputed && KnK_cache_usable();

	// Compute Kuf * noise_vector * Kfu separately for energy, force and stress noises
	if (precomputed) {

		m_KnK_e = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse );
		m_KnK_f = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse );
		m_KnK_s = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse );

		int count_i = 0, count_ij = 0;

		for (int i = 0; i < m_n_kernels; i++) {

			const std::vector<double> hyps_i = m_kernels[ i ]->m_kernel_hyperparameters;
			if (hyps_i.size() != 1) {
				m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_KnK(): Error: hyps_i.size() != 1.\n\n" );
				PKABORT;
			}
			const int size_i = m_Kuu_kernels[ i ].GetRows();
			int count_j = 0;

			for (int j = 0; j < m_n_kernels; j++) {

				const std::vector<double> hyps_j = m_kernels[ j ]->m_kernel_hyperparameters;
				if (hyps_j.size() != 1) {
					m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_KnK(): Error: hyps_j.size() != 1.\n\n" );
					PKABORT;
				}
				const int size_j = m_Kuu_kernels[ j ].GetRows();

				const double sig4 = hyps_i[ 0 ] * hyps_i[ 0 ] * hyps_j[ 0 ] * hyps_j[ 0 ];

				m_KnK_e.AssignBlock( LA_MatScale( sig4, m_Kuf_e_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
				m_KnK_f.AssignBlock( LA_MatScale( sig4, m_Kuf_f_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
				m_KnK_s.AssignBlock( LA_MatScale( sig4, m_Kuf_s_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );

				count_ij += 1;
				count_j += size_j;
			}

			count_i += size_i;
		}

	} else {

		//KnK_e = LA_MatMatMatMul_NNT( Kuf, e_noise_one.ToDiagonalMatrix(), Kuf );
		//KnK_f = LA_MatMatMatMul_NNT( Kuf, f_noise_one.ToDiagonalMatrix(), Kuf );
		//KnK_s = LA_MatMatMatMul_NNT( Kuf, s_noise_one.ToDiagonalMatrix(), Kuf );

		m_KnK_e = CPKLAMatrixD::Unset( m_IN, m_n_sparse, m_n_sparse );
		m_KnK_f = CPKLAMatrixD::Unset( m_IN, m_n_sparse, m_n_sparse );
		m_KnK_s = CPKLAMatrixD::Unset( m_IN, m_n_sparse, m_n_sparse );

		int zrowcounter = 0;
		for (int zrow=0;zrow<(int)m_Kuf_kernels.size();zrow++) {
			int zcolcounter = 0;
			for (int zcol=0;zcol<(int)m_Kuf_kernels.size();zcol++) {
				m_KnK_e.AssignBlock( LA_MatDiagMatMul_NNT( m_Kuf_kernels[ zrow ], m_e_noise_one, m_Kuf_kernels[ zcol ] ),
					m_Kuf_kernels[ zrow ].GetRows(), m_Kuf_kernels[ zcol ].GetRows(), 0, 0, zrowcounter, zcolcounter );
				m_KnK_f.AssignBlock( LA_MatDiagMatMul_NNT( m_Kuf_kernels[ zrow ], m_f_noise_one, m_Kuf_kernels[ zcol ] ),
					m_Kuf_kernels[ zrow ].GetRows(), m_Kuf_kernels[ zcol ].GetRows(), 0, 0, zrowcounter, zcolcounter );
				m_KnK_s.AssignBlock( LA_MatDiagMatMul_NNT( m_Kuf_kernels[ zrow ], m_s_noise_one, m_Kuf_kernels[ zcol ] ),
					m_Kuf_kernels[ zrow ].GetRows(), m_Kuf_kernels[ zcol ].GetRows(), 0, 0, zrowcounter, zcolcounter );
				zcolcounter += m_Kuf_kernels[ zcol ].GetRows();
			}
			zrowcounter += m_Kuf_kernels[ zrow ].GetRows();
		}
	}
}




// compute_likelihood_gradient_stable() takes the sigma derivative from alpha and Sigma instead
CPKLAMatrixD CXF_SparseGP::compute_dKnK( int i ) {

	CPKLAMatrixD dKnK = CPKLAMatrixD::Zero( m_IN, m_n_sparse, m_n_sparse );

	int count_ij = i * m_n_kernels;
	std::vector<double> hyps_i = m_kernels[ i ]->m_kernel_hyperparameters;
	if (hyps_i.size() != 1) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_dKnK(): Error: hyps_i.size() != 1.\n\n" );
		PKABORT;
	}

	int count_i = 0;
	for (int r = 0; r < i; r++)
		count_i += m_Kuu_kernels[ r ].GetRows();

	const int size_i = m_Kuu_kernels[ i ].GetRows();

	int count_j = 0;

	for (int j = 0; j < m_n_kernels; j++) {

		const std::vector<double> hyps_j = m_kernels[ j ]->m_kernel_hyperparameters;
		if (hyps_j.size() != 1) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_dKnK(): Error: hyps_j.size() != 1.\n\n" );
			PKABORT;
		}
		const int size_j = m_Kuu_kernels[ j ].GetRows();

		const double sig3 = 2.0 * hyps_i[ 0 ] * hyps_j[ 0 ] * hyps_j[ 0 ];
		const double sig3e = sig3 / (m_energy_noise * m_energy_noise);
		const double sig3f = sig3 / (m_force_noise  * m_force_noise );
		const double sig3s = sig3 / (m_stress_noise * m_stress_noise);

		dKnK.AddBlock( LA_MatScale( sig3e, m_Kuf_e_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
		dKnK.AddBlock( LA_MatScale( sig3f, m_Kuf_f_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
		dKnK.AddBlock( LA_MatScale( sig3s, m_Kuf_s_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );

		count_ij++;
		count_j += size_j;
	}

	return dKnK;
}


#endif // UNUSED_CODE




// A * diag( noise_one ) * B^T for the KnK cache
CPKLAMatrixD CXF_SparseGP::KnK_noise_product( const CPKLAMatrixD & A, const CPKLAMatrixD & B, const CPKLAVectorD & noise_one ) {

	// Diagonal blocks pass the same matrix twice, so the product is symmetric
	const bool same = (&A == &B);

	std::vector<int> cols;
	for (int z = 0; z < noise_one.GetDim(); z++)
		if (noise_one( z ) != 0.0)
			cols.push_back( z );

	// E.g. no stress labels at all
	if (cols.empty())
		return CPKLAMatrixD::Zero( m_IN, A.GetRows(), B.GetRows() );

	// Most columns carry weight (forces): a gathered copy would need more memory than it saves
	if (2 * (int)cols.size() > noise_one.GetDim()) {
		if (same)
			return LA_MatDiagMatMul_NNT( A, noise_one );
		return LA_MatDiagMatMul_NNT( A, noise_one, B );
	}

	// Few columns carry weight (energies, stresses): multiply only those
	const CPKLAMatrixD A_cols = LA_MatKeepCols( A, cols );
	const CPKLAVectorD v_cols = LA_VecKeepVals( noise_one, cols );

	if (same)
		return LA_MatDiagMatMul_NNT( A_cols, v_cols );

	return LA_MatDiagMatMul_NNT( A_cols, v_cols, LA_MatKeepCols( B, cols ) );
}




// Block ( i, j ) of Kuf * diag( noise_vector ) * Kfu at the current hyperparameters, from the KnK cache
CPKLAMatrixD CXF_SparseGP::KnK_block( int i, int j ) const {

	const int count_ij = i * m_n_kernels + j;

	const double sig_i = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
	const double sig_j = m_kernels[ j ]->m_kernel_hyperparameters[ 0 ];

	const double sig4 = sig_i * sig_i * sig_j * sig_j;

	const int size_i = m_Kuf_e_noise_Kfu[ count_ij ].GetRows();
	const int size_j = m_Kuf_e_noise_Kfu[ count_ij ].GetCols();

	CPKLAMatrixD block = LA_MatScale( sig4 / (m_energy_noise * m_energy_noise), m_Kuf_e_noise_Kfu[ count_ij ] );

	block.AddBlock( LA_MatScale( sig4 / (m_force_noise  * m_force_noise ), m_Kuf_f_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, 0, 0 );
	block.AddBlock( LA_MatScale( sig4 / (m_stress_noise * m_stress_noise), m_Kuf_s_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, 0, 0 );

	return block;
}




// Adds ( sign = +1, new frame ) or subtracts ( sign = -1, dropped frames ) the label columns cols in the KnK cache
void CXF_SparseGP::KnK_update_labels( std::vector<int> & cols, double sign ) {

	if (!KnK_cache_usable())
		return;

	PK_TIMER_START_2( XFLARE_update_KnK );

	const CPKLAVectorD e_one = LA_VecKeepVals( m_e_noise_one, cols );
	const CPKLAVectorD f_one = LA_VecKeepVals( m_f_noise_one, cols );
	const CPKLAVectorD s_one = LA_VecKeepVals( m_s_noise_one, cols );

	// Dropped frames need not be adjacent, so the columns are gathered
	std::vector<CPKLAMatrixD> Kuf_cols;
	for (int i = 0; i < m_n_kernels; i++)
		Kuf_cols.push_back( LA_MatKeepCols( m_Kuf_kernels[ i ], cols ) );

	for (int i = 0; i < m_n_kernels; i++) {

		const double sig_i = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
		const int size_i = Kuf_cols[ i ].GetRows();

		for (int j = i; j < m_n_kernels; j++) {

			const double sig_j = m_kernels[ j ]->m_kernel_hyperparameters[ 0 ];
			const double sig4 = sig_i * sig_i * sig_j * sig_j;
			const int size_j = Kuf_cols[ j ].GetRows();
			const int count_ij = i * m_n_kernels + j;

			m_Kuf_e_noise_Kfu[ count_ij ].AddBlock( LA_MatScale( sign/sig4, KnK_noise_product( Kuf_cols[ i ], Kuf_cols[ j ], e_one ) ), size_i, size_j, 0, 0, 0, 0 );
			m_Kuf_f_noise_Kfu[ count_ij ].AddBlock( LA_MatScale( sign/sig4, KnK_noise_product( Kuf_cols[ i ], Kuf_cols[ j ], f_one ) ), size_i, size_j, 0, 0, 0, 0 );
			m_Kuf_s_noise_Kfu[ count_ij ].AddBlock( LA_MatScale( sign/sig4, KnK_noise_product( Kuf_cols[ i ], Kuf_cols[ j ], s_one ) ), size_i, size_j, 0, 0, 0, 0 );

			if (j > i) {
				const int count_ji = j * m_n_kernels + i;
				m_Kuf_e_noise_Kfu[ count_ji ] = m_Kuf_e_noise_Kfu[ count_ij ].Transpose();
				m_Kuf_f_noise_Kfu[ count_ji ] = m_Kuf_f_noise_Kfu[ count_ij ].Transpose();
				m_Kuf_s_noise_Kfu[ count_ji ] = m_Kuf_s_noise_Kfu[ count_ij ].Transpose();
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_update_KnK );
}




// Inserts the rows and columns of new sparse atom environments into the KnK cache. Called at the end of update_Kuf(),
// when the Kuf blocks already hold the new rows and m_sparse_descriptors still has the old counts.
// Same layout as in update_Kuu(): per type, the old atom environments first, then the new ones.
void CXF_SparseGP::KnK_insert_envs( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors ) {

	if (!KnK_cache_usable())
		return;

	PK_TIMER_START_2( XFLARE_update_KnK );

	const int nk = m_n_kernels;

	// Old and new counts per type, and the rows of the new environments in the new layout
	std::vector<std::vector<int> > n_old( nk ), n_new( nk ), new_rows( nk );

	for (int i = 0; i < nk; i++) {

		// The cache must still match the sparse set without the new environments
		if (m_Kuf_e_noise_Kfu[ i * nk + i ].GetRows() != m_sparse_descriptors[ i ].m_n_clusters) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::KnK_insert_envs(): Error: The KnK cache holds %d atom environments of kernel %d, but the sparse set %d. This signals a bug!\n\n",
				m_Kuf_e_noise_Kfu[ i * nk + i ].GetRows(), i+1, m_sparse_descriptors[ i ].m_n_clusters );
			PKABORT;
		}

		int pos = 0;
		for (int t = 0; t < cluster_descriptors[ i ].m_n_types; t++) {
			n_old[ i ].push_back( m_sparse_descriptors[ i ].m_n_clusters_by_type[ t ] );
			n_new[ i ].push_back(  cluster_descriptors[ i ].m_n_clusters_by_type[ t ] );
			// Skip the old environments of type t, the new ones follow them
			pos += n_old[ i ][ t ];
			for (int k = 0; k < n_new[ i ][ t ]; k++)
				new_rows[ i ].push_back( pos++ );
		}
	}

	int n_new_total = 0;
	for (int i = 0; i < nk; i++)
		n_new_total += (int)new_rows[ i ].size();

	// Nothing new: the cache still matches
	if (n_new_total == 0) {
		PK_TIMER_STOP_2( XFLARE_update_KnK );
		return;
	}

	// Inserting k environments costs about 2 * k * N * M, a rebuild N * M^2 (M after the insert)
	int n_sparse_total = 0;
	for (int i = 0; i < nk; i++)
		n_sparse_total += m_Kuf_kernels[ i ].GetRows();

	if (2 * n_new_total > n_sparse_total) {
		KnK_cache_clear();
		PK_TIMER_STOP_2( XFLARE_update_KnK );
		return;
	}

	// Rows of the new environments of kernel i in block ( i, j ), at index i * nk + j
	std::vector<CPKLAMatrixD> R_e, R_f, R_s;

	for (int i = 0; i < nk; i++) {

		const double sig_i = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
		// Kuf rows of the new environments of kernel i only
		const CPKLAMatrixD Kuf_rows = LA_MatKeepRows( m_Kuf_kernels[ i ], new_rows[ i ] );

		for (int j = 0; j < nk; j++) {

			const double sig_j = m_kernels[ j ]->m_kernel_hyperparameters[ 0 ];
			const double sig4 = sig_i * sig_i * sig_j * sig_j;

			// Against all environments of kernel j, old and new, with the same sig^4 scaling as precompute_KnK()
			R_e.push_back( LA_MatScale( 1.0/sig4, KnK_noise_product( Kuf_rows, m_Kuf_kernels[ j ], m_e_noise_one ) ) );
			R_f.push_back( LA_MatScale( 1.0/sig4, KnK_noise_product( Kuf_rows, m_Kuf_kernels[ j ], m_f_noise_one ) ) );
			R_s.push_back( LA_MatScale( 1.0/sig4, KnK_noise_product( Kuf_rows, m_Kuf_kernels[ j ], m_s_noise_one ) ) );
		}
	}

	// Rebuild the blocks ( i, j ) with i <= j for all three noise types, mirror the others
	std::vector<CPKLAMatrixD> *cache[ 3 ] = { &m_Kuf_e_noise_Kfu, &m_Kuf_f_noise_Kfu, &m_Kuf_s_noise_Kfu };
	const std::vector<CPKLAMatrixD> *rows[ 3 ] = { &R_e, &R_f, &R_s };

	for (int c = 0; c < 3; c++) {

		for (int i = 0; i < nk; i++) {

			const int size_i = m_Kuf_kernels[ i ].GetRows();

			for (int j = i; j < nk; j++) {

				const int size_j = m_Kuf_kernels[ j ].GetRows();
				// The block at its new size
				CPKLAMatrixD block = CPKLAMatrixD::Zero( m_IN, size_i, size_j );

				// Old entries, per type pair
				// src: old layout, dst: new layout with a gap for the new environments of each type
				int src_r = 0, dst_r = 0;
				for (int t = 0; t < (int)n_old[ i ].size(); t++) {
					int src_c = 0, dst_c = 0;
					for (int u = 0; u < (int)n_old[ j ].size(); u++) {
						block.AssignBlock( (*cache[ c ])[ i * nk + j ], n_old[ i ][ t ], n_old[ j ][ u ], src_r, src_c, dst_r, dst_c );
						src_c += n_old[ j ][ u ];
						dst_c += n_old[ j ][ u ] + n_new[ j ][ u ];
					}
					src_r += n_old[ i ][ t ];
					dst_r += n_old[ i ][ t ] + n_new[ i ][ t ];
				}

				// Columns of the new environments of kernel j, then the rows of those of kernel i
				// R( j, i )^T: all environments of kernel i against the new ones of kernel j
				const CPKLAMatrixD R_ji_T = (*rows[ c ])[ j * nk + i ].Transpose();
				int k = 0, pos = 0;
				for (int u = 0; u < (int)n_new[ j ].size(); u++) {
					pos += n_old[ j ][ u ];
					block.AssignBlock( R_ji_T, size_i, n_new[ j ][ u ], 0, k, 0, pos );
					k   += n_new[ j ][ u ];
					pos += n_new[ j ][ u ];
				}

				// Overwrites the new-new corner of the column pass with equal values (up to rounding)
				k = 0, pos = 0;
				for (int t = 0; t < (int)n_new[ i ].size(); t++) {
					pos += n_old[ i ][ t ];
					block.AssignBlock( (*rows[ c ])[ i * nk + j ], n_new[ i ][ t ], size_j, k, 0, pos, 0 );
					k   += n_new[ i ][ t ];
					pos += n_new[ i ][ t ];
				}

				// Block ( j, i ) is the exact transpose
				if (j > i)
					(*cache[ c ])[ j * nk + i ] = block.Transpose();
				(*cache[ c ])[ i * nk + j ] = block;
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_update_KnK );
}




// Slices the discarded sparse atom environments of kernel ikernel out of the KnK cache, id_keep as in remove_sparse_envs()
void CXF_SparseGP::KnK_remove_envs( int ikernel, std::vector<int> & id_keep ) {

	if (!KnK_cache_usable())
		return;

	PK_TIMER_START_2( XFLARE_update_KnK );

	std::vector<CPKLAMatrixD> *cache[ 3 ] = { &m_Kuf_e_noise_Kfu, &m_Kuf_f_noise_Kfu, &m_Kuf_s_noise_Kfu };

	for (int c = 0; c < 3; c++) {

		for (int j = 0; j < m_n_kernels; j++) {

			const int count_ij = ikernel * m_n_kernels + j;
			const int count_ji = j * m_n_kernels + ikernel;

			if (j == ikernel)
				(*cache[ c ])[ count_ij ] = LA_MatKeepRowsCols( (*cache[ c ])[ count_ij ], id_keep, id_keep );
			else {
				(*cache[ c ])[ count_ij ] = LA_MatKeepRows( (*cache[ c ])[ count_ij ], id_keep );
				(*cache[ c ])[ count_ji ] = LA_MatKeepCols( (*cache[ c ])[ count_ji ], id_keep );
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_update_KnK );
}




bool CXF_SparseGP::C_mat_cache_usable() const {

	// Normalized by sigma like the KnK cache, so the same condition holds
	for (int i = 0; i < m_n_kernels; i++)
		if (m_kernels[ i ]->m_kernel_hyperparameters.size() != 1)
			return false;

	return ((int)m_C_mat_e.size() == m_n_kernels * m_n_kernels);
}




// The diagonal blocks of the cache scaled as in update_matrices_Cholesky_C(), so it holds for any hyperparameters,
// in the layout of set_hyperparameters(): sigma of every kernel, then the energy, force and stress noises
double CXF_SparseGP::C_mat_max_diagonal( const std::vector<double> & hyps ) const {

	const int nk = m_n_kernels;

	if (!C_mat_cache_usable() || ((int)hyps.size() != nk + 3)) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::C_mat_max_diagonal(): Error: No usable C_mat cache, or %d hyperparameters for %d kernels. This signals a bug!\n\n",
			(int)hyps.size(), nk );
		PKABORT;
	}

	const double noise2[ 3 ] = { hyps[ nk ] * hyps[ nk ], hyps[ nk + 1 ] * hyps[ nk + 1 ], hyps[ nk + 2 ] * hyps[ nk + 2 ] };
	const std::vector<CPKLAMatrixD> *cache[ 3 ] = { &m_C_mat_e, &m_C_mat_f, &m_C_mat_s };

	double c_max = 1.0;
	for (int i = 0; i < nk; i++) {
		const int ii = i * nk + i;
		const double s = hyps[ i ] * hyps[ i ];
		for (int k = 0; k < m_C_mat_e[ ii ].GetRows(); k++) {
			double c_kk = 1.0;
			for (int c = 0; c < 3; c++)
				c_kk += s / noise2[ c ] * (*cache[ c ])[ ii ]( k, k );
			c_max = std::max( c_max, c_kk );
		}
	}

	return c_max;
}




// The C_mat cache must match the current sparse sets and labels. Called where the cache is read.
void CXF_SparseGP::C_mat_check_sizes() const {

	const std::vector<CPKLAMatrixD> *cache[ 3 ] = { &m_C_mat_e, &m_C_mat_f, &m_C_mat_s };
	const std::vector<CPKLAVectorD> *vecs[ 3 ] = { &m_C_vec_e, &m_C_vec_f, &m_C_vec_s };

	// The cache must hold the current label columns
	if (m_n_labels_cached != m_n_labels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::C_mat_check_sizes(): Error: C_mat cache holds %d label columns, but the model %d. This signals a bug!\n\n",
			m_n_labels_cached, m_n_labels );
		PKABORT;
	}

	for (int i = 0; i < m_n_kernels; i++) {

		const int size_i = m_Kuu_kernels[ i ].GetRows();

		// One Kuu factor per type, at the size of its block
		bool types_match = ((int)m_C_mat_L[ i ].size() == m_sparse_descriptors[ i ].m_n_types);
		for (int t = 0; types_match && (t < (int)m_C_mat_L[ i ].size()); t++)
			if (m_C_mat_L[ i ][ t ].GetRows() != m_sparse_descriptors[ i ].m_n_clusters_by_type[ t ])
				types_match = false;

		if (!types_match) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::C_mat_check_sizes(): Error: The C_mat cache Kuu factors of kernel %d do not match its sparse set by type. This signals a bug!\n\n", i+1 );
			PKABORT;
		}

		for (int c = 0; c < 3; c++) {

			if ((*vecs[ c ])[ i ].GetDim() != size_i) {
				m_IN.pkiprintf_err( "\nCXF_SparseGP::C_mat_check_sizes(): Error: C_mat cache vector of kernel %d has %d entries, but the sparse set %d. This signals a bug!\n\n",
					i+1, (*vecs[ c ])[ i ].GetDim(), size_i );
				PKABORT;
			}

			for (int j = 0; j < m_n_kernels; j++) {
				const CPKLAMatrixD & block = (*cache[ c ])[ i * m_n_kernels + j ];
				if ((block.GetRows() != size_i) || (block.GetCols() != m_Kuu_kernels[ j ].GetRows())) {
					m_IN.pkiprintf_err( "\nCXF_SparseGP::C_mat_check_sizes(): Error: C_mat cache block (%d,%d) is %d x %d, but the sparse sets are %d x %d. This signals a bug!\n\n",
						i+1, j+1, block.GetRows(), block.GetCols(), size_i, m_Kuu_kernels[ j ].GetRows() );
					PKABORT;
				}
			}
		}
	}
}




// Empties the C_mat cache, the next Cholesky_C update builds it again
void CXF_SparseGP::C_mat_cache_clear() {

	m_C_mat_L.clear();
	m_C_mat_e.clear();
	m_C_mat_f.clear();
	m_C_mat_s.clear();
	m_C_vec_e.clear();
	m_C_vec_f.clear();
	m_C_vec_s.clear();

	m_n_labels_cached = 0;
}




// Builds the C_mat cache from scratch. Per kernel and type the Cholesky factor L of Kuu / sig^2 + jitter,
// then B^T = L^-1 Kuf / sig^2, and per noise type ( e, f, s ) the blocks B^T_i diag( noise_one ) B^T_j^T
// and the vectors B^T_i ( noise_one * y ). B^T is formed by blocks of label columns and not kept.
void CXF_SparseGP::precompute_C_mat() {

	C_mat_cache_clear();
	m_n_labels_dropped_last = m_n_labels_dropped;
	m_n_labels_cached = m_Kuf_kernels[ 0 ].GetCols();

	// Leave the cache empty for kernels the scheme does not apply to
	for (int i = 0; i < m_n_kernels; i++)
		if (m_kernels[ i ]->m_kernel_hyperparameters.size() != 1)
			return;

	PK_TIMER_START_2( XFLARE_precompute_C_mat );

	const int nk = m_n_kernels;

	for (int i = 0; i < nk; i++) {

		const double sig = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];

		m_C_mat_L.push_back( std::vector<CPKLAMatrixD>() );

		// Kuu is block-diagonal by type, and so is its factor
		int pos = 0;
		for (int t = 0; t < m_sparse_descriptors[ i ].m_n_types; t++) {

			const int n = m_sparse_descriptors[ i ].m_n_clusters_by_type[ t ];

			CPKLAMatrixD L = LA_MatAddDiagonalMat( LA_MatScale( 1.0/(sig*sig), m_Kuu_kernels[ i ].GetBlock( pos, pos, n, n ) ),
				CPKLAVectorD::Constant( m_IN, n, m_Kuu_jitter ) ); // Overwritten by its Cholesky factor

			// Only the factor is needed
			CPKLAMatrixD unused( m_IN );
			LA_Cholesky_Solve( L, CPKLAMatrixD::Zero( m_IN, n, 0 ), unused );

			L.SetID( PK_MEMLOG_MAT_SGP_CMat_L );

			m_C_mat_L[ i ].push_back( L );
			pos += n;
		}
	}

	const CPKLAVectorD e_y = LA_VecVecCWMul( m_e_noise_one, m_y );
	const CPKLAVectorD f_y = LA_VecVecCWMul( m_f_noise_one, m_y );
	const CPKLAVectorD s_y = LA_VecVecCWMul( m_s_noise_one, m_y );

	// B^T by blocks of label columns, as in Form_C_Matrix_SplitKuf(), so it is never held whole
	const CPKLAVectorD *noise_one[ 3 ] = { &m_e_noise_one, &m_f_noise_one, &m_s_noise_one };
	const CPKLAVectorD *noise_y[ 3 ] = { &e_y, &f_y, &s_y };
	std::vector<CPKLAMatrixD> *cache[ 3 ] = { &m_C_mat_e, &m_C_mat_f, &m_C_mat_s };
	std::vector<CPKLAVectorD> *vecs[ 3 ] = { &m_C_vec_e, &m_C_vec_f, &m_C_vec_s };
	const int ids[ 3 ] = { PK_MEMLOG_MAT_SGP_CMat_e, PK_MEMLOG_MAT_SGP_CMat_f, PK_MEMLOG_MAT_SGP_CMat_s };

	// The blocks ( i, j ) with i <= j and the vectors accumulate from zero, the others are their transposes
	for (int c = 0; c < 3; c++) {
		for (int i = 0; i < nk; i++) {
			for (int j = 0; j < nk; j++) {
				if (j < i) {
					cache[ c ]->push_back( CPKLAMatrixD( m_IN ) ); // Set at the end
					continue;
				}
				cache[ c ]->push_back( CPKLAMatrixD::Zero( m_IN, m_Kuu_kernels[ i ].GetRows(), m_Kuu_kernels[ j ].GetRows() ) );
				cache[ c ]->back().SetID( ids[ c ] );
			}
			vecs[ c ]->push_back( CPKLAVectorD::Zero( m_IN, m_Kuu_kernels[ i ].GetRows() ) );
		}
	}

	const int n_labels = m_Kuf_kernels[ 0 ].GetCols();
	const int block = 4096;

	for (int j0 = 0; j0 < n_labels; j0 += block) {

		const int nb = std::min( block, n_labels - j0 );

		// Columns j0 .. j0 + nb - 1 of L^-1 Kuf per kernel, the products below take the 1 / sig^2
		std::vector<CPKLAMatrixD> W;
		for (int i = 0; i < nk; i++) {
			W.push_back( m_Kuf_kernels[ i ].GetBlock( 0, j0, m_Kuf_kernels[ i ].GetRows(), nb ) );
			int pos = 0;
			for (int t = 0; t < (int)m_C_mat_L[ i ].size(); t++) {
				LA_SolveLowerTriangularInPlace( m_C_mat_L[ i ][ t ], W[ i ], pos );
				pos += m_C_mat_L[ i ][ t ].GetRows();
			}
		}

		for (int c = 0; c < 3; c++) {

			const CPKLAVectorD one_b = noise_one[ c ]->GetSegment( j0, nb );
			const CPKLAVectorD y_b = noise_y[ c ]->GetSegment( j0, nb );

			for (int i = 0; i < nk; i++) {
				const double sig_i = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];
				// W[ i ] twice for j == i, so the product takes its symmetric path
				for (int j = i; j < nk; j++) {
					const double sig_j = m_kernels[ j ]->m_kernel_hyperparameters[ 0 ];
					C_mat_noise_product_add( (*cache[ c ])[ i * nk + j ], 1.0/(sig_i*sig_i*sig_j*sig_j), W[ i ], W[ j ], one_b );
				}
				(*vecs[ c ])[ i ].AddScaled( LA_MatVecMul( W[ i ], y_b ), 1.0/(sig_i*sig_i) );
			}
		}
	}

	for (int c = 0; c < 3; c++)
		for (int i = 0; i < nk; i++)
			for (int j = 0; j < i; j++) {
				(*cache[ c ])[ i * nk + j ] = (*cache[ c ])[ j * nk + i ].Transpose();
				(*cache[ c ])[ i * nk + j ].SetID( ids[ c ] );
			}

	PK_TIMER_STOP_2( XFLARE_precompute_C_mat );
}




// C += sign * A * diag( noise_one ) * B^T, as KnK_noise_product() but accumulated into C
void CXF_SparseGP::C_mat_noise_product_add( CPKLAMatrixD & C, double sign, const CPKLAMatrixD & A, const CPKLAMatrixD & B, const CPKLAVectorD & noise_one ) {

	// Diagonal blocks pass the same matrix twice, so the product is symmetric
	const bool same = (&A == &B);

	std::vector<int> cols;
	for (int z = 0; z < noise_one.GetDim(); z++)
		if (noise_one( z ) != 0.0)
			cols.push_back( z );

	// E.g. no stress labels
	if (cols.empty())
		return;

	// Most columns carry weight (forces): a gathered copy would need more memory than it saves
	if (2 * (int)cols.size() > noise_one.GetDim()) {
		if (same)
			LA_MatDiagMatMul_NNT_Add( C, sign, A, noise_one );
		else
			LA_MatDiagMatMul_NNT_Add( C, sign, A, noise_one, B );
		return;
	}

	// Few columns carry weight (energies, stresses): multiply only those
	const CPKLAMatrixD A_cols = LA_MatKeepCols( A, cols );
	const CPKLAVectorD v_cols = LA_VecKeepVals( noise_one, cols );

	if (same)
		LA_MatDiagMatMul_NNT_Add( C, sign, A_cols, v_cols );
	else
		LA_MatDiagMatMul_NNT_Add( C, sign, A_cols, v_cols, LA_MatKeepCols( B, cols ) );
}




// Adds ( sign = +1, new frame ) or subtracts ( sign = -1, dropped frames ) the label columns cols in the C_mat cache.
void CXF_SparseGP::C_mat_update_labels( std::vector<int> & cols, double sign ) {

	if (!C_mat_cache_usable())
		return;

	PK_TIMER_START_2( XFLARE_update_C_mat );

	const int nk = m_n_kernels;
	// The label columns in the cache
	const int n_cols = m_n_labels_cached;

	// Subtracting cancels, so its rounding stays relative to the subtracted columns:
	// once more were subtracted since the last build than are left, the next solve rebuilds the cache
	if ((sign < 0.0) && (m_n_labels_dropped - m_n_labels_dropped_last > n_cols - (int)cols.size())) {
		C_mat_cache_clear();
		PK_TIMER_STOP_2( XFLARE_update_C_mat );
		return;
	}

	if (sign > 0.0) {

		// add_training_structure() appends the frame, so its columns follow the cached ones
		for (int z = 0; z < (int)cols.size(); z++) {
			if (cols[ z ] != n_cols + z) {
				m_IN.pkiprintf_err( "\nCXF_SparseGP::C_mat_update_labels(): Error: New label column %d does not follow the %d cached ones. This signals a bug!\n\n",
					cols[ z ], n_cols );
				PKABORT;
			}
		}
	}

	// Whitened label columns from Kuf, with the current factors: Kuf already holds those of a new frame, and still those of dropped ones
	std::vector<CPKLAMatrixD> BT_cols;

	for (int i = 0; i < nk; i++) {

		const double sig = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];

		BT_cols.push_back( LA_MatScale( 1.0/(sig*sig), LA_MatKeepCols( m_Kuf_kernels[ i ], cols ) ) );

		int pos = 0;
		for (int t = 0; t < (int)m_C_mat_L[ i ].size(); t++) {
			LA_SolveLowerTriangularInPlace( m_C_mat_L[ i ][ t ], BT_cols[ i ], pos );
			pos += m_C_mat_L[ i ][ t ].GetRows();
		}
	}

	const CPKLAVectorD e_one = LA_VecKeepVals( m_e_noise_one, cols );
	const CPKLAVectorD f_one = LA_VecKeepVals( m_f_noise_one, cols );
	const CPKLAVectorD s_one = LA_VecKeepVals( m_s_noise_one, cols );
	const CPKLAVectorD y_cols = LA_VecKeepVals( m_y, cols );

	for (int i = 0; i < nk; i++) {

		for (int j = i; j < nk; j++) {

			const int count_ij = i * nk + j;

			C_mat_noise_product_add( m_C_mat_e[ count_ij ], sign, BT_cols[ i ], BT_cols[ j ], e_one );
			C_mat_noise_product_add( m_C_mat_f[ count_ij ], sign, BT_cols[ i ], BT_cols[ j ], f_one );
			C_mat_noise_product_add( m_C_mat_s[ count_ij ], sign, BT_cols[ i ], BT_cols[ j ], s_one );

			if (j > i) {
				const int count_ji = j * nk + i;
				m_C_mat_e[ count_ji ] = m_C_mat_e[ count_ij ].Transpose();
				m_C_mat_f[ count_ji ] = m_C_mat_f[ count_ij ].Transpose();
				m_C_mat_s[ count_ji ] = m_C_mat_s[ count_ij ].Transpose();
			}
		}

		m_C_vec_e[ i ].AddScaled( LA_MatVecMul( BT_cols[ i ], LA_VecVecCWMul( e_one, y_cols ) ), sign );
		m_C_vec_f[ i ].AddScaled( LA_MatVecMul( BT_cols[ i ], LA_VecVecCWMul( f_one, y_cols ) ), sign );
		m_C_vec_s[ i ].AddScaled( LA_MatVecMul( BT_cols[ i ], LA_VecVecCWMul( s_one, y_cols ) ), sign );
	}

	m_n_labels_cached += (sign > 0.0) ? (int)cols.size() : -(int)cols.size();

	PK_TIMER_STOP_2( XFLARE_update_C_mat );
}




// Inserts the rows and columns of new sparse atom environments into the C_mat cache. Called at the end of update_Kuf(),
// like KnK_insert_envs(), with the same layout: per type, the old atom environments first, then the new ones.
// The Kuu factor of a type grows by a bordered Cholesky, so the old rows of B^T keep their values.
void CXF_SparseGP::C_mat_insert_envs( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors ) {

	if (!C_mat_cache_usable())
		return;

	PK_TIMER_START_2( XFLARE_update_C_mat );

	const int nk = m_n_kernels;

	// Old and new counts per type, and the rows of the new environments in the new layout
	std::vector<std::vector<int> > n_old( nk ), n_new( nk ), new_rows( nk );

	for (int i = 0; i < nk; i++) {

		int pos = 0;
		for (int t = 0; t < cluster_descriptors[ i ].m_n_types; t++) {
			n_old[ i ].push_back( m_sparse_descriptors[ i ].m_n_clusters_by_type[ t ] );
			n_new[ i ].push_back(  cluster_descriptors[ i ].m_n_clusters_by_type[ t ] );
			// Skip the old environments of type t, the new ones follow them
			pos += n_old[ i ][ t ];
			for (int k = 0; k < n_new[ i ][ t ]; k++)
				new_rows[ i ].push_back( pos++ );
		}

		// The cache must still match the sparse set without the new environments, type by type
		const int n_cached = m_C_vec_e[ i ].GetDim(); // The vectors get the new entries below
		bool match = ((n_cached == m_sparse_descriptors[ i ].m_n_clusters) && (m_C_mat_L[ i ].size() == n_old[ i ].size()));
		for (int t = 0; match && (t < (int)n_old[ i ].size()); t++)
			if (m_C_mat_L[ i ][ t ].GetRows() != n_old[ i ][ t ])
				match = false;

		if (!match) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::C_mat_insert_envs(): Error: The C_mat cache holds %d atom environments of kernel %d, but the sparse set %d (or other counts by type). This signals a bug!\n\n",
				n_cached, i+1, m_sparse_descriptors[ i ].m_n_clusters );
			PKABORT;
		}
	}

	int n_new_total = 0;
	for (int i = 0; i < nk; i++)
		n_new_total += (int)new_rows[ i ].size();

	// Nothing new: the cache still matches
	if (n_new_total == 0) {
		PK_TIMER_STOP_2( XFLARE_update_C_mat );
		return;
	}

	// Inserting k environments costs about 2 * k * N * M, a rebuild N * M^2 (M after the insert)
	int n_sparse_total = 0;
	for (int i = 0; i < nk; i++)
		n_sparse_total += m_Kuf_kernels[ i ].GetRows();

	if (2 * n_new_total > n_sparse_total) {
		C_mat_cache_clear();
		PK_TIMER_STOP_2( XFLARE_update_C_mat );
		return;
	}

	// The new B^T rows of each kernel, type by type as in new_rows, for the noise products below
	std::vector<CPKLAMatrixD> BT_new;

	// Kuu factors and B^T rows of all kernels first, the noise products below need the new rows of every kernel
	for (int i = 0; i < nk; i++) {

		const int n_labels = m_Kuf_kernels[ i ].GetCols();
		BT_new.push_back( CPKLAMatrixD::Unset( m_IN, (int)new_rows[ i ].size(), n_labels ) );

		if (new_rows[ i ].empty())
			continue;

		const double sig = m_kernels[ i ]->m_kernel_hyperparameters[ 0 ];

		int pos = 0; // First row of type t in the new layout
		int r = 0;   // First row of type t in BT_new
		for (int t = 0; t < (int)n_old[ i ].size(); t++) {

			const int no = n_old[ i ][ t ];
			const int nn = n_new[ i ][ t ];

			if (nn == 0) {
				pos += no;
				continue;
			}

			// [ L 0 ; l21^T l22 ] with l21 = L^-1 k_on and l22 l22^T = S = k_nn + jitter - l21^T l21
			CPKLAMatrixD S = LA_MatAddDiagonalMat( LA_MatScale( 1.0/(sig*sig), m_Kuu_kernels[ i ].GetBlock( pos + no, pos + no, nn, nn ) ),
				CPKLAVectorD::Constant( m_IN, nn, m_Kuu_jitter ) ); // Overwritten by l22

			CPKLAMatrixD L = CPKLAMatrixD::Zero( m_IN, no + nn, no + nn );

			CPKLAMatrixD l21_BT( m_IN ); // l21^T B^T_old, empty without old environments

			if (no > 0) {

				CPKLAMatrixD l21 = LA_MatScale( 1.0/(sig*sig), m_Kuu_kernels[ i ].GetBlock( pos, pos + no, no, nn ) );
				LA_SolveLowerTriangularInPlace( m_C_mat_L[ i ][ t ], l21, 0 );

				S = LA_MatDiff( S, LA_MatMatMul_TN( l21, l21 ) );
				// ( L^-T l21 )^T Kuf_old / sig^2, with the old factor
				const CPKLAMatrixD y = LA_MatScale( 1.0/(sig*sig), m_C_mat_L[ i ][ t ].Transpose().SolveUpperTriangular( l21 ) );
				l21_BT = LA_MatMatMul_TN_Rows( y, m_Kuf_kernels[ i ], pos );

				L.AssignBlock( m_C_mat_L[ i ][ t ], no, no, 0, 0, 0, 0 );
				L.AssignBlock_T( l21, no, nn, 0, 0, no, 0 );
			}

			// New B^T rows l22^-1 ( Kuf_new / sig^2 - l21^T B^T_old ), solved in place with the factor alone
			LA_AssignRows_ScaleDiff( BT_new[ i ], r, m_Kuf_kernels[ i ], pos + no, nn, 1.0/(sig*sig), l21_BT );

			CPKLAMatrixD unused( m_IN );
			LA_Cholesky_Solve( S, CPKLAMatrixD::Zero( m_IN, nn, 0 ), unused );
			LA_SolveLowerTriangularInPlace( S, BT_new[ i ], r );

			L.AssignBlock( S, nn, nn, 0, 0, no, no );
			m_C_mat_L[ i ][ t ] = L;

			pos += no + nn;
			r += nn;
		}
	}

	const CPKLAVectorD e_y = LA_VecVecCWMul( m_e_noise_one, m_y );
	const CPKLAVectorD f_y = LA_VecVecCWMul( m_f_noise_one, m_y );
	const CPKLAVectorD s_y = LA_VecVecCWMul( m_s_noise_one, m_y );

	std::vector<CPKLAVectorD> *vecs[ 3 ] = { &m_C_vec_e, &m_C_vec_f, &m_C_vec_s };
	const CPKLAVectorD *noise_y[ 3 ] = { &e_y, &f_y, &s_y };

	// Rows of the new environments of kernel i in block ( i, j ), at index i * nk + j
	std::vector<CPKLAMatrixD> R_e, R_f, R_s;

	for (int i = 0; i < nk; i++) {

		// B^T rows of the new environments of kernel i only
		const CPKLAMatrixD & BT_rows = BT_new[ i ];

		for (int j = 0; j < nk; j++) {

			// Against all environments of kernel j, old and new
			// ( BT_rows diag( noise_one ) Kfu_j / sig_j^2 ) L_j^-T, with the new factors of kernel j
			const double sig_j = m_kernels[ j ]->m_kernel_hyperparameters[ 0 ];
			const CPKLAVectorD *noise_one[ 3 ] = { &m_e_noise_one, &m_f_noise_one, &m_s_noise_one };
			std::vector<CPKLAMatrixD> *R[ 3 ] = { &R_e, &R_f, &R_s };

			for (int c = 0; c < 3; c++) {
				CPKLAMatrixD RT = LA_MatScale( 1.0/(sig_j*sig_j), KnK_noise_product( BT_rows, m_Kuf_kernels[ j ], *noise_one[ c ] ) ).Transpose();
				int pos = 0;
				for (int t = 0; t < (int)m_C_mat_L[ j ].size(); t++) {
					LA_SolveLowerTriangularInPlace( m_C_mat_L[ j ][ t ], RT, pos );
					pos += m_C_mat_L[ j ][ t ].GetRows();
				}
				R[ c ]->push_back( RT.Transpose() );
			}
		}

		if (new_rows[ i ].empty())
			continue;

		// Vector entries of the new environments, after the old ones of their type
		for (int c = 0; c < 3; c++) {

			const CPKLAVectorD v_rows = LA_MatVecMul( BT_rows, *noise_y[ c ] );
			CPKLAVectorD v = CPKLAVectorD::Unset( m_IN, m_Kuu_kernels[ i ].GetRows() );

			int src = 0, k = 0, dst = 0;
			for (int t = 0; t < (int)n_old[ i ].size(); t++) {
				v.AssignSegment( (*vecs[ c ])[ i ], n_old[ i ][ t ], src, dst );
				v.AssignSegment( v_rows, n_new[ i ][ t ], k, dst + n_old[ i ][ t ] );
				src += n_old[ i ][ t ];
				k   += n_new[ i ][ t ];
				dst += n_old[ i ][ t ] + n_new[ i ][ t ];
			}

			(*vecs[ c ])[ i ] = v;
		}
	}

	// Rebuild the blocks ( i, j ) with i <= j for all three noise types, mirror the others
	std::vector<CPKLAMatrixD> *cache[ 3 ] = { &m_C_mat_e, &m_C_mat_f, &m_C_mat_s };
	const std::vector<CPKLAMatrixD> *rows[ 3 ] = { &R_e, &R_f, &R_s };

	for (int c = 0; c < 3; c++) {

		for (int i = 0; i < nk; i++) {

			const int size_i = m_Kuu_kernels[ i ].GetRows();

			for (int j = i; j < nk; j++) {

				const int size_j = m_Kuu_kernels[ j ].GetRows();

				// The old entries at their new rows and columns, with a gap for the new environments of each type.
				// The two passes below write all of the gaps.
				CPKLAMatrixD block = LA_MatInsertRowsCols( (*cache[ c ])[ i * nk + j ], n_old[ i ], n_new[ i ], n_old[ j ], n_new[ j ] );

				// Columns of the new environments of kernel j, then the rows of those of kernel i
				// R( j, i )^T: all environments of kernel i against the new ones of kernel j
				const CPKLAMatrixD R_ji_T = (*rows[ c ])[ j * nk + i ].Transpose();
				int k = 0, pos = 0;
				for (int u = 0; u < (int)n_new[ j ].size(); u++) {
					pos += n_old[ j ][ u ];
					block.AssignBlock( R_ji_T, size_i, n_new[ j ][ u ], 0, k, 0, pos );
					k   += n_new[ j ][ u ];
					pos += n_new[ j ][ u ];
				}

				// Overwrites the new-new corner of the column pass with equal values (up to rounding)
				k = 0, pos = 0;
				for (int t = 0; t < (int)n_new[ i ].size(); t++) {
					pos += n_old[ i ][ t ];
					block.AssignBlock( (*rows[ c ])[ i * nk + j ], n_new[ i ][ t ], size_j, k, 0, pos, 0 );
					k   += n_new[ i ][ t ];
					pos += n_new[ i ][ t ];
				}

				// Block ( j, i ) is the exact transpose
				if (j > i)
					(*cache[ c ])[ j * nk + i ] = block.Transpose();
				(*cache[ c ])[ i * nk + j ] = std::move( block );
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_update_C_mat );
}




// Rows of X by type, n_old[ t ] rows per type: the first n_lead[ t ] stay, the reflectors V[ t ], T[ t ] of QR_RemoveRows()
// mix the others into keep[ t ].size() rows, in place. V[ t ] is empty for a type without kept rows after a removed one.
void CXF_SparseGP::C_mat_transform_rows( CPKLAMatrixD & X, const std::vector<int> & n_old, const std::vector<int> & n_lead,
		const std::vector<std::vector<int> > & keep, const std::vector<CPKLAMatrixD> & V, const std::vector<CPKLAMatrixD> & T ) {

	std::vector<int> n_keep;
	std::vector<CPKLAMatrixD> no_rows;
	int src = 0;
	for (int t = 0; t < (int)n_old.size(); t++) {
		if (V[ t ].GetRows() > 0)
			LA_QR_RemoveRows_Apply( V[ t ], T[ t ], keep[ t ], X, src + n_lead[ t ] );
		n_keep.push_back( n_lead[ t ] + (int)keep[ t ].size() );
		no_rows.push_back( CPKLAMatrixD( m_IN ) );
		src += n_old[ t ];
	}

	X.ReplaceRows( n_old, n_keep, no_rows );
}




// Removes the discarded sparse atom environments of kernel ikernel from the C_mat cache, id_keep as in remove_sparse_envs().
// Per type, the kept rows of the Kuu factor from the first removed one on are made triangular again by a QR, L_KS^T = Q R,
// and Q^T mixes the same rows of the C blocks and of the vectors. The rows before stay as they are.
void CXF_SparseGP::C_mat_remove_envs( int ikernel, std::vector<int> & id_keep ) {

	if (!C_mat_cache_usable())
		return;

	PK_TIMER_START_2( XFLARE_update_C_mat );

	const int nk = m_n_kernels;
	const int n_types = (int)m_C_mat_L[ ikernel ].size();

	// Old counts by type from the cached factors, m_sparse_descriptors already holds the new ones
	std::vector<int> n_old( n_types ), n_lead( n_types );
	std::vector<std::vector<int> > keep_S( n_types );
	std::vector<CPKLAMatrixD> V, T;

	int first = 0; // First row of type t in the old layout
	int z = 0;     // Position in id_keep

	for (int t = 0; t < n_types; t++) {

		const CPKLAMatrixD & L = m_C_mat_L[ ikernel ][ t ];
		const int n = L.GetRows();

		// Kept rows of type t, local to its block
		std::vector<int> keep;
		while ((z < (int)id_keep.size()) && (id_keep[ z ] < first + n))
			keep.push_back( id_keep[ z++ ] - first );

		// Rows before the first removed one
		int p0 = 0;
		while ((p0 < (int)keep.size()) && (keep[ p0 ] == p0))
			p0++;

		n_old[ t ] = n;
		n_lead[ t ] = p0;
		V.push_back( CPKLAMatrixD( m_IN ) );
		T.push_back( CPKLAMatrixD( m_IN ) );
		first += n;

		// Nothing removed
		if (p0 == n)
			continue;

		// Kept rows from p0 on, local to the trailing block S = p0 .. n - 1
		for (int k = p0; k < (int)keep.size(); k++)
			keep_S[ t ].push_back( keep[ k ] - p0 );

		const int s = n - p0;
		const int n_K = (int)keep_S[ t ].size();

		CPKLAMatrixD L_new = CPKLAMatrixD::Zero( m_IN, p0 + n_K, p0 + n_K );
		L_new.AssignBlock( L, p0, p0, 0, 0, 0, 0 );

		if (n_K > 0) {

			// Kept rows of L below the lead block: [ L_K,lead | L_KS ], with L_KS = R^T Q^T
			CPKLAMatrixD R_T( m_IN );
			LA_QR_RemoveRows( L, p0, keep_S[ t ], R_T, V[ t ], T[ t ] );

			if (p0 > 0)
				L_new.AssignBlock( LA_MatKeepRows( L.GetBlock( p0, 0, s, p0 ), keep_S[ t ] ), n_K, p0, 0, 0, p0, 0 );
			L_new.AssignBlock( R_T, n_K, n_K, 0, 0, p0, p0 );
		}

		m_C_mat_L[ ikernel ][ t ] = L_new;
	}

	std::vector<CPKLAMatrixD> *cache[ 3 ] = { &m_C_mat_e, &m_C_mat_f, &m_C_mat_s };
	std::vector<CPKLAVectorD> *vecs[ 3 ] = { &m_C_vec_e, &m_C_vec_f, &m_C_vec_s };

	for (int c = 0; c < 3; c++) {

		for (int j = 0; j < nk; j++) {

			const int count_ij = ikernel * nk + j;
			const int count_ji = j * nk + ikernel;

			CPKLAMatrixD & block = (*cache[ c ])[ count_ij ];
			C_mat_transform_rows( block, n_old, n_lead, keep_S, V, T );

			// The diagonal block also in its columns, as the rows of its transpose
			if (j == ikernel) {
				block = LA_MatTranspose( block );
				C_mat_transform_rows( block, n_old, n_lead, keep_S, V, T );
			} else
				(*cache[ c ])[ count_ji ] = LA_MatTranspose( block );
		}

		// The vector the same way as the rows of B^T
		CPKLAVectorD & v = (*vecs[ c ])[ ikernel ];
		CPKLAVectorD v_new = CPKLAVectorD::Unset( m_IN, m_sparse_descriptors[ ikernel ].m_n_clusters );

		int src = 0, dst = 0;
		for (int t = 0; t < n_types; t++) {

			if (V[ t ].GetRows() > 0)
				LA_QR_RemoveRows_Apply( V[ t ], T[ t ], keep_S[ t ], v, src + n_lead[ t ] );

			const int n_keep = n_lead[ t ] + (int)keep_S[ t ].size();
			v_new.AssignSegment( v, n_keep, src, dst );
			dst += n_keep;

			src += n_old[ t ];
		}

		(*vecs[ c ])[ ikernel ] = v_new;
	}

	PK_TIMER_STOP_2( XFLARE_update_C_mat );
}




void CXF_SparseGP::compute_likelihood() {

	m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_likelihood(): Currently not implemented.\n\n" );
	PKABORT;

/*	if (n_labels == 0) {
		m_IN.pkiprintf_warn( "\nSparseGP::compute_likelihood(): Warning: The likelihood is being computed without any labels in the training set. The result won't be meaningful.\n\n" );
		return;
	}

	// Construct noise vector.
	//CPKLAVectorD noise = 1.0 / noise_vector.array();
	CPKLAVectorD noise( noise_vector.GetDim() );
	for (int z=0;z<noise_vector.GetDim();z++)
			noise(z) = 1.0 / noise_vector(z);

	//CPKLAMatrixD Qff_plus_lambda =
	//    Kuf.transpose() * Kuu_inverse * Kuf +
	//    noise.asDiagonal() * CPKLAMatrixD::Identity(n_labels, n_labels);

	// Build Kuu_inverse: update_matrices_QR*() no longer maintains the member.
	const CPKLAMatrixD Kuu_inverse = LA_MatMatMul_TN( L_inv, L_inv );

	CPKLAMatrixD Qff_plus_lambda = LA_MatAdd(
			LA_MatMatMatMul_TNN( Kuf, Kuu_inverse, Kuf ),
			LA_MatMatMul( noise.ToDiagonalMatrix(), CPKLAMatrixD::Identity(n_labels, n_labels) ) );

	// Decompose the matrix. Use QR decomposition instead of LLT/LDLT because Qff
	// becomes nonpositive when the training set is large.
	Eigen::ColPivHouseholderQR<CPKLAMatrixD> qr(Qff_plus_lambda);
	CPKLAVectorD Q_inv_y = qr.solve(y);
	CPKLAMatrixD qr_mat = qr.matrixQR();
	// Compute the complexity penalty.
	complexity_penalty = 0;
	for (int i = 0; i < qr_mat.GetRows(); i++) {
		complexity_penalty += -log(abs(qr_mat(i, i)));
	}
	complexity_penalty /= 2;

	double half = 1.0 / 2.0;
	//data_fit = -half * y.transpose() * Q_inv_y;
	data_fit = -half * LA_DotP( y, Q_inv_y );
	constant_term = -half * n_labels * log(2 * M_PI);
	log_marginal_likelihood = complexity_penalty + data_fit + constant_term;*/
}




double CXF_SparseGP::compute_likelihood_gradient( const std::vector<double> & hyperparameters ) {

	UNUSED(hyperparameters);

	m_IN.pkiprintf_err( "\nCXF_SparseGP::compute_likelihood_gradient(): Currently not implemented.\n\n" );
	PKABORT;

/*	// Compute Kuu and Kuf matrices and gradients.
	int n_hyps_total = (int)hyperparameters.size();

	CPKLAMatrixD Kuu_mat = CPKLAMatrixD::Zero(n_sparse, n_sparse);
	CPKLAMatrixD Kuf_mat = CPKLAMatrixD::Zero(n_sparse, n_labels);

	std::vector<CPKLAMatrixD> Kuu_grad, Kuf_grad, Kuu_grads, Kuf_grads;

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
			Kuu_grads.push_back(CPKLAMatrixD::Zero(n_sparse, n_sparse));
			Kuf_grads.push_back(CPKLAMatrixD::Zero(n_sparse, n_labels));

			//Kuu_grads[hyp_index + j].block(count, count, size, size) = Kuu_grad[j + 1];
			//Kuf_grads[hyp_index + j].block(count, 0, size, n_labels) = Kuf_grad[j + 1];
			Kuu_grads[hyp_index + j].AssignBlock( Kuu_grad[j + 1], size, size, 0, 0, count, count );
			Kuf_grads[hyp_index + j].AssignBlock( Kuf_grad[j + 1], size, n_labels, 0, 0, count, 0 );
		}

		count += size;
		hyp_index += n_hyps;
	}

	//CPKLAMatrixD Kuu_inverse = (Kuu_mat + Kuu_jitter * CPKLAMatrixD::Identity(Kuu.GetRows(), Kuu.GetCols())).inverse();
	CPKLAMatrixD Kuu_inverse = LA_MatAdd( Kuu_mat, LA_MatScale( Kuu_jitter, CPKLAMatrixD::Identity(Kuu.GetRows(), Kuu.GetCols()) ) ).Inverse();

	// Construct updated noise vector and gradients.
	double sigma_e = hyperparameters[hyp_index];
	double sigma_f = hyperparameters[hyp_index + 1];
	double sigma_s = hyperparameters[hyp_index + 2];

	CPKLAVectorD noise_vec = LA_VecAdd(
			LA_VecScale( sigma_e * sigma_e, inv_e_noise_one ),
			LA_VecScale( sigma_f * sigma_f, inv_f_noise_one ),
			LA_VecScale( sigma_s * sigma_s, inv_s_noise_one ) );
	CPKLAVectorD e_noise_grad = LA_VecScale( 2 * sigma_e, inv_e_noise_one );
	CPKLAVectorD f_noise_grad = LA_VecScale( 2 * sigma_f, inv_f_noise_one );
	CPKLAVectorD s_noise_grad = LA_VecScale( 2 * sigma_s, inv_s_noise_one );

	// Compute Qff and Qff grads.
	//CPKLAMatrixD Qff_plus_lambda =
	//    Kuf_mat.transpose() * Kuu_inverse * Kuf_mat +
	//    noise_vec.asDiagonal() * CPKLAMatrixD::Identity(n_labels, n_labels);
	CPKLAMatrixD Qff_plus_lambda =
			LA_MatAdd(
					LA_MatMatMatMul_TNN( Kuf_mat, Kuu_inverse, Kuf_mat ),
					LA_MatMatMul( noise_vec.ToDiagonalMatrix(), CPKLAMatrixD::Identity(n_labels, n_labels) )
			);

	std::vector<CPKLAMatrixD> Qff_grads;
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
					LA_MatDiff(
							LA_MatMatMatMul_TNN( Kuf_grads[grad_index], Kuu_inverse, Kuf_mat ),
							LA_MatAdd(
									LA_MatMatMatMatMatMul_TNNNN( Kuf_mat, Kuu_inverse, Kuu_grads[grad_index], Kuu_inverse, Kuf_mat ),
									LA_MatMatMatMul_TNN( Kuf_mat, Kuu_inverse, Kuf_grads[grad_index])
							)
					)
			);

			grad_index++;
		}
	}

	Qff_grads.push_back( LA_MatMatMul( e_noise_grad.ToDiagonalMatrix(), CPKLAMatrixD::Identity(n_labels, n_labels) ) );
	Qff_grads.push_back( LA_MatMatMul( f_noise_grad.ToDiagonalMatrix(), CPKLAMatrixD::Identity(n_labels, n_labels) ) );
	Qff_grads.push_back( LA_MatMatMul( s_noise_grad.ToDiagonalMatrix(), CPKLAMatrixD::Identity(n_labels, n_labels) ) );

	// Perform LU decomposition inplace and compute the inverse.
	Eigen::PartialPivLU<Eigen::Ref<CPKLAMatrixD> > lu(Qff_plus_lambda);
	CPKLAMatrixD Qff_inverse = lu.inverse();

	// Compute log determinant from the diagonal of U.
	complexity_penalty = 0;
PK_PRAGMA_OMP( "omp parallel for reduction(+:complexity_penalty)" )
	for (int i = 0; i < Qff_plus_lambda.GetRows(); i++) {
		complexity_penalty += -log(abs(Qff_plus_lambda(i, i)));
	}
	complexity_penalty /= 2;

	// Compute log marginal likelihood.
	CPKLAVectorD Q_inv_y = LA_MatVecMul( Qff_inverse, y );
	//data_fit = -(1.0 / 2.0) * LA_MatVecMul( y.Transpose(), Q_inv_y )( 0 );
	data_fit = -(1.0 / 2.0) * LA_DotP( y, Q_inv_y );
	constant_term = -n_labels * log(2 * M_PI) / 2;
	log_marginal_likelihood = complexity_penalty + data_fit + constant_term;

	// Compute likelihood gradient.
	likelihood_gradient = CPKLAVectorD::Zero(n_hyps_total);
	CPKLAMatrixD Qff_inv_grad;
	for (int i = 0; i < n_hyps_total; i++) {
		Qff_inv_grad = LA_MatMatMul( Qff_inverse, Qff_grads[i] );
		double complexity_grad = - Qff_inv_grad.Trace();
		//double datafit_grad = LA_MatVecMul( y.Transpose(), LA_MatVecMul( Qff_inv_grad, Q_inv_y ) )( 0 );
		double datafit_grad = LA_DotP( y, LA_MatVecMul( Qff_inv_grad, Q_inv_y ) );
		likelihood_gradient(i) = (complexity_grad + datafit_grad) / 2.0;
	}

	return log_marginal_likelihood;*/
}




void CXF_SparseGP::set_hyperparameters( std::vector<double> hyps ) {

	// Reset Kuu and Kuf matrices.
	int n_hyps, hyp_index = 0;
	std::vector<double> new_hyps;
	std::vector<CPKLAMatrixD> Kuu_grad, Kuf_grad;

	for (int i = 0; i < m_n_kernels; i++) {

		n_hyps = (int)m_kernels[ i ]->m_kernel_hyperparameters.size();
		new_hyps = std::vector<double>( n_hyps );
		for (int z=0;z<n_hyps;z++)
			new_hyps[ z ] = hyps[ hyp_index + z ];

		// In place for kernels whose matrices only scale with the new hyperparameters
		if (!m_kernels[ i ]->rescale_Kuu_Kuf( m_Kuu_kernels[ i ], m_Kuf_kernels[ i ], new_hyps )) {

			Kuu_grad = m_kernels[ i ]->Kuu_grad( m_sparse_descriptors[ i ], m_Kuu_kernels[ i ], new_hyps );
			Kuf_grad = m_kernels[ i ]->Kuf_grad( m_sparse_descriptors[ i ], m_training_structures, i, m_Kuf_kernels[ i ], new_hyps );

			m_Kuu_kernels[ i ] = Kuu_grad[ 0 ];
			m_Kuf_kernels[ i ] = Kuf_grad[ 0 ];
		}

		m_kernels[ i ]->set_hyperparameters( new_hyps );
		hyp_index += n_hyps;
	}

	stack_Kuu();

	m_hyperparameters = hyps;
	m_energy_noise    = hyps[ hyp_index     ];
	m_force_noise     = hyps[ hyp_index + 1 ];
	m_stress_noise    = hyps[ hyp_index + 2 ];

	m_noise_vector = LA_VecAdd(
			LA_VecScale( 1.0 / (m_energy_noise * m_energy_noise), m_e_noise_one ),
			LA_VecScale( 1.0 / (m_force_noise  * m_force_noise) , m_f_noise_one ),
			LA_VecScale( 1.0 / (m_stress_noise * m_stress_noise), m_s_noise_one ) );

	// Update remaining matrices.
	// This is now the responsibility of the caller!
	//update_matrices_QR( true /* silent */ );
}




void CXF_SparseGP::write_mapping_coefficients( std::string file_name, std::string contributor, int kernel_index ) {

	// Compute mapping coefficients.
	CPKLAMatrixD mapping_coeffs = m_kernels[ kernel_index ]->compute_mapping_coefficients( *this, kernel_index );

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
	m_kernels[ kernel_index ]->write_info( coeff_file );

	// Write descriptor information to file.
	int coeff_size = mapping_coeffs.GetRowVector( 0 ).GetDim();
	m_training_structures[ 0 ]->m_descriptor_calculators[ kernel_index ]->write_to_file( coeff_file, coeff_size );

	// Write beta vectors to file.
	coeff_file << std::scientific << std::setprecision( 16 );

	int count = 0;

	for (int i = 0; i < mapping_coeffs.GetRows(); i++) {

		CPKLAVectorD coeff_vals = mapping_coeffs.GetRowVector( i );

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




void CXF_SparseGP::write_varmap_coefficients( std::string file_name, std::string contributor, int kernel_index ) {

	// TODO: Merge this function with write_mapping_coeff,
	// add an option in the function above for mapping "mean" or "var"

	// Compute mapping coefficients.
	CPKLAMatrixD varmap_coeffs = m_kernels[ kernel_index ]->compute_varmap_coefficients( *this, kernel_index );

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

	// Record the hyps
	coeff_file << m_hyperparameters.size() << "\n";
	coeff_file << std::scientific << std::setprecision( 16 );
	for (int i = 0; i < (int)m_hyperparameters.size(); i++)
		coeff_file << m_hyperparameters[ i ] << " ";
	coeff_file << "\n" << m_kernels[ kernel_index ]->m_kernel_name << "\n";

	// Write descriptor information to file.
	int coeff_size = varmap_coeffs.GetRowVector( 0 ).GetDim();
	m_training_structures[ 0 ]->m_descriptor_calculators[ kernel_index ]->write_to_file( coeff_file, coeff_size );

	// Write beta vectors to file.
	coeff_file << std::scientific << std::setprecision( 16 );

	int count = 0;

	for (int i = 0; i < varmap_coeffs.GetRows(); i++) {

		CPKLAVectorD coeff_vals = varmap_coeffs.GetRowVector( i );

		// Start a new line for each beta.
		if (count != 0) {
			coeff_file << "\n";
			count = 0;
		}

		for (int j = 0; j < coeff_vals.GetDim(); j++) {

			double coeff_val = coeff_vals( j );

			// Pad with 2 spaces if positive, 1 if negative.
			if (coeff_val > 0)
				coeff_file << "  ";
			else
				coeff_file << " ";

			//coeff_file << coeff_vals[j];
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




void CXF_SparseGP::write_L_inverse( std::string file_name, std::string contributor ) {

	// Make beta file.
	std::ofstream coeff_file;
	coeff_file.open( file_name );

	// Record file name
	coeff_file << "L_inverse_block file ";

	// Record the date.
	time_t now = std::time( 0 );
	std::string t( ctime( &now ) );
	coeff_file << "DATE: ";
	coeff_file << t.substr( 0, t.length() - 1 ) << " ";

	// Record the contributor.
	coeff_file << "CONTRIBUTOR: ";
	coeff_file << contributor << "\n";

	// Write the kernel power
	// TODO: Support multiple kernels.
	m_kernels[ 0 ]->write_info( coeff_file );

	// Record the hyps
	coeff_file << m_hyperparameters.size() << "\n";
	coeff_file << std::scientific << std::setprecision( 16 );
	for (int i = 0; i < (int)m_hyperparameters.size(); i++)
		coeff_file << m_hyperparameters[ i ] << " ";
	coeff_file << "\n";

	int sparse_count = 0;

	for (int i = 0; i < m_n_kernels; i++) {

		//  sparse_descriptors[i].descriptors[s];
		m_training_structures[ 0 ]->m_descriptor_calculators[ i ]->write_to_file( coeff_file, m_n_kernels );

		coeff_file << std::scientific << std::setprecision( 16 );

		// write the lower triangular part of L_inv_block
		const int n_clusters = m_sparse_descriptors[ i ].m_n_clusters;
		CPKLAMatrixD L_inverse_block = m_L_inv.GetBlock( sparse_count, sparse_count, n_clusters, n_clusters );
		sparse_count += n_clusters;

		coeff_file << n_clusters << "\n";
		int count = 1;
		for (int j = 0; j < n_clusters; j++) {
			for (int k = 0; k <= j; k++) {
				coeff_file << L_inverse_block( j, k ) << " ";

				// Change line after writing 5 numbers
				if (count % 5 == 0) coeff_file << "\n";
				count++;
			}
		}
		if (count % 5 != 0) coeff_file << "\n";

	}

	coeff_file.close();
}




void CXF_SparseGP::write_sparse_descriptors( std::string file_name, std::string contributor ) {

	double empty_thresh = 1.0e-8;

	// Make beta file.
	std::ofstream coeff_file;
	coeff_file.open( file_name );

	// Record file name
	coeff_file << "sparse_descriptors file ";

	// Record the date.
	time_t now = std::time( 0 );
	std::string t( ctime( &now ) );
	coeff_file << "DATE: ";
	coeff_file << t.substr( 0, t.length() - 1 ) << " ";

	// Record the contributor.
	coeff_file << "CONTRIBUTOR: ";
	coeff_file << contributor << "\n";

	coeff_file << std::scientific << std::setprecision( 16 );

	// Record the number of kernels
	coeff_file << m_n_kernels << "\n";

	for (int i = 0; i < m_n_kernels; i++) {

		int n_types = m_sparse_descriptors[ i ].m_n_types;
		int n_clusters = m_sparse_descriptors[ i ].m_n_clusters;

		coeff_file << i << " " << n_clusters << " " << n_types << "\n";

		int count = 1;

		for (int s = 0; s < n_types; s++) {

			const int n_clusters_by_type = m_sparse_descriptors[ i ].m_n_clusters_by_type[ s ];
			const int n_descriptors = m_sparse_descriptors[ i ].m_n_descriptors;

			coeff_file << n_clusters_by_type << "\n";
			for (int j = 0; j < n_clusters_by_type; j++) {
				for (int k = 0; k < n_descriptors; k++) {
					if (m_sparse_descriptors[ i ].m_descriptor_norms[ s ]( j ) < empty_thresh) {
						coeff_file << 0.0 << " ";
					} else {
						if (m_kernels[ i ]->m_kernel_name.find( "NormalizedDotProduct" ) != std::string::npos)
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								coeff_file << (double)m_sparse_descriptors[ i ].m_descriptors[ s ]( j, k ) /
									m_sparse_descriptors[ i ].m_descriptor_norms[ s ]( j ) << " ";
							#else
								coeff_file << m_sparse_descriptors[ i ].m_descriptors[ s ]( j, k ) /
									m_sparse_descriptors[ i ].m_descriptor_norms[ s ]( j ) << " ";
							#endif
						else
							coeff_file << m_sparse_descriptors[ i ].m_descriptors[ s ]( j, k ) << " ";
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
 * The criterion is the complement (1 − ℓ_j) of the rank-p leverage score ℓ_j used
 * for column selection in CUR approximation; ranking is equivalent to selecting
 * the lowest-leverage atom environments.
 *
 * This version uses the block-diagonal shape of Kuu.
 *
 * @param max_n   Maximum number of sparse envs to discard.
 * @param cutoff  Only consider correlations with eigenvectors with eigenvalues lower than this cutoff.
 */
void CXF_SparseGP::CUR_Kuu_legacy( const int max_n, const double cutoff ) {

	PK_TIMER_START_2( XFLARE_CUR_K );

	m_removed_frames.clear();

	std::vector<int> n_discard( m_Kuu_kernels.size(), 0 );

	for (int ikernel = 0; ikernel < (int)m_Kuu_kernels.size(); ikernel++) {

		CPKLAVectorD eigvals = CPKLAVectorD::Zero( m_IN, m_Kuu_kernels[ ikernel ].GetRows() );
		CPKLAMatrixD eigvecs = CPKLAMatrixD::Zero( m_IN, m_Kuu_kernels[ ikernel ].GetRows(), m_Kuu_kernels[ ikernel ].GetCols() );

		for (int itp = 0; itp < (int)m_sparse_descriptors[ ikernel ].m_n_types; itp++) {

			const int type_size   = m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ itp ];
			const int type_offset = m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ itp ];

			// Skip this species if it has no environments!
			// This prevents Eigen from crashing on a 0x0 matrix in LA_SelfAdjointEigenSolver!
			if (type_size == 0)
				continue;

			CPKLAVectorD type_eigvals( m_IN );
			CPKLAMatrixD type_eigvecs( m_IN );

			const CPKLAMatrixD type_block = m_Kuu_kernels[ ikernel ].GetBlock( type_offset, type_offset, type_size, type_size );

			LA_SelfAdjointEigenSolver( type_block, type_eigvecs, type_eigvals );

			eigvecs.AssignBlock( type_eigvecs, type_size, type_size, 0, 0, type_offset, type_offset );
			eigvals.AssignSegment( type_eigvals, type_eigvals.GetDim(), 0, type_offset );
		}

		// Test with diagonalization of full Kuu
		// LA_SelfAdjointEigenSolver( Kuu_kernels[ ikernel ], eigvecs, eigvals );

		int low_count = 0;
		std::vector<double> scores( eigvecs.GetRows(), 0.0 );
		for (int i = 0; i < eigvals.GetDim(); i++) {
			if (eigvals( i ) < cutoff) {
				if ((eigvals( i ) < 0.0) && ( fabs( eigvals( i ) ) > 1.0e-8 )) {
					m_IN.pkiprintf_err( "\nCXF_SparseGP::CUR_Kuu_legacy(): Error: The Kuu kernel has negative eigenvalues, this should not happen and signals a bug!\n" );
					m_IN.pkiprintf_err( "Please report this issue to the developers.\n" );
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

			std::sort( sorted_scores.begin(), sorted_scores.end(), []( const std::pair<int, double> & a, const std::pair<int, double> & b ) {
				return a.second > b.second;
			} );

			for (int i = 0; i < n_discard[ ikernel ]; i++)
				id_discard.push_back( sorted_scores[ i ].first );

			std::sort( id_discard.begin(), id_discard.end() );

			remove_sparse_envs( id_discard, ikernel );

		} else {

			m_IN.pkiprintf( "CUR: no redundant environment to discarded!\n");
		}
	}

	// Drop any earlier frame that now contributes no sparse environment
	// in any kernel, the just-added last frame is never removed.
	// Their label columns are then sliced out of Kuf.
	std::vector<int> empty_frames;
	for (int istr = 0; istr < m_n_strucs - 1; istr++) {
		bool empty = true;
		for (int k = 0; k < m_n_kernels; k++) {
			if (!m_sparse_indices[ k ][ istr ].empty()) {
				empty = false;
				break;
			}
		}
		if (empty)
			empty_frames.push_back( istr );
	}
	if (!empty_frames.empty()) {
		// Print the original reference IDs before remove_reference_strucs shifts them
		m_IN.pkiprintf( "CUR: removed reference frame(s) contributing no sparse environment, at index:" );
		for (int i = 0; i < (int)empty_frames.size(); i++)
			m_IN.pkiprintf( "  %d", m_ref_frame_ids[ empty_frames[ i ] ] );
		m_IN.pkiprintf( "\n" );

		remove_reference_strucs( empty_frames );
	}

	stack_Kuu();

	PK_TIMER_STOP_2( XFLARE_CUR_K );
}




/**
 * @brief CUR sparsification: prunes the sparse set by the complement of ridge-leverage
 * scores, diag((M+εI)⁻¹), keeping the highest-leverage atom environments per atom type.
 * The actual CUR factors are never formed — only the selection step is used.
 *
 * This version uses the block-diagonal shape of Kuu (scores are computed per type-block).
 * In the sequential path the survivors are re-scored after each removal (sequential greedy
 * selection via rank-one downdates of the block inverse).
 *
 * @param prune_kernel  Per-kernel mask of the kernels to prune (size n_kernels), an empty
 *                      mask prunes every kernel.
 */
void CXF_SparseGP::CUR_Kuu( const std::vector<bool> & prune_kernel ) {

	PK_TIMER_START_2( XFLARE_CUR_K );

	// Reset removed_frames here
	m_removed_frames.clear();

	for (int ikernel = 0; ikernel < (int)m_Kuu_kernels.size(); ikernel++) {

		// Only prune the kernels whose own CUR buffer is full (an empty mask prunes every kernel)
		if (!prune_kernel.empty() && !prune_kernel[ ikernel ])
			continue;

		// Skip the factorization if no type is over its cap!
		const std::vector<int> caps = CUR_type_caps( ikernel );
		bool cap_exceeded = false;
		for (int t = 0; t < m_sparse_descriptors[ ikernel ].m_n_types; t++) {
			if (m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ t ] > caps[ t ]) {
				cap_exceeded = true;
				break;
			}
		}

		if (!cap_exceeded) {
			// This message is not really informative... Turn it off for now.
			//m_IN.pkiprintf( "CUR: upper limits of sparse atom environments are not reached for kernel %d\n", ikernel+1 );
			continue;
		}

		// TODO: Fall back to use dense Kuu when the kernel couples species (e.g. NDP ICM)
		if (m_kernels[ ikernel ]->couples_types())
			m_IN.pkiprintf( PK_COL_YELLOW, "CUR: kernel %d has non-zero cross-species Kuu blocks; they are not considered for the CUR scores.\n", ikernel+1 );

		// Env IDs to discard (for sequential scoring)
		std::vector<int> id_discard;

		// Redundancy scores per env (for one-shot scoring):
		// scores[j] = Σ_i 1/(λ_i + ε) [v_i v_iᵀ]_{jj} = Σ_i v_i(j)² / (λ_i + ε) = [ (Kuu + εI)⁻¹ ]_{jj},
		// where v_i is the i-th eigenvector, λ_i the corresponding eigenvalue, and v_i(j) denotes the j-th component of v_i.
		// Higher score -> more redundant.
		// Scores are computed block-by-block (Kuu is block-diagonal by type).
		std::vector<double> scores( m_CUR_seq_scores ? 0 : m_Kuu_kernels[ ikernel ].GetRows(), 0.0 );

		for (int itp = 0; itp < (int)m_sparse_descriptors[ ikernel ].m_n_types; itp++) {

			const int type_size   = m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ itp ];
			const int type_offset = m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ itp ];

			// Skip a type that is not over its cap: it loses no envs, so its scores are never used
			if (type_size <= caps[ itp ])
				continue;

			const CPKLAMatrixD type_block = m_Kuu_kernels[ ikernel ].GetBlock( type_offset, type_offset, type_size, type_size );

			// `eps` regularizes the near-zero directions, which is what the score is dominated by,
			// so it must scale with the block's largest eigenvalue (λ_max).
			// LA_MatMaxAbsRowSum gives an upper bound on λ_max.
			const double scale = LA_MatMaxAbsRowSum( type_block );
			const double eps   = (scale > 0.0) ? m_eps_floor * scale : 1.0;

			if (m_CUR_seq_scores) {

				// --- Sequential path: greedy selection with rank-one downdates ---
				// The survivors are re-scored after each removal, so groups of near-identical envs
				// lose exactly the right number of them (one-shot scoring cannot see that removing
				// one env from a group makes the remaining ones more unique/less redundant).
				const std::vector<int> block_ids = LA_DiagRegInvSeqDiscard( type_block, eps,
					std::vector<int>( type_size, 0 ), std::vector<int>( 1, caps[ itp ] ), m_tie_rel_tol );

				for (int i = 0; i < (int)block_ids.size(); i++)
					id_discard.push_back( type_offset + block_ids[ i ] );

			} else {

				// --- One-shot path: Cholesky diag-inverse ---
				// (Kuu_block + εI) = LLᵀ -> scores[j] = [ (Kuu_block + εI)⁻¹ ]_{jj} = Σ_k (L⁻¹)²_{kj} = ‖column j of L⁻¹‖²
				// A non-PSD block aborts inside PK_DiagInverseSPD.
				const CPKLAVectorD block_scores = LA_DiagRegInverse( type_block, eps );

				for (int j = 0; j < type_size; j++)
					scores[ type_offset + j ] = block_scores( j );
			}
		}

		// Prune this kernel's sparse set to the per-type caps (slices Kuu/Kuf, updates bookkeeping)
		if (m_CUR_seq_scores)
			remove_sparse_envs( id_discard, ikernel );
		else
			cap_sparse_envs( ikernel, scores, caps );
	}

	// Drop any earlier frame that now contributes no sparse environment
	// in any kernel, the just-added last frame is never removed.
	// Their label columns are then sliced out of Kuf.
	std::vector<int> empty_frames;
	for (int istr = 0; istr < m_n_strucs - 1; istr++) {
		bool empty = true;
		for (int k = 0; k < m_n_kernels; k++) {
			if (!m_sparse_indices[ k ][ istr ].empty()) {
				empty = false;
				break;
			}
		}
		if (empty)
			empty_frames.push_back( istr );
	}
	if (!empty_frames.empty()) {
		// Print the original reference IDs before remove_reference_strucs shifts them
		m_IN.pkiprintf( "CUR: removed reference frame(s) contributing no sparse environment, at index:" );
		for (int i = 0; i < (int)empty_frames.size(); i++)
			m_IN.pkiprintf( "  %d", m_ref_frame_ids[ empty_frames[ i ] ] );
		m_IN.pkiprintf( "\n" );

		remove_reference_strucs( empty_frames );
	}

	cap_reference_frames();

	stack_Kuu();

	PK_TIMER_STOP_2( XFLARE_CUR_K );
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
 *
 * @param prune_kernel  Per-kernel mask of the kernels to prune (size n_kernels), an empty
 *                      mask prunes every kernel.
 */
void CXF_SparseGP::CUR_KnK( const std::vector<bool> & prune_kernel ) {

	PK_TIMER_START_2( XFLARE_CUR_K );

	// Reset removed_frames here
	m_removed_frames.clear();

	for (int ikernel = 0; ikernel < (int)m_Kuf_kernels.size(); ikernel++) {

		// Only prune the kernels whose own CUR buffer is full (an empty mask prunes every kernel)
		if (!prune_kernel.empty() && !prune_kernel[ ikernel ])
			continue;

		// Skip a kernel with no sparse envs!
		if (m_Kuf_kernels[ ikernel ].GetRows() == 0)
			continue;

		// Skip the factorization if no type is over its cap!
		const std::vector<int> caps = CUR_type_caps( ikernel );
		bool cap_exceeded = false;
		for (int t = 0; t < m_sparse_descriptors[ ikernel ].m_n_types; t++) {
			if (m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ t ] > caps[ t ]) {
				cap_exceeded = true;
				break;
			}
		}

		if (!cap_exceeded) {
			// This message is not really informative... Turn it off for now.
			//m_IN.pkiprintf( "CUR: upper limits of sparse atom environments are not reached for kernel %d\n", ikernel+1 );
			continue;
		}

		// Noise-weighted Gram matrix of the Kuf rows for this kernel:
		// KnK = Kuf * diag(noise_vector) * Kfu  (n_sparse x n_sparse), from the KnK cache when it is kept
		CPKLAMatrixD KnK( m_IN );
		if (KnK_cache_usable()) {
			KnK_check_sizes();
			KnK = KnK_block( ikernel, ikernel );
		} else
			KnK = LA_MatDiagMatMul_NNT( m_Kuf_kernels[ ikernel ], m_noise_vector );

		// Redundancy scores = diag((KnK + εI)⁻¹), the diagonal of the regularized inverse.
		// `eps` is scaled by an upper bound on λ_max.
		// A non-PSD KnK aborts inside LA_DiagRegInverse.
		const double scale = LA_MatMaxAbsRowSum( KnK );
		if (scale <= 0.0)
			continue; // degenerate
		const double eps = m_eps_floor * scale;

		// --- Sequential path: greedy selection with rank-one downdates ---
		if (m_CUR_seq_scores) {

			// Map each env (cumulative ID) to its type
			std::vector<int> env_type( KnK.GetRows(), -1 );
			for (int t = 0; t < m_sparse_descriptors[ ikernel ].m_n_types; t++) {
				const int t_offset = m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ t ];
				const int t_size   = m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ t ];
				for (int e = t_offset; e < t_offset + t_size; e++)
					env_type[ e ] = t;
			}

			const std::vector<int> id_discard = LA_DiagRegInvSeqDiscard( KnK, eps, env_type, caps, m_tie_rel_tol );

			// Slice the discarded envs out of Kuu/Kuf and update the bookkeeping
			remove_sparse_envs( id_discard, ikernel );
			continue;
		}

		// --- One-shot path: Cholesky diag-inverse ---
		const CPKLAVectorD diag_inv = LA_DiagRegInverse( KnK, eps );
		std::vector<double> scores( diag_inv.GetDim() );
		for (int i = 0; i < diag_inv.GetDim(); i++)
			scores[ i ] = diag_inv( i );

		// Prune this kernel's sparse set to the per-type caps (slices Kuu/Kuf, updates bookkeeping)
		cap_sparse_envs( ikernel, scores, caps );
	}

	// Drop any earlier frame that now contributes no sparse environment in any kernel
	std::vector<int> empty_frames;
	for (int istr = 0; istr < m_n_strucs - 1; istr++) {
		bool empty = true;
		for (int k = 0; k < m_n_kernels; k++) {
			if (!m_sparse_indices[ k ][ istr ].empty()) {
				empty = false;
				break;
			}
		}
		if (empty)
			empty_frames.push_back( istr );
	}
	if (!empty_frames.empty()) {
		m_IN.pkiprintf( "CUR: removed reference frame(s) contributing no sparse environment, at index:" );
		for (int i = 0; i < (int)empty_frames.size(); i++)
			m_IN.pkiprintf( "  %d", m_ref_frame_ids[ empty_frames[ i ] ] );
		m_IN.pkiprintf( "\n" );

		remove_reference_strucs( empty_frames );
	}

	cap_reference_frames();

	stack_Kuu();

	PK_TIMER_STOP_2( XFLARE_CUR_K );
}




/**
 * @brief CUR variant that prunes the sparse set using the additive combination of Kuu and KnK,
 * (optionally via a trace-normalized additive combination).
 *
 * Kuu is the prior-precision term (pairwise descriptor similarity among the sparse
 * atom environments alone); KnK is the data-precision term. Their sum Kuu + KnK is
 * the sparse-GP posterior precision (inverse covariance of the posterior over
 * the model parameters).
 *
 * Alternatively, each term can be first scaled to unit trace and then added:
 *     M = Kuu / tr(Kuu) + KnK / tr(KnK).
 * M is a symmetric PSD matrix; a single Cholesky per kernel gives the per-env redundancy
 * scores diag((M+εI)⁻¹). Envs redundant under the prior (Kuu) and unconstrained by the data
 * (KnK) score highest and are dropped first when a type is over its cap.
 *
 * @param prune_kernel  Per-kernel mask of the kernels to prune (size n_kernels), an empty
 *                      mask prunes every kernel.
 */
void CXF_SparseGP::CUR_Kuu_KnK( const std::vector<bool> & prune_kernel ) {

	PK_TIMER_START_2( XFLARE_CUR_K );

	// Reset removed_frames here
	m_removed_frames.clear();

	for (int ikernel = 0; ikernel < (int)m_Kuf_kernels.size(); ikernel++) {

		// Only prune the kernels whose own CUR buffer is full (an empty mask prunes every kernel)
		if (!prune_kernel.empty() && !prune_kernel[ ikernel ])
			continue;

		// Skip a kernel with no sparse envs!
		if (m_Kuf_kernels[ ikernel ].GetRows() == 0)
			continue;

		// Skip the factorization if no type is over its cap!
		const std::vector<int> caps = CUR_type_caps( ikernel );
		bool cap_exceeded = false;
		for (int t = 0; t < m_sparse_descriptors[ ikernel ].m_n_types; t++) {
			if (m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ t ] > caps[ t ]) {
				cap_exceeded = true;
				break;
			}
		}

		if (!cap_exceeded) {
			// This message is not really informative... Turn it off for now.
			//m_IN.pkiprintf( "CUR: upper limits of sparse atom environments are not reached for kernel %d\n", ikernel+1 );
			continue;
		}

		CPKLAMatrixD KnK( m_IN );
		if (KnK_cache_usable()) {
			KnK_check_sizes();
			KnK = KnK_block( ikernel, ikernel );
		} else
			KnK = LA_MatDiagMatMul_NNT( m_Kuf_kernels[ ikernel ], m_noise_vector );

		const CPKLAMatrixD   M = LA_MatAdd( m_Kuu_kernels[ ikernel ], KnK ); // M = Kuu + KnK

		// Trace-normalized additive combination of Kuu and KnK: M = Kuu / tr(Kuu) + KnK / tr(KnK)
		// const double tr_Kuu = Kuu_kernels[ ikernel ].Trace();
		// const double tr_KnK = KnK.Trace();
		// const double sc_Kuu = (tr_Kuu > 0.0) ? 1.0 / tr_Kuu : 0.0;
		// const double sc_KnK = (tr_KnK > 0.0) ? 1.0 / tr_KnK : 0.0;
		// const CPKLAMatrixD  M = LA_MatAdd( LA_MatScale( sc_Kuu, Kuu_kernels[ ikernel ] ),
		//                                  LA_MatScale( sc_KnK, KnK ) );

		// Redundancy scores = diag((M + εI)⁻¹), the diagonal of the regularized inverse.
		// `eps` is scaled by an upper bound on λ_max.
		// A non-PSD M aborts inside LA_DiagRegInverse.
		const double scale = LA_MatMaxAbsRowSum( M );
		if (scale <= 0.0)
			continue;
		const double eps = m_eps_floor * scale;

		// --- Sequential path: greedy selection with rank-one downdates ---
		if (m_CUR_seq_scores) {

			// Map each env (cumulative ID) to its type
			std::vector<int> env_type( M.GetRows(), -1 );
			for (int t = 0; t < m_sparse_descriptors[ ikernel ].m_n_types; t++) {
				const int t_offset = m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ t ];
				const int t_size   = m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ t ];
				for (int e = t_offset; e < t_offset + t_size; e++)
					env_type[ e ] = t;
			}

			const std::vector<int> id_discard = LA_DiagRegInvSeqDiscard( M, eps, env_type, caps, m_tie_rel_tol );

			// Slice the discarded envs out of Kuu/Kuf and update the bookkeeping
			remove_sparse_envs( id_discard, ikernel );
			continue;
		}

		// --- One-shot path: Cholesky diag-inverse ---
		const CPKLAVectorD diag_inv = LA_DiagRegInverse( M, eps );
		std::vector<double> scores( diag_inv.GetDim() );
		for (int i = 0; i < diag_inv.GetDim(); i++)
			scores[ i ] = diag_inv( i );

		// Prune this kernel's sparse set to the per-type caps (slices Kuu/Kuf, updates bookkeeping)
		cap_sparse_envs( ikernel, scores, caps );
	}

	// Drop any earlier frame that now contributes no sparse environment in any kernel
	std::vector<int> empty_frames;
	for (int istr = 0; istr < m_n_strucs - 1; istr++) {
		bool empty = true;
		for (int k = 0; k < m_n_kernels; k++) {
			if (!m_sparse_indices[ k ][ istr ].empty()) {
				empty = false;
				break;
			}
		}
		if (empty)
			empty_frames.push_back( istr );
	}
	if (!empty_frames.empty()) {
		m_IN.pkiprintf( "CUR: removed reference frame(s) contributing no sparse environment, at index:" );
		for (int i = 0; i < (int)empty_frames.size(); i++)
			m_IN.pkiprintf( "  %d", m_ref_frame_ids[ empty_frames[ i ] ] );
		m_IN.pkiprintf( "\n" );

		remove_reference_strucs( empty_frames );
	}

	cap_reference_frames();

	stack_Kuu();

	PK_TIMER_STOP_2( XFLARE_CUR_K );
}




/**
 * @brief Dispatch CUR sparsification to the selected method.
 *
 * `CUR_method` selects the scoring matrix used to rank redundancy of sparse atom environments.
 *
 * @param prune_kernel  Per-kernel mask of the kernels to prune, as returned by
 *                      CUR_full_buffer() (size n_kernels). An empty mask prunes every kernel.
 */
void CXF_SparseGP::run_CUR( const std::vector<bool> & prune_kernel ) {

	if (!prune_kernel.empty() && ((int)prune_kernel.size() != m_n_kernels)) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::run_CUR(): Error: The prune mask holds %d entries, but the model has %d kernel(s).\n\n",
			(int)prune_kernel.size(), m_n_kernels );
		PKABORT;
	}

	if (m_CUR_method == XFLARE_CUR_KUU_KNK)
		CUR_Kuu_KnK( prune_kernel );
	else if (m_CUR_method == XFLARE_CUR_KNK)
		CUR_KnK( prune_kernel );
	else if (m_CUR_method == XFLARE_CUR_KUU)
		CUR_Kuu( prune_kernel );
	else if (m_CUR_method == XFLARE_CUR_NONE) {
		// No CUR
	} else {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::run_CUR(): Error: Unknown CUR method %d.\n\n", m_CUR_method );
		PKABORT;
	}
}




/**
 * @brief Per-kernel CUR buffer state: which kernels have collected enough new sparse
 * atom environments to be pruned.
 *
 * A kernel is pruned once its own buffer, i.e. the number of sparse envs added to it
 * since its last prune, reaches its own CUR_buffer_threshold.
 *
 * @return  Per-kernel mask (size n_kernels), an all-false mask means no kernel buffer is full.
 */
std::vector<bool> CXF_SparseGP::CUR_full_buffer() const {

	std::vector<bool> full( m_n_kernels, false );
	std::vector<int>  full_ids;

	if ((int)m_CUR_buffer_threshold.size() != m_n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::CUR_full_buffer(): Error: CUR_buffer_threshold has " PK_PF_ST " entries, but there are %d kernels.\n\n",
			m_CUR_buffer_threshold.size(), m_n_kernels );
		PKABORT;
	}

	for (int i = 0; (i < m_n_kernels) && (i < (int)m_CUR_buffer.size()); i++) {
		const int count = std::accumulate( m_CUR_buffer[ i ].begin(), m_CUR_buffer[ i ].end(), 0 );
		full[ i ] = (count >= m_CUR_buffer_threshold[ i ]);
		if (full[ i ])
			full_ids.push_back( i );
	}

	// These messages are not really helpful... Disable them for now.
	// The results of successful CUR will still be shown.

	//if (full_ids.empty()) {
	//	m_IN.pkiprintf( "CUR: buffer limit not reached, skipping sparsification.\n" );
	//} else {
	//	m_IN.pkiprintf( "CUR: buffer is full for kernel(s)" );
	//	for (int i = 0; i < (int)full_ids.size(); i++)
	//		m_IN.pkiprintf( "  %d", full_ids[ i ]+1 );
	//	m_IN.pkiprintf( ", running sparsification...\n" );
	//}

	return full;
}




/**
 * @brief Whether the reference frames are due for a pass of cap_reference_frames(): once frame_buffer
 * frames are above frame_cap (the frame counterpart of CUR_full_buffer()).
 */
bool CXF_SparseGP::frame_buffer_full() const {

	return (m_frame_cap > 0) && (m_n_strucs - m_frame_cap >= m_frame_buffer);
}




/**
 * @brief Frame cap: removes reference frames, with their sparse envs in every kernel and their label
 * columns, until frame_cap are left. Runs once frame_buffer_full().
 *
 * The newest frame stays, and so does a frame that holds the last sparse env of a type in a kernel.
 * The others are removed in the order of frame_cap_method:
 *   - scaled_local: greedy by the lowest sum over the frame's envs of ( c * rho )^(1/root), with rho the
 *     env's normalized uncertainty once the whole frame is gone and c the per-atom scale factor of the
 *     kernel's scaled_local selector (1 without one), rescored after every removal (LA_SeqDiscardGroups);
 *   - fewest_envs: the fewest sparse envs over all kernels.
 * Ties (with a tolerance) go to the oldest frame. The removed envs are subtracted from the CUR
 * buffers (down to 0), so they keep the net growth of the sparse set since the last CUR prune.
 */
void CXF_SparseGP::cap_reference_frames() {

	if (!frame_buffer_full())
		return;

	PK_TIMER_START_2( XFLARE_cap_frames );

	const int n_remove = m_n_strucs - m_frame_cap;

	// One block per kernel and type with sparse envs: the frame and the atom of each env, in the order of Kuu.
	// Walking sparse_indices in frame order, and within a frame in insertion order, gives that order (see remove_sparse_envs())
	std::vector<int> block_kernel, block_offset;
	std::vector<std::vector<int> > group, block_atoms;

	for (int ikernel = 0; ikernel < m_n_kernels; ikernel++) {

		std::vector<std::vector<std::pair<int, int> > > type_map( m_sparse_descriptors[ ikernel ].m_n_types );

		for (int istr = 0; istr < (int)m_sparse_indices[ ikernel ].size(); istr++)
			for (int ienv = 0; ienv < (int)m_sparse_indices[ ikernel ][ istr ].size(); ienv++) {
				const int atom = m_sparse_indices[ ikernel ][ istr ][ ienv ];
				type_map[ m_training_structures[ istr ]->m_species[ atom ] ].push_back( std::make_pair( istr, atom ) );
			}

		for (int itp = 0; itp < m_sparse_descriptors[ ikernel ].m_n_types; itp++) {

			const int type_size = m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ itp ];

			if ((int)type_map[ itp ].size() != type_size) {
				m_IN.pkiprintf_err( "\nCXF_SparseGP::cap_reference_frames(): Error: Kernel %d holds %d env(s) of type %d in sparse_indices, but %d in sparse_descriptors, they are out of sync!\n\n",
					ikernel+1, (int)type_map[ itp ].size(), itp+1, type_size );
				PKABORT;
			}

			if (type_size == 0)
				continue;

			std::vector<int> frames_t( type_size ), atoms_t( type_size );
			for (int t = 0; t < type_size; t++) {
				frames_t[ t ] = type_map[ itp ][ t ].first;
				atoms_t[ t ]  = type_map[ itp ][ t ].second;
			}

			block_kernel.push_back( ikernel );
			block_offset.push_back( m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ itp ] );
			group.push_back( frames_t );
			block_atoms.push_back( atoms_t );
		}
	}

	const int n_blocks = (int)group.size();

	// Every frame but the newest is a candidate
	std::vector<char> removable( m_n_strucs, 1 );
	removable[ m_n_strucs - 1 ] = 0;

	std::vector<int> frames;

	if (m_frame_cap_method == XFLARE_FRAME_CAP_SCALED_LOCAL) {

		// The type blocks are read in place from Kuu
		std::vector<const CPKLAMatrixD*> mats;
		std::vector<double> shifts;
		std::vector<std::vector<double> > weight( n_blocks );

		for (int b = 0; b < n_blocks; b++) {

			const int ikernel = block_kernel[ b ];
			const int size = (int)group[ b ].size();

			mats.push_back( &m_Kuu_kernels[ ikernel ] );

			// The CUR regularizer, as in CUR_Kuu()
			const double scale = LA_MatMaxAbsRowSum( m_Kuu_kernels[ ikernel ], block_offset[ b ], size );
			shifts.push_back( (scale > 0.0) ? m_eps_floor * scale : 1.0 );

			// No scale factors (no scaled_local selector, or no past reference frame yet): c = 1
			weight[ b ].assign( size, 1.0 );
			if ((ikernel < (int)m_frame_cap_scale.size()) && !m_frame_cap_scale[ ikernel ].empty()) {
				for (int t = 0; t < size; t++) {
					const int atom = block_atoms[ b ][ t ];
					if (atom >= (int)m_frame_cap_scale[ ikernel ].size()) {
						m_IN.pkiprintf_err( "\nCXF_SparseGP::cap_reference_frames(): Error: Atom %d of kernel %d has no scale factor (" PK_PF_ST " given).\n\n",
							atom, ikernel+1, m_frame_cap_scale[ ikernel ].size() );
						PKABORT;
					}
					weight[ b ][ t ] = m_frame_cap_scale[ ikernel ][ atom ];
				}
			}
		}

		frames = LA_SeqDiscardGroups( mats, block_offset, shifts, group, weight, removable, n_remove, m_frame_cap_root, m_frame_tie_rel_tol );

	} else if (m_frame_cap_method == XFLARE_FRAME_CAP_FEWEST_ENVS) {

		// Envs per frame and block, envs left per block, envs per frame
		std::vector<std::vector<int> > count( m_n_strucs, std::vector<int>( n_blocks, 0 ) );
		std::vector<int> n_left( n_blocks, 0 );
		std::vector<int> n_envs( m_n_strucs, 0 );

		for (int b = 0; b < n_blocks; b++) {
			for (int t = 0; t < (int)group[ b ].size(); t++) {
				count[ group[ b ][ t ] ][ b ]++;
				n_envs[ group[ b ][ t ] ]++;
			}
			n_left[ b ] = (int)group[ b ].size();
		}

		while ((int)frames.size() < n_remove) {

			// The fewest envs among the frames that do not hold the last env of a block, the oldest on ties
			int best = -1;
			for (int istr = 0; istr < m_n_strucs; istr++) {
				if (!removable[ istr ])
					continue;
				bool last = false;
				for (int b = 0; b < n_blocks; b++)
					if ((count[ istr ][ b ] > 0) && (count[ istr ][ b ] == n_left[ b ]))
						last = true;
				if (last)
					continue;
				if ((best < 0) || (n_envs[ istr ] < n_envs[ best ]))
					best = istr;
			}
			if (best < 0)
				break;

			removable[ best ] = 0;
			frames.push_back( best );
			for (int b = 0; b < n_blocks; b++)
				n_left[ b ] -= count[ best ][ b ];
		}

		std::sort( frames.begin(), frames.end() );

	} else {

		m_IN.pkiprintf_err( "\nCXF_SparseGP::cap_reference_frames(): Error: Unknown frame cap method %d.\n\n", m_frame_cap_method );
		PKABORT;
	}

	if ((int)frames.size() < n_remove)
		m_IN.pkiprintf( "Frame Cap: %d frame(s) over the cap are kept, each holds the last environment of a type\n",
			n_remove - (int)frames.size() );

	if (frames.empty()) {
		PK_TIMER_STOP_2( XFLARE_cap_frames );
		return;
	}

	// Print the original reference IDs before remove_reference_strucs shifts them
	m_IN.pkiprintf( "Frame Cap: removed %d reference frame(s), at index:", (int)frames.size() );
	for (int i = 0; i < (int)frames.size(); i++)
		m_IN.pkiprintf( "  %d", m_ref_frame_ids[ frames[ i ] ] );
	m_IN.pkiprintf( "\n" );

	// First their envs, one slice per kernel (ascending, as the blocks are in the order of Kuu), then the frames, empty by then
	std::vector<char> drop( m_n_strucs, 0 );
	for (int i = 0; i < (int)frames.size(); i++)
		drop[ frames[ i ] ] = 1;

	std::vector<std::vector<int> > id_discard( m_n_kernels );
	for (int b = 0; b < n_blocks; b++)
		for (int t = 0; t < (int)group[ b ].size(); t++)
			if (drop[ group[ b ][ t ] ])
				id_discard[ block_kernel[ b ] ].push_back( block_offset[ b ] + t );

	for (int ikernel = 0; ikernel < m_n_kernels; ikernel++)
		remove_sparse_envs( id_discard[ ikernel ], ikernel, "Frame Cap", false );

	remove_reference_strucs( frames );

	PK_TIMER_STOP_2( XFLARE_cap_frames );
}




/**
 * @brief Per-type sparse-env caps for one kernel.
 *
 * Uses the kernel's own avg_env_per_type and min_env_per_type.
 * With avg_env_per_type == 0 every type is capped at min_env_per_type. Otherwise the
 * cap is mean-anchored by the system composition (sqrt, floored):
 *     p_t    = N_t / sum_u N_u,
 *     s_avg  = sum_t p_t * sqrt(N_t),
 *     cap[t] = max( min_env_per_type, round( avg_env_per_type * sqrt(N_t) / s_avg ) ),
 * with N_t = counts_per_type[t]. An average-abundance type keeps ~avg_env_per_type;
 * more/less abundant types keep proportionally more/less. The anchor s_avg is the mean
 * of sqrt(N_t) weighted by abundance.
 *
 * Falls back to a uniform cap[t] = avg_env_per_type when the counts_per_type size does
 * not match the descriptor's type count, or when the composition holds no atoms.
 *
 * @param ikernel  Kernel ID.
 * @return         Per-type caps, size sparse_descriptors[ikernel].n_types.
 */
std::vector<int> CXF_SparseGP::CUR_type_caps( const int ikernel ) {

	if (((int)m_avg_env_per_type.size() != m_n_kernels) || ((int)m_min_env_per_type.size() != m_n_kernels)) {
		m_IN.pkiprintf_err( "\nCXF_SparseGP::CUR_type_caps(): Error: avg_env_per_type has " PK_PF_ST " and min_env_per_type " PK_PF_ST " entries, but there are %d kernels.\n\n",
			m_avg_env_per_type.size(), m_min_env_per_type.size(), m_n_kernels );
		PKABORT;
	}

	const int avg_env = m_avg_env_per_type[ ikernel ];
	const int min_env = m_min_env_per_type[ ikernel ];

	const int n_types = m_sparse_descriptors.empty() ? (int)m_counts_per_type.size()
		: m_sparse_descriptors[ ikernel ].m_n_types;

	// avg_env_per_type == 0: cap at the floor for every type
	if (avg_env == 0)
		return std::vector<int>( n_types, min_env );

	std::vector<int> cap( n_types, avg_env );

	if ((int)m_counts_per_type.size() == n_types) {

		// Total atom count of the system
		double n_sum = 0.0;
		for (int t = 0; t < n_types; t++)
			n_sum += (double)std::max( m_counts_per_type[ t ], 0 );

		if (n_sum > 0.0) {

			// Abundance-weighted mean of sqrt(N_t)
			double s_avg = 0.0;
			for (int t = 0; t < n_types; t++) {
				const double n_t = (double)std::max( m_counts_per_type[ t ], 0 );
				s_avg += (n_t / n_sum) * sqrt( n_t );
			}

			if (s_avg > 0.0) {
				for (int t = 0; t < n_types; t++) {
					const double c = avg_env * sqrt( (double)std::max( m_counts_per_type[ t ], 0 ) ) / s_avg;
					cap[ t ] = std::max( min_env, (int)lround( c ) );
				}
			}
		}
	}

	return cap;
}




/**
 * @brief Prune one kernel's sparse set down to the per-type caps.
 *
 * For each atom type over its cap, selects the highest-scoring atom environments of that
 * type until the cap[t] is reached, then passes their IDs to remove_sparse_envs,
 * which removes them from Kuu/Kuf, updates the bookkeeping, and resets the CUR buffer.
 *
 * Envs whose scores agree to within `tie_rel_tol` (relative) are treated as one tie group
 * and ranked oldest-first, retaining the most recently added env (which is the most likely
 * to resemble the configurations the simulation explores next). The preference is confined
 * to the tie group, so recency can only override score differences up to `tie_rel_tol`.
 *
 * @param ikernel  Kernel ID.
 * @param scores   Per-env graded redundancy scores (higher = more removable; cumulative env ID).
 * @param caps     Per-type caps from CUR_type_caps (size n_types).
 */
void CXF_SparseGP::cap_sparse_envs( const int ikernel, const std::vector<double> & scores,
	const std::vector<int> & caps ) {

	const int n_env   = (int)scores.size(); // number of sparse envs for this kernel
	const int n_types = m_sparse_descriptors[ ikernel ].m_n_types;

	if (n_env == 0 || n_types == 0)
		return;

	// Rank all envs by graded score, descending (highest = most redundant / removable).
	// Duplicate envs should have degenerate scores, so ties are broken by ascending env ID
	// to keep the discarded set reproducible.
	std::vector<std::pair<int, double> > sorted_scores; // pairs (env_id, score)
	sorted_scores.reserve( n_env );
	for (int e = 0; e < n_env; e++)
		sorted_scores.push_back( { e, scores[ e ] } );

	std::sort( sorted_scores.begin(), sorted_scores.end(), []( const std::pair<int, double> & a, const std::pair<int, double> & b ) {
		if (a.second != b.second)
			return a.second > b.second;
		return a.first < b.first;
	} );

	// Group ties: a group runs while a score stays within tie_rel_tol of the group leader.
	// Within a group, ascending env ID puts the older envs first in the discard order,
	// extending the exact-tie rule above to scores that differ only by tie_rel_tol.
	std::size_t lead = 0;
	for (std::size_t i = 1; i <= sorted_scores.size(); i++) {
		const bool in_group = (i < sorted_scores.size()) &&
			(sorted_scores[ lead ].second - sorted_scores[ i ].second <= m_tie_rel_tol * sorted_scores[ lead ].second);
		if (!in_group) {
			if (i - lead > 1)
				std::sort( sorted_scores.begin() + lead, sorted_scores.begin() + i,
					[]( const std::pair<int, double> & a, const std::pair<int, double> & b ) {
						return a.first < b.first;
					} );
			lead = i;
		}
	}

	// Map each env (cumulative ID) to its type
	std::vector<int> env_type( n_env, -1 );
	for (int t = 0; t < n_types; t++) {
		const int t_offset = m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ t ];
		const int t_size = m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ t ];
		for (int e = t_offset; e < t_offset + t_size; e++)
			env_type[ e ] = t;
	}

	// Current per-type populations; walk the ranking (highest score first) and drop over-cap envs
	std::vector<int> survivors( n_types, 0 );
	for (int e = 0; e < n_env; e++) {
		if (env_type[ e ] < 0) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::cap_sparse_envs(): Error: Environment %d was not assigned a type, this signals a bug!\n\n", e );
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

	// Collect the discarded IDs in ascending order (as `remove_sparse_envs` expects)
	std::vector<int> id_discard;
	for (int e = 0; e < n_env; e++)
		if (discard[ e ])
			id_discard.push_back( e );

	// Slice the discarded envs out of Kuu/Kuf and update the bookkeeping
	remove_sparse_envs( id_discard, ikernel );
}



/**
 * @brief Remove the given sparse envs from one kernel: slice them out of Kuu/Kuf, kick them
 * out of all relevant data structures in SparseGP, and reset (or reduce) the CUR buffer for this kernel.
 *
 * Given a sorted list of cumulative Kuu column IDs to discard, slices those rows/columns out
 * of Kuu_kernels/Kuf_kernels, then kicks the envs out of every per-kernel bookkeeping
 * structure.
 *
 * @param id_discard    Identity of to-be-discarded sparse envs (cumulative i.e., column ID of Kuu), ascending.
 * @param ikernel       Kernel ID.
 * @param label         Prefix of the log line, e.g. "CUR" or "Frame Cap".
 * @param reset_buffer  Reset the CUR buffer of this kernel (a CUR prune); otherwise the removed envs are
 *                      subtracted from it per type, down to 0 (the frame cap: the buffer keeps the net growth).
 *
 * @details The bookkeeping envs are to be removed in reverse order, to prevent the IDs
 * from shifting as we progressively remove them. (Since the envs are located and marked
 * through the per-type location map and dropped afterwards, nothing shifts anymore and
 * the reverse order is no longer required.)
 */
void CXF_SparseGP::remove_sparse_envs( const std::vector<int> & id_discard, const int ikernel, const char *label, const bool reset_buffer ) {

	if (id_discard.empty())
		return;

	// The IDs have to be strictly ascending and in range
	const int n_cols = m_Kuu_kernels[ ikernel ].GetCols();
	for (int i = 0; i < (int)id_discard.size(); i++) {
		if ((id_discard[ i ] < 0) || (id_discard[ i ] >= n_cols)) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::remove_sparse_envs(): Error: Discard ID %d of kernel %d is out of range (0 .. %d).\n\n",
				id_discard[ i ], ikernel+1, n_cols - 1 );
			PKABORT;
		}
		if ((i > 0) && (id_discard[ i ] <= id_discard[ i - 1 ])) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::remove_sparse_envs(): Error: Discard IDs of kernel %d are not strictly ascending (%d after %d).\n\n",
				ikernel+1, id_discard[ i ], id_discard[ i - 1 ] );
			PKABORT;
		}
	}

	// Complementary keep-list for slicing Kuu and Kuf
	int idx = 0;
	int lastval = 0;
	std::vector<int> id_keep( m_Kuu_kernels[ ikernel ].GetCols() - (int)id_discard.size() );
	for (int icol = 0; icol < m_Kuu_kernels[ ikernel ].GetCols(); icol++) {
		if ((idx < (int)id_discard.size()) && (icol == id_discard[ idx ])) {
			idx++;
			continue;
		}
		id_keep[ lastval ] = icol;
		lastval++;
	}

	// Slice Kuu and Kuf
	m_Kuu_kernels[ ikernel ] = LA_MatKeepRowsCols( m_Kuu_kernels[ ikernel ], id_keep, id_keep );
	m_Kuf_kernels[ ikernel ] = LA_MatKeepRows(     m_Kuf_kernels[ ikernel ], id_keep );

	// Steps that need the old counts, do first
	// std::vector<int> id_species( id_discard.size(), -1 ); // NOTE: To be filled in _reverse_ order!
	std::vector<int> n_removed_by_type( m_sparse_descriptors[ ikernel ].m_n_types, 0 );

	int species = (int)m_sparse_descriptors[ ikernel ].m_cumulative_type_count.size() - 1;

	for (int id = (int)id_discard.size() - 1; id >= 0; id--) {
		while (id_discard[ id ] < m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ species ])
			species--;
		n_removed_by_type[ species ]++;
	}

	std::vector<std::vector<int> > id_discard_by_type( m_sparse_descriptors[ ikernel ].m_n_types );
	for (int i = 0; i < (int)n_removed_by_type.size(); i++) {
		const int n_removed = std::accumulate( n_removed_by_type.begin(), n_removed_by_type.begin() + i, 0 );
		for (int j = n_removed; j < n_removed + n_removed_by_type[ i ]; j++)
			id_discard_by_type[ i ].push_back( id_discard[ j ] );
	}

	std::vector<std::vector<int> > id_keep_by_type( m_sparse_descriptors[ ikernel ].m_n_types );
	for (int itp = 0; itp < m_sparse_descriptors[ ikernel ].m_n_types; itp++) {
		int i_discard         = 0;
		const int cumul_count = m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ itp ];
		for (int ival = cumul_count; ival < cumul_count + m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ itp ]; ival++) {
			if (id_discard_by_type[ itp ].size() > 0) {
				if ((i_discard < (int)id_discard_by_type[ itp ].size()) && ( ival == id_discard_by_type[ itp ][ i_discard ] )) {
					i_discard++;
					continue;
				}
			}
			id_keep_by_type[ itp ].push_back( ival - m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ itp ] );
		}
	}

	// for (int i = 0; i < (int)id_discard_by_type.size(); i++) {
	// 	m_IN.pkiprintf( "Discard type %d", i );
	// 	for (int j = 0; j < (int)id_discard_by_type[ i ].size(); j++)
	// 		m_IN.pkiprintf( " %d", id_discard_by_type[ i ][ j ] );
	// 	m_IN.pkiprintf( "\n" );
	// }

	// Decrement count in sparse_descriptors[ikernel].n_clusters_by_type[ispecies count]
	for (int i = 0; i < (int)m_sparse_descriptors[ ikernel ].m_n_clusters_by_type.size(); i++)
		m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ i ] -= n_removed_by_type[ i ];

	//m_IN.pkiprintf( "CUR: new cluster counts for kernel %d: ", ikernel+1 );
	m_IN.pkiprintf( "%s: discarded atom environments for kernel %d: ", label, ikernel+1 );

	const bool named = ((int)m_type_names.size() == m_sparse_descriptors[ ikernel ].m_n_types);
	bool tb = false;
	for (int i = 0; i < (int)m_sparse_descriptors[ ikernel ].m_n_clusters_by_type.size(); i++) {
		if (n_removed_by_type[ i ] != 0) {
			if (tb)
				m_IN.pkiprintf( ", " );
			if (named)
				m_IN.pkiprintf( "%s %d", m_type_names[ i ].c_str(), n_removed_by_type[ i ] );
			else
				m_IN.pkiprintf( "type %d: %d", i+1, n_removed_by_type[ i ] );
			//m_IN.pkiprintf( "  %d", sparse_descriptors[ ikernel ].n_clusters_by_type[ i ] );
			tb = true;
		}
	}
	//m_IN.pkiprintf( "  ,  Kuu: %d x %d", Kuu_kernels[ ikernel ].GetRows(), Kuu_kernels[ ikernel ].GetCols() );
	m_IN.pkiprintf( "\n" );

	for (int itp = 0; itp < m_sparse_descriptors[ ikernel ].m_n_types; itp++) {

		// Delete rows in sparse_descriptors[ikernel].descriptors[ispecies]
		m_sparse_descriptors[ ikernel ].m_descriptors[ itp ] =
			LA_MatKeepRows( m_sparse_descriptors[ ikernel ].m_descriptors[ itp ], id_keep_by_type[ itp ] );

		// Kick out entries in sparse_descriptors[ikernel].descriptor_norms[ispecies][entry]
		m_sparse_descriptors[ ikernel ].m_descriptor_norms[ itp ] =
			LA_VecKeepVals( m_sparse_descriptors[ ikernel ].m_descriptor_norms[ itp ], id_keep_by_type[ itp ] );

		// Kick out entries in sparse_descriptors[ikernel].cutoff_values[ispecies][entry]
		const CPKLAVectorD tempV2 =
			LA_VecKeepVals( m_sparse_descriptors[ ikernel ].m_cutoff_values[ itp ], id_keep_by_type[ itp ] );

		m_sparse_descriptors[ ikernel ].m_cutoff_values[ itp ] = tempV2;
	}

	// Superseded by the per-type location map below, which the same single pass produces
	/*
	// Build cumulative type count from sparse_indices
	// NOTE: This holds the cumulative count up to and _including_ the current structure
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

		// m_IN.pkiprintf( "frame %d cum counts:", istr );
		// for (int i = 0; i < counts.size(); i++)
		// 	m_IN.pkiprintf( " %d", counts[ i ] );
		// m_IN.pkiprintf( "\n" );
	}
	*/

	// Per-type map from a type-local sparse index to (frame, position in that frame's list).
	// Walking sparse_indices in frame order, and within a frame in insertion order, reproduces
	// exactly the order in which add_clusters*() appended the clusters into sparse_descriptors,
	// so type_map[ itp ][ t ] locates the t-th env of type itp in the sparse set
	std::vector<std::vector<std::pair<int, int> > > type_map( m_sparse_descriptors[ ikernel ].m_n_types );

	for (int istr = 0; istr < (int)m_sparse_indices[ ikernel ].size(); istr++)
		for (int ienv = 0; ienv < (int)m_sparse_indices[ ikernel ][ istr ].size(); ienv++) {
			const int itp = m_training_structures[ istr ]->m_species[ m_sparse_indices[ ikernel ][ istr ][ ienv ] ];
			type_map[ itp ].push_back( std::make_pair( istr, ienv ) );
		}

	// sparse_indices has to mirror sparse_descriptors for the lookups below to mean anything.
	for (int itp = 0; itp < m_sparse_descriptors[ ikernel ].m_n_types; itp++) {
		const int n_expected = m_sparse_descriptors[ ikernel ].m_n_clusters_by_type[ itp ] + n_removed_by_type[ itp ];
		if ((int)type_map[ itp ].size() != n_expected) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::remove_sparse_envs(): Error: Kernel %d holds %d env(s) of type %d in sparse_indices, but %d in sparse_descriptors, they are out of sync!\n\n",
				ikernel+1, (int)type_map[ itp ].size(), itp+1, n_expected );
			PKABORT;
		}
	}

	// find last structure that contributes envs
	// int last_contributing_str = (int)sparse_indices[ ikernel ].size() - 1;
	// for (auto it = sparse_indices[ ikernel ].rbegin(); it != sparse_indices[ ikernel ].rend() ;++it) {
	// 	if (it->size() == 0)
	// 		continue;
	// 	else {
	// 		std::cout << it->size() << endl;
	// 		last_contributing_str = it.base() - sparse_indices[ ikernel ].begin() - 1;
	// 		break;
	// 	}
	// }

	// Clean SparseGP::sparse_indices
	// Superseded by the per-type location map below
	/*
	for (int itp = 0; itp < (int)id_discard_by_type.size(); itp++) {

		const int cum_count = sparse_descriptors[ ikernel ].cumulative_type_count[ itp ];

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
					if (istr == (int)sparse_indices[ ikernel ].size() - 1)
						m_iaEnvsAdded[ index_in_str ] = bit_set_to( m_iaEnvsAdded[ index_in_str ], ikernel + 1, 0 );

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
	*/

	// The envs are located through type_map instead of being hunted down by counting indices
	// per type and frame, and they are only marked here and dropped afterwards.
	const int last_frame = (int)m_sparse_indices[ ikernel ].size() - 1;
	std::vector<char> frame_dirty( m_sparse_indices[ ikernel ].size(), 0 );

	for (int itp = 0; itp < (int)id_discard_by_type.size(); itp++) {

		const int cum_count = m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ itp ];

		for (int j = (int)id_discard_by_type[ itp ].size() - 1; j >= 0; j--) {

			const int t    = id_discard_by_type[ itp ][ j ] - cum_count; // index local to this type
			const int istr = type_map[ itp ][ t ].first;
			const int ienv = type_map[ itp ][ t ].second;

			const int index_in_str = m_sparse_indices[ ikernel ][ istr ][ ienv ];

			// For the last structure, clean up m_iaEnvsAdded here.
			// The previous structures have to be cleaned at a higher level function call, as the data is not available here
			if (istr == last_frame)
				m_iaEnvsAdded[ index_in_str ] = bit_set_to( m_iaEnvsAdded[ index_in_str ], ikernel + 1, 0 );

			// Only mark the env, erasing it here would invalidate every later position in type_map.
			// Atom indices are never negative, so -1 is safe as the marker
			m_sparse_indices[ ikernel ][ istr ][ ienv ] = -1;
			frame_dirty[ istr ] = 1;

			if (!m_new_restart)
				if (istr < last_frame) // Need to write a new restart
					m_new_restart = true;
		}
	}

	// Drop the marked envs, one pass per touched frame
	for (int istr = 0; istr <= last_frame; istr++)
		if (frame_dirty[ istr ])
			m_sparse_indices[ ikernel ][ istr ].erase(
				std::remove( m_sparse_indices[ ikernel ][ istr ].begin(), m_sparse_indices[ ikernel ][ istr ].end(), -1 ),
					m_sparse_indices[ ikernel ][ istr ].end() );

	// Decrement counts in sparse_descriptors[ikernel].cumulative_type_count[ispecies count]
	// Should be done last, only before n_clusters and n_sparse
	for (int i = 1; i < (int)m_sparse_descriptors[ ikernel ].m_cumulative_type_count.size(); i++)
		for (int j = i - 1; j >= 0; j--)
			m_sparse_descriptors[ ikernel ].m_cumulative_type_count[ i ] -= n_removed_by_type[ j ];

	// std::cout << "After CUR cum:";
	// for (int i = 0; i < (int)sparse_descriptors[ ikernel ].cumulative_type_count.size(); i++) {
	// 	std::cout << " " << sparse_descriptors[ ikernel ].cumulative_type_count[ i ];
	// }
	// std::cout << endl;

	// Decrement sparse_descriptors[].n_clusters
	m_sparse_descriptors[ ikernel ].m_n_clusters -= (int)id_discard.size();

	// Modify SparseGP::n_sparse
	m_n_sparse -= (int)id_discard.size();

	// reset CUR_buffer for this kernel
	if (reset_buffer)
		std::fill( m_CUR_buffer[ ikernel ].begin(), m_CUR_buffer[ ikernel ].end(), 0 );
	else
		for (int itp = 0; (itp < (int)m_CUR_buffer[ ikernel ].size()) && (itp < (int)n_removed_by_type.size()); itp++)
			m_CUR_buffer[ ikernel ][ itp ] = std::max( 0, m_CUR_buffer[ ikernel ][ itp ] - n_removed_by_type[ itp ] );

	// Slice the same environments out of the KnK and C_mat caches
	KnK_remove_envs( ikernel, id_keep );
	C_mat_remove_envs( ikernel, id_keep );

	// std::vector<int> structure_n_sparse( training_structures.size(), 0 );
	// cumulative_training_type_count = *(new std::vector<std::vector<std::vector<int> > >( sparse_descriptors.size() ) );
	// cumulative_training_type_count[ ikernel ] = *(new std::vector<std::vector<int> >( training_structures.size() ) );

	// for (int itp = 0; itp < sparse_descriptors[ ikernel ].n_types; itp++)
	// 	cumulative_training_type_count[ ikernel ][ 0 ].push_back( 0 );

	// for (int i = 0; i < (int)training_structures.size() - 1; i++)
	// 	for (int j = 0; j < (int)training_structures[ i ]->descriptors.size() ; j++)
	// 		for (int k = 0; k < (int)training_structures[ i ]->descriptors[ j ].atom_indices.size(); k++)
	// 			cumulative_training_type_count[ ikernel ][ i+1 ].push_back( cumulative_training_type_count[ ikernel ][ i ][ k ] + (int)training_structures[ i ]->descriptors[ j ].atom_indices[ k ].size() );
}




/**
 * @brief Remove training structures (frames) that no longer contribute any
 * sparse environment, dropping their label columns from Kuf and all their
 * per-structure bookkeeping.
 *
 * Identification is the caller's job (`CUR_K*`), this function just executes the
 * removal for the given frame IDs. It slices only label columns (and entries of
 * the label vectors), the sparse rows (`n_sparse`) are untouched. The removed
 * IDs are stored in `removed_frames` so higher-level code can mirror the removal
 * in its own structure list, and `new_restart` is set so the restart file is
 * rewritten without these frames.
 *
 * @param id_discard  Ascending list of training-structure indices to remove.
 */
void CXF_SparseGP::remove_reference_strucs( const std::vector<int> & id_discard ) {

	int z, z2;

	if (id_discard.empty())
		return;

	for (z = 0; z < (int)id_discard.size(); z++) {

		// The IDs have to be strictly ascending and in range
		if ((id_discard[ z ] < 0) || (id_discard[ z ] >= m_n_strucs)) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::remove_reference_strucs(): Error: Frame ID %d is out of range (0 .. %d).\n\n",
				id_discard[ z ], m_n_strucs - 1 );
			PKABORT;
		}

		if ((z > 0) && (id_discard[ z ] <= id_discard[ z - 1 ])) {
			m_IN.pkiprintf_err( "\nCXF_SparseGP::remove_reference_strucs(): Error: Frame IDs are not strictly ascending (%d after %d).\n\n",
				id_discard[ z ], id_discard[ z - 1 ] );
			PKABORT;
		}

		// Only frames that no longer contribute a sparse env may be dropped.
		for (z2 = 0; z2 < m_n_kernels; z2++) {
			if (!m_sparse_indices[ z2 ][ id_discard[ z ] ].empty()) {
				m_IN.pkiprintf_err( "\nCXF_SparseGP::remove_reference_strucs(): Error: Frame %d still contributes %d sparse env(s) to kernel %d.\n\n",
					id_discard[ z ], (int)m_sparse_indices[ z2 ][ id_discard[ z ] ].size(), z2+1 );
				PKABORT;
			}
		}
	}

	// Label columns to keep: all columns not inside any removed frame's
	// [ label_count[ istr ], label_count[ istr+1 ] ) block
	std::vector<bool> drop( m_n_labels, false );
	for (z = 0; z < (int)id_discard.size(); z++) {
		const int istr = id_discard[ z ];
		for (int col = m_label_count[ istr ]; col < m_label_count[ istr + 1 ]; col++)
			drop[ col ] = true;
	}

	std::vector<int> keep, dropped;
	keep.reserve( m_n_labels );
	for (int col = 0; col < m_n_labels; col++) {
		if (drop[ col ])
			dropped.push_back( col );
		else
			keep.push_back( col );
	}

	m_n_labels_dropped += (int)dropped.size();

	// Subtract the dropped columns from the KnK and C_mat caches, while Kuf and the noise vectors still hold them
	KnK_update_labels( dropped, -1.0 );
	C_mat_update_labels( dropped, -1.0 );

	// Slice the label columns out of every per-kernel Kuf block,
	// and out of the label-indexed vectors (shared across kernels)
	for (z = 0; z < m_n_kernels; z++)
		m_Kuf_kernels[ z ] = LA_MatKeepCols( m_Kuf_kernels[ z ], keep );

	m_y               = LA_VecKeepVals( m_y,               keep );
	m_noise_vector    = LA_VecKeepVals( m_noise_vector,    keep );
	m_e_noise_one     = LA_VecKeepVals( m_e_noise_one,     keep );
	m_f_noise_one     = LA_VecKeepVals( m_f_noise_one,     keep );
	m_s_noise_one     = LA_VecKeepVals( m_s_noise_one,     keep );
	m_inv_e_noise_one = LA_VecKeepVals( m_inv_e_noise_one, keep );
	m_inv_f_noise_one = LA_VecKeepVals( m_inv_f_noise_one, keep );
	m_inv_s_noise_one = LA_VecKeepVals( m_inv_s_noise_one, keep );

	// Decrement the running label-count totals by each removed frame's contribution.
	// The frame's full label width w = label_count[istr+1] - label_count[istr] is
	// the source of truth. Energy/stress dims come from the structure, the force
	// labels count is calculated as w - ne - ns so n_labels/n_force_labels stay
	// in sync with the sliced columns even for frames added with a subset of atoms
	// (where forces.GetDim() != the number of force labels actually added).
	for (z = 0; z < (int)id_discard.size(); z++) {
		const int istr = id_discard[ z ];
		const int w  = m_label_count[ istr + 1 ] - m_label_count[ istr ];
		const int ne = m_training_structures[ istr ]->m_energy.GetDim();
		const int ns = m_training_structures[ istr ]->m_stresses.GetDim();
		m_n_energy_labels -= ne;
		m_n_force_labels  -= (w - ne - ns);
		m_n_stress_labels -= ns;
		m_n_labels        -= w;
	}

	// Rebuild label_count as the prefix-sum over the surviving frames
	std::vector<int> new_label_count;
	new_label_count.reserve( (int)m_label_count.size() - (int)id_discard.size() );
	new_label_count.push_back( 0 );
	int ti = 0;
	for (z = 0; z < m_n_strucs; z++) {
		if ((ti < (int)id_discard.size()) && (z == id_discard[ ti ])) {
			ti++;
			continue;
		}
		new_label_count.push_back( new_label_count.back() + (m_label_count[ z + 1 ] - m_label_count[ z ]) );
	}
	m_label_count = new_label_count;

	// Erase the per-structure bookkeeping in descending order so the indices
	// of not-yet-removed frames stay valid
	for (z = (int)id_discard.size() - 1; z >= 0; z--) {
		const int istr = id_discard[ z ];
		m_training_structures.erase( m_training_structures.begin() + istr );
		m_training_atom_indices.erase( m_training_atom_indices.begin() + istr );
		m_ref_frame_ids.erase( m_ref_frame_ids.begin() + istr );
		for (int k = 0; k < m_n_kernels; k++)
			m_sparse_indices[ k ].erase( m_sparse_indices[ k ].begin() + istr );
	}
	m_n_strucs -= (int)id_discard.size();

	// Hand the removed IDs to the caller and request a restart rewrite. IDs removed earlier in the same pass
	// (empty frames, then the frame cap) are numbered before both removals, so the new ones are mapped to that numbering.
	std::vector<int> merged;
	merged.reserve( m_removed_frames.size() + id_discard.size() );
	int ip = 0;
	for (z = 0; z < (int)id_discard.size(); z++) {
		while ((ip < (int)m_removed_frames.size()) && (m_removed_frames[ ip ] <= id_discard[ z ] + ip)) {
			merged.push_back( m_removed_frames[ ip ] );
			ip++;
		}
		merged.push_back( id_discard[ z ] + ip );
	}
	for (; ip < (int)m_removed_frames.size(); ip++)
		merged.push_back( m_removed_frames[ ip ] );
	m_removed_frames = merged;
	m_new_restart = true;
}




// Some code branches may have caches for faster prediction
// which need to be rebuilt if the model changes
void CXF_SparseGP::InvalidateEnvCaches() {

	#ifdef PK_NDP_FAST_BRANCH
		// Wherever m_sparse_descriptors changes (adding/removing sparse environments)
		m_fast_pred.invalidate_sparse_cache();
		// Wherever m_L_inv or kernel hyperparameters change on a fixed sparse set
		m_fast_pred.invalidate_linv_cache();
	#endif
}






// END  #ifdef PK_BUILD_xxx
#endif



