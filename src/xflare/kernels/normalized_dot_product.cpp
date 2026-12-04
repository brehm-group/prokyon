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
######    (c) Hossam Elgabarty, Omid Shayestehpour,               ######
######        Robert Schade, Martin Brehm                         ######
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
#include "../../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE


#include "normalized_dot_product.h"

#include "../descriptors/descriptor.h"
#include "../sparse_gp.h"
#include "../structure.h"

#include "../descriptors/b2.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <cstdlib>
#include <numeric>




// We no longer hard-code the kernel power to 2, as other values (1, 3) might also be useful.
// I recommend to still keep this branch (it is only ~ 20 lines).
//#define KERNEL_POWER_HARDCODED_2




CXF_NormalizedDotProduct::CXF_NormalizedDotProduct( CPKInstance & inst ) : CXF_Kernel( inst ), m_power( 2 )
	#ifdef PK_MB_FAST_B2_FORCE_DOT
		, m_mForceDotWorkspace( inst )
	#endif
		{
}




CXF_NormalizedDotProduct::CXF_NormalizedDotProduct( CPKInstance & inst, double sigma, int power )
	: CXF_Kernel( inst ), m_power( power )
	#ifdef PK_MB_FAST_B2_FORCE_DOT
		, m_mForceDotWorkspace( inst )
	#endif
		{

	#ifdef KERNEL_POWER_HARDCODED_2
		if (power != 2) {
			m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::NormalizedDotProduct(): Error: KERNEL_POWER_HARDCODED_2 is defined, but %d was specified.\n\n",
				power );
			PKABORT;
		}
	#endif

	m_sigma = sigma;
	m_sig2 = sigma * sigma;
	m_kernel_name = "NormalizedDotProduct";

	// Set kernel hyperparameters.
	std::vector<double> hyps( 1 );
	hyps[ 0 ] = sigma;
	m_kernel_hyperparameters = hyps;
}




CPKLAMatrixD CXF_NormalizedDotProduct::envs_envs( const CXF_ClusterDescriptor & envs1,
	const CXF_ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_NDP_envs_envs );

	// Set square of the signal variance.
	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	// Check types.
	if (envs1.m_n_types != envs2.m_n_types) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::envs_envs(): Error: envs1.m_n_types != envs2.m_n_types.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	if (envs1.m_n_descriptors != envs2.m_n_descriptors) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::envs_envs(): Error: envs1.m_n_descriptors != envs2.m_n_descriptors.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );
	const double empty_thresh = 1.0e-8;

	for (int s = 0; s < envs1.m_n_types; s++) {

		if ((envs1.m_descriptors[ s ].GetRows() == 0) || (envs1.m_descriptors[ s ].GetCols() == 0) ||
			(envs2.m_descriptors[ s ].GetRows() == 0) || (envs2.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Why not do envs1.descriptors[s] / envs1.descriptor_norms[s]
		// and then multiply them to get norm_dot matrix directly??

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( envs1.m_descriptors[ s ], envs2.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( envs1.m_descriptors[ s ], envs2.m_descriptors[ s ] );
		#endif

		// Compute kernels.
		const int n_sparse_1 = envs1.m_n_clusters_by_type[ s ];
		const int c_sparse_1 = envs1.m_cumulative_type_count[ s ];
		const int n_sparse_2 = envs2.m_n_clusters_by_type[ s ];
		const int c_sparse_2 = envs2.m_cumulative_type_count[ s ];

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_sparse_1; i++) {

			const double norm_i = envs1.m_descriptor_norms[ s ]( i );

			// Continue if sparse environment i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const int ind1 = c_sparse_1 + i;

			for (int j = 0; j < n_sparse_2; j++) {

				const double norm_j = envs2.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_ij = norm_i * norm_j;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j ) / norm_ij;

				#ifdef KERNEL_POWER_HARDCODED_2
					kern_mat( ind1, c_sparse_2 + j ) += sig_sq * norm_dot * norm_dot;
				#else
					// It is bad to call pow() in the inner loop, but as we have the fast branch, it does not matter here
					kern_mat( ind1, c_sparse_2 + j ) += sig_sq * pow( norm_dot, m_power );
				#endif
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_NDP_envs_envs );

	return kern_mat;
}




std::vector<CPKLAMatrixD> CXF_NormalizedDotProduct::envs_envs_grad( const CXF_ClusterDescriptor & envs1,
	const CXF_ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	std::vector<CPKLAMatrixD> grad_mats;
	CPKLAMatrixD kern = envs_envs( envs1, envs2, hyps );
	CPKLAMatrixD grad = LA_MatScale( 2.0 / hyps[ 0 ], kern );
	grad_mats.push_back( kern );
	grad_mats.push_back( grad );
	return grad_mats;
}




std::vector<CPKLAMatrixD> CXF_NormalizedDotProduct::envs_struc_grad( const CXF_ClusterDescriptor & envs,
	const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) {

	std::vector<CPKLAMatrixD> grad_mats;

	CPKLAMatrixD kern = envs_struc( envs, struc, hyps );
	CPKLAMatrixD grad = LA_MatScale( 2.0 / hyps[ 0 ], kern );
	grad_mats.push_back( kern );
	grad_mats.push_back( grad );

	return grad_mats;
}




CPKLAMatrixD CXF_NormalizedDotProduct::envs_struc(
		const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc, const std::vector<double> & hyps
	) {

	PK_TIMER_START_2( XFLARE_KERNEL_NDP_envs_struc );

	// Set square of the signal variance.
	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	// Check types.
	if (envs.m_n_types != struc.m_n_types) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::envs_struc(): Error: envs.m_n_types != struc.m_n_types.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	if (envs.m_n_descriptors != struc.m_n_descriptors) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::envs_struc(): Error: envs.m_n_descriptors != struc.m_n_descriptors.\n\n" );
		PKABORT;
	}

	// No zero initialization needed - every row is overwritten below now
	//CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );
	CPKLAMatrixD kern_mat = CPKLAMatrixD::Unset( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );

	const int n_types = envs.m_n_types;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = 1.0 / struc.m_volume;
	#endif

	for (int s = 0; s < n_types; s++) {

		if ((envs.m_descriptors[ s ].GetRows() == 0) || (envs.m_descriptors[ s ].GetCols() == 0))
			continue;

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( envs.m_descriptors[ s ], struc.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( envs.m_descriptors[ s ], struc.m_descriptors[ s ] );
		#endif

		#ifdef PK_XFLARE_LOWMEM
			const CPKLAMatrixD force_dot = struc.m_pDescriptor->compute_force_dot( envs.m_descriptors[ s ], struc, s );
		#else
			const CPKLAMatrixD force_dot = LA_MatMatMul_NT( envs.m_descriptors[ s ], struc.m_descriptor_force_dervs[ s ] );
		#endif

		const CPKLAVectorD & struc_force_dot = struc.m_descriptor_force_dots[ s ];

		// Compute kernels. Can parallelize over environments.
		const int n_sparse = envs.m_n_clusters_by_type[ s ];
		const int n_struc = struc.m_n_clusters_by_type[ s ];
		const int c_sparse = envs.m_cumulative_type_count[ s ];

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_sparse; i++) {

			const double norm_i = envs.m_descriptor_norms[ s ]( i );
			const int sparse_index = c_sparse + i;

			// Zero the row and continue if sparse environment i has no neighbors.
			if (norm_i < empty_thresh) {
				kern_mat.AssignRow( CPKLAVectorD::Zero( m_IN, 1 + struc.m_n_atoms * 3 + 6 ), sparse_index );
				continue;
			}

			//std::vector<double> row( 1 + struc.m_n_atoms * 3 + 6, 0.0 );
			CPKLAVectorD row = CPKLAVectorD::Zero( m_IN, 1 + struc.m_n_atoms * 3 + 6 );

			for (int j = 0; j < n_struc; j++) {

				const double norm_j = struc.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_ij = norm_i * norm_j;
				const double norm_ij3 = norm_ij * norm_j * norm_j;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j ) / norm_ij;
				const double norm_dot_ij3 = dot_vals( i, j ) / norm_ij3;

				#ifdef KERNEL_POWER_HARDCODED_2
					const double dval = 2.0 * norm_dot;
					row( 0 ) += sig_sq * norm_dot * norm_dot;
				#else
					// It is bad to call pow() in the inner loop, but as we have the fast branch, it does not matter here
					const double dval = m_power * pow( norm_dot, m_power - 1 );
					row( 0 ) += sig_sq * pow( norm_dot, m_power );
				#endif

				const double sigsq_dval = sig_sq * dval;
				const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];

				for (int k = 0; k < n_neigh; k++) {

					const int ind = c_neigh + k;

					/*const*/ int atom_index_3     = 1 + 3 * struc.m_atom_indices[ s ][ j ];
					/*const*/ int neighbor_index_3 = 1 + 3 * struc.m_neighbor_indices[ s ][ c_neigh + k ];
					/*const*/ int ind3 = 3 * ind;

					#ifdef PK_XFLARE_STRESS
						int stress_counter = 0;
					#endif

					for (int comp = 0; comp < 3; comp++) {

						const double f1 = force_dot( i, ind3 /*force_index*/ ) / norm_ij;
						const double f2 = struc_force_dot( ind3 /*force_index*/ ) * norm_dot_ij3;
						const double f3 = f1 - f2;
						const double force_kern_val = sigsq_dval * f3;

						row( neighbor_index_3 /*+ comp + 1*/ ) -= force_kern_val;
						row( atom_index_3 /*+ comp + 1*/ ) += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc.m_neighbor_coordinates[ s ]( ind, comp2 );
								row( 1 + 3 * struc.m_n_atoms + stress_counter ) -= force_kern_val * coord * vol_inv;
								stress_counter++;
							}
						#endif

						ind3++;
						neighbor_index_3++;
						atom_index_3++;
					}
				}
			}

			//for (int c = 0; c < 1 + struc.m_n_atoms * 3 + 6; c++)
			//	kern_mat( sparse_index, c ) = row[ c ];
			kern_mat.AssignRow( row, sparse_index );
		}
	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_NDP_envs_struc );

	return kern_mat;
}




#ifdef PK_MB_FAST_B2_FORCE_DOT


CPKLAMatrixD CXF_NormalizedDotProduct::envs_struc_fast(
		const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc, const std::vector<double> & hyps
	) {

	PK_TIMER_START_2( XFLARE_KERNEL_NDP_envs_struc_fast );

	// Set square of the signal variance.
	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	// Check types.
	if (envs.m_n_types != struc.m_n_types) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::envs_struc_fast(): Error: envs.m_n_types != struc.m_n_types.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	if (envs.m_n_descriptors != struc.m_n_descriptors) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::envs_struc_fast(): Error: envs.m_n_descriptors != struc.m_n_descriptors.\n\n" );
		PKABORT;
	}

	// No zero initialization needed - every row is overwritten below now
	//CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );
	CPKLAMatrixD kern_mat = CPKLAMatrixD::Unset( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );

	const int n_types = envs.m_n_types;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = 1.0 / struc.m_volume;
	#endif

	for (int s = 0; s < n_types; s++) {

		if ((envs.m_descriptors[ s ].GetRows() == 0) || (envs.m_descriptors[ s ].GetCols() == 0))
			continue;

		const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( envs.m_descriptors[ s ], struc.m_descriptors[ s ] );

		#ifdef PK_XFLARE_LOWMEM
			#ifdef PK_MB_FAST_B2_FORCE_DOT
				((CXF_B2*)struc.m_pDescriptor)->compute_force_dot_fast( envs.m_descriptors[ s ], struc, s, m_mForceDotWorkspace );
			#else
				const CPKLAMatrixD force_dot = struc.m_pDescriptor->compute_force_dot( envs.m_descriptors[ s ], struc, s );
			#endif
		#else
			const CPKLAMatrixD force_dot = LA_MatMatMul_NT( envs.m_descriptors[ s ], struc.m_descriptor_force_dervs[ s ] );
		#endif

		const CPKLAVectorD & struc_force_dot = struc.m_descriptor_force_dots[ s ];

		// Compute kernels. Can parallelize over environments.
		const int n_sparse = envs.m_n_clusters_by_type[ s ];
		const int n_struc = struc.m_n_clusters_by_type[ s ];
		const int c_sparse = envs.m_cumulative_type_count[ s ];

		//m_IN.pkiprintf( "@@ species=%d, n_sparse=%d, n_struc=%d, c_sparse=%d, atoms=%d\n",
		//	s, n_sparse, n_struc, c_sparse, struc.m_n_atoms );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_sparse; i++) {

			const double norm_i = envs.m_descriptor_norms[ s ]( i );
			const int sparse_index = c_sparse + i;

			// Zero the row and continue if sparse environment i has no neighbors.
			if (norm_i < empty_thresh) {
				kern_mat.AssignRow( CPKLAVectorD::Zero( m_IN, 1 + struc.m_n_atoms * 3 + 6 ), sparse_index );
				continue;
			}

			//std::vector<double> row( 1 + struc.m_n_atoms * 3 + 6, 0.0 );
			CPKLAVectorD row = CPKLAVectorD::Zero( m_IN, 1 + struc.m_n_atoms * 3 + 6 );

			for (int j = 0; j < n_struc; j++) {

				const double norm_j = struc.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_ij = norm_i * norm_j;
				const double norm_ij3 = norm_ij * norm_j * norm_j;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j ) / norm_ij;
				const double norm_dot_ij3 = dot_vals( i, j ) / norm_ij3;

				#ifdef KERNEL_POWER_HARDCODED_2
					const double dval = 2.0 * norm_dot;
					row( 0 ) += sig_sq * norm_dot * norm_dot;
				#else
					// It is bad to call pow() in the inner loop, but as we have the fast branch, it does not matter here
					const double dval = power * pow( norm_dot, power - 1 );
					row( 0 ) += sig_sq * pow( norm_dot, power );
				#endif

				const double sigsq_dval = sig_sq * dval;
				const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];

				for (int k = 0; k < n_neigh; k++) {

					const int ind = c_neigh + k;

					/*const*/ int atom_index_3     = 1 + 3 * struc.m_atom_indices[ s ][ j ];
					/*const*/ int neighbor_index_3 = 1 + 3 * struc.m_neighbor_indices[ s ][ c_neigh + k ];
					/*const*/ int ind3 = 3 * ind;

					#ifdef PK_XFLARE_STRESS
						int stress_counter = 0;
					#endif

					for (int comp = 0; comp < 3; comp++) {

						//const int force_index = ind3 + comp;
						#ifdef PK_MB_FAST_B2_FORCE_DOT
							const double f1 = m_mForceDotWorkspace( i, ind3 /*force_index*/ ) / norm_ij;
						#else
							const double f1 = force_dot( i, ind3 /*force_index*/ ) / norm_ij;
						#endif
						const double f2 = struc_force_dot( ind3 /*force_index*/ ) * norm_dot_ij3;
						const double f3 = f1 - f2;
						const double force_kern_val = sigsq_dval * f3;

						row( neighbor_index_3 /*+ comp + 1*/ ) -= force_kern_val;
						row( atom_index_3 /*+ comp + 1*/ ) += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc.m_neighbor_coordinates[ s ]( ind, comp2 );
								row( 1 + 3 * struc.m_n_atoms + stress_counter ) -= force_kern_val * coord * vol_inv;
								stress_counter++;
							}
						#endif

						ind3++;
						neighbor_index_3++;
						atom_index_3++;
					}
				}
			}

			//for (int c = 0; c < 1 + struc.m_n_atoms * 3 + 6; c++)
			//	kern_mat( sparse_index, c ) = row[ c ];
			kern_mat.AssignRow( row, sparse_index );
		}
	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_NDP_envs_struc_fast );

	return kern_mat;
}


#endif




CPKLAMatrixD CXF_NormalizedDotProduct::struc_struc( const CXF_DescriptorValues & struc1,
	const CXF_DescriptorValues & struc2, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_NDP_struc_struc );

	// Set square of the signal variance.
	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	const int n_elements_1 = 1 + 3 * struc1.m_n_atoms + 6;
	const int n_elements_2 = 1 + 3 * struc2.m_n_atoms + 6;
	CPKLAMatrixD kernel_matrix = CPKLAMatrixD::Zero( m_IN, n_elements_1, n_elements_2 );

	// Check types.
	const int n_types_1 = struc1.m_n_types;
	const int n_types_2 = struc2.m_n_types;
	//bool type_check = (n_types_1 == n_types_2);
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::struc_struc(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = struc1.m_n_descriptors;
	const int n_descriptors_2 = struc2.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::struc_struc(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	#ifdef PK_XFLARE_STRESS
		const double vol_inv_1 = 1.0 / struc1.m_volume;
		const double vol_inv_2 = 1.0 / struc2.m_volume;
		std::vector<int> stress_inds{ 0, 3, 5 };
	#endif

	const double empty_thresh = 1.0e-8;

	for (int s = 0; s < n_types_1; s++) {

		if ((struc1.m_descriptors[ s ].GetRows() == 0) || (struc1.m_descriptors[ s ].GetCols() == 0) ||
			(struc2.m_descriptors[ s ].GetRows() == 0) || (struc2.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products.
		//CPKLAMatrixD dot_vals = struc1.descriptors[s] * struc2.descriptors[s].transpose();
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( struc1.m_descriptors[ s ], struc2.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( struc1.m_descriptors[ s ], struc2.m_descriptors[ s ] );
		#endif

		#ifdef PK_XFLARE_LOWMEM
			// Reconstruct the force derivative matrices locally for this species
			const CPKLAMatrixD force_dervs_1 = struc1.m_pDescriptor->compute_force_dervs( struc1, s );
			const CPKLAMatrixD force_dervs_2 = struc2.m_pDescriptor->compute_force_dervs( struc2, s );
		#else
			const CPKLAMatrixD & force_dervs_1 = struc1.m_descriptor_force_dervs[ s ];
			const CPKLAMatrixD & force_dervs_2 = struc2.m_descriptor_force_dervs[ s ];
		#endif

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD force_dot_1 = LA_MatMatMul_NT_Custom( force_dervs_1, struc2.m_descriptors[ s ] );
			const CPKLAMatrixD force_dot_2 = LA_MatMatMul_NT_Custom( force_dervs_2, struc1.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD force_dot_1 = LA_MatMatMul_NT( force_dervs_1, struc2.m_descriptors[ s ] );
			const CPKLAMatrixD force_dot_2 = LA_MatMatMul_NT( force_dervs_2, struc1.m_descriptors[ s ] );
		#endif

		const CPKLAMatrixD force_force = LA_MatMatMul_NT( force_dervs_1, force_dervs_2 );

		// CPKLAMatrixD force_dot_1 = struc1.descriptor_force_dervs[s] * struc2.descriptors[s].transpose();
		// CPKLAMatrixD force_dot_2 = struc2.descriptor_force_dervs[s] * struc1.descriptors[s].transpose();
		// CPKLAMatrixD force_force = struc1.descriptor_force_dervs[s] * struc2.descriptor_force_dervs[s].transpose();

		const CPKLAVectorD & struc_force_dot_1 = struc1.m_descriptor_force_dots[ s ];
		const CPKLAVectorD & struc_force_dot_2 = struc2.m_descriptor_force_dots[ s ];

		// Compute kernels.
		const int n_struc1 = struc1.m_n_clusters_by_type[ s ];
		const int n_struc2 = struc2.m_n_clusters_by_type[ s ];

		// TODO: Parallelize.
		std::vector<CPKLAMatrixD> par_mat( n_struc1, CPKLAMatrixD::Zero( m_IN, n_elements_1, n_elements_2 ) );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_struc1; i++) {

			const double norm_i = struc1.m_descriptor_norms[ s ]( i );

			// Continue if atom i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double norm_i3 = norm_i2 * norm_i;

			for (int j = 0; j < n_struc2; j++) {

				const double norm_j = struc2.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_j2 = norm_j * norm_j;
				const double norm_j3 = norm_j2 * norm_j;
				const double norm_ij = norm_i * norm_j;

				// Energy/energy kernel.
				const double norm_dot = dot_vals( i, j ) / norm_ij;
				if ((abs( norm_dot ) < empty_thresh) && (m_power < 2)) {
					m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::struc_struc(): Error: Dot product of descriptors is 0, and the negative power function in force-force kernel diverges.\n\n" );
					PKABORT;
				}
				const double c1 = ( m_power - 1 ) * m_power * pow( norm_dot, m_power - 2 );
				const double c2 = m_power * pow( norm_dot, m_power - 1 );
				par_mat[ i ]( 0, 0 ) += sig_sq * pow( norm_dot, m_power );

				const int n_neigh_1 = struc1.m_neighbor_counts[ s ][ i ];
				const int c_neigh_1 = struc1.m_cumulative_neighbor_counts[ s ][ i ];
				const int c_ind_1 = struc1.m_atom_indices[ s ][ i ];

				const int n_neigh_2 = struc2.m_neighbor_counts[ s ][ j ];
				const int c_neigh_2 = struc2.m_cumulative_neighbor_counts[ s ][ j ];
				const int c_ind_2 = struc2.m_atom_indices[ s ][ j ];

				// Energy/force and energy/stress kernels.
				for (int k = 0; k < n_neigh_2; k++) {

					const int ind = c_neigh_2 + k;
					const int neighbor_index = struc2.m_neighbor_indices[ s ][ ind ];

					#ifdef PK_XFLARE_STRESS
						int stress_counter = 0;
					#endif

					for (int comp = 0; comp < 3; comp++) {

						const int force_index = 3 * ind + comp;
						const double f1 = force_dot_2( force_index, i ) / norm_ij;
						const double f2 = dot_vals( i, j ) * struc_force_dot_2( force_index ) / ( norm_i * norm_j3 );
						const double f3 = f1 - f2;
						const double force_kern_val = sig_sq * c2 * f3;

						// Energy/force.
						par_mat[ i ]( 0, 1 + 3 * neighbor_index + comp ) -= force_kern_val;
						par_mat[ i ]( 0, 1 + 3 * c_ind_2 + comp ) += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							// Energy/stress.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc2.m_neighbor_coordinates[ s ]( ind, comp2 );
								par_mat[ i ]( 0, 1 + 3 * struc2.m_n_atoms + stress_counter ) -=
									force_kern_val * coord * vol_inv_2;
								stress_counter++;
							}
						#endif
					}
				}

				// Force/energy and stress/energy kernels.
				for (int k = 0; k < n_neigh_1; k++) {

					const int ind = c_neigh_1 + k;
					const int neighbor_index = struc1.m_neighbor_indices[ s ][ ind ];

					#ifdef PK_XFLARE_STRESS
						int stress_counter = 0;
					#endif

					for (int comp = 0; comp < 3; comp++) {

						const int force_index = 3 * ind + comp;
						const double f1 = force_dot_1( force_index, j ) / norm_ij;
						const double f2 = dot_vals( i, j ) * struc_force_dot_1( force_index ) / ( norm_j * norm_i3 );
						const double f3 = f1 - f2;
						const double force_kern_val = sig_sq * c2 * f3;

						// Force/energy.
						par_mat[ i ]( 1 + 3 * neighbor_index + comp, 0 ) -= force_kern_val;
						par_mat[ i ]( 1 + 3 * c_ind_1 + comp, 0 ) += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							// Stress/energy.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc1.m_neighbor_coordinates[ s ]( ind, comp2 );
								par_mat[ i ]( 1 + 3 * struc1.m_n_atoms + stress_counter, 0 ) -=
									force_kern_val * coord * vol_inv_1;
								stress_counter++;
							}
						#endif
					}
				}

				// Force/force, force/stress, stress/force, and stress/stress kernels.
				for (int k = 0; k < n_neigh_1; k++) {

					const int ind1 = c_neigh_1 + k;
					const int n_ind_1 = struc1.m_neighbor_indices[ s ][ ind1 ];

					for (int l = 0; l < n_neigh_2; l++) {

						const int ind2 = c_neigh_2 + l;
						const int n_ind_2 = struc2.m_neighbor_indices[ s ][ ind2 ];

						for (int m = 0; m < 3; m++) {

							const int f_ind_1 = 3 * ind1 + m;

							for (int n = 0; n < 3; n++) {

								const int f_ind_2 = 3 * ind2 + n;
								const double v1 = force_dot_1( f_ind_1, j ) / norm_ij - norm_dot * struc_force_dot_1( f_ind_1 ) / norm_i2;
								const double v2 = force_dot_2( f_ind_2, i ) / norm_ij - norm_dot * struc_force_dot_2( f_ind_2 ) / norm_j2;
								const double v3 = force_force( f_ind_1, f_ind_2 ) / norm_ij;
								const double v4 = struc_force_dot_1( f_ind_1 ) * force_dot_2( f_ind_2, i ) / ( norm_i3 * norm_j );
								const double v5 = struc_force_dot_2( f_ind_2 ) * force_dot_1( f_ind_1, j ) / ( norm_i * norm_j3 );
								const double v6 = struc_force_dot_1( f_ind_1 ) * struc_force_dot_2( f_ind_2 ) * norm_dot / ( norm_i2 * norm_j2 );

								const double kern_val = sig_sq * ( c1 * v1 * v2 + c2 * ( v3 - v4 - v5 + v6 ) );

								// Force/force.
								par_mat[ i ]( 1 + c_ind_1 * 3 + m, 1 + c_ind_2 * 3 + n ) += kern_val;
								par_mat[ i ]( 1 + c_ind_1 * 3 + m, 1 + n_ind_2 * 3 + n ) -= kern_val;
								par_mat[ i ]( 1 + n_ind_1 * 3 + m, 1 + c_ind_2 * 3 + n ) -= kern_val;
								par_mat[ i ]( 1 + n_ind_1 * 3 + m, 1 + n_ind_2 * 3 + n ) += kern_val;

								#ifdef PK_XFLARE_STRESS

									// Stress/force.
									int stress_ind_1 = stress_inds[ m ];
									for (int p = m; p < 3; p++) {
										const double coord = struc1.m_neighbor_coordinates[ s ]( ind1, p );
										par_mat[ i ]( 1 + 3 * struc1.m_n_atoms + stress_ind_1, 1 + c_ind_2 * 3 + n ) -=
											kern_val * coord * vol_inv_1;
										par_mat[ i ]( 1 + 3 * struc1.m_n_atoms + stress_ind_1, 1 + n_ind_2 * 3 + n ) +=
											kern_val * coord * vol_inv_1;
										stress_ind_1++;
									}

									// Force/stress.
									int stress_ind_2 = stress_inds[ n ];
									for (int p = n; p < 3; p++) {
										const double coord = struc2.m_neighbor_coordinates[ s ]( ind2, p );
										par_mat[ i ]( 1 + c_ind_1 * 3 + m, 1 + 3 * struc2.m_n_atoms + stress_ind_2 ) -=
											kern_val * coord * vol_inv_2;
										par_mat[ i ]( 1 + n_ind_1 * 3 + m, 1 + 3 * struc2.m_n_atoms + stress_ind_2 ) +=
											kern_val * coord * vol_inv_2;
										stress_ind_2++;
									}

									// Stress/stress.
									stress_ind_1 = stress_inds[ m ];
									for (int p = m; p < 3; p++) {
										const double coord1 = struc1.m_neighbor_coordinates[ s ]( ind1, p );
										stress_ind_2 = stress_inds[ n ];
										for (int q = n; q < 3; q++) {
											const double coord2 = struc2.m_neighbor_coordinates[ s ]( ind2, q );
											par_mat[ i ]( 1 + 3 * struc1.m_n_atoms + stress_ind_1, 1 + 3 * struc2.m_n_atoms + stress_ind_2 ) +=
												kern_val * coord1 * coord2 * vol_inv_1 * vol_inv_2;
											stress_ind_2++;
										}
										stress_ind_1++;
									}

								#endif

							}
						}
					}
				}
			}
		}

		// Accumulate kernel values from thread-safe matrices
		for (int i = 0; i < n_struc1; i++)
			for (int row = 0; row < n_elements_1; row++)
				for (int col = 0; col < n_elements_2; col++)
					kernel_matrix( row, col ) += par_mat[ i ]( row, col );

	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_NDP_struc_struc );

	return kernel_matrix;
}




#ifndef PK_XFLARE_STRESS



// One entry of force_force, i.e. the dot product of two rows of the
// force-derivative matrix, formed on demand from its transpose.
static inline double force_force_entry( const double *fdT, size_t n_desc, int a, int b ) {

	const double *p1 = fdT + (size_t)a * n_desc;
	const double *p2 = fdT + (size_t)b * n_desc;

	// double d = 0.0;
	// for (size_t c = 0; c < n_desc; c++)
	// 	d += p1[ c ] * p2[ c ];
	// return d;

	double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
	const size_t n_quads = n_desc / 4;

	for (size_t c = 0; c < n_quads * 4; c += 4) {
		d0 += p1[ c ]     * p2[ c ];
		d1 += p1[ c + 1 ] * p2[ c + 1 ];
		d2 += p1[ c + 2 ] * p2[ c + 2 ];
		d3 += p1[ c + 3 ] * p2[ c + 3 ];
	}

	for (size_t c = n_quads * 4; c < n_desc; c++)
		d0 += p1[ c ] * p2[ c ];

	return ( d0 + d1 ) + ( d2 + d3 );
}



#endif




CPKLAVectorD CXF_NormalizedDotProduct::self_kernel_struc( const CXF_DescriptorValues & struc,
	const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_NDP_self_k_struc );

	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];
	const int n_elements = 1 + 3 * struc.m_n_atoms + 6;
	const int n_types = struc.m_n_types;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = 1.0 / struc.m_volume;
		const double vol_inv_sq = vol_inv * vol_inv;
	#endif

	CPKLAVectorD kernel_vector = CPKLAVectorD::Zero( m_IN, n_elements );

	for (int s = 0; s < n_types; s++) {

		if ((struc.m_descriptors[ s ].GetRows() == 0) || (struc.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products. (Should be done in parallel with MKL.)
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( struc.m_descriptors[ s ], struc.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( struc.m_descriptors[ s ], struc.m_descriptors[ s ] );
		#endif

		// const CPKLAMatrixD force_dot = PK_MatMatMul_NT( struc.descriptor_force_dervs[s], struc.descriptors[s] );
		// const CPKLAMatrixD force_force = PK_MatMatMul_NT( struc.descriptor_force_dervs[s], struc.descriptor_force_dervs[s] );

		#ifdef PK_XFLARE_LOWMEM
			// Reconstruct the force derivative matrix locally for this species
			const CPKLAMatrixD force_dervs = struc.m_pDescriptor->compute_force_dervs( struc, s );
			// (n_struc x 3 * n_neigh_total), from the descriptor's own (factorized) contraction
			const CPKLAMatrixD force_dot_T = struc.m_pDescriptor->compute_force_dot( struc.m_descriptors[ s ], struc, s );
		#else
			const CPKLAMatrixD & force_dervs = struc.m_descriptor_force_dervs[ s ];
			const CPKLAMatrixD force_dot_T = LA_MatMatMul_NT( struc.m_descriptors[ s ], force_dervs );
		#endif

		#ifdef PK_XFLARE_STRESS
			const CPKLAMatrixD force_force = LA_MatMatMul_NT( force_dervs, force_dervs );
		#else
			// Only the (k,l) pairs kept by the test in the inner loop are ever read, a fraction
			// of the (3 * n_neigh_total)^2 entries, so the full product is never formed.
			const CPKLAMatrixD force_dervs_T = force_dervs.Transpose();
			const double * const fdT = force_dervs_T.GetRawPointer_CM_Const();
			const size_t n_desc = (size_t)force_dervs_T.GetRows();
		#endif

		const CPKLAVectorD & struc_force_dot = struc.m_descriptor_force_dots[ s ];

		// Compute kernels.
		const int n_struc = struc.m_n_clusters_by_type[ s ];

		// TODO: Parallelize.
		CPKLAMatrixD par_mat = CPKLAMatrixD::Zero( m_IN, n_struc, n_elements );

PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
		for (int i = 0; i < n_struc; i++) {

			const double norm_i = struc.m_descriptor_norms[ s ]( i );

			// Continue if atom i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double norm_i3 = norm_i2 * norm_i;

			for (int j = i; j < n_struc; j++) {

				const double norm_j = struc.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				double mult_fac;
				if (i == j)
					mult_fac = 1.0;
				else
					mult_fac = 2.0;

				const double norm_j2 = norm_j * norm_j;
				const double norm_j3 = norm_j2 * norm_j;
				const double norm_ij = norm_i * norm_j;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j ) / norm_ij;

				#ifdef KERNEL_POWER_HARDCODED_2
					const double c1 = 2.0;
					const double c2 = 2.0 * norm_dot;
					par_mat( i, 0 ) += sig_sq * mult_fac * norm_dot * norm_dot;
				#else
					if ((abs( norm_dot ) < empty_thresh) && (m_power < 2)) {
						m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::self_kernel_struc(): Error: Dot product of descriptors is 0, and the negative power function in force-force kernel diverges.\n\n" );
						PKABORT;
					}
					// It is bad to call pow() in the inner loop, but as we have the fast branch, it does not matter here
					const double c1 = ( m_power - 1 ) * m_power * pow( norm_dot, m_power - 2 );
					const double c2 = m_power * pow( norm_dot, m_power - 1 );
					par_mat( i, 0 ) += sig_sq * mult_fac * pow( norm_dot, m_power );
				#endif

				// Force kernel.
				const int n_neigh_1 = struc.m_neighbor_counts[ s ][ i ];
				const int c_neigh_1 = struc.m_cumulative_neighbor_counts[ s ][ i ];
				const int c_ind_1 = struc.m_atom_indices[ s ][ i ];

				const int n_neigh_2 = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh_2 = struc.m_cumulative_neighbor_counts[ s ][ j ];
				const int c_ind_2 = struc.m_atom_indices[ s ][ j ];

				for (int k = 0; k < n_neigh_1; k++) {

					const int ind1 = c_neigh_1 + k;
					const int n_ind_1 = struc.m_neighbor_indices[ s ][ ind1 ];

					for (int l = 0; l < n_neigh_2; l++) {

						const int ind2 = c_neigh_2 + l;
						const int n_ind_2 = struc.m_neighbor_indices[ s ][ ind2 ];

						#ifndef PK_XFLARE_STRESS
							// kern_val is consumed only by the four index tests below, so a (k,l) pair that matches
							// none of them contributes nothing. Skipping here leaves the result unchanged.
							if ((c_ind_1 != c_ind_2) && (c_ind_1 != n_ind_2) && (n_ind_1 != c_ind_2) && (n_ind_1 != n_ind_2))
								continue;
						#endif

						#ifdef PK_XFLARE_STRESS
							int stress_counter = 0;
						#endif

						for (int m = 0; m < 3; m++) {

							const int f_ind_1 = 3 * ind1 + m;
							const int f_ind_2 = 3 * ind2 + m;
							const double v1 = force_dot_T( j, f_ind_1 ) / norm_ij - norm_dot * struc_force_dot( f_ind_1 ) / norm_i2;
							const double v2 = force_dot_T( i, f_ind_2 ) / norm_ij - norm_dot * struc_force_dot( f_ind_2 ) / norm_j2;
							#ifdef PK_XFLARE_STRESS
								const double v3 = force_force( f_ind_1, f_ind_2 ) / norm_ij;
							#else
								const double v3 = force_force_entry( fdT, n_desc, f_ind_1, f_ind_2 ) / norm_ij;
							#endif
							const double v4 = struc_force_dot( f_ind_1 ) * force_dot_T( i, f_ind_2 ) / ( norm_i3 * norm_j );
							const double v5 = struc_force_dot( f_ind_2 ) * force_dot_T( j, f_ind_1 ) / ( norm_i * norm_j3 );
							const double v6 = struc_force_dot( f_ind_1 ) * struc_force_dot( f_ind_2 ) * norm_dot / ( norm_i2 * norm_j2 );

							const double kern_val = sig_sq * mult_fac * ( c1 * v1 * v2 + c2 * ( v3 - v4 - v5 + v6 ) );

							if (c_ind_1 == c_ind_2)
								par_mat( i, 1 + c_ind_1 * 3 + m ) += kern_val;
							if (c_ind_1 == n_ind_2)
								par_mat( i, 1 + c_ind_1 * 3 + m ) -= kern_val;
							if (n_ind_1 == c_ind_2)
								par_mat( i, 1 + n_ind_1 * 3 + m ) -= kern_val;
							if (n_ind_1 == n_ind_2)
								par_mat( i, 1 + n_ind_1 * 3 + m ) += kern_val;

							#ifdef PK_XFLARE_STRESS
								// Stress kernel.
								for (int n = m; n < 3; n++) {
									const double coord1 = struc.m_neighbor_coordinates[ s ]( ind1, n );
									const double coord2 = struc.m_neighbor_coordinates[ s ]( ind2, n );
									par_mat( i, 1 + 3 * struc.m_n_atoms + stress_counter ) += kern_val * coord1 * coord2 * vol_inv_sq;
									stress_counter++;
								}
							#endif
						}
					}
				}
			}
		}

		// Reduce kernel values.
		for (int i = 0; i < n_struc; i++)
			for (int j = 0; j < n_elements; j++)
				kernel_vector( j ) += par_mat( i, j );
	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_NDP_self_k_struc );

	return kernel_vector;
}




std::vector<CPKLAMatrixD> CXF_NormalizedDotProduct::Kuu_grad(
		const CXF_ClusterDescriptor & envs, const CPKLAMatrixD & Kuu,
		const std::vector<double> & new_hyps
	) {

	UNUSED(envs);

	std::vector<CPKLAMatrixD> kernel_gradients;

	// Compute Kuu.
	CPKLAMatrixD Kuu_new = LA_MatScale( new_hyps[ 0 ] * new_hyps[ 0 ] / m_sig2, Kuu );
	kernel_gradients.push_back( Kuu_new );

	// Compute sigma gradient.
	CPKLAMatrixD sigma_gradient = LA_MatScale( 2.0 * new_hyps[ 0 ] / m_sig2, Kuu );
	kernel_gradients.push_back( sigma_gradient );

	return kernel_gradients;
}




std::vector<CPKLAMatrixD> CXF_NormalizedDotProduct::Kuf_grad(
		const CXF_ClusterDescriptor & envs, const std::vector<const CXF_Structure*> & strucs,
		int kernel_index, const CPKLAMatrixD & Kuf, const std::vector<double> & new_hyps
	) {

	UNUSED(envs); UNUSED(strucs); UNUSED(kernel_index);

	std::vector<CPKLAMatrixD> kernel_gradients;

	// Compute Kuf.
	CPKLAMatrixD Kuf_new = LA_MatScale( new_hyps[ 0 ] * new_hyps[ 0 ] / m_sig2, Kuf );
	kernel_gradients.push_back( Kuf_new );

	// Compute sigma gradient.
	CPKLAMatrixD sigma_gradient = LA_MatScale( 2.0 * new_hyps[ 0 ] / m_sig2, Kuf );
	kernel_gradients.push_back( sigma_gradient );

	return kernel_gradients;
}




bool CXF_NormalizedDotProduct::rescale_Kuu_Kuf( CPKLAMatrixD & Kuu, CPKLAMatrixD & Kuf, const std::vector<double> & new_hyps ) {

	// The kernel is proportional to sigma^2; m_sig2 is still the old value
	const double f = new_hyps[ 0 ] * new_hyps[ 0 ] / m_sig2;
	Kuu.Scale( f );
	Kuf.Scale( f );

	return true;
}




void CXF_NormalizedDotProduct::set_hyperparameters( std::vector<double> new_hyps ) {

	m_sigma = new_hyps[ 0 ];
	m_sig2 = m_sigma * m_sigma;
	m_kernel_hyperparameters = new_hyps;
}




CPKLAMatrixD CXF_NormalizedDotProduct::compute_mapping_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) {

	// Assumes there is at least one sparse environment stored in the sparse GP.

	CPKLAMatrixD mapping_coeffs( m_IN );

	if (m_power == 1.0) {
		mapping_coeffs = compute_map_coeff_pow1( gp_model, kernel_index );
	} else if (m_power == 2.0) {
		mapping_coeffs = compute_map_coeff_pow2( gp_model, kernel_index );
	} else {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::compute_mapping_coefficients(): Error: Mapping coefficients of the normalized dot product kernel are implemented for power 1 or 2 only.\n\n" );
		PKABORT;
	}

	return mapping_coeffs;
}




CPKLAMatrixD CXF_NormalizedDotProduct::compute_map_coeff_pow1( const CXF_SparseGP & gp_model, int kernel_index ) {

	// Initialize beta vector.
	int p_size = gp_model.m_sparse_descriptors[ kernel_index ].m_n_descriptors;
	int beta_size = p_size;
	int n_species = gp_model.m_sparse_descriptors[ kernel_index ].m_n_types;
	CPKLAMatrixD mapping_coeffs = CPKLAMatrixD::Zero( m_IN, n_species, beta_size );
	double empty_thresh = 1.0e-8;


	// Get alpha index.
	int alpha_ind = 0;
	for (int i = 0; i < kernel_index; i++)
		alpha_ind += gp_model.m_sparse_descriptors[ i ].m_n_clusters;

	// Loop over types.
	for (int i = 0; i < n_species; i++) {

		const int n_types = gp_model.m_sparse_descriptors[ kernel_index ].m_n_clusters_by_type[ i ];
		const int c_types = gp_model.m_sparse_descriptors[ kernel_index ].m_cumulative_type_count[ i ];

		// Loop over clusters within each type.
		for (int j = 0; j < n_types; j++) {

			const CPKLAVectorD p_current = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptors[ i ].GetRowVector( j );
			const double p_norm = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptor_norms[ i ]( j );

			// Skip empty environments.
			if (p_norm < empty_thresh)
				continue;

			const double alpha_val = gp_model.m_alpha( alpha_ind + c_types + j );
			int beta_count = 0;

			// First loop over descriptor values.
			for (int k = 0; k < p_size; k++) {
				const double p_ik = p_current( k ) / p_norm;
				mapping_coeffs( i, beta_count ) += m_sig2 * p_ik * alpha_val;
				beta_count++;
			}
		}
	}

	return mapping_coeffs;
}




CPKLAMatrixD CXF_NormalizedDotProduct::compute_map_coeff_pow2( const CXF_SparseGP & gp_model, int kernel_index ) {

	// Initialize beta vector.
	int p_size = gp_model.m_sparse_descriptors[ kernel_index ].m_n_descriptors;
	int beta_size = p_size * ( p_size + 1 ) / 2;
	int n_species = gp_model.m_sparse_descriptors[ kernel_index ].m_n_types;
	CPKLAMatrixD mapping_coeffs = CPKLAMatrixD::Zero( m_IN, n_species, beta_size );
	double empty_thresh = 1.0e-8;


	// Get alpha index.
	int alpha_ind = 0;
	for (int i = 0; i < kernel_index; i++)
		alpha_ind += gp_model.m_sparse_descriptors[ i ].m_n_clusters;

	// Loop over types.
	for (int i = 0; i < n_species; i++) {

		const int n_types = gp_model.m_sparse_descriptors[ kernel_index ].m_n_clusters_by_type[ i ];
		const int c_types = gp_model.m_sparse_descriptors[ kernel_index ].m_cumulative_type_count[ i ];

		// Loop over clusters within each type.
		for (int j = 0; j < n_types; j++) {

			const CPKLAVectorD p_current = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptors[ i ].GetRowVector( j );
			const double p_norm = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptor_norms[ i ]( j );

			// Skip empty environments.
			if (p_norm < empty_thresh)
				continue;

			const double alpha_val = gp_model.m_alpha( alpha_ind + c_types + j );
			int beta_count = 0;

			// First loop over descriptor values.
			for (int k = 0; k < p_size; k++) {

				const double p_ik = p_current( k ) / p_norm;

				// Second loop over descriptor values.
				for (int l = k; l < p_size; l++) {

					const double p_il = p_current( l ) / p_norm;
					const double beta_val = m_sig2 * p_ik * p_il * alpha_val;

					// Update beta vector.
					if (k != l)
						mapping_coeffs( i, beta_count ) += 2 * beta_val;
					else
						mapping_coeffs( i, beta_count ) += beta_val;

					beta_count++;
				}
			}
		}
	}

	return mapping_coeffs;
}




CPKLAMatrixD CXF_NormalizedDotProduct::compute_varmap_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) {

	// Assumes there is at least one sparse environment stored in the sparse GP.

	CPKLAMatrixD mapping_coeffs( m_IN );

	if (m_power != 1) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct::compute_varmap_coefficients(): Error: Mapping coefficients of the normalized dot product kernel are implemented for power 1 only.\n\n" );
		PKABORT;
		//return mapping_coeffs;
	}

	const double empty_thresh = 1.0e-8;

	// Initialize beta vector.
	const int p_size = gp_model.m_sparse_descriptors[ kernel_index ].m_n_descriptors;
	const int n_species = gp_model.m_sparse_descriptors[ kernel_index ].m_n_types;
	mapping_coeffs = CPKLAMatrixD::Zero( m_IN, n_species, p_size * p_size ); // can be reduced by symmetry

	const double jitter_root = sqrt( gp_model.m_Kuu_jitter );

	// Loop over types.
	for (int s = 0; s < n_species; s++) {

		const int n_types = gp_model.m_sparse_descriptors[ kernel_index ].m_n_clusters_by_type[ s ];
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			CPKLAMatrixD pi = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptors[ s ].ToMatrixD();
		#else
			CPKLAMatrixD pi = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptors[ s ];
		#endif

		// Loop over clusters within each type.
		for (int i = 0; i < n_types; i++) {

			const double pi_norm = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptor_norms[ s ]( i );

			// Skip empty environments.
			if (pi_norm < empty_thresh)
				continue;

			//pi.row(i) /= pi_norm; // normalize descriptor by norm
			pi.ScaleRow( i, 1.0 / pi_norm ); // normalize descriptor by norm
		}

		CPKLAMatrixD A = CPKLAMatrixD::Zero( m_IN, p_size + n_types, n_types );

		//A.block(0, 0, p_size, n_types) = pi.transpose();
		A.AssignBlock( pi.Transpose(), p_size, n_types, 0, 0, 0, 0 );

		//A.block(p_size, 0, n_types, n_types) = jitter_root * CPKLAMatrixD::Identity(n_types, n_types) / sigma;
		// sqrt( jitter * sigma^2 ) / sigma, as Kuu_jitter is relative to sigma^2
		A.AssignBlock( LA_MatScale( jitter_root, CPKLAMatrixD::Identity( m_IN, n_types, n_types ) ),
			n_types, n_types, 0, 0, p_size, 0 );

		//Eigen::HouseholderQR<CPKLAMatrixD> qr(A);
		//CPKLAMatrixD Q = qr.householderQ(); // (p_size + n_types, n_types)
		const CPKLAMatrixD Q = A.HouseholderQ();

		int beta_count = 0;
		for (int i = 0; i < p_size; i++) {
			for (int j = 0; j < p_size; j++) {
				if (j < n_types)
					mapping_coeffs( s, beta_count ) += Q( i, j );
				beta_count++;
			}
		}
	}

	return mapping_coeffs;
}




void CXF_NormalizedDotProduct::write_info( std::ofstream & coeff_file ) {

	coeff_file << std::fixed << std::setprecision( 0 );
	coeff_file << m_power << " NormalizedDotProduct\n";
}





// END  #ifdef PK_BUILD_xxx
#endif


