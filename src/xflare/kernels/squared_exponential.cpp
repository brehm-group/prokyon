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
#include "../../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE


#include "squared_exponential.h"

#include "../descriptors/descriptor.h"
#include "../structure.h"

#include <iostream>
#include <stdio.h>
//#include <assert.h>
#include <cmath>




CXF_SquaredExponential::CXF_SquaredExponential( CPKInstance & inst ) : CXF_Kernel( inst ) {
}




CXF_SquaredExponential::CXF_SquaredExponential( CPKInstance & inst, double sigma, double ls )
	: CXF_Kernel( inst ) {

	m_sigma = sigma;
	m_ls = ls;
	m_kernel_name = "SquaredExponential";

	// Set kernel hyperparameters.
	std::vector<double> hyps( 2 );
	hyps[ 0 ] = sigma;
	hyps[ 1 ] = ls;
	m_kernel_hyperparameters = hyps;
}




CPKLAMatrixD CXF_SquaredExponential::envs_envs( const CXF_ClusterDescriptor & envs1,
	const CXF_ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_SE_envs_envs );

	const double sig2 = hyps[ 0 ] * hyps[ 0 ];
	const double ls2  = hyps[ 1 ] * hyps[ 1 ];

	// Check types.
	const int n_types_1 = envs1.m_n_types;
	const int n_types_2 = envs2.m_n_types;
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::envs_envs(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs1.m_n_descriptors;
	const int n_descriptors_2 = envs2.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::envs_envs(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );
	const int n_types = n_types_1;

	const double empty_thresh = 1.0e-8;

	for (int s = 0; s < n_types; s++) {

		if ((envs1.m_descriptors[ s ].GetRows() == 0) || (envs1.m_descriptors[ s ].GetCols() == 0) ||
			(envs2.m_descriptors[ s ].GetRows() == 0) || (envs2.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products.
		//CPKLAMatrixD dot_vals = envs1.descriptors[s] * envs2.descriptors[s].transpose();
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

			// Continue if environment i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double cut_i = envs1.m_cutoff_values[ s ]( i );
			const int ind1 = c_sparse_1 + i;

			for (int j = 0; j < n_sparse_2; j++) {

				const double norm_j = envs2.m_descriptor_norms[ s ]( j );

				// Continue if environment j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_j2 = norm_j * norm_j;
				const double cut_j = envs2.m_cutoff_values[ s ]( j );
				const int ind2 = c_sparse_2 + j;

				// Energy kernel.
				const double exp_arg = (norm_i2 + norm_j2 - 2.0 * dot_vals( i, j )) / (2.0 * ls2);
				kern_mat( ind1, ind2 ) += sig2 * cut_i * cut_j * exp( -exp_arg );
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_SE_envs_envs );

	return kern_mat;
}




std::vector<CPKLAMatrixD> CXF_SquaredExponential::envs_envs_grad( const CXF_ClusterDescriptor & envs1,
	const CXF_ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	// Set hyperparameters.
	const double sig_new = hyps[ 0 ];
	const double sig2_new = sig_new * sig_new;
	const double ls_new = hyps[ 1 ];
	const double ls2_new = ls_new * ls_new;

	// Check types.
	const int n_types_1 = envs1.m_n_types;
	const int n_types_2 = envs2.m_n_types;
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::envs_envs_grad(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs1.m_n_descriptors;
	const int n_descriptors_2 = envs2.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::envs_envs_grad(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );
	const int n_types = n_types_1;
	CPKLAMatrixD sig_mat = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );
	CPKLAMatrixD ls_mat = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );

	const double empty_thresh = 1.0e-8;

	for (int s = 0; s < n_types; s++) {

		if ((envs1.m_descriptors[ s ].GetRows() == 0) || (envs1.m_descriptors[ s ].GetCols() == 0) ||
			(envs2.m_descriptors[ s ].GetRows() == 0) || (envs2.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products.
		//CPKLAMatrixD dot_vals = envs1.descriptors[s] * envs2.descriptors[s].transpose();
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

			const double norm_i = envs1.m_descriptor_norms[ s] ( i );

			// Continue if environment i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double cut_i = envs1.m_cutoff_values[ s ]( i );
			const int ind1 = c_sparse_1 + i;

			for (int j = 0; j < n_sparse_2; j++) {

				const double norm_j = envs2.m_descriptor_norms[ s ]( j );

				// Continue if environment j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_j2 = norm_j * norm_j;
				const double cut_j = envs2.m_cutoff_values[ s ]( j );
				const int ind2 = c_sparse_2 + j;

				// Energy kernel.
				const double val1 = norm_i2 + norm_j2 - 2.0 * dot_vals( i, j );
				const double exp_arg = val1 / (2.0 * ls2_new);
				const double val2 = exp( -exp_arg ) * cut_i * cut_j;
				const double en_kern = sig2_new * val2;
				kern_mat( ind1, ind2 ) += en_kern;
				sig_mat( ind1, ind2 ) += 2 * sig_new * val2;
				ls_mat( ind1, ind2 ) += 2 * en_kern * exp_arg / ls_new;
			}
		}
	}

	std::vector<CPKLAMatrixD> kernel_gradients;
	kernel_gradients.push_back( kern_mat );
	kernel_gradients.push_back( sig_mat );
	kernel_gradients.push_back( ls_mat );

	return kernel_gradients;
}




CPKLAMatrixD CXF_SquaredExponential::envs_struc( const CXF_ClusterDescriptor & envs,
	const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_SE_envs_struc );

	const double sig2 = hyps[ 0 ] * hyps[ 0 ];
	const double ls2 = hyps[ 1 ] * hyps[ 1 ];

	// Check types.
	const int n_types_1 = envs.m_n_types;
	const int n_types_2 = struc.m_n_types;
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::envs_struc(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs.m_n_descriptors;
	const int n_descriptors_2 = struc.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::envs_struc(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );

	const int n_types = envs.m_n_types;

	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
	#endif

	for (int s = 0; s < n_types; s++) {

		if ((envs.m_descriptors[ s ].GetRows() == 0) || (envs.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products.
		//CPKLAMatrixD dot_vals = envs.descriptors[s] * struc.descriptors[s].transpose();
		//CPKLAMatrixD force_dot = envs.descriptors[s] * struc.descriptor_force_dervs[s].transpose();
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

		// Compute kernels, parallelizing over environments.
		const int n_sparse = envs.m_n_clusters_by_type[ s ];
		const int n_struc = struc.m_n_clusters_by_type[ s ];
		const int c_sparse = envs.m_cumulative_type_count[ s ];

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_sparse; i++) {

			const double norm_i = envs.m_descriptor_norms[ s ]( i );

			// Continue if sparse environment i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double cut_i = envs.m_cutoff_values[ s ]( i );
			const int sparse_index = c_sparse + i;

			// Accumulate the row contiguously here and write it out once at the end.
			std::vector<double> row( 1 + struc.m_n_atoms * 3 + 6, 0.0 );

			for (int j = 0; j < n_struc; j++) {

				const double norm_j = struc.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_j2 = norm_j * norm_j;
				const double cut_j = struc.m_cutoff_values[ s ]( j );

				// Energy kernel.
				const double exp_arg = (norm_i2 + norm_j2 - 2 * dot_vals( i, j )) / (2 * ls2);
				const double exp_val = exp( -exp_arg );
				const double en_kern = sig2 * exp_val * cut_i * cut_j;
				row[ 0 ] += en_kern;

				// Force kernel.
				const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
				const int atom_index = struc.m_atom_indices[ s ][ j ];

				for (int k = 0; k < n_neigh; k++) {

					const int neighbor_index = struc.m_neighbor_indices[ s ][ c_neigh + k ];
					#ifdef PK_XFLARE_STRESS
						int stress_counter = 0;
					#endif
					const int ind = c_neigh + k;

					for (int comp = 0; comp < 3; comp++) {

						const int force_index = 3 * ind + comp;
						const double cut_derv = struc.m_cutoff_dervs[ s ]( force_index );
						const double f1 = force_dot( i, force_index );
						const double f2 = struc_force_dot( force_index );
						const double f3 = (f1 - f2) / ls2;
						const double force_kern_val = sig2 * exp_val * cut_i * (f3 * cut_j + cut_derv);

						row[ 1 + 3 * neighbor_index + comp ] -= force_kern_val;
						row[ 1 + 3 * atom_index + comp ] += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc.m_neighbor_coordinates[ s ]( ind, comp2 );
								row[ 1 + 3 * struc.m_n_atoms + stress_counter ] -= force_kern_val * coord * vol_inv;
								stress_counter++;
							}
						#endif
					}
				}
			}

			// sparse_index belongs to exactly one species, so no other pass of the s loop writes this row.
			for (int c = 0; c < 1 + struc.m_n_atoms * 3 + 6; c++)
				kern_mat( sparse_index, c ) = row[ c ];
		}
	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_SE_envs_struc );

	return kern_mat;
}




std::vector<CPKLAMatrixD> CXF_SquaredExponential::envs_struc_grad( const CXF_ClusterDescriptor & envs,
	const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) {

	// Define hyperparameters.
	const double sig_new = hyps[ 0 ];
	const double sig2_new = sig_new * sig_new;
	const double ls_new = hyps[ 1 ];
	const double ls2_new = ls_new * ls_new;

	// Check types.
	const int n_types_1 = envs.m_n_types;
	const int n_types_2 = struc.m_n_types;
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::envs_struc_grad(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs.m_n_descriptors;
	const int n_descriptors_2 = struc.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::envs_struc_grad(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );
	CPKLAMatrixD sig_mat = CPKLAMatrixD::Zero( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );
	CPKLAMatrixD ls_mat = CPKLAMatrixD::Zero( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );

	const int n_types = envs.m_n_types;

	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
	#endif

	for (int s = 0; s < n_types; s++) {

		if ((envs.m_descriptors[ s ].GetRows() == 0) || (envs.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products.
		//CPKLAMatrixD dot_vals = envs.descriptors[s] * struc.descriptors[s].transpose();
		//CPKLAMatrixD force_dot = envs.descriptors[s] * struc.descriptor_force_dervs[s].transpose();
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

		// Compute kernels, parallelizing over environments.
		const int n_sparse = envs.m_n_clusters_by_type[ s ];
		const int n_struc = struc.m_n_clusters_by_type[ s ];
		const int c_sparse = envs.m_cumulative_type_count[ s ];

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_sparse; i++) {

			const double norm_i = envs.m_descriptor_norms[ s ]( i );

			// Continue if sparse environment i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double cut_i = envs.m_cutoff_values[ s ]( i );
			const int sparse_index = c_sparse + i;

			for (int j = 0; j < n_struc; j++) {

				const double norm_j = struc.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_j2 = norm_j * norm_j;
				const double cut_j = struc.m_cutoff_values[ s ]( j );

				// Energy kernel.
				const double exp_arg = (norm_i2 + norm_j2 - 2 * dot_vals( i, j )) / (2 * ls2_new);
				const double exp_val = exp( -exp_arg );
				const double en_kern = sig2_new * exp_val * cut_i * cut_j;
				const double sig_derv = 2 * en_kern / sig_new;
				const double ls_derv = 2 * en_kern * exp_arg / ls_new;
				kern_mat( sparse_index, 0 ) += en_kern;
				sig_mat( sparse_index, 0 ) += sig_derv;
				ls_mat( sparse_index, 0 ) += ls_derv;

				// Force kernel.
				const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
				const int atom_index = struc.m_atom_indices[ s ][ j ];

				for (int k = 0; k < n_neigh; k++) {

					const int neighbor_index = struc.m_neighbor_indices[ s ][ c_neigh + k ];
					#ifdef PK_XFLARE_STRESS
						int stress_counter = 0;
					#endif
					const int ind = c_neigh + k;

					for (int comp = 0; comp < 3; comp++) {

						const int force_index = 3 * ind + comp;
						const double cut_derv = struc.m_cutoff_dervs[ s ]( force_index );
						const double f1 = force_dot( i, force_index );
						const double f2 = struc_force_dot( force_index );
						const double f3 = (f1 - f2) / ls2_new;

						const double force_kern_val = sig2_new * exp_val * cut_i * (f3 * cut_j + cut_derv);
						const double sig_force_derv = sig_derv * (f3 + cut_derv / cut_j);
						const double ls_force_derv = ls_derv * (f3 + cut_derv / cut_j) - 2 * en_kern * f3 / ls_new;

						kern_mat( sparse_index, 1 + 3 * neighbor_index + comp ) -= force_kern_val;
						kern_mat( sparse_index, 1 + 3 * atom_index + comp ) += force_kern_val;

						sig_mat( sparse_index, 1 + 3 * neighbor_index + comp ) -= sig_force_derv;
						sig_mat( sparse_index, 1 + 3 * atom_index + comp ) += sig_force_derv;

						ls_mat( sparse_index, 1 + 3 * neighbor_index + comp ) -= ls_force_derv;
						ls_mat( sparse_index, 1 + 3 * atom_index + comp ) += ls_force_derv;

						#ifdef PK_XFLARE_STRESS
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc.m_neighbor_coordinates[ s ]( ind, comp2 );
								kern_mat( sparse_index, 1 + 3 * struc.m_n_atoms + stress_counter ) -=
									force_kern_val * coord * vol_inv;
								sig_mat( sparse_index, 1 + 3 * struc.m_n_atoms + stress_counter ) -=
									sig_force_derv * coord * vol_inv;
								ls_mat( sparse_index, 1 + 3 * struc.m_n_atoms + stress_counter ) -=
									ls_force_derv * coord * vol_inv;
								stress_counter++;
							}
						#endif
					}
				}
			}
		}
	}

	std::vector<CPKLAMatrixD> kernel_gradients;
	kernel_gradients.push_back( kern_mat );
	kernel_gradients.push_back( sig_mat );
	kernel_gradients.push_back( ls_mat );

	return kernel_gradients;
}




CPKLAMatrixD CXF_SquaredExponential::struc_struc( const CXF_DescriptorValues & struc1,
	const CXF_DescriptorValues & struc2, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_SE_struc_struc );

	const double sig2 = hyps[ 0 ] * hyps[ 0 ];
	const double ls2 = hyps[ 1 ] * hyps[ 1 ];

	const int n_elements_1 = 1 + 3 * struc1.m_n_atoms + 6;
	const int n_elements_2 = 1 + 3 * struc2.m_n_atoms + 6;
	CPKLAMatrixD kernel_matrix = CPKLAMatrixD::Zero( m_IN, n_elements_1, n_elements_2 );

	// Check types.
	const int n_types_1 = struc1.m_n_types;
	const int n_types_2 = struc2.m_n_types;
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::struc_struc(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = struc1.m_n_descriptors;
	const int n_descriptors_2 = struc2.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_SquaredExponential::struc_struc(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	#ifdef PK_XFLARE_STRESS
		const double vol_inv_1 = (struc1.m_volume > 0.0) ? 1.0 / struc1.m_volume : 0.0;
		const double vol_inv_2 = (struc2.m_volume > 0.0) ? 1.0 / struc2.m_volume : 0.0;
		const std::vector<int> stress_inds{0, 3, 5};
	#endif

	const double empty_thresh = 1.0e-8;

	for (int s = 0; s < n_types_1; s++) {

		if ((struc1.m_descriptors[ s ].GetRows() == 0) || (struc1.m_descriptors[ s ].GetCols() == 0) ||
			(struc2.m_descriptors[ s ].GetRows() == 0) || (struc2.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products.
		//CPKLAMatrixD dot_vals = struc1.descriptors[s] * struc2.descriptors[s].transpose();
		//CPKLAMatrixD force_dot_1 = struc1.descriptor_force_dervs[s] * struc2.descriptors[s].transpose();
		//CPKLAMatrixD force_dot_2 = struc2.descriptor_force_dervs[s] * struc1.descriptors[s].transpose();
		//CPKLAMatrixD force_force = struc1.descriptor_force_dervs[s] * struc2.descriptor_force_dervs[s].transpose();
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( struc1.m_descriptors[ s ], struc2.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( struc1.m_descriptors[ s ], struc2.m_descriptors[ s ] );
		#endif
		// CPKLAMatrixD force_dot_1 = PK_MatMatMul_NT( struc1.descriptor_force_dervs[s], struc2.descriptors[s] );
		// CPKLAMatrixD force_dot_2 = PK_MatMatMul_NT( struc2.descriptor_force_dervs[s], struc1.descriptors[s] );
		// CPKLAMatrixD force_force = PK_MatMatMul_NT( struc1.descriptor_force_dervs[s], struc2.descriptor_force_dervs[s] );

		#ifdef PK_XFLARE_LOWMEM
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

		const CPKLAVectorD & struc_force_dot_1 = struc1.m_descriptor_force_dots[ s ];
		const CPKLAVectorD & struc_force_dot_2 = struc2.m_descriptor_force_dots[ s ];

		// Compute kernels.
		const int n_struc1 = struc1.m_n_clusters_by_type[ s ];
		const int n_struc2 = struc2.m_n_clusters_by_type[ s ];

		// Thread-safe accumulator matrix.
		std::vector<CPKLAMatrixD> par_mat( n_struc1, CPKLAMatrixD::Zero( m_IN, n_elements_1, n_elements_2 ) );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_struc1; i++) {

			const double norm_i = struc1.m_descriptor_norms[ s ]( i );

			// Continue if atom j has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double cut_i = struc1.m_cutoff_values[ s ]( i );

			for (int j = 0; j < n_struc2; j++) {

				const double norm_j = struc2.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_j2 = norm_j * norm_j;
				const double cut_j = struc2.m_cutoff_values[ s ]( j );

				// Energy kernel.
				const double exp_arg = (norm_i2 + norm_j2 - 2 * dot_vals( i, j )) / (2 * ls2);
				const double exp_val = exp( -exp_arg );
				const double en_kern = sig2 * exp_val * cut_i * cut_j;
				par_mat[ i ]( 0, 0 ) += en_kern;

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
						const double cut_derv_2 = struc2.m_cutoff_dervs[ s ] (force_index );
						const double f1 = force_dot_2( force_index, i );
						const double f2 = struc_force_dot_2( force_index );
						const double f3 = (f1 - f2) / ls2;
						const double force_kern_val = sig2 * exp_val * cut_i * (f3 * cut_j + cut_derv_2);

						// Energy/force.
						par_mat[ i ]( 0, 1 + 3 * neighbor_index + comp ) -= force_kern_val;
						par_mat[ i ]( 0, 1 + 3 * c_ind_2 + comp ) += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							// Energy/stress.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc2.m_neighbor_coordinates[ s ] (ind, comp2 );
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
						const double cut_derv_1 = struc1.m_cutoff_dervs[ s ]( force_index );
						const double f1 = force_dot_1( force_index, j );
						const double f2 = struc_force_dot_1( force_index );
						const double f3 = (f1 - f2) / ls2;
						const double force_kern_val = sig2 * exp_val * cut_j * (f3 * cut_i + cut_derv_1);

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
							const double cut_derv_1 = struc1.m_cutoff_dervs[ s ]( f_ind_1 );

							for (int n = 0; n < 3; n++) {

								const int f_ind_2 = 3 * ind2 + n;
								const double cut_derv_2 = struc2.m_cutoff_dervs[ s ]( f_ind_2 );

								const double v1 = (force_dot_1( f_ind_1, j ) - struc_force_dot_1( f_ind_1 )) / ls2;
								const double v2 = (force_dot_2( f_ind_2, i ) - struc_force_dot_2( f_ind_2 )) / ls2;
								const double v3 = force_force( f_ind_1, f_ind_2 ) / ls2;

								const double v4 = cut_i * cut_derv_2 * v1;
								const double v5 = cut_derv_1 * cut_j * v2;
								const double v6 = cut_i * cut_j * v1 * v2;
								const double v7 = cut_i * cut_j * v3;
								const double v8 = cut_derv_1 * cut_derv_2;

								const double kern_val = sig2 * exp_val * (v4 + v5 + v6 + v7 + v8);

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

	PK_TIMER_STOP_2( XFLARE_KERNEL_SE_struc_struc );

	return kernel_matrix;
}




// One entry of the force_dervs * force_dervs^T product, computed on demand from a cached
// transpose so that the full (3 * n_neighbors)^2 matrix never has to be formed.
static inline double force_force_entry( const double *fdT, size_t n_desc, int a, int b ) {

	const double *p1 = fdT + (size_t)a * n_desc;
	const double *p2 = fdT + (size_t)b * n_desc;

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




CPKLAVectorD CXF_SquaredExponential::self_kernel_struc( const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_SE_self_k_struc );

	// Superseded by the faster route below that ignores off-diagonal kernel values
	//int n_elements = 1 + 3 * struc.n_atoms + 6;
	// CPKLAMatrixD kernel_matrix = struc_struc( struc, struc, hyps );
	//CPKLAVectorD kernel_vector = kernel_matrix.diagonal();
	// CPKLAVectorD kernel_vector = kernel_matrix.GetDiagonalVector();

	const double sig2 = hyps[ 0 ] * hyps[ 0 ];
	const double ls2  = hyps[ 1 ] * hyps[ 1 ];

	const int n_elements = 1 + 3 * struc.m_n_atoms + 6;
	CPKLAVectorD kernel_vector = CPKLAVectorD::Zero( m_IN, n_elements );

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
		const std::vector<int> stress_inds{0, 3, 5};
	#endif

	const double empty_thresh = 1.0e-8;

	const int n_types = struc.m_n_types;

	for (int s = 0; s < n_types; s++) {

		if ((struc.m_descriptors[ s ].GetRows() == 0) || (struc.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products.
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( struc.m_descriptors[ s ], struc.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( struc.m_descriptors[ s ], struc.m_descriptors[ s ] );
		#endif

		#ifdef PK_XFLARE_LOWMEM
			const CPKLAMatrixD force_dervs = struc.m_pDescriptor->compute_force_dervs( struc, s );
		#else
			const CPKLAMatrixD & force_dervs = struc.m_descriptor_force_dervs[ s ];
		#endif

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD force_dot = LA_MatMatMul_NT_Custom( force_dervs, struc.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD force_dot = LA_MatMatMul_NT( force_dervs, struc.m_descriptors[ s ] );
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

		const int n_struc = struc.m_n_clusters_by_type[ s ];

		// Thread-safe accumulator matrix
		CPKLAMatrixD par_mat = CPKLAMatrixD::Zero( m_IN, n_struc, n_elements );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_struc; i++) {

			const double norm_i = struc.m_descriptor_norms[ s ]( i );

			// Continue if atom j has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double cut_i = struc.m_cutoff_values[ s ]( i );

			for (int j = i; j < n_struc; j++) {

				const double norm_j = struc.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const double norm_j2 = norm_j * norm_j;
				const double cut_j = struc.m_cutoff_values[ s ]( j );

				// If we are off-diagonal, double the accumulation
				const double mult_fac = (i == j) ? 1.0 : 2.0;

				// Energy kernel.
				const double exp_arg = (norm_i2 + norm_j2 - 2 * dot_vals( i, j )) / (2 * ls2);
				const double exp_val = exp( -exp_arg );
				const double en_kern = sig2 * exp_val * cut_i * cut_j;
				par_mat( i, 0 ) += mult_fac * en_kern;

				const int n_neigh_1 = struc.m_neighbor_counts[ s ][ i ];
				const int c_neigh_1 = struc.m_cumulative_neighbor_counts[ s ][ i ];
				const int c_ind_1   = struc.m_atom_indices[ s ][ i ];

				const int n_neigh_2 = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh_2 = struc.m_cumulative_neighbor_counts[ s ][ j ];
				const int c_ind_2   = struc.m_atom_indices[ s ][ j ];

				// Force/force and stress/stress diagonal components.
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

						for (int m = 0; m < 3; m++) {

							const int f_ind_1 = 3 * ind1 + m;
							const double cut_derv_1 = struc.m_cutoff_dervs[ s ]( f_ind_1 );

							const int f_ind_2 = 3 * ind2 + m;
							const double cut_derv_2 = struc.m_cutoff_dervs[ s ]( f_ind_2 );

							const double v1 = (force_dot( f_ind_1, j ) - struc_force_dot( f_ind_1 )) / ls2;
							const double v2 = (force_dot( f_ind_2, i ) - struc_force_dot( f_ind_2 )) / ls2;
							#ifdef PK_XFLARE_STRESS
								const double v3 = force_force( f_ind_1, f_ind_2 ) / ls2;
							#else
								const double v3 = force_force_entry( fdT, n_desc, f_ind_1, f_ind_2 ) / ls2;
							#endif

							const double v4 = cut_i * cut_derv_2 * v1;
							const double v5 = cut_derv_1 * cut_j * v2;
							const double v6 = cut_i * cut_j * v1 * v2;
							const double v7 = cut_i * cut_j * v3;
							const double v8 = cut_derv_1 * cut_derv_2;

							const double kern_val = sig2 * exp_val * (v4 + v5 + v6 + v7 + v8);
							const double kern_val_mult = mult_fac * kern_val;

							// Force variance
							if (c_ind_1 == c_ind_2)
								par_mat( i, 1 + c_ind_1 * 3 + m ) += kern_val_mult;
							if (c_ind_1 == n_ind_2)
								par_mat( i, 1 + c_ind_1 * 3 + m ) -= kern_val_mult;
							if (n_ind_1 == c_ind_2)
								par_mat( i, 1 + n_ind_1 * 3 + m ) -= kern_val_mult;
							if (n_ind_1 == n_ind_2)
								par_mat( i, 1 + n_ind_1 * 3 + m ) += kern_val_mult;

							#ifdef PK_XFLARE_STRESS
								// Stress variance
								int stress_ind = stress_inds[ m ];
								for (int p = m; p < 3; p++) {
									const double coord1 = struc.m_neighbor_coordinates[ s ]( ind1, p );
									const double coord2 = struc.m_neighbor_coordinates[ s ]( ind2, p );

									par_mat( i, 1 + 3 * struc.m_n_atoms + stress_ind ) +=
										kern_val_mult * coord1 * coord2 * vol_inv * vol_inv;
									stress_ind++;
								}
							#endif
						}
					}
				}
			}
		}

		// Reduce thread-safe matrix
		for (int i = 0; i < n_struc; i++)
			for (int j = 0; j < n_elements; j++)
				kernel_vector( j ) += par_mat( i, j );

	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_SE_self_k_struc );

	return kernel_vector;
}




void CXF_SquaredExponential::set_hyperparameters( std::vector<double> hyps ) {

	m_sigma = hyps[ 0 ];
	m_ls = hyps[ 1 ];
	m_kernel_hyperparameters = hyps;
}




CPKLAMatrixD CXF_SquaredExponential::compute_mapping_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) {

	UNUSED(gp_model); UNUSED(kernel_index);

	m_IN.pkiprintf_err( "\nCXF_SquaredExponential::compute_mapping_coefficients(): Error: Mapping coefficients are not implemented for the squared exponential kernel.\n\n" );
	PKABORT;
}




CPKLAMatrixD CXF_SquaredExponential::compute_varmap_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) {

	UNUSED(gp_model); UNUSED(kernel_index);

	m_IN.pkiprintf_err( "\nCXF_SquaredExponential::compute_varmap_coefficients(): Error: Mapping coefficients are not implemented for the squared exponential kernel.\n\n" );
	PKABORT;
}




void CXF_SquaredExponential::write_info( std::ofstream & coeff_file ) {

	UNUSED(coeff_file);

	m_IN.pkiprintf_err( "\nCXF_SquaredExponential::write_info(): Error: Not implemented.\n\n" );
	PKABORT;
}




// END  #ifdef PK_BUILD_xxx
#endif




