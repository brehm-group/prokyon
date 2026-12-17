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


#include "dot_product.h"

#include "../descriptors/descriptor.h"
#include "../sparse_gp.h"
#include "../structure.h"

//#include <assert.h>
#include <cmath>
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <stdexcept>




/*
This kernel is k = sigma^2 * ( d_i . d_j )^power, where d_i is the raw descriptor vector of
environment i. It is not normalized, so an environment's prior variance is sigma^2 * ||d_i||^(2*power)
instead of a constant. Every descriptor here is a sum over neighbors, so ||d|| tracks the coordination
number, and that spread propagates:

  - Kuu = D * Kuu_ndp * D exactly, with D = diag( ||d_i||^power ), so the condition number is
    multiplied by ( max||d|| / min||d|| )^(2*power).
  - Local uncertainties carry the same factor and are not comparable to the NDP ones.
  - Kuu_jitter and the sparsification thresholds are absolute constants calibrated against the
    NDP diagonal of sigma^2, so they no longer regularize or discriminate as intended.
  - Uncertainty-driven sparsification then ranks environments by descriptor magnitude rather
    than by novelty, since the prior variance grows with ||d|| however well sampled they are.

A self-normalizing descriptor (B2_Norm is the only one) removes all of this, but the result is
then identical to NormalizedDotProduct on the raw descriptors.
*/
CXF_DotProduct::CXF_DotProduct( CPKInstance & inst ) : CXF_Kernel( inst ) {
}




CXF_DotProduct::CXF_DotProduct( CPKInstance & inst, double sigma, int power ) : CXF_Kernel( inst ) {

	m_sigma = sigma;
	m_sig2 = sigma * sigma;
	m_power = power;
	m_kernel_name = "DotProduct";

	// Set kernel hyperparameters.
	std::vector<double> hyps( 1 );
	hyps[ 0 ] = sigma;
	m_kernel_hyperparameters = hyps;
}




CPKLAMatrixD CXF_DotProduct::envs_envs( const CXF_ClusterDescriptor & envs1, const CXF_ClusterDescriptor & envs2,
	const std::vector<double> & hyps ) {

	// Set square of the signal variance.
	double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	// Check types.
	const int n_types_1 = envs1.m_n_types;
	const int n_types_2 = envs2.m_n_types;

	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_DotProduct::envs_envs(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs1.m_n_descriptors;
	const int n_descriptors_2 = envs2.m_n_descriptors;

	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_DotProduct::envs_envs(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );
	const int n_types = n_types_1;
	const double empty_thresh = 1.0e-8;

	for (int s = 0; s < n_types; s++) {

		if ((envs1.m_descriptors[ s ].GetRows() == 0) || (envs1.m_descriptors[ s ].GetCols() == 0) ||
			(envs2.m_descriptors[ s ].GetRows() == 0) || (envs2.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Why not do envs1.descriptors[s] / envs1.descriptor_norms[s]
		// and then multiply them to get norm_dot matrix directly??
		// Compute dot products. (Should be done in parallel with MKL.)
		//CPKLAMatrixD dot_vals = envs1.descriptors[s] * envs2.descriptors[s].transpose();
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( envs1.m_descriptors[ s ], envs2.m_descriptors[ s ] );
		#else
			CPKLAMatrixD dot_vals = LA_MatMatMul_NT( envs1.m_descriptors[ s ], envs2.m_descriptors[ s ] );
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
				//double norm_ij = norm_i * norm_j;

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const int ind2 = c_sparse_2 + j;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j );

				//if ((norm_dot < 0.0) && (m_power != std::floor( m_power ))) {
				//	m_IN.pkiprintf_err( "\nCXF_DotProduct::envs_envs(): Error: Descriptor dot product %f is negative and the power %f is not an integer, so the kernel is not real-valued.\n\n",
				//		norm_dot, m_power );
				//	PKABORT;
				//}

				kern_mat( ind1, ind2 ) += sig_sq * pow( norm_dot, m_power );
			}
		}
	}

	return kern_mat;
}




std::vector<CPKLAMatrixD> CXF_DotProduct::envs_envs_grad( const CXF_ClusterDescriptor & envs1,
	const CXF_ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	std::vector<CPKLAMatrixD> grad_mats;
	CPKLAMatrixD kern = envs_envs( envs1, envs2, hyps );
	//CPKLAMatrixD grad = 2 * kern / hyps( 0 );
	CPKLAMatrixD grad = LA_MatScale( 2.0 / hyps[ 0 ], kern );
	grad_mats.push_back( kern );
	grad_mats.push_back( grad );
	return grad_mats;
}




std::vector<CPKLAMatrixD> CXF_DotProduct::envs_struc_grad( const CXF_ClusterDescriptor & envs,
	const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) {

	std::vector<CPKLAMatrixD> grad_mats;
	CPKLAMatrixD kern = envs_struc( envs, struc, hyps );
	//CPKLAMatrixD grad = 2 * kern / hyps( 0 );
	CPKLAMatrixD grad = LA_MatScale( 2.0 / hyps[ 0 ], kern );
	grad_mats.push_back( kern );
	grad_mats.push_back( grad );
	return grad_mats;
}




CPKLAMatrixD CXF_DotProduct::envs_struc( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
	const std::vector<double> & hyps ) {

	// Set square of the signal variance.
	double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	// Check types.
	const int n_types_1 = envs.m_n_types;
	const int n_types_2 = struc.m_n_types;

	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_DotProduct::envs_struc(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs.m_n_descriptors;
	const int n_descriptors_2 = struc.m_n_descriptors;

	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_DotProduct::envs_struc(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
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

		// Compute dot products. (Should be done in parallel with MKL.)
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

		//CPKLAVectorD struc_force_dot = struc.descriptor_force_dots[s];

		// Compute kernels. Can parallelize over environments.
		const int n_sparse = envs.m_n_clusters_by_type[ s ];
		const int n_struc = struc.m_n_clusters_by_type[ s ];
		const int c_sparse = envs.m_cumulative_type_count[ s ];

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_sparse; i++) {

			const double norm_i = envs.m_descriptor_norms[ s ]( i );

			// Continue if sparse environment i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const int sparse_index = c_sparse + i;

			for (int j = 0; j < n_struc; j++) {

				const double norm_j = struc.m_descriptor_norms[ s ]( j );
				//double norm_ij = norm_i * norm_j;
				//double norm_ij3 = norm_ij * norm_j * norm_j;

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j ); // / norm_ij;

				//if ((norm_dot < 0.0) && (m_power != std::floor( m_power ))) {
				//	m_IN.pkiprintf_err( "\nCXF_DotProduct::envs_struc(): Error: Descriptor dot product %f is negative and the power %f is not an integer, so the kernel is not real-valued.\n\n",
				//		norm_dot, m_power );
				//	PKABORT;
				//}

				const double dval = (m_power == 0.0) ? 0.0 : m_power * pow( norm_dot, m_power - 1 );
				kern_mat( sparse_index, 0 ) += sig_sq * pow( norm_dot, m_power );

				// Force kernel.
				const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
				const int atom_index = struc.m_atom_indices[ s ][ j ];

				for (int k = 0; k < n_neigh; k++) {

					const int neighbor_index = struc.m_neighbor_indices[ s ][ c_neigh + k ];

					#ifdef PK_XFLARE_STRESS
						int stress_counter = 0;
					#endif

					for (int comp = 0; comp < 3; comp++) {

						const int ind = c_neigh + k;
						const int force_index = 3 * ind + comp;
						const double f1 = force_dot( i, force_index ); // / norm_ij;
						//double f2 = dot_vals( i, j ) * struc_force_dot( force_index ) / norm_ij3;
						const double f3 = f1; // - f2;
						const double force_kern_val = sig_sq * dval * f3;

						kern_mat( sparse_index, 1 + 3 * neighbor_index + comp ) -= force_kern_val;
						kern_mat( sparse_index, 1 + 3 * atom_index + comp ) += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc.m_neighbor_coordinates[ s ]( ind, comp2 );
								kern_mat( sparse_index, 1 + 3 * struc.m_n_atoms + stress_counter ) -= force_kern_val * coord * vol_inv;
								stress_counter++;
							}
						#endif
					}
				}
			}
		}
	}

	return kern_mat;
}




CPKLAMatrixD CXF_DotProduct::struc_struc( const CXF_DescriptorValues & struc1, const CXF_DescriptorValues & struc2,
	const std::vector<double> & hyps ) {

	//throw std::logic_error( "struc_struc kernel for DotProduct is not implemented" );

	// Set square of the signal variance.
	double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	const int n_elements_1 = 1 + 3 * struc1.m_n_atoms + 6;
	const int n_elements_2 = 1 + 3 * struc2.m_n_atoms + 6;
	CPKLAMatrixD kernel_matrix = CPKLAMatrixD::Zero( m_IN, n_elements_1, n_elements_2 );

	// Check types.
	const int n_types_1 = struc1.m_n_types;
	const int n_types_2 = struc2.m_n_types;
	//bool type_check = (n_types_1 == n_types_2);

	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_DotProduct::struc_struc(): Error: n_types_1 != n_types_2).\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = struc1.m_n_descriptors;
	const int n_descriptors_2 = struc2.m_n_descriptors;

	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_DotProduct::struc_struc(): Error: n_descriptors_1 != n_descriptors_2).\n\n" );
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
			CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( struc1.m_descriptors[ s ], struc2.m_descriptors[ s ] );
		#else
			CPKLAMatrixD dot_vals = LA_MatMatMul_NT( struc1.m_descriptors[ s ], struc2.m_descriptors[ s ] );
		#endif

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

		// CPKLAMatrixD force_dot_1 = LA_MatMatMul_NT( struc1.descriptor_force_dervs[s], struc2.descriptors[s] );
		// CPKLAMatrixD force_dot_2 = LA_MatMatMul_NT( struc2.descriptor_force_dervs[s], struc1.descriptors[s] );
		// CPKLAMatrixD force_force = LA_MatMatMul_NT( struc1.descriptor_force_dervs[s], struc2.descriptor_force_dervs[s] );

		//CPKLAVectorD struc_force_dot_1 = struc1.descriptor_force_dots[s];
		//CPKLAVectorD struc_force_dot_2 = struc2.descriptor_force_dots[s];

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

			// double norm_i2 = norm_i * norm_i;
			// double norm_i3 = norm_i2 * norm_i;

			for (int j = 0; j < n_struc2; j++) {

				const double norm_j = struc2.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				// double norm_j2 = norm_j * norm_j;
				// double norm_j3 = norm_j2 * norm_j;
				// double norm_ij = norm_i * norm_j;

				// Energy/energy kernel.
				const double norm_dot = dot_vals( i, j ); // / norm_ij;

				//if ((norm_dot < 0.0) && (m_power != std::floor( m_power ))) {
				//	m_IN.pkiprintf_err( "\nCXF_DotProduct::struc_struc(): Error: Descriptor dot product %f is negative and the power %f is not an integer, so the kernel is not real-valued.\n\n",
				//		norm_dot, m_power );
				//	PKABORT;
				//}

				// A zero prefactor (power 0 or 1) means the derivative vanishes identically, so the
				// negative exponent must not be evaluated: 0 * pow( 0, -1 ) is NaN, not 0.
				// Only 1 < power < 2 makes c1 genuinely diverge as norm_dot -> 0. The threshold is
				// relative to norm_i * norm_j because norm_dot here is an unnormalized dot product.
				const double c1_prefactor = (m_power - 1) * m_power;

				if ((c1_prefactor != 0.0) && (m_power < 2) && (std::fabs( norm_dot ) < empty_thresh * norm_i * norm_j)) {
					m_IN.pkiprintf_err( "\nCXF_DotProduct::struc_struc(): Error: Dot product of descriptors is 0, and the negative power function in force-force kernel diverges.\n\n" );
					PKABORT;
				}

				const double c1 = (c1_prefactor == 0.0) ? 0.0 : c1_prefactor * pow( norm_dot, m_power - 2 );
				const double c2 = (m_power == 0.0)        ? 0.0 : m_power * pow( norm_dot, m_power - 1 );
				par_mat[ i ]( 0, 0 ) += sig_sq * pow( norm_dot, m_power );

				const int n_neigh_1 = struc1.m_neighbor_counts[ s ][ i ];
				const int c_neigh_1 = struc1.m_cumulative_neighbor_counts[ s] [ i ];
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
						// double f1 = force_dot_2( force_index, i ) / norm_ij;
						// double f2 = dot_vals( i, j ) * struc_force_dot_2( force_index ) / (norm_i * norm_j3);
						// double f3 = f1 - f2;
						const double f3 = force_dot_2( force_index, i );
						const double force_kern_val = sig_sq * c2 * f3;

						// Energy/force.
						par_mat[ i ]( 0, 1 + 3 * neighbor_index + comp ) -= force_kern_val;
						par_mat[ i ]( 0, 1 + 3 * c_ind_2 + comp ) += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							// Energy/stress.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc2.m_neighbor_coordinates[ s ]( ind, comp2 );
								par_mat[ i ]( 0, 1 + 3 * struc2.m_n_atoms + stress_counter ) -= force_kern_val * coord * vol_inv_2;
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
						// double f1 = force_dot_1( force_index, j ) / norm_ij;
						// double f2 = dot_vals( i, j ) * struc_force_dot_1( force_index ) / (norm_j * norm_i3);
						// double f3 = f1 - f2;
						const double f3 = force_dot_1( force_index, j );
						const double force_kern_val = sig_sq * c2 * f3;

						// Force/energy.
						par_mat[ i ]( 1 + 3 * neighbor_index + comp, 0 ) -= force_kern_val;
						par_mat[ i ]( 1 + 3 * c_ind_1 + comp, 0 ) += force_kern_val;

						#ifdef PK_XFLARE_STRESS
							// Stress/energy.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc1.m_neighbor_coordinates[ s ]( ind, comp2 );
								par_mat[ i ]( 1 + 3 * struc1.m_n_atoms + stress_counter, 0 ) -= force_kern_val * coord * vol_inv_1;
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
								// double v1 = force_dot_1( f_ind_1, j ) / norm_ij - norm_dot * struc_force_dot_1( f_ind_1 ) / norm_i2;
								// double v2 = force_dot_2( f_ind_2, i ) / norm_ij - norm_dot * struc_force_dot_2( f_ind_2 ) / norm_j2;
								// double v3 = force_force( f_ind_1, f_ind_2 ) / norm_ij;
								// double v4 = struc_force_dot_1( f_ind_1 ) * force_dot_2( f_ind_2, i ) / (norm_i3 * norm_j);
								// double v5 = struc_force_dot_2( f_ind_2 ) * force_dot_1( f_ind_1, j ) / (norm_i * norm_j3);
								// double v6 = struc_force_dot_1( f_ind_1 ) * struc_force_dot_2( f_ind_2 ) * norm_dot / (norm_i2 * norm_j2);

								// double kern_val = sig_sq * (c1 * v1 * v2 + c2 * (v3 - v4 - v5 + v6));

								const double v1 = force_dot_1( f_ind_1, j );
								const double v2 = force_dot_2( f_ind_2, i );
								const double v3 = force_force( f_ind_1, f_ind_2 );

								const double kern_val = sig_sq * (c1 * v1 * v2 + c2 * v3);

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
										double coord1 = struc1.m_neighbor_coordinates[ s ]( ind1, p );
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

	return kernel_matrix;
}




CPKLAVectorD CXF_DotProduct::self_kernel_struc( const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) {

	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	const int n_elements = 1 + 3 * struc.m_n_atoms + 6;
	CPKLAVectorD kernel_vector = CPKLAVectorD::Zero( m_IN, n_elements );

	const int n_types = struc.m_n_types;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
		const double vol_inv_sq = vol_inv * vol_inv;
	#endif

	for (int s = 0; s < n_types; s++) {

		if ((struc.m_descriptors[ s ].GetRows() == 0) || (struc.m_descriptors[ s ].GetCols() == 0))
			continue;

		// Compute dot products. (Should be done in parallel with MKL.)
		//CPKLAMatrixD dot_vals = struc.descriptors[s] * struc.descriptors[s].transpose();
		//CPKLAMatrixD force_dot = struc.descriptor_force_dervs[s] * struc.descriptors[s].transpose();
		//CPKLAMatrixD force_force = struc.descriptor_force_dervs[s] * struc.descriptor_force_dervs[s].transpose();

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( struc.m_descriptors[ s ], struc.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( struc.m_descriptors[ s ], struc.m_descriptors[ s ] );
		#endif
		// CPKLAMatrixD force_dot = PK_MatMatMul_NT( struc.descriptor_force_dervs[s], struc.descriptors[s] );
		// CPKLAMatrixD force_force = PK_MatMatMul_NT( struc.descriptor_force_dervs[s], struc.descriptor_force_dervs[s] );

		#ifdef PK_XFLARE_LOWMEM
			const CPKLAMatrixD force_dervs = struc.m_pDescriptor->compute_force_dervs( struc, s );
		#else
			const CPKLAMatrixD & force_dervs = struc.m_descriptor_force_dervs[ s ];
		#endif

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD force_dot   = LA_MatMatMul_NT_Custom( force_dervs, struc.m_descriptors[ s ] );
		#else
			const CPKLAMatrixD force_dot   = LA_MatMatMul_NT( force_dervs, struc.m_descriptors[ s ] );
		#endif

		const CPKLAMatrixD force_force = LA_MatMatMul_NT( force_dervs, force_dervs );

		//CPKLAVectorD struc_force_dot = struc.descriptor_force_dots[s];

		// Compute kernels.
		const int n_struc = struc.m_n_clusters_by_type[ s ];

		// TODO: Parallelize.
		CPKLAMatrixD par_mat = CPKLAMatrixD::Zero( m_IN, n_struc, n_elements );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_struc; i++) {

			const double norm_i = struc.m_descriptor_norms[ s ]( i );

			// Continue if atom i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			// double norm_i2 = norm_i * norm_i;
			// double norm_i3 = norm_i2 * norm_i;

			for (int j = i; j < n_struc; j++) {

				const double norm_j = struc.m_descriptor_norms[ s ]( j );

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				//double mult_fac;
				//if (i == j)
				//	mult_fac = 1;
				//else
				//	mult_fac = 2;

				const double mult_fac = (i == j) ? 1 : 2;

				// double norm_j2 = norm_j * norm_j;
				// double norm_j3 = norm_j2 * norm_j;
				// double norm_ij = norm_i * norm_j;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j ); // / norm_ij;

				//if ((norm_dot < 0.0) && (m_power != std::floor( m_power ))) {
				//	m_IN.pkiprintf_err( "\nCXF_DotProduct::self_kernel_struc(): Error: Descriptor dot product %f is negative and the power %f is not an integer, so the kernel is not real-valued.\n\n",
				//		norm_dot, m_power );
				//	PKABORT;
				//}

				const double c1_prefactor = (m_power - 1) * m_power;

				if ((c1_prefactor != 0.0) && (m_power < 2) && (std::fabs( norm_dot ) < empty_thresh * norm_i * norm_j)) {
					m_IN.pkiprintf_err( "\nCXF_DotProduct::self_kernel_struc(): Error: Dot product of descriptors is 0, and the negative power function in force-force kernel diverges.\n\n" );
					PKABORT;
				}

				const double c1 = (c1_prefactor == 0.0) ? 0.0 : c1_prefactor * pow( norm_dot, m_power - 2 );
				const double c2 = (m_power == 0.0)      ? 0.0 : m_power * pow( norm_dot, m_power - 1 );
				par_mat( i, 0 ) += sig_sq * mult_fac * pow( norm_dot, m_power );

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

						#ifdef PK_XFLARE_STRESS
							int stress_counter = 0;
						#endif

						for (int m = 0; m < 3; m++) {

							const int f_ind_1 = 3 * ind1 + m;
							const int f_ind_2 = 3 * ind2 + m;
							// double v1 = force_dot(f_ind_1, j) / norm_ij - norm_dot * struc_force_dot(f_ind_1) / norm_i2;
							// double v2 = force_dot(f_ind_2, i) / norm_ij - norm_dot * struc_force_dot(f_ind_2) / norm_j2;
							// double v3 = force_force(f_ind_1, f_ind_2) / norm_ij;
							// double v4 = struc_force_dot(f_ind_1) * force_dot(f_ind_2, i) / (norm_i3 * norm_j);
							// double v5 = struc_force_dot(f_ind_2) * force_dot(f_ind_1, j) / (norm_i * norm_j3);
							// double v6 = struc_force_dot(f_ind_1) * struc_force_dot(f_ind_2) * norm_dot / (norm_i2 * norm_j2);

							// double kern_val = sig_sq * mult_fac * (c1 * v1 * v2 + c2 * (v3 - v4 - v5 + v6));

							const double v1 = force_dot( f_ind_1, j );
							const double v2 = force_dot( f_ind_2, i );
							const double v3 = force_force( f_ind_1, f_ind_2 );

							const double kern_val = sig_sq * mult_fac * (c1 * v1 * v2 + c2 * v3);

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

	return kernel_vector;
}




std::vector<CPKLAMatrixD> CXF_DotProduct::Kuu_grad( const CXF_ClusterDescriptor & envs, const CPKLAMatrixD & Kuu,
	const std::vector<double> & new_hyps ) {

	UNUSED(envs);

	std::vector<CPKLAMatrixD> kernel_gradients;

	// Compute Kuu.
	//CPKLAMatrixD Kuu_new = Kuu * (new_hyps(0) * new_hyps(0) / sig2);
	const CPKLAMatrixD Kuu_new = LA_MatScale( new_hyps[ 0 ] * new_hyps[ 0 ] / m_sig2, Kuu );
	kernel_gradients.push_back( Kuu_new );

	// Compute sigma gradient.
	//CPKLAMatrixD sigma_gradient = Kuu * (2 * new_hyps(0) / sig2);
	const CPKLAMatrixD sigma_gradient = LA_MatScale( 2.0 * new_hyps[ 0 ] / m_sig2, Kuu );
	kernel_gradients.push_back( sigma_gradient );

	return kernel_gradients;
}




std::vector<CPKLAMatrixD> CXF_DotProduct::Kuf_grad( const CXF_ClusterDescriptor & envs,
	const std::vector<const CXF_Structure*> & strucs, int kernel_index, const CPKLAMatrixD & Kuf,
	const std::vector<double> & new_hyps ) {

	UNUSED(strucs); UNUSED(kernel_index); UNUSED(envs);

	std::vector<CPKLAMatrixD> kernel_gradients;

	// Compute Kuf.
	//CPKLAMatrixD Kuf_new = Kuf * (new_hyps(0) * new_hyps(0) / sig2);
	const CPKLAMatrixD Kuf_new = LA_MatScale( new_hyps[ 0 ] * new_hyps[ 0 ] / m_sig2, Kuf );
	kernel_gradients.push_back( Kuf_new );

	// Compute sigma gradient.
	//CPKLAMatrixD sigma_gradient = Kuf * (2 * new_hyps(0) / sig2);
	const CPKLAMatrixD sigma_gradient = LA_MatScale( 2.0 * new_hyps[ 0 ] / m_sig2, Kuf );
	kernel_gradients.push_back( sigma_gradient );

	return kernel_gradients;
}




void CXF_DotProduct::set_hyperparameters( std::vector<double> new_hyps ) {

	m_sigma = new_hyps[ 0 ];
	m_sig2 = m_sigma * m_sigma;
	m_kernel_hyperparameters = new_hyps;
}




CPKLAMatrixD CXF_DotProduct::compute_mapping_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) {

	// Assumes there is at least one sparse environment stored in the sparse GP.

	CPKLAMatrixD mapping_coeffs( m_IN );

	if (m_power == 1) {
		mapping_coeffs = compute_map_coeff_pow1( gp_model, kernel_index );
	} else if (m_power == 2) {
		mapping_coeffs = compute_map_coeff_pow2( gp_model, kernel_index );
	} else {
		m_IN.pkiprintf_err( "\nCXF_DotProduct::compute_mapping_coefficients(): Error: Mapping coefficients of the dot product kernel are implemented for power 1 or 2 only.\n\n" );
		PKABORT;
	}

	return mapping_coeffs;
}




CPKLAMatrixD CXF_DotProduct::compute_map_coeff_pow1( const CXF_SparseGP & gp_model, int kernel_index ) {

	// Initialize beta vector.
	const int p_size = gp_model.m_sparse_descriptors[ kernel_index ].m_n_descriptors;
	const int beta_size = p_size;
	const int n_species = gp_model.m_sparse_descriptors[ kernel_index ].m_n_types;
	//int n_sparse = gp_model.sparse_descriptors[kernel_index].n_clusters;
	CPKLAMatrixD mapping_coeffs = CPKLAMatrixD::Zero( m_IN, n_species, beta_size );
	const double empty_thresh = 1.0e-8;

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
				const double p_ik = p_current( k ); // / p_norm;
				mapping_coeffs( i, beta_count ) += m_sig2 * p_ik * alpha_val;
				beta_count++;
			}
		}
	}

	return mapping_coeffs;
}




CPKLAMatrixD CXF_DotProduct::compute_map_coeff_pow2( const CXF_SparseGP & gp_model, int kernel_index ) {

	// Initialize beta vector.
	const int p_size = gp_model.m_sparse_descriptors[ kernel_index ].m_n_descriptors;
	const int beta_size = p_size * (p_size + 1) / 2;
	const int n_species = gp_model.m_sparse_descriptors[ kernel_index ].m_n_types;
	//int n_sparse = gp_model.sparse_descriptors[kernel_index].n_clusters;
	CPKLAMatrixD mapping_coeffs = CPKLAMatrixD::Zero( m_IN, n_species, beta_size );
	const double empty_thresh = 1.0e-8;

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

				const double p_ik = p_current( k ); // / p_norm;

				// Second loop over descriptor values.
				for (int l = k; l < p_size; l++) {

					const double p_il = p_current( l ); // / p_norm;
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




CPKLAMatrixD CXF_DotProduct::compute_varmap_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) {

	// Assumes there is at least one sparse environment stored in the sparse GP.

	CPKLAMatrixD mapping_coeffs( m_IN );

	if (m_power != 1) {
		m_IN.pkiprintf_err( "\nCXF_DotProduct::compute_varmap_coefficients(): Error: Mapping coefficients of the normalized dot product kernel are implemented for power 1 only.\n\n" );
		PKABORT;
	}

	//double empty_thresh = 1.0e-8;

	// Initialize beta vector.
	const int p_size = gp_model.m_sparse_descriptors[ kernel_index ].m_n_descriptors;
	//int beta_size = p_size * (p_size + 1) / 2;
	const int n_species = gp_model.m_sparse_descriptors[ kernel_index ].m_n_types;
	//int n_sparse = gp_model.sparse_descriptors[kernel_index].n_clusters;
	mapping_coeffs = CPKLAMatrixD::Zero( m_IN, n_species, p_size * p_size ); // can be reduced by symmetry
	//double jitter_root = pow(gp_model.Kuu_jitter, 0.5);
	const double jitter_root = sqrt( gp_model.m_Kuu_jitter );

	// Get alpha index.

	//int alpha_ind = 0;
	//for (int i = 0; i < kernel_index; i++)
	//	alpha_ind += gp_model.sparse_descriptors[i].n_clusters;

	// Loop over types.
	for (int s = 0; s < n_species; s++) {

		const int n_types = gp_model.m_sparse_descriptors[ kernel_index ].m_n_clusters_by_type[ s ];
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD pi = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptors[ s ].ToMatrixD();
		#else
			const CPKLAMatrixD pi = gp_model.m_sparse_descriptors[ kernel_index ].m_descriptors[ s ];
		#endif
		CPKLAMatrixD A = CPKLAMatrixD::Zero( m_IN, p_size + n_types, n_types );

		//A.block(0, 0, p_size, n_types) = pi.transpose();
		//A.block(p_size, 0, n_types, n_types) = jitter_root * CPKLAMatrixD::Identity(n_types, n_types) / sigma;

		A.AssignBlock( pi.Transpose(), p_size, n_types, 0, 0, 0, 0 );
		// sqrt( jitter * sigma^2 ) / sigma, as Kuu_jitter is relative to sigma^2
		A.AssignBlock( LA_MatScale( jitter_root, CPKLAMatrixD::Identity( m_IN, n_types, n_types ) ), n_types, n_types, 0, 0, p_size, 0 );

		//Eigen::HouseholderQR<CPKLAMatrixD> qr(A);
		//CPKLAMatrixD Q = qr.householderQ(); // (p_size + n_types, n_types)
		CPKLAMatrixD Q = A.HouseholderQ();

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




void CXF_DotProduct::write_info( std::ofstream & coeff_file ) {

	coeff_file << std::fixed << std::setprecision( 0 );
	coeff_file << m_power << " DotProduct\n";
}




// END  #ifdef PK_BUILD_xxx
#endif


