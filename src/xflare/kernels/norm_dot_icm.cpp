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


#include "norm_dot_icm.h"

#include "../descriptors/descriptor.h"
#include "../sparse_gp.h"
#include "../structure.h"

#include <algorithm>
//#include <assert.h>
#include <cmath>
#include <iostream>




CXF_NormalizedDotProduct_ICM::CXF_NormalizedDotProduct_ICM( CPKInstance & inst )
	: CXF_Kernel( inst ), m_icm_coeffs( m_IN ) {
}




/**
 * @brief Intrinsic Coregionalization Model (ICM) variant of the Normalized Dot Product (NDP) kernel.
 *
 * Unlike the standard NDP which treats chemical species independently, the ICM variant explicitly
 * models cross-species covariances. It introduces a species-dependent coregionalization matrix (B),
 * which assigns a learnable weight to each cross-species block of the covariance matrix.
 *
 * K = sigma^2 * B_{s1, s2} * (normalized_dot_product)^power
 *
 * Physically, this allows the model to share local geometric information across different elements.
 * Consequently, reference local environments from one species can help the model predict forces on
 * another species.
 *
 * @note The coregionalization coefficients are (probably) initialized as an Identity matrix (?)
 * (defaulting to isolated species) and are optimized alongside the kernel hyperparameters.
 *
 * @note The matrix B is commonly parameterized as B = LL^T using the Cholesky decomposition,
 * with L ∈ R^{T×r} and r being the rank of B, in order to guarantee positive-semidefiniteness
 * (See section 2.2 of reference [1]).
 *
 * [1] https://papers.nips.cc/paper/2007/hash/66368270ffd51418ec58bd793f2d9b1b-Abstract.html
 */
CXF_NormalizedDotProduct_ICM::CXF_NormalizedDotProduct_ICM( CPKInstance & inst, double sigma, int power,
		CPKLAMatrixD icm_coeffs ) : CXF_Kernel( inst ), m_icm_coeffs( m_IN ) {

	m_sigma = sigma;
	m_sig2 = sigma * sigma;
	m_power = power;
	m_icm_coeffs = icm_coeffs;
	m_kernel_name = "NormalizedDotProduct_ICM";

	// Set kernel hyperparameters.
	m_no_types = icm_coeffs.GetRows();
	m_n_icm_coeffs = m_no_types * (m_no_types + 1) / 2;
	std::vector<double> hyps( 1 + m_n_icm_coeffs, 0 );
	hyps[ 0 ] = sigma;
	int icm_counter = 0;
	for (int i = 0; i < m_no_types; i++) {
		for (int j = i; j < m_no_types; j++) {
			hyps[ 1 + icm_counter ] = icm_coeffs( i, j );
			icm_counter++;
		}
	}
	m_kernel_hyperparameters = hyps;
}




CPKLAMatrixD CXF_NormalizedDotProduct_ICM::envs_envs( const CXF_ClusterDescriptor & envs1,
	const CXF_ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_ICM_envs_envs );

	// Set square of the signal variance.
	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	// Check types.
	const int n_types_1 = envs1.m_n_types;
	const int n_types_2 = envs2.m_n_types;
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::envs_envs(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs1.m_n_descriptors;
	const int n_descriptors_2 = envs2.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::envs_envs(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );
	const int n_types = n_types_1;
	const double empty_thresh = 1.0e-8;

	for (int s1 = 0; s1 < n_types; s1++) {

		for (int s2 = 0; s2 < n_types; s2++) {

			if ((envs1.m_descriptors[ s1 ].GetRows() == 0) || (envs1.m_descriptors[ s1 ].GetCols() == 0) ||
				(envs2.m_descriptors[ s2 ].GetRows() == 0) || (envs2.m_descriptors[ s2 ].GetCols() == 0))
				continue;

			const int icm_index = get_icm_index( s1, s2, n_types );
			const double icm_val = hyps[ 1 + icm_index ];

			// Compute dot products. (Should be done in parallel with MKL.)
			//CPKLAMatrixD dot_vals = envs1.descriptors[s1] * envs2.descriptors[s2].transpose();
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( envs1.m_descriptors[ s1 ], envs2.m_descriptors[ s2 ] );
			#else
				const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( envs1.m_descriptors[ s1 ], envs2.m_descriptors[ s2 ] );
			#endif

			// Compute kernels.
			const int n_sparse_1 = envs1.m_n_clusters_by_type[ s1 ];
			const int c_sparse_1 = envs1.m_cumulative_type_count[ s1 ];
			const int n_sparse_2 = envs2.m_n_clusters_by_type[ s2 ];
			const int c_sparse_2 = envs2.m_cumulative_type_count[ s2 ];

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_sparse_1; i++) {

				const double norm_i = envs1.m_descriptor_norms[ s1 ]( i );

				// Continue if sparse environment i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				const int ind1 = c_sparse_1 + i;

				for (int j = 0; j < n_sparse_2; j++) {

					const double norm_j = envs2.m_descriptor_norms[ s2 ]( j );
					const double norm_ij = norm_i * norm_j;

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					const int ind2 = c_sparse_2 + j;

					// Energy kernel.
					const double norm_dot = dot_vals( i, j ) / norm_ij;
					const double kern_val = sig_sq * icm_val * pow( norm_dot, m_power );
					kern_mat( ind1, ind2 ) += kern_val;
				}
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_ICM_envs_envs );

	return kern_mat;
}




/*
std::vector<CPKLAMatrixD> NormalizedDotProduct_ICM::envs_envs_grad( const ClusterDescriptor & envs1,
		const ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	std::vector<CPKLAMatrixD> grad_mats;

	CPKLAMatrixD kern = envs_envs( envs1, envs2, hyps );
	CPKLAMatrixD grad = PK_MatScale( 2.0 / hyps[0], kern );

	grad_mats.push_back( kern );
	grad_mats.push_back( grad );

	// Initialize ICM gradients.
	CPKLAMatrixD init_mat = CPKLAMatrixD::Zero(envs1.n_clusters, envs2.n_clusters);
	std::vector<CPKLAMatrixD> icm_mats;

	for (int i = 0; i < n_icm_coeffs; i++)
		icm_mats.push_back(init_mat);

	int n_types = envs1.n_types;

	for (int s1 = 0; s1 < n_types; s1++) {

		int n_sparse_1 = envs1.n_clusters_by_type[s1];
		int c_sparse_1 = envs1.cumulative_type_count[s1];

		for (int s2 = 0; s2 < n_types; s2++) {

			int n_sparse_2 = envs2.n_clusters_by_type[s2];
			int c_sparse_2 = envs2.cumulative_type_count[s2];

			int icm_index = get_icm_index(s1, s2, n_types);
			double icm_val = hyps[1 + icm_index];

			// If an ICM coefficient is ever set exactly to 0, this function will throw a Divide-By-Zero NaN error!
			//icm_mats[icm_index].block(c_sparse_1, c_sparse_2, n_sparse_1, n_sparse_2) = kern.block(c_sparse_1, c_sparse_2, n_sparse_1, n_sparse_2) / icm_val;
			icm_mats[icm_index].AssignBlock_Scale( kern, 1.0/icm_val, n_sparse_1, n_sparse_2, c_sparse_1, c_sparse_2, c_sparse_1, c_sparse_2 );
		}
	}

	for (int i = 0; i < n_icm_coeffs; i++)
		grad_mats.push_back(icm_mats[i]);

	return grad_mats;
}
*/




std::vector<CPKLAMatrixD> CXF_NormalizedDotProduct_ICM::envs_envs_grad( const CXF_ClusterDescriptor & envs1,
	const CXF_ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	std::vector<CPKLAMatrixD> grad_mats;

	const double sig = hyps[ 0 ];
	const double sig_sq = sig * sig;
	const double empty_thresh = 1.0e-8;

	const int n_types = envs1.m_n_types;

	// Check types
	if (envs1.m_n_types != envs2.m_n_types) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::envs_envs_grad(): Error: envs1.m_n_types != envs2.m_n_types.\n\n" );
		PKABORT;
	}

	// Check descriptor size
	if (envs1.m_n_descriptors != envs2.m_n_descriptors) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::envs_envs_grad(): Error: envs1.m_n_descriptors != envs2.m_n_descriptors.\n\n" );
		PKABORT;
	}

	// Initialize the base kernel matrix and the gradient matrices
	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );
	CPKLAMatrixD sig_mat  = CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters );
	std::vector<CPKLAMatrixD> icm_mats( m_n_icm_coeffs, CPKLAMatrixD::Zero( m_IN, envs1.m_n_clusters, envs2.m_n_clusters ) );

	for (int s1 = 0; s1 < n_types; s1++) {

		for (int s2 = 0; s2 < n_types; s2++) {

			if ((envs1.m_descriptors[ s1 ].GetRows() == 0) || (envs1.m_descriptors[ s1 ].GetCols() == 0) ||
				(envs2.m_descriptors[ s2 ].GetRows() == 0) || (envs2.m_descriptors[ s2 ].GetCols() == 0))
				continue;

			// Map the specific (s1, s2) pair to its hyperparameter index
			const int icm_index = get_icm_index( s1, s2, n_types );
			const double icm_val = hyps[ 1 + icm_index ];

			// Compute dot products for this species block
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( envs1.m_descriptors[ s1 ], envs2.m_descriptors[ s2 ] );
			#else
				CPKLAMatrixD dot_vals = LA_MatMatMul_NT( envs1.m_descriptors[ s1 ], envs2.m_descriptors[ s2 ] );
			#endif

			// Compute kernels
			const int n_sparse_1 = envs1.m_n_clusters_by_type[ s1 ];
			const int c_sparse_1 = envs1.m_cumulative_type_count[ s1 ];
			const int n_sparse_2 = envs2.m_n_clusters_by_type[ s2 ];
			const int c_sparse_2 = envs2.m_cumulative_type_count[ s2 ];

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_sparse_1; i++) {

				const double norm_i = envs1.m_descriptor_norms[ s1 ]( i );

				// Continue if atom i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				const int sparse_index_1 = c_sparse_1 + i;

				for (int j = 0; j < n_sparse_2; j++) {

					const double norm_j = envs2.m_descriptor_norms[ s2 ]( j );

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					const int sparse_index_2 = c_sparse_2 + j;

					const double norm_ij = norm_i * norm_j;
					const double norm_dot = dot_vals( i, j ) / norm_ij;

					const double dot_pow = pow( norm_dot, m_power );

					// Accumulate Base Kernel: K = sig^2 * B * (dot)^p
					kern_mat( sparse_index_1, sparse_index_2 ) += sig_sq * icm_val * dot_pow;

					// Accumulate Sigma Gradient: dK/d(sig) = 2 * sig * B * (dot)^p
					sig_mat( sparse_index_1, sparse_index_2 ) += 2.0 * sig * icm_val * dot_pow;

					// Accumulate ICM Gradient: dK/dB = sig^2 * (dot)^p
					icm_mats[ icm_index ]( sparse_index_1, sparse_index_2 ) += sig_sq * dot_pow;

				} // j
			} // i
		} // s2
	} // s1

	// Pack all the matrices into the final vector in the correct order
	grad_mats.push_back( kern_mat ); // Index 0: Base Kernel
	grad_mats.push_back( sig_mat );  // Index 1: Sigma Gradient

	for (int i = 0; i < m_n_icm_coeffs; i++)
		grad_mats.push_back( icm_mats[ i ] ); // Indices 2+: ICM Coefficients Gradients

	return grad_mats;
}




std::vector<CPKLAMatrixD> CXF_NormalizedDotProduct_ICM::envs_struc_grad( const CXF_ClusterDescriptor & envs,
	const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) {

	// Set square of the signal variance.
	const double sig_new = hyps[ 0 ];
	const double sig_sq = sig_new * sig_new;

	// Check types.
	const int n_types_1 = envs.m_n_types;
	const int n_types_2 = struc.m_n_types;
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::envs_struc_grad(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs.m_n_descriptors;
	const int n_descriptors_2 = struc.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::envs_struc_grad(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD init_mat = CPKLAMatrixD::Zero( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );
	CPKLAMatrixD kern_mat = init_mat;
	std::vector<CPKLAMatrixD> icm_mats;

	for (int i = 0; i < m_n_icm_coeffs; i++)
		icm_mats.push_back( init_mat );

	const int n_types = envs.m_n_types;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
	#endif

	// s2 outermost: the force derivatives of a structure species depend on s2 alone, so this
	// reconstructs them once instead of once per (s1, s2) pair.
	for (int s2 = 0; s2 < n_types; s2++) {

		if ((struc.m_descriptors[ s2 ].GetRows() == 0) || (struc.m_descriptors[ s2 ].GetCols() == 0))
			continue;

		#ifdef PK_XFLARE_LOWMEM
			// Reconstructed lazily: once per s2, and not at all when no s1 block survives the
			// tests below (an empty sparse set, or an all-zero row of B).
			CPKLAMatrixD force_dervs_2( m_IN );
			bool have_dervs_2 = false;
		#else
			const CPKLAMatrixD & force_dervs_2 = struc.m_descriptor_force_dervs[ s2 ];
		#endif

		const CPKLAVectorD & struc_force_dot = struc.m_descriptor_force_dots[ s2 ];

		const int n_struc = struc.m_n_clusters_by_type[ s2 ];

		for (int s1 = 0; s1 < n_types; s1++) {

			if ((envs.m_descriptors[ s1 ].GetRows() == 0) || (envs.m_descriptors[ s1 ].GetCols() == 0))
				continue;

			const int icm_index = get_icm_index( s1, s2, n_types );
			const double icm_val = hyps[ 1 + icm_index ];

			#ifdef PK_XFLARE_LOWMEM
				if (!have_dervs_2) {
					force_dervs_2 = struc.m_pDescriptor->compute_force_dervs( struc, s2 );
					have_dervs_2 = true;
				}
			#endif

			// Compute dot products. (Should be done in parallel with MKL.)
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixD dot_vals  = LA_MatMatMul_NT_Custom( envs.m_descriptors[ s1 ], struc.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot = LA_MatMatMul_NT_Custom( envs.m_descriptors[ s1 ], force_dervs_2 );
			#else
				const CPKLAMatrixD dot_vals  = LA_MatMatMul_NT( envs.m_descriptors[ s1 ], struc.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot = LA_MatMatMul_NT( envs.m_descriptors[ s1 ], force_dervs_2 );
			#endif

			// Compute kernels. Can parallelize over environments.
			const int n_sparse = envs.m_n_clusters_by_type[ s1 ];
			const int c_sparse = envs.m_cumulative_type_count[ s1 ];

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_sparse; i++) {

				const double norm_i = envs.m_descriptor_norms[ s1 ]( i );

				// Continue if sparse environment i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				const int sparse_index = c_sparse + i;

				// Both matrices are column-major, so every scattered write below would land on
				// its own cache line. Accumulate into contiguous rows and scatter once per i.
				std::vector<double> row_kern( 1 + struc.m_n_atoms * 3 + 6, 0.0 );
				std::vector<double> row_icm ( 1 + struc.m_n_atoms * 3 + 6, 0.0 );

				for (int j = 0; j < n_struc; j++) {

					const double norm_j = struc.m_descriptor_norms[ s2 ]( j );

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					const double norm_ij = norm_i * norm_j;
					const double norm_ij3 = norm_ij * norm_j * norm_j;

					// Energy kernel.
					const double norm_dot = dot_vals( i, j ) / norm_ij;
					const double dot_pow = pow( norm_dot, m_power );
					const double dval = m_power * pow( norm_dot, m_power - 1 );

					row_kern[ 0 ] += sig_sq * icm_val * dot_pow;
					row_icm [ 0 ] += sig_sq * dot_pow;

					// Force kernel.
					const int n_neigh = struc.m_neighbor_counts[ s2 ][ j ];
					const int c_neigh = struc.m_cumulative_neighbor_counts[ s2 ][ j ];
					const int atom_index = struc.m_atom_indices[ s2 ][ j ];

					for (int k = 0; k < n_neigh; k++) {

						const int neighbor_index = struc.m_neighbor_indices[ s2 ][ c_neigh + k ];

						#ifdef PK_XFLARE_STRESS
							int stress_counter = 0;
						#endif

						for (int comp = 0; comp < 3; comp++) {

							const int ind = c_neigh + k;
							const int force_index = 3 * ind + comp;
							const double f1 = force_dot( i, force_index ) / norm_ij;
							const double f2 = dot_vals( i, j ) * struc_force_dot( force_index ) / norm_ij3;
							const double f3 = f1 - f2;
							const double force_kern_val = sig_sq * icm_val * dval * f3;
							const double icm_force_derv = sig_sq * dval * f3;

							row_kern[ 1 + 3 * neighbor_index + comp ] -= force_kern_val;
							row_kern[ 1 + 3 * atom_index + comp ] += force_kern_val;

							row_icm [ 1 + 3 * neighbor_index + comp ] -= icm_force_derv;
							row_icm [ 1 + 3 * atom_index + comp ] += icm_force_derv;

							#ifdef PK_XFLARE_STRESS
								for (int comp2 = comp; comp2 < 3; comp2++) {
									double coord = struc.m_neighbor_coordinates[ s2 ]( ind, comp2 );
									row_kern[ 1 + 3 * struc.m_n_atoms + stress_counter ] -= force_kern_val * coord * vol_inv;
									row_icm [ 1 + 3 * struc.m_n_atoms + stress_counter ] -= icm_force_derv * coord * vol_inv;
									stress_counter++;
								}
							#endif
						}
					}
				}

				// Accumulated, not assigned: for a given s1 every s2 iteration adds into these rows.
				for (int c = 0; c < 1 + struc.m_n_atoms * 3 + 6; c++) {
					kern_mat( sparse_index, c ) += row_kern[ c ];
					icm_mats[ icm_index ]( sparse_index, c ) += row_icm[ c ];
				}
			}
		}
	}

	// dK/dsigma = (2/sigma) * K exactly, so it is scaled once here
	// rather than accumulated term by term alongside kern_mat.
	const CPKLAMatrixD sig_mat = LA_MatScale( 2.0 / sig_new, kern_mat );

	std::vector<CPKLAMatrixD> kernel_gradients;
	kernel_gradients.push_back( kern_mat );
	kernel_gradients.push_back( sig_mat );

	for (int i = 0; i < m_n_icm_coeffs; i++)
		kernel_gradients.push_back( icm_mats[ i ] );

	return kernel_gradients;
}




CPKLAMatrixD CXF_NormalizedDotProduct_ICM::envs_struc( const CXF_ClusterDescriptor & envs,
	const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_ICM_envs_struc );

	// Set square of the signal variance.
	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	// Check types.
	const int n_types_1 = envs.m_n_types;
	const int n_types_2 = struc.m_n_types;
	if (n_types_1 != n_types_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::envs_struc(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = envs.m_n_descriptors;
	const int n_descriptors_2 = struc.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::envs_struc(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	CPKLAMatrixD kern_mat = CPKLAMatrixD::Zero( m_IN, envs.m_n_clusters, 1 + struc.m_n_atoms * 3 + 6 );
	const int n_types = envs.m_n_types;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
	#endif

	// s2 outermost: the force derivatives of a structure species depend on s2 alone, so this
	// reconstructs them once instead of once per (s1, s2) pair.
	for (int s2 = 0; s2 < n_types; s2++) {

		if ((struc.m_descriptors[ s2 ].GetRows() == 0) || (struc.m_descriptors[ s2 ].GetCols() == 0))
			continue;

		#ifdef PK_XFLARE_LOWMEM
			// Reconstructed lazily: once per s2, and not at all when no s1 block survives the
			// tests below (an empty sparse set, or an all-zero row of B).
			CPKLAMatrixD force_dervs_2( m_IN );
			bool have_dervs_2 = false;
		#else
			const CPKLAMatrixD & force_dervs_2 = struc.m_descriptor_force_dervs[ s2 ];
		#endif

		const CPKLAVectorD & struc_force_dot = struc.m_descriptor_force_dots[ s2 ];

		const int n_struc = struc.m_n_clusters_by_type[ s2 ];

		for (int s1 = 0; s1 < n_types; s1++) {

			if ((envs.m_descriptors[ s1 ].GetRows() == 0) || (envs.m_descriptors[ s1 ].GetCols() == 0))
				continue;

			const int icm_index = get_icm_index( s1, s2, n_types );
			const double icm_val = hyps[ 1 + icm_index ];

			// Every term this function accumulates carries a factor icm_val,
			// so a zero coefficient makes the whole block zero.
			if (icm_val == 0.0)
				continue;

			#ifdef PK_XFLARE_LOWMEM
				if (!have_dervs_2) {
					force_dervs_2 = struc.m_pDescriptor->compute_force_dervs( struc, s2 );
					have_dervs_2 = true;
				}
			#endif

			// Compute dot products. (Should be done in parallel with MKL.)
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixD dot_vals  = LA_MatMatMul_NT_Custom( envs.m_descriptors[ s1 ], struc.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot = LA_MatMatMul_NT_Custom( envs.m_descriptors[ s1 ], force_dervs_2 );
			#else
				const CPKLAMatrixD dot_vals  = LA_MatMatMul_NT( envs.m_descriptors[ s1 ], struc.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot = LA_MatMatMul_NT( envs.m_descriptors[ s1 ], force_dervs_2 );
			#endif

			// Compute kernels. Can parallelize over environments.
			const int n_sparse = envs.m_n_clusters_by_type[ s1 ];
			const int c_sparse = envs.m_cumulative_type_count[ s1 ];

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_sparse; i++) {

				const double norm_i = envs.m_descriptor_norms[ s1 ]( i );

				// Continue if sparse environment i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				const int sparse_index = c_sparse + i;

				// kern_mat is column-major, so the scattered writes below would each land on their own
				// cache line. Accumulate into a contiguous row and scatter once per i.
				std::vector<double> row( 1 + struc.m_n_atoms * 3 + 6, 0.0 );

				for (int j = 0; j < n_struc; j++) {

					const double norm_j = struc.m_descriptor_norms[ s2 ]( j );

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					const double norm_ij = norm_i * norm_j;
					const double norm_ij3 = norm_ij * norm_j * norm_j;

					// Energy kernel.
					const double norm_dot = dot_vals( i, j ) / norm_ij;
					const double dval = m_power * pow( norm_dot, m_power - 1 );
					row[ 0 ] += sig_sq * icm_val * pow( norm_dot, m_power );

					// Force kernel.
					const int n_neigh = struc.m_neighbor_counts[ s2 ][ j ];
					const int c_neigh = struc.m_cumulative_neighbor_counts[ s2 ][ j ];
					const int atom_index = struc.m_atom_indices[ s2 ][ j ];

					for (int k = 0; k < n_neigh; k++) {

						const int neighbor_index = struc.m_neighbor_indices[ s2 ][ c_neigh + k ];

						#ifdef PK_XFLARE_STRESS
							int stress_counter = 0;
						#endif

						for (int comp = 0; comp < 3; comp++) {

							const int ind = c_neigh + k;
							const int force_index = 3 * ind + comp;
							const double f1 = force_dot( i, force_index ) / norm_ij;
							const double f2 = dot_vals( i, j ) * struc_force_dot( force_index ) / norm_ij3;
							const double f3 = f1 - f2;
							const double force_kern_val = sig_sq * icm_val * dval * f3;

							row[ 1 + 3 * neighbor_index + comp ] -= force_kern_val;
							row[ 1 + 3 * atom_index + comp ] += force_kern_val;

							#ifdef PK_XFLARE_STRESS
								for (int comp2 = comp; comp2 < 3; comp2++) {
									const double coord = struc.m_neighbor_coordinates[ s2 ]( ind, comp2 );
									row[ 1 + 3 * struc.m_n_atoms + stress_counter ] -= force_kern_val * coord * vol_inv;
									stress_counter++;
								}
							#endif
						}
					}
				}

				// Accumulated, not assigned: for a given s1 every s2 iteration adds into this row.
				for (int c = 0; c < 1 + struc.m_n_atoms * 3 + 6; c++)
					kern_mat( sparse_index, c ) += row[ c ];
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_KERNEL_ICM_envs_struc );

	return kern_mat;
}




CPKLAMatrixD CXF_NormalizedDotProduct_ICM::struc_struc( const CXF_DescriptorValues & struc1,
	const CXF_DescriptorValues & struc2, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_ICM_struc_struc );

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
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::struc_struc(): Error: n_types_1 != n_types_2.\n\n" );
		PKABORT;
	}

	// Check descriptor size.
	const int n_descriptors_1 = struc1.m_n_descriptors;
	const int n_descriptors_2 = struc2.m_n_descriptors;
	if (n_descriptors_1 != n_descriptors_2) {
		m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::struc_struc(): Error: n_descriptors_1 != n_descriptors_2.\n\n" );
		PKABORT;
	}

	#ifdef PK_XFLARE_STRESS
		const double vol_inv_1 = (struc1.m_volume > 0.0) ? 1.0 / struc1.m_volume : 0.0;
		const double vol_inv_2 = (struc2.m_volume > 0.0) ? 1.0 / struc2.m_volume : 0.0;
		const std::vector<int> stress_inds { 0, 3, 5 };
	#endif

	const double empty_thresh = 1.0e-8;

	for (int s1 = 0; s1 < n_types_1; s1++) {

		// Tested before the derivatives are reconstructed, so an empty species costs nothing.
		if ((struc1.m_descriptors[ s1 ].GetRows() == 0) || (struc1.m_descriptors[ s1 ].GetCols() == 0))
			continue;

		#ifdef PK_XFLARE_LOWMEM
			const CPKLAMatrixD force_dervs_1 = struc1.m_pDescriptor->compute_force_dervs( struc1, s1 );
		#else
			const CPKLAMatrixD & force_dervs_1 = struc1.m_descriptor_force_dervs[ s1 ];
		#endif

		for (int s2 = 0; s2 < n_types_1; s2++) {

			if ((struc2.m_descriptors[ s2 ].GetRows() == 0) || (struc2.m_descriptors[ s2 ].GetCols() == 0))
				continue;

			const int icm_index = get_icm_index( s1, s2, n_types_1 );
			const double icm_val = hyps[ 1 + icm_index ];

			// Compute dot products.
			//CPKLAMatrixD dot_vals = struc1.descriptors[s1] * struc2.descriptors[s2].transpose();
			//CPKLAMatrixD force_dot_1 = struc1.descriptor_force_dervs[s1] * struc2.descriptors[s2].transpose();
			//CPKLAMatrixD force_dot_2 = struc2.descriptor_force_dervs[s2] * struc1.descriptors[s1].transpose();
			//CPKLAMatrixD force_force = struc1.descriptor_force_dervs[s1] * struc2.descriptor_force_dervs[s2].transpose();
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixD dot_vals = LA_MatMatMul_NT_Custom( struc1.m_descriptors[ s1 ], struc2.m_descriptors[ s2 ] );
			#else
				const CPKLAMatrixD dot_vals = LA_MatMatMul_NT( struc1.m_descriptors[ s1 ], struc2.m_descriptors[ s2 ] );
			#endif
			// CPKLAMatrixD force_dot_1 = PK_MatMatMul_NT( struc1.descriptor_force_dervs[s1], struc2.descriptors[s2] );
			// CPKLAMatrixD force_dot_2 = PK_MatMatMul_NT( struc2.descriptor_force_dervs[s2], struc1.descriptors[s1] );
			// CPKLAMatrixD force_force = PK_MatMatMul_NT( struc1.descriptor_force_dervs[s1], struc2.descriptor_force_dervs[s2] );

			#ifdef PK_XFLARE_LOWMEM
				const CPKLAMatrixD force_dervs_2 = struc2.m_pDescriptor->compute_force_dervs( struc2, s2 );
			#else
				const CPKLAMatrixD & force_dervs_2 = struc2.m_descriptor_force_dervs[ s2 ];
			#endif

			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixD force_dot_1 = LA_MatMatMul_NT_Custom( force_dervs_1, struc2.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot_2 = LA_MatMatMul_NT_Custom( force_dervs_2, struc1.m_descriptors[ s1 ] );
			#else
				const CPKLAMatrixD force_dot_1 = LA_MatMatMul_NT( force_dervs_1, struc2.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot_2 = LA_MatMatMul_NT( force_dervs_2, struc1.m_descriptors[ s1 ] );
			#endif

			const CPKLAMatrixD force_force = LA_MatMatMul_NT( force_dervs_1, force_dervs_2 );

			const CPKLAVectorD struc_force_dot_1 = struc1.m_descriptor_force_dots[ s1 ];
			const CPKLAVectorD struc_force_dot_2 = struc2.m_descriptor_force_dots[ s2 ];

			// Compute kernels.
			const int n_struc1 = struc1.m_n_clusters_by_type[ s1 ];
			const int n_struc2 = struc2.m_n_clusters_by_type[ s2 ];

			// TODO: Parallelize.
			std::vector<CPKLAMatrixD> par_mat( n_struc1, CPKLAMatrixD::Zero( m_IN, n_elements_1, n_elements_2 ) );

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_struc1; i++) {

				const double norm_i = struc1.m_descriptor_norms[ s1 ]( i );

				// Continue if atom i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				const double norm_i2 = norm_i * norm_i;
				const double norm_i3 = norm_i2 * norm_i;

				for (int j = 0; j < n_struc2; j++) {

					const double norm_j = struc2.m_descriptor_norms[ s2 ]( j );

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					const double norm_j2 = norm_j * norm_j;
					const double norm_j3 = norm_j2 * norm_j;
					const double norm_ij = norm_i * norm_j;

					// Energy/energy kernel.
					const double norm_dot = dot_vals( i, j ) / norm_ij;
					if ((std::fabs( norm_dot ) < empty_thresh) && (m_power < 2)) {
						m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::struc_struc(): Error: Dot product of descriptors is 0, and the negative power function in force-force kernel diverges.\n\n" );
						PKABORT;
					}
					const double c1 = (m_power - 1) * m_power * pow( norm_dot, m_power - 2 );
					const double c2 = m_power * pow( norm_dot, m_power - 1 );
					par_mat[ i ]( 0, 0 ) += sig_sq * icm_val * pow( norm_dot, m_power );

					const int n_neigh_1 = struc1.m_neighbor_counts[ s1 ][ i ];
					const int c_neigh_1 = struc1.m_cumulative_neighbor_counts[ s1 ][ i ];
					const int c_ind_1 = struc1.m_atom_indices[ s1 ][ i ];

					const int n_neigh_2 = struc2.m_neighbor_counts[ s2 ][ j ];
					const int c_neigh_2 = struc2.m_cumulative_neighbor_counts[ s2 ][ j ];
					const int c_ind_2 = struc2.m_atom_indices[ s2 ][ j ];

					// Energy/force and energy/stress kernels.
					for (int k = 0; k < n_neigh_2; k++) {

						const int ind = c_neigh_2 + k;
						const int neighbor_index = struc2.m_neighbor_indices[ s2 ][ ind ];

						#ifdef PK_XFLARE_STRESS
							int stress_counter = 0;
						#endif

						for (int comp = 0; comp < 3; comp++) {

							const int force_index = 3 * ind + comp;
							const double f1 = force_dot_2( force_index, i ) / norm_ij;
							const double f2 = dot_vals( i, j ) * struc_force_dot_2( force_index ) / (norm_i * norm_j3);
							const double f3 = f1 - f2;
							const double force_kern_val = sig_sq * icm_val * c2 * f3;

							// Energy/force.
							par_mat[ i ]( 0, 1 + 3 * neighbor_index + comp ) -= force_kern_val;
							par_mat[ i ]( 0, 1 + 3 * c_ind_2 + comp ) += force_kern_val;

							#ifdef PK_XFLARE_STRESS
								// Energy/stress.
								for (int comp2 = comp; comp2 < 3; comp2++) {
									const double coord = struc2.m_neighbor_coordinates[ s2 ]( ind, comp2 );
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
						const int neighbor_index = struc1.m_neighbor_indices[ s1 ][ ind ];

						#ifdef PK_XFLARE_STRESS
							int stress_counter = 0;
						#endif

						for (int comp = 0; comp < 3; comp++) {

							const int force_index = 3 * ind + comp;
							const double f1 = force_dot_1( force_index, j ) / norm_ij;
							const double f2 = dot_vals( i, j ) * struc_force_dot_1( force_index ) / (norm_j * norm_i3);
							const double f3 = f1 - f2;
							const double force_kern_val = sig_sq * icm_val * c2 * f3;

							// Force/energy.
							par_mat[ i ]( 1 + 3 * neighbor_index + comp, 0 ) -= force_kern_val;
							par_mat[ i ]( 1 + 3 * c_ind_1 + comp, 0 ) += force_kern_val;

							#ifdef PK_XFLARE_STRESS
								// Stress/energy.
								for (int comp2 = comp; comp2 < 3; comp2++) {
									const double coord = struc1.m_neighbor_coordinates[ s1 ]( ind, comp2 );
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
						const int n_ind_1 = struc1.m_neighbor_indices[ s1 ][ ind1 ];

						for (int l = 0; l < n_neigh_2; l++) {

							const int ind2 = c_neigh_2 + l;
							const int n_ind_2 = struc2.m_neighbor_indices[ s2 ][ ind2 ];

							for (int m = 0; m < 3; m++) {

								const int f_ind_1 = 3 * ind1 + m;

								for (int n = 0; n < 3; n++) {

									const int f_ind_2 = 3 * ind2 + n;
									const double v1 = force_dot_1( f_ind_1, j ) / norm_ij - norm_dot * struc_force_dot_1( f_ind_1 ) / norm_i2;
									const double v2 = force_dot_2( f_ind_2, i ) / norm_ij - norm_dot * struc_force_dot_2( f_ind_2 ) / norm_j2;
									const double v3 = force_force( f_ind_1, f_ind_2 ) / norm_ij;
									const double v4 = struc_force_dot_1( f_ind_1 ) * force_dot_2( f_ind_2, i ) / (norm_i3 * norm_j);
									const double v5 = struc_force_dot_2( f_ind_2 ) * force_dot_1( f_ind_1, j ) / (norm_i * norm_j3);
									const double v6 = struc_force_dot_1( f_ind_1 ) * struc_force_dot_2( f_ind_2 ) * norm_dot / (norm_i2 * norm_j2);

									const double kern_val = sig_sq * icm_val * (c1 * v1 * v2 + c2 * (v3 - v4 - v5 + v6));

									// Force/force.
									par_mat[ i ]( 1 + c_ind_1 * 3 + m, 1 + c_ind_2 * 3 + n ) += kern_val;
									par_mat[ i ]( 1 + c_ind_1 * 3 + m, 1 + n_ind_2 * 3 + n ) -= kern_val;
									par_mat[ i ]( 1 + n_ind_1 * 3 + m, 1 + c_ind_2 * 3 + n ) -= kern_val;
									par_mat[ i ]( 1 + n_ind_1 * 3 + m, 1 + n_ind_2 * 3 + n ) += kern_val;

									#ifdef PK_XFLARE_STRESS

										// Stress/force.
										int stress_ind_1 = stress_inds[ m ];

										for (int p = m; p < 3; p++) {
											const double coord = struc1.m_neighbor_coordinates[ s1 ]( ind1, p );
											par_mat[ i ]( 1 + 3 * struc1.m_n_atoms + stress_ind_1, 1 + c_ind_2 * 3 + n ) -=
												kern_val * coord * vol_inv_1;
											par_mat[ i ]( 1 + 3 * struc1.m_n_atoms + stress_ind_1, 1 + n_ind_2 * 3 + n ) +=
												kern_val * coord * vol_inv_1;
											stress_ind_1++;
										}

										// Force/stress.
										int stress_ind_2 = stress_inds[ n ];
										for (int p = n; p < 3; p++) {
											const double coord = struc2.m_neighbor_coordinates[ s2 ]( ind2, p );
											par_mat[ i ]( 1 + c_ind_1 * 3 + m, 1 + 3 * struc2.m_n_atoms + stress_ind_2 ) -=
												kern_val * coord * vol_inv_2;
											par_mat[ i ]( 1 + n_ind_1 * 3 + m, 1 + 3 * struc2.m_n_atoms + stress_ind_2 ) +=
												kern_val * coord * vol_inv_2;
											stress_ind_2++;
										}

										// Stress/stress.
										stress_ind_1 = stress_inds[ m ];
										for (int p = m; p < 3; p++) {
											const double coord1 = struc1.m_neighbor_coordinates[ s1 ]( ind1, p );
											stress_ind_2 = stress_inds[ n ];
											for (int q = n; q < 3; q++) {
												const double coord2 = struc2.m_neighbor_coordinates[ s2 ]( ind2, q );
												par_mat[ i ]( 1 + 3 * struc1.m_n_atoms + stress_ind_1, 1 + 3 * struc2.m_n_atoms + stress_ind_2 ) +=
													kern_val * coord1 * coord2 * vol_inv_1 * vol_inv_2;
												stress_ind_2++;
											}
											stress_ind_1++;
										}

									#endif

								} // n
							} // m
						} // l
					} // k
				} // j
			} // i

			// Accumulate kernel values from thread-safe matrices
			for (int i = 0; i < n_struc1; i++)
				for (int row = 0; row < n_elements_1; row++)
					for (int col = 0; col < n_elements_2; col++)
						kernel_matrix( row, col ) += par_mat[ i ]( row, col );

		} // s2
	} // s1

	PK_TIMER_STOP_2( XFLARE_KERNEL_ICM_struc_struc );

	return kernel_matrix;
}




#ifndef PK_XFLARE_STRESS



// One entry of force_force, i.e. the dot product of a row of each force-derivative matrix,
// formed on demand from their transposes. The two species may differ, hence two pointers.
static inline double force_force_entry( const double *fdT_1, const double *fdT_2,
	size_t n_desc, int a, int b ) {

	const double *p1 = fdT_1 + (size_t)a * n_desc;
	const double *p2 = fdT_2 + (size_t)b * n_desc;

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




CPKLAVectorD CXF_NormalizedDotProduct_ICM::self_kernel_struc( const CXF_DescriptorValues & struc,
	const std::vector<double> & hyps ) {

	PK_TIMER_START_2( XFLARE_KERNEL_ICM_self_k_struc );

	// Superseded by the faster route below that ignores off-diagonal kernel values
	//int n_elements = 1 + 3 * struc.n_atoms + 6;
	// CPKLAMatrixD kernel_matrix = struc_struc( struc, struc, hyps );
	//CPKLAVectorD kernel_vector = kernel_matrix.diagonal();
	// CPKLAVectorD kernel_vector = kernel_matrix.GetDiagonalVector();

	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];
	const int n_elements = 1 + 3 * struc.m_n_atoms + 6;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
		const std::vector<int> stress_inds{0, 3, 5};
	#endif

	CPKLAVectorD kernel_vector = CPKLAVectorD::Zero( m_IN, n_elements );

	// Optimize species interactions (Upper triangle only)
	for (int s1 = 0; s1 < m_no_types; s1++) {

		// Tested before the derivatives are reconstructed, so an empty species costs nothing.
		if ((struc.m_descriptors[ s1 ].GetRows() == 0) || (struc.m_descriptors[ s1 ].GetCols() == 0))
			continue;

		#ifdef PK_XFLARE_LOWMEM
			// Compute s1 derivatives ONCE per s1 loop!
			const CPKLAMatrixD force_dervs_1 = struc.m_pDescriptor->compute_force_dervs( struc, s1 );
		#else
			const CPKLAMatrixD & force_dervs_1 = struc.m_descriptor_force_dervs[ s1 ];
		#endif

		for (int s2 = s1; s2 < m_no_types; s2++) {

			if ((struc.m_descriptors[ s2 ].GetRows() == 0) || (struc.m_descriptors[ s2 ].GetCols() == 0))
				continue;

			const double icm_val = hyps[ 1 + get_icm_index( s1, s2, m_no_types ) ];

			#ifdef PK_XFLARE_LOWMEM
				// Only reconstruct when the species differ. Bound by reference, so s1 == s2 reuses
				// force_dervs_1 instead of deep-copying a (3 * n_neigh x n_descriptors) matrix.
				CPKLAMatrixD force_dervs_2_storage( m_IN );
				if (s1 != s2)
					force_dervs_2_storage = struc.m_pDescriptor->compute_force_dervs( struc, s2 );
				const CPKLAMatrixD & force_dervs_2 = ((s1 == s2) ? force_dervs_1 : force_dervs_2_storage);
			#else
				const CPKLAMatrixD & force_dervs_2 = struc.m_descriptor_force_dervs[ s2 ];
			#endif

			// Compute dot products.
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixD dot_vals    = LA_MatMatMul_NT_Custom( struc.m_descriptors[ s1 ], struc.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot_1 = LA_MatMatMul_NT_Custom( force_dervs_1, struc.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot_2 = LA_MatMatMul_NT_Custom( force_dervs_2, struc.m_descriptors[ s1 ] );
			#else
				const CPKLAMatrixD dot_vals    = LA_MatMatMul_NT( struc.m_descriptors[ s1 ], struc.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot_1 = LA_MatMatMul_NT( force_dervs_1, struc.m_descriptors[ s2 ] );
				const CPKLAMatrixD force_dot_2 = LA_MatMatMul_NT( force_dervs_2, struc.m_descriptors[ s1 ] );
			#endif

			#ifdef PK_XFLARE_STRESS
				CPKLAMatrixD force_force = LA_MatMatMul_NT( force_dervs_1, force_dervs_2 );
			#else
				// Only the (k,l) pairs kept by the test in the inner loop are ever read, a fraction
				// of the (3 * n_neigh_total)^2 entries, so the full product is never formed.
				const CPKLAMatrixD force_dervs_1_T = force_dervs_1.Transpose();
				const CPKLAMatrixD force_dervs_2_T = force_dervs_2.Transpose();
				const double * const fdT_1 = force_dervs_1_T.GetRawPointer_CM_Const();
				const double * const fdT_2 = force_dervs_2_T.GetRawPointer_CM_Const();
				const size_t n_desc = (size_t)force_dervs_1_T.GetRows();
			#endif

			const CPKLAVectorD & struc_force_dot_1 = struc.m_descriptor_force_dots[ s1 ];
			const CPKLAVectorD & struc_force_dot_2 = struc.m_descriptor_force_dots[ s2 ];

			const int n_struc1 = struc.m_n_clusters_by_type[ s1 ];
			const int n_struc2 = struc.m_n_clusters_by_type[ s2 ];

			// Thread-safe accumulator matrix
			CPKLAMatrixD par_mat = CPKLAMatrixD::Zero( m_IN, n_struc1, n_elements );

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_struc1; i++) {

				const double norm_i = struc.m_descriptor_norms[ s1 ]( i );

				// Continue if atom i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				const double norm_i2 = norm_i * norm_i;
				const double norm_i3 = norm_i2 * norm_i;

				// Optimize atomic interactions (Upper triangle if species are the same)
				int j_start = (s1 == s2) ? i : 0;

				for (int j = j_start; j < n_struc2; j++) {

					const double norm_j = struc.m_descriptor_norms[ s2 ]( j );

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					// If we are off-diagonal (either different species or different atoms), double it!
					const double mult_fac = ((s1 == s2) && (i == j)) ? 1.0 : 2.0;

					const double norm_j2 = norm_j * norm_j;
					const double norm_j3 = norm_j2 * norm_j;
					const double norm_ij = norm_i * norm_j;

					// Energy/energy kernel.
					const double norm_dot = dot_vals( i, j ) / norm_ij;

					if ((std::fabs( norm_dot ) < empty_thresh) && (m_power < 2.0)) {
						m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::self_kernel_struc(): Error: Dot product of descriptors is 0, and the negative power function in force-force kernel diverges.\n\n" );
						PKABORT;
					}

					const double c1 = (m_power - 1) * m_power * pow( norm_dot, m_power - 2 );
					const double c2 = m_power * pow( norm_dot, m_power - 1 );

					// Add to Energy variance
					par_mat( i, 0 ) += sig_sq * icm_val * mult_fac * pow( norm_dot, m_power );

					const int n_neigh_1 = struc.m_neighbor_counts[ s1 ][ i ];
					const int c_neigh_1 = struc.m_cumulative_neighbor_counts[ s1 ][ i ];
					const int c_ind_1 = struc.m_atom_indices[ s1 ][ i ];

					const int n_neigh_2 = struc.m_neighbor_counts[ s2 ][ j ];
					const int c_neigh_2 = struc.m_cumulative_neighbor_counts[ s2 ][ j ];
					const int c_ind_2 = struc.m_atom_indices[ s2 ][ j ];

					// Force/force and stress/stress diagonal components.
					for (int k = 0; k < n_neigh_1; k++) {

						const int ind1 = c_neigh_1 + k;
						const int n_ind_1 = struc.m_neighbor_indices[ s1 ][ ind1 ];

						for (int l = 0; l < n_neigh_2; l++) {

							const int ind2 = c_neigh_2 + l;
							const int n_ind_2 = struc.m_neighbor_indices[ s2 ][ ind2 ];

							#ifndef PK_XFLARE_STRESS
								// kern_val is consumed only by the four index tests below, so a (k,l) pair that matches
								// none of them contributes nothing. Skipping here leaves the result unchanged.
								if ((c_ind_1 != c_ind_2) && (c_ind_1 != n_ind_2) && (n_ind_1 != c_ind_2) && (n_ind_1 != n_ind_2))
									continue;
							#endif

							for (int m = 0; m < 3; m++) {

								const int f_ind_1 = 3 * ind1 + m;
								const int f_ind_2 = 3 * ind2 + m;

								// Quotient rules as the Normalized Dot Product kernel
								const double v1 = force_dot_1( f_ind_1, j ) / norm_ij - norm_dot * struc_force_dot_1( f_ind_1 ) / norm_i2;
								const double v2 = force_dot_2( f_ind_2, i ) / norm_ij - norm_dot * struc_force_dot_2( f_ind_2 ) / norm_j2;
								#ifdef PK_XFLARE_STRESS
									const double v3 = force_force( f_ind_1, f_ind_2 ) / norm_ij;
								#else
									const double v3 = force_force_entry( fdT_1, fdT_2, n_desc, f_ind_1, f_ind_2 ) / norm_ij;
								#endif
								const double v4 = struc_force_dot_1( f_ind_1 ) * force_dot_2( f_ind_2, i ) / (norm_i3 * norm_j);
								const double v5 = struc_force_dot_2( f_ind_2 ) * force_dot_1( f_ind_1, j ) / (norm_i * norm_j3);
								const double v6 = struc_force_dot_1( f_ind_1 ) * struc_force_dot_2( f_ind_2 ) * norm_dot / (norm_i2 * norm_j2);

								const double kern_val = sig_sq * icm_val * mult_fac * (c1 * v1 * v2 + c2 * (v3 - v4 - v5 + v6));

								// Force variance (Accumulate only on matching atom indices)
								if (c_ind_1 == c_ind_2)
									par_mat( i, 1 + c_ind_1 * 3 + m ) += kern_val;
								if (c_ind_1 == n_ind_2)
									par_mat( i, 1 + c_ind_1 * 3 + m ) -= kern_val;
								if (n_ind_1 == c_ind_2)
									par_mat( i, 1 + n_ind_1 * 3 + m ) -= kern_val;
								if (n_ind_1 == n_ind_2)
									par_mat( i, 1 + n_ind_1 * 3 + m ) += kern_val;

								#ifdef PK_XFLARE_STRESS
									// Stress variance
									int stress_ind = stress_inds[ m ];
									for (int n = m; n < 3; n++) {
										const double coord1 = struc.m_neighbor_coordinates[ s1 ]( ind1, n );
										const double coord2 = struc.m_neighbor_coordinates[ s2 ]( ind2, n );
										par_mat( i, 1 + 3 * struc.m_n_atoms + stress_ind ) +=
											kern_val * coord1 * coord2 * vol_inv * vol_inv;
										stress_ind++;
									}
								#endif

							} // m
						} // l
					} // k
				} // j
			} // i

			// Reduce thread-safe matrix
			for (int i = 0; i < n_struc1; i++)
				for (int j = 0; j < n_elements; j++)
					kernel_vector( j ) += par_mat( i, j );

		} // s2
	} // s1

	PK_TIMER_STOP_2( XFLARE_KERNEL_ICM_self_k_struc );

	return kernel_vector;
}




void CXF_NormalizedDotProduct_ICM::set_hyperparameters( std::vector<double> new_hyps ) {

	m_sigma = new_hyps[ 0 ];
	m_sig2 = m_sigma * m_sigma;
	m_kernel_hyperparameters = new_hyps;

	// Store ICM coefficients.
	int icm_counter = 0;
	for (int i = 0; i < m_no_types; i++) {
		for (int j = i; j < m_no_types; j++) {
			m_icm_coeffs( i, j ) = new_hyps[ 1 + icm_counter ];
			m_icm_coeffs( j, i ) = new_hyps[ 1 + icm_counter ];
			icm_counter += 1;
		}
	}
}




// TODO: Implement.
CPKLAMatrixD CXF_NormalizedDotProduct_ICM::compute_mapping_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) {

	UNUSED(kernel_index); UNUSED(gp_model);

	m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::compute_mapping_coefficients(): Error: Not implemented yet.\n\n" );
	PKABORT;
}




CPKLAMatrixD CXF_NormalizedDotProduct_ICM::compute_varmap_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) {

	UNUSED(kernel_index); UNUSED(gp_model);

	m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::compute_varmap_coefficients(): Error: Not implemented yet.\n\n" );
	PKABORT;
}




void CXF_NormalizedDotProduct_ICM::write_info( std::ofstream & coeff_file ) {

	UNUSED(coeff_file);

	m_IN.pkiprintf_err( "\nCXF_NormalizedDotProduct_ICM::write_info(): Error: Not implemented.\n\n" );
	PKABORT;
}




bool CXF_NormalizedDotProduct_ICM::couples_types() const {

	// Only the off-diagonal coefficients put anything into the cross-species blocks of Kuu.
	for (int i = 0; i < m_no_types; i++)
		for (int j = i + 1; j < m_no_types; j++)
			if (m_icm_coeffs( i, j ) != 0.0)
				return true;

	return false;
}




int get_icm_index( int s1, int s2, int n_types ) {

	const int s_min = std::min( s1, s2 );
	const int diff_1 = n_types - s_min;
	const int diff_2 = abs( s1 - s2 );
	const int index_1 = (n_types * (n_types + 1) / 2) - (diff_1 * (diff_1 + 1) / 2);
	const int icm_index = index_1 + diff_2;
	return icm_index;
}




// END  #ifdef PK_BUILD_xxx
#endif
