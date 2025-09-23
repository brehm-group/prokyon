

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include "normalized_dot_product.h"
#include "../descriptors/descriptor.h"
#include "../sparse_gp.h"
#include "../structure.h"
#include <assert.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <cstdlib>
#include <numeric>

#include "../debugprint.h"



#define KERNEL_POWER_HARDCODED_2



NormalizedDotProduct::NormalizedDotProduct() {
}



NormalizedDotProduct::NormalizedDotProduct( double sigma, double power ) {

	#ifdef KERNEL_POWER_HARDCODED_2
		if (power != 2.0) {
			pkprintf_err( "\nNormalizedDotProduct::NormalizedDotProduct(): Error: KERNEL_POWER_HARDCODED_2 is defined, but %f was specified.\n\n",
				power );
			PKABORT;
		}
	#endif

	this->sigma = sigma;
	sig2 = sigma * sigma;
	this->power = power;
	kernel_name = "NormalizedDotProduct";

	// Set kernel hyperparameters.
	std::vector<double> hyps( 1 );
	hyps[0] = sigma;
	kernel_hyperparameters = hyps;
}



CPKMatrixD NormalizedDotProduct::envs_envs( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( FLARE_KERNEL_NDP_envs_envs );

	// Set square of the signal variance.
	const double sig_sq = hyps[0] * hyps[0];

	// Check types.
	assert( envs1.n_types == envs2.n_types );

	// Check descriptor size.
	assert( envs1.n_descriptors == envs2.n_descriptors );

	CPKMatrixD kern_mat = CPKMatrixD::Zero( envs1.n_clusters, envs2.n_clusters );
	const double empty_thresh = 1.0e-8;

	for (int s = 0; s < envs1.n_types; s++) {

		// Why not do envs1.descriptors[s] / envs1.descriptor_norms[s]
		// and then multiply them to get norm_dot matrix directly??

		// Compute dot products. (Should be done in parallel with MKL.)

		// Fix MB 23.09.2024
		CPKMatrixD dot_vals;
		if ((envs1.descriptors[s].GetRows() != 0) && (envs1.descriptors[s].GetCols() != 0))
			dot_vals = PK_MatMatMul_NT( envs1.descriptors[s], envs2.descriptors[s] );

		// Compute kernels.
		const int n_sparse_1 = envs1.n_clusters_by_type[s];
		const int c_sparse_1 = envs1.cumulative_type_count[s];
		const int n_sparse_2 = envs2.n_clusters_by_type[s];
		const int c_sparse_2 = envs2.cumulative_type_count[s];

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_sparse_1; i++) {

			const double norm_i = envs1.descriptor_norms[s]( i );

			// Continue if sparse environment i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const int ind1 = c_sparse_1 + i;

			for (int j = 0; j < n_sparse_2; j++) {

				const double norm_j = envs2.descriptor_norms[s]( j );
				const double norm_ij = norm_i * norm_j;

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				const int ind2 = c_sparse_2 + j;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j ) / norm_ij;

				#ifdef KERNEL_POWER_HARDCODED_2
					kern_mat(ind1, ind2) += sig_sq * norm_dot * norm_dot;
				#else
					kern_mat(ind1, ind2) += sig_sq * pow(norm_dot, power);
				#endif
			}
		}
	}

	PK_TIMER_STOP_2( FLARE_KERNEL_NDP_envs_envs );

	return kern_mat;
}



std::vector<CPKMatrixD> NormalizedDotProduct::envs_envs_grad( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	std::vector<CPKMatrixD> grad_mats;
	CPKMatrixD kern = envs_envs( envs1, envs2, hyps );
	CPKMatrixD grad = PK_MatScale( 2.0 / hyps[0], kern );
	grad_mats.push_back( kern );
	grad_mats.push_back( grad );
	return grad_mats;
}



std::vector<CPKMatrixD> NormalizedDotProduct::envs_struc_grad( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps, const Structure & str ) {

	UNUSED(str);

	std::vector<CPKMatrixD> grad_mats;

//#ifdef PK_FLARE_LOWMEM
//	CPKMatrixD kern = envs_struc( envs, struc, hyps, str );
//#else
	CPKMatrixD kern = envs_struc( envs, struc, hyps );
//#endif

	CPKMatrixD grad = PK_MatScale( 2.0 / hyps[0], kern );
	grad_mats.push_back( kern );
	grad_mats.push_back( grad );

	return grad_mats;
}



CPKMatrixD NormalizedDotProduct::envs_struc(
		const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps
/*#ifdef PK_FLARE_LOWMEM
		, const Structure & str
#endif*/
	) {

	PK_TIMER_START_2( FLARE_KERNEL_NDP_envs_struc );

	// Set square of the signal variance.
	const double sig_sq = hyps[0] * hyps[0];

	// Check types.
	assert( envs.n_types == struc.n_types );

	// Check descriptor size.
	assert( envs.n_descriptors == struc.n_descriptors );

	CPKMatrixD kern_mat = CPKMatrixD::Zero( envs.n_clusters, 1 + struc.n_atoms * 3 + 6 );

	//if (envs.n_clusters == 0)
	//    return kern_mat;

	const int n_types = envs.n_types;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_FLARE_STRESS
		const double vol_inv = 1.0 / struc.volume;
	#endif

	for (int s = 0; s < n_types; s++) {

		// Compute dot products. (Should be done in parallel with MKL.)
		CPKMatrixD dot_vals;
		CPKMatrixD force_dot;

		// Fix MB 23.09.2024
		if ((envs.descriptors[s].GetRows() != 0) && (envs.descriptors[s].GetCols() != 0)) {

			dot_vals = PK_MatMatMul_NT( envs.descriptors[s], struc.descriptors[s] );

			//pkprintf( "@ s=%d, envs.descriptors[s]=(%dx%d)\n",
			//	s, envs.descriptors[s].GetRows(), envs.descriptors[s].GetCols() );

#ifdef PK_FLARE_LOWMEM
			force_dot = struc.m_pDescriptor->compute_force_dot( envs.descriptors[s], struc, /*str,*/ s );
#else
			//pkprintf( "@ struc.descriptor_force_dervs[s]=(%dx%d)\n",
			//	struc.descriptor_force_dervs[s].GetRows(), struc.descriptor_force_dervs[s].GetCols() );
			force_dot = PK_MatMatMul_NT( envs.descriptors[s], struc.descriptor_force_dervs[s] );
			//pkprintf( "@ force_dot=(%dx%d)\n", force_dot.GetRows(), force_dot.GetCols() );
#endif
		}

		const CPKVectorD struc_force_dot = struc.descriptor_force_dots[s];

		// Compute kernels. Can parallelize over environments.
		const int n_sparse = envs.n_clusters_by_type[s];
		const int n_struc = struc.n_clusters_by_type[s];
		const int c_sparse = envs.cumulative_type_count[s];

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_sparse; i++) {

			const double norm_i = envs.descriptor_norms[s]( i );

			// Continue if sparse environment i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const int sparse_index = c_sparse + i;

			for (int j = 0; j < n_struc; j++) {

				const double norm_j = struc.descriptor_norms[s]( j );
				const double norm_ij = norm_i * norm_j;
				const double norm_ij3 = norm_ij * norm_j * norm_j;

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				// Energy kernel.
				const double norm_dot = dot_vals( i, j ) / norm_ij;

				#ifdef KERNEL_POWER_HARDCODED_2
					const double dval = 2.0 * norm_dot;
					kern_mat( sparse_index, 0 ) += sig_sq * norm_dot * norm_dot;
				#else
					const double dval = power * pow(norm_dot, power - 1);
					kern_mat( sparse_index, 0 ) += sig_sq * pow( norm_dot, power );
				#endif

				// Force kernel.
				const int n_neigh = struc.neighbor_counts[s][j];
				const int c_neigh = struc.cumulative_neighbor_counts[s][j];
				const int atom_index = struc.atom_indices[s][j];

				for (int k = 0; k < n_neigh; k++) {

					const int neighbor_index = struc.neighbor_indices[s][c_neigh + k];

					#ifdef PK_FLARE_STRESS
						int stress_counter = 0;
					#endif

					for (int comp = 0; comp < 3; comp++) {

						const int ind = c_neigh + k;
						const int force_index = 3 * ind + comp;
						const double f1 = force_dot( i, force_index ) / norm_ij;
						const double f2 = dot_vals( i, j ) * struc_force_dot( force_index ) / norm_ij3;
						const double f3 = f1 - f2;
						const double force_kern_val = sig_sq * dval * f3;

						kern_mat( sparse_index, 1 + 3 * neighbor_index + comp ) -= force_kern_val;
						kern_mat( sparse_index, 1 + 3 * atom_index     + comp ) += force_kern_val;

						#ifdef PK_FLARE_STRESS
							for (int comp2 = comp; comp2 < 3; comp2++) {
								const double coord = struc.neighbor_coordinates[s]( ind, comp2 );
								kern_mat( sparse_index, 1 + 3 * struc.n_atoms + stress_counter ) -= force_kern_val * coord * vol_inv;
								stress_counter++;
							}
						#endif
					}
				}
			}
		}
	}

	PK_TIMER_STOP_2( FLARE_KERNEL_NDP_envs_struc );

	return kern_mat;
}




#ifdef UNUSED_CODE


CPKMatrixD NormalizedDotProduct::struc_struc( const DescriptorValues & struc1, const DescriptorValues & struc2, const std::vector<double> & hyps ) {

	PK_TIMER_START_2( FLARE_KERNEL_NDP_struc_struc );

	// Set square of the signal variance.
	double sig_sq = hyps[0] * hyps[0];

	int n_elements_1 = 1 + 3 * struc1.n_atoms + 6;
	int n_elements_2 = 1 + 3 * struc2.n_atoms + 6;
	CPKMatrixD kernel_matrix = CPKMatrixD::Zero(n_elements_1, n_elements_2);

	// Check types.
	int n_types_1 = struc1.n_types;
	int n_types_2 = struc2.n_types;
	bool type_check = (n_types_1 == n_types_2);
	assert(n_types_1 == n_types_2);

	// Check descriptor size.
	int n_descriptors_1 = struc1.n_descriptors;
	int n_descriptors_2 = struc2.n_descriptors;
	assert(n_descriptors_1 == n_descriptors_2);

	#ifdef PK_FLARE_STRESS
		double vol_inv_1 = 1 / struc1.volume;
		double vol_inv_2 = 1 / struc2.volume;
		std::vector<int> stress_inds{0, 3, 5};
	#endif

	double empty_thresh = 1.0e-8;

	for (int s = 0; s < n_types_1; s++) {

		// Compute dot products.
		CPKMatrixD dot_vals = struc1.descriptors[s] * struc2.descriptors[s].transpose();
//#ifndef PK_FLARE_LOWMEM
		CPKMatrixD force_dot_1 = struc1.descriptor_force_dervs[s] * struc2.descriptors[s].transpose();
		CPKMatrixD force_dot_2 = struc2.descriptor_force_dervs[s] * struc1.descriptors[s].transpose();
		CPKMatrixD force_force = struc1.descriptor_force_dervs[s] * struc2.descriptor_force_dervs[s].transpose();
//#endif

		CPKVectorD struc_force_dot_1 = struc1.descriptor_force_dots[s];
		CPKVectorD struc_force_dot_2 = struc2.descriptor_force_dots[s];

		// Compute kernels.
		int n_struc1 = struc1.n_clusters_by_type[s];
		int n_struc2 = struc2.n_clusters_by_type[s];

		// TODO: Parallelize.
		for (int i = 0; i < n_struc1; i++) {
			double norm_i = struc1.descriptor_norms[s](i);

			// Continue if atom i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			double norm_i2 = norm_i * norm_i;
			double norm_i3 = norm_i2 * norm_i;

			for (int j = 0; j < n_struc2; j++) {
				double norm_j = struc2.descriptor_norms[s](j);

				// Continue if atom j has no neighbors.
				if (norm_j < empty_thresh)
					continue;

				double norm_j2 = norm_j * norm_j;
				double norm_j3 = norm_j2 * norm_j;
				double norm_ij = norm_i * norm_j;

				// Energy/energy kernel.
				double norm_dot = dot_vals(i, j) / norm_ij;
				double c1 = (power - 1) * power * pow(norm_dot, power - 2);
				if ((abs(norm_dot) < empty_thresh) && (power < 2)) {
					pkprintf_err( "\nNormalizedDotProduct::struc_struc(): Error: Dot product of descriptors is 0, and the negative power function in force-force kernel diverges.\n\n" );
					PKABORT;
				}
				double c2 = power * pow(norm_dot, power - 1);
				kernel_matrix(0, 0) += sig_sq * pow(norm_dot, power);

				int n_neigh_1 = struc1.neighbor_counts[s](i);
				int c_neigh_1 = struc1.cumulative_neighbor_counts[s](i);
				int c_ind_1 = struc1.atom_indices[s](i);

				int n_neigh_2 = struc2.neighbor_counts[s](j);
				int c_neigh_2 = struc2.cumulative_neighbor_counts[s](j);
				int c_ind_2 = struc2.atom_indices[s](j);

				// Energy/force and energy/stress kernels.
				for (int k = 0; k < n_neigh_2; k++) {

					int ind = c_neigh_2 + k;
					int neighbor_index = struc2.neighbor_indices[s](ind);

					#ifdef PK_FLARE_STRESS
						int stress_counter = 0;
					#endif

					for (int comp = 0; comp < 3; comp++) {

						int force_index = 3 * ind + comp;
						double f1 = force_dot_2(force_index, i) / norm_ij;
						double f2 = dot_vals(i, j) * struc_force_dot_2(force_index) / (norm_i * norm_j3);
						double f3 = f1 - f2;
						double force_kern_val = sig_sq * c2 * f3;

						// Energy/force.
						kernel_matrix(0, 1 + 3 * neighbor_index + comp) -= force_kern_val;
						kernel_matrix(0, 1 + 3 * c_ind_2 + comp) += force_kern_val;

						#ifdef PK_FLARE_STRESS
							// Energy/stress.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								double coord = struc2.neighbor_coordinates[s](ind, comp2);
								kernel_matrix(0, 1 + 3 * struc2.n_atoms + stress_counter) -= force_kern_val * coord * vol_inv_2;
								stress_counter++;
							}
						#endif
					}
				}

				// Force/energy and stress/energy kernels.
				for (int k = 0; k < n_neigh_1; k++) {

					int ind = c_neigh_1 + k;
					int neighbor_index = struc1.neighbor_indices[s](ind);

					#ifdef PK_FLARE_STRESS
						int stress_counter = 0;
					#endif

					for (int comp = 0; comp < 3; comp++) {

						int force_index = 3 * ind + comp;
						double f1 = force_dot_1(force_index, j) / norm_ij;
						double f2 = dot_vals(i, j) * struc_force_dot_1(force_index) / (norm_j * norm_i3);
						double f3 = f1 - f2;
						double force_kern_val = sig_sq * c2 * f3;

						// Force/energy.
						kernel_matrix(1 + 3 * neighbor_index + comp, 0) -= force_kern_val;
						kernel_matrix(1 + 3 * c_ind_1 + comp, 0) += force_kern_val;

						#ifdef PK_FLARE_STRESS
							// Stress/energy.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								double coord = struc1.neighbor_coordinates[s](ind, comp2);
								kernel_matrix(1 + 3 * struc1.n_atoms + stress_counter, 0) -= force_kern_val * coord * vol_inv_1;
								stress_counter++;
							}
						#endif
					}
				}

				// Force/force, force/stress, stress/force, and stress/stress kernels.
				for (int k = 0; k < n_neigh_1; k++) {

					int ind1 = c_neigh_1 + k;
					int n_ind_1 = struc1.neighbor_indices[s](ind1);

					for (int l = 0; l < n_neigh_2; l++) {

						int ind2 = c_neigh_2 + l;
						int n_ind_2 = struc2.neighbor_indices[s](ind2);

						for (int m = 0; m < 3; m++) {

							int f_ind_1 = 3 * ind1 + m;

							for (int n = 0; n < 3; n++) {

								int f_ind_2 = 3 * ind2 + n;
								double v1 = force_dot_1(f_ind_1, j) / norm_ij - norm_dot * struc_force_dot_1(f_ind_1) / norm_i2;
								double v2 = force_dot_2(f_ind_2, i) / norm_ij - norm_dot * struc_force_dot_2(f_ind_2) / norm_j2;
								double v3 = force_force(f_ind_1, f_ind_2) / norm_ij;
								double v4 = struc_force_dot_1(f_ind_1) * force_dot_2(f_ind_2, i) / (norm_i3 * norm_j);
								double v5 = struc_force_dot_2(f_ind_2) * force_dot_1(f_ind_1, j) / (norm_i * norm_j3);
								double v6 = struc_force_dot_1(f_ind_1) * struc_force_dot_2(f_ind_2) * norm_dot / (norm_i2 * norm_j2);

								double kern_val = sig_sq * (c1 * v1 * v2 + c2 * (v3 - v4 - v5 + v6));

								// Force/force.
								kernel_matrix(1 + c_ind_1 * 3 + m, 1 + c_ind_2 * 3 + n) += kern_val;
								kernel_matrix(1 + c_ind_1 * 3 + m, 1 + n_ind_2 * 3 + n) -= kern_val;
								kernel_matrix(1 + n_ind_1 * 3 + m, 1 + c_ind_2 * 3 + n) -= kern_val;
								kernel_matrix(1 + n_ind_1 * 3 + m, 1 + n_ind_2 * 3 + n) += kern_val;

								#ifdef PK_FLARE_STRESS

									// Stress/force.
									int stress_ind_1 = stress_inds[m];
									for (int p = m; p < 3; p++) {
										double coord = struc1.neighbor_coordinates[s](ind1, p);
										kernel_matrix(1 + 3 * struc1.n_atoms + stress_ind_1, 1 + c_ind_2 * 3 + n) -= kern_val * coord * vol_inv_1;
										kernel_matrix(1 + 3 * struc1.n_atoms + stress_ind_1, 1 + n_ind_2 * 3 + n) += kern_val * coord * vol_inv_1;
										stress_ind_1++;
									}

									// Force/stress.
									int stress_ind_2 = stress_inds[n];
									for (int p = n; p < 3; p++) {
										double coord = struc2.neighbor_coordinates[s](ind2, p);
										kernel_matrix(1 + c_ind_1 * 3 + m, 1 + 3 * struc2.n_atoms + stress_ind_2) -= kern_val * coord * vol_inv_2;
										kernel_matrix(1 + n_ind_1 * 3 + m, 1 + 3 * struc2.n_atoms + stress_ind_2) += kern_val * coord * vol_inv_2;
										stress_ind_2++;
									}

									// Stress/stress.
									stress_ind_1 = stress_inds[m];
									for (int p = m; p < 3; p++) {
										double coord1 = struc1.neighbor_coordinates[s](ind1, p);
										stress_ind_2 = stress_inds[n];
										for (int q = n; q < 3; q++) {
											double coord2 = struc2.neighbor_coordinates[s](ind2, q);
											kernel_matrix(1 + 3 * struc1.n_atoms + stress_ind_1, 1 + 3 * struc2.n_atoms + stress_ind_2) += kern_val * coord1 * coord2 * vol_inv_1 * vol_inv_2;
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
	}

	PK_TIMER_STOP_2( FLARE_KERNEL_NDP_struc_struc );

	return kernel_matrix;
}


#endif



CPKVectorD NormalizedDotProduct::self_kernel_struc( const DescriptorValues & struc, const std::vector<double> & hyps ) {

#ifdef PK_FLARE_LOWMEM

	UNUSED(struc); UNUSED(hyps);
	pkprintf_err( "\nNormalizedDotProduct::self_kernel_struc(): Error: Not yet adapted to the LOWMEM implementation.\n\n" );
	PKABORT;

#else

	PK_TIMER_START_2( FLARE_KERNEL_NDP_self_k_struc );

	const double sig_sq = hyps[0] * hyps[0];
	const int n_elements = 1 + 3 * struc.n_atoms + 6;
	const int n_types = struc.n_types;
	const double empty_thresh = 1.0e-8;

	#ifdef PK_FLARE_STRESS
		const double vol_inv = 1.0 / struc.volume;
		const double vol_inv_sq = vol_inv * vol_inv;
	#endif

	CPKVectorD kernel_vector = CPKVectorD::Zero( n_elements );

	for (int s = 0; s < n_types; s++) {

		// Compute dot products. (Should be done in parallel with MKL.)
		const CPKMatrixD dot_vals = PK_MatMatMul_NT( struc.descriptors[s], struc.descriptors[s] );

		const CPKMatrixD force_dot = PK_MatMatMul_NT( struc.descriptor_force_dervs[s], struc.descriptors[s] );
		const CPKMatrixD force_force = PK_MatMatMul_NT( struc.descriptor_force_dervs[s], struc.descriptor_force_dervs[s] );

		const CPKVectorD struc_force_dot = struc.descriptor_force_dots[s];

		// Compute kernels.
		const int n_struc = struc.n_clusters_by_type[s];

		// TODO: Parallelize.
		CPKMatrixD par_mat = CPKMatrixD::Zero( n_struc, n_elements );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < n_struc; i++) {

			const double norm_i = struc.descriptor_norms[s]( i );

			// Continue if atom i has no neighbors.
			if (norm_i < empty_thresh)
				continue;

			const double norm_i2 = norm_i * norm_i;
			const double norm_i3 = norm_i2 * norm_i;

			for (int j = i; j < n_struc; j++) {

				const double norm_j = struc.descriptor_norms[s]( j );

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
					const double c1 = (power - 1) * power * pow( norm_dot, power - 2 );
					if ((abs(norm_dot) < empty_thresh) && (power < 2)) {
						pkprintf_err( "\nNormalizedDotProduct::self_kernel_struc(): Error: Dot product of descriptors is 0, and the negative power function in force-force kernel diverges.\n\n" );
						PKABORT;
					}
					const double c2 = power * pow( norm_dot, power - 1 );
					par_mat( i, 0 ) += sig_sq * mult_fac * pow( norm_dot, power );
				#endif

				// Force kernel.
				const int n_neigh_1 = struc.neighbor_counts[s][i];
				const int c_neigh_1 = struc.cumulative_neighbor_counts[s][i];
				const int c_ind_1 = struc.atom_indices[s][i];

				const int n_neigh_2 = struc.neighbor_counts[s][j];
				const int c_neigh_2 = struc.cumulative_neighbor_counts[s][j];
				const int c_ind_2 = struc.atom_indices[s][j];

				for (int k = 0; k < n_neigh_1; k++) {

					const int ind1 = c_neigh_1 + k;
					const int n_ind_1 = struc.neighbor_indices[s][ind1];

					for (int l = 0; l < n_neigh_2; l++) {

						const int ind2 = c_neigh_2 + l;
						const int n_ind_2 = struc.neighbor_indices[s][ind2];

						#ifdef PK_FLARE_STRESS
							int stress_counter = 0;
						#endif

						for (int m = 0; m < 3; m++) {

							const int f_ind_1 = 3 * ind1 + m;
							const int f_ind_2 = 3 * ind2 + m;
							const double v1 = force_dot( f_ind_1, j ) / norm_ij - norm_dot * struc_force_dot( f_ind_1 ) / norm_i2;
							const double v2 = force_dot( f_ind_2, i ) / norm_ij - norm_dot * struc_force_dot( f_ind_2 ) / norm_j2;
							const double v3 = force_force( f_ind_1, f_ind_2 ) / norm_ij;
							const double v4 = struc_force_dot( f_ind_1 ) * force_dot( f_ind_2, i ) / (norm_i3 * norm_j);
							const double v5 = struc_force_dot( f_ind_2 ) * force_dot( f_ind_1, j ) / (norm_i * norm_j3);
							const double v6 = struc_force_dot( f_ind_1 ) * struc_force_dot( f_ind_2 ) * norm_dot / (norm_i2 * norm_j2);

							const double kern_val = sig_sq * mult_fac * (c1 * v1 * v2 + c2 * (v3 - v4 - v5 + v6));

							if (c_ind_1 == c_ind_2)
								par_mat( i, 1 + c_ind_1 * 3 + m ) += kern_val;
							if (c_ind_1 == n_ind_2)
								par_mat( i, 1 + c_ind_1 * 3 + m ) -= kern_val;
							if (n_ind_1 == c_ind_2)
								par_mat( i, 1 + n_ind_1 * 3 + m ) -= kern_val;
							if (n_ind_1 == n_ind_2)
								par_mat( i, 1 + n_ind_1 * 3 + m ) += kern_val;

							#ifdef PK_FLARE_STRESS
								// Stress kernel.
								for (int n = m; n < 3; n++) {
									const double coord1 = struc.neighbor_coordinates[s]( ind1, n );
									const double coord2 = struc.neighbor_coordinates[s]( ind2, n );
									par_mat( i, 1 + 3 * struc.n_atoms + stress_counter ) += kern_val * coord1 * coord2 * vol_inv_sq;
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
				kernel_vector(j) += par_mat( i, j );
	}

	PK_TIMER_STOP_2( FLARE_KERNEL_NDP_self_k_struc );

	return kernel_vector;
#endif
}



std::vector<CPKMatrixD> NormalizedDotProduct::Kuu_grad(
		const ClusterDescriptor & envs, const CPKMatrixD & Kuu,
		const std::vector<double> & new_hyps
	) {

	UNUSED(envs);

	std::vector<CPKMatrixD> kernel_gradients;

	// Compute Kuu.
	CPKMatrixD Kuu_new = PK_MatScale( new_hyps[0] * new_hyps[0] / sig2, Kuu );
	kernel_gradients.push_back( Kuu_new );

	// Compute sigma gradient.
	CPKMatrixD sigma_gradient = PK_MatScale( 2.0 * new_hyps[0] / sig2, Kuu );
	kernel_gradients.push_back( sigma_gradient );

	return kernel_gradients;
}



std::vector<CPKMatrixD> NormalizedDotProduct::Kuf_grad(
		const ClusterDescriptor & envs, const std::vector<Structure> & strucs,
		int kernel_index, const CPKMatrixD & Kuf, const std::vector<double> & new_hyps
	) {

	UNUSED(envs); UNUSED(strucs); UNUSED(kernel_index);

	std::vector<CPKMatrixD> kernel_gradients;

	// Compute Kuf.
	CPKMatrixD Kuf_new = PK_MatScale( new_hyps[0] * new_hyps[0] / sig2, Kuf );
	kernel_gradients.push_back( Kuf_new );

	// Compute sigma gradient.
	CPKMatrixD sigma_gradient = PK_MatScale( 2.0 * new_hyps[0] / sig2, Kuf );
	kernel_gradients.push_back( sigma_gradient );

	return kernel_gradients;
}



void NormalizedDotProduct::set_hyperparameters( std::vector<double> new_hyps ) {

	sigma = new_hyps[0];
	sig2 = sigma * sigma;
	kernel_hyperparameters = new_hyps;
}



CPKMatrixD NormalizedDotProduct::compute_mapping_coefficients( const SparseGP & gp_model, int kernel_index ) {

	// Assumes there is at least one sparse environment stored in the sparse GP.

	CPKMatrixD mapping_coeffs;

	if (power == 1.0) {
		mapping_coeffs = compute_map_coeff_pow1( gp_model, kernel_index );
	} else if (power == 2.0) {
		mapping_coeffs = compute_map_coeff_pow2( gp_model, kernel_index );
	} else {
		pkprintf_err( "\nNormalizedDotProduct::compute_mapping_coefficients(): Error: Mapping coefficients of the normalized dot product kernel are implemented for power 1 or 2 only.\n\n" );
		PKABORT;
	}

	return mapping_coeffs;
}



CPKMatrixD NormalizedDotProduct::compute_map_coeff_pow1( const SparseGP & gp_model, int kernel_index ) {

	// Initialize beta vector.
	int p_size = gp_model.sparse_descriptors[kernel_index].n_descriptors;
	int beta_size = p_size;
	int n_species = gp_model.sparse_descriptors[kernel_index].n_types;
	//int n_sparse = gp_model.sparse_descriptors[kernel_index].n_clusters;
	CPKMatrixD mapping_coeffs = CPKMatrixD::Zero( n_species, beta_size );
	double empty_thresh = 1.0e-8;

	// Get alpha index.
	int alpha_ind = 0;
	for (int i = 0; i < kernel_index; i++)
		alpha_ind += gp_model.sparse_descriptors[i].n_clusters;

	// Loop over types.
	for (int i = 0; i < n_species; i++) {

		int n_types = gp_model.sparse_descriptors[kernel_index].n_clusters_by_type[i];
		int c_types = gp_model.sparse_descriptors[kernel_index].cumulative_type_count[i];

		// Loop over clusters within each type.
		for (int j = 0; j < n_types; j++) {

			CPKVectorD p_current = gp_model.sparse_descriptors[kernel_index].descriptors[i].GetRowVector( j );
			double p_norm = gp_model.sparse_descriptors[kernel_index].descriptor_norms[i]( j );

			// Skip empty environments.
			if (p_norm < empty_thresh)
				continue;

			double alpha_val = gp_model.alpha(alpha_ind + c_types + j);
			int beta_count = 0;

			// First loop over descriptor values.
			for (int k = 0; k < p_size; k++) {
				double p_ik = p_current( k ) / p_norm;
				mapping_coeffs( i, beta_count ) += sig2 * p_ik * alpha_val;
				beta_count++;
			}
		}
	}

	return mapping_coeffs;
}



CPKMatrixD NormalizedDotProduct::compute_map_coeff_pow2( const SparseGP & gp_model, int kernel_index ) {

	// Initialize beta vector.
	int p_size = gp_model.sparse_descriptors[kernel_index].n_descriptors;
	int beta_size = p_size * (p_size + 1) / 2;
	int n_species = gp_model.sparse_descriptors[kernel_index].n_types;
	//int n_sparse = gp_model.sparse_descriptors[kernel_index].n_clusters;
	CPKMatrixD mapping_coeffs = CPKMatrixD::Zero( n_species, beta_size );
	double empty_thresh = 1.0e-8;

	// Get alpha index.
	int alpha_ind = 0;
	for (int i = 0; i < kernel_index; i++)
		alpha_ind += gp_model.sparse_descriptors[i].n_clusters;

	// Loop over types.
	for (int i = 0; i < n_species; i++) {

		int n_types = gp_model.sparse_descriptors[kernel_index].n_clusters_by_type[i];
		int c_types = gp_model.sparse_descriptors[kernel_index].cumulative_type_count[i];

		// Loop over clusters within each type.
		for (int j = 0; j < n_types; j++) {

			CPKVectorD p_current = gp_model.sparse_descriptors[kernel_index].descriptors[i].GetRowVector( j );
			double p_norm = gp_model.sparse_descriptors[kernel_index].descriptor_norms[i]( j );

			// Skip empty environments.
			if (p_norm < empty_thresh)
				continue;

			double alpha_val = gp_model.alpha( alpha_ind + c_types + j );
			int beta_count = 0;

			// First loop over descriptor values.
			for (int k = 0; k < p_size; k++) {

				double p_ik = p_current( k ) / p_norm;

				// Second loop over descriptor values.
				for (int l = k; l < p_size; l++) {

					double p_il = p_current( l ) / p_norm;
					double beta_val = sig2 * p_ik * p_il * alpha_val;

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



CPKMatrixD NormalizedDotProduct::compute_varmap_coefficients( const SparseGP & gp_model, int kernel_index ) {

	// Assumes there is at least one sparse environment stored in the sparse GP.

	CPKMatrixD mapping_coeffs;

	if (power != 1) {
		pkprintf_err( "\nNormalizedDotProduct::compute_varmap_coefficients(): Error: Mapping coefficients of the normalized dot product kernel are implemented for power 1 only.\n\n" );
		PKABORT;
		//return mapping_coeffs;
	}

	double empty_thresh = 1.0e-8;

	// Initialize beta vector.
	int p_size = gp_model.sparse_descriptors[kernel_index].n_descriptors;
	//int beta_size = p_size * (p_size + 1) / 2;
	int n_species = gp_model.sparse_descriptors[kernel_index].n_types;
	//int n_sparse = gp_model.sparse_descriptors[kernel_index].n_clusters;
	mapping_coeffs = CPKMatrixD::Zero( n_species, p_size * p_size ); // can be reduced by symmetry

	//double jitter_root = pow(gp_model.Kuu_jitter, 0.5);
	double jitter_root = sqrt( gp_model.Kuu_jitter );

	// Get alpha index.

	// MB: variable set but never used...
	//int alpha_ind = 0;
	//for (int i = 0; i < kernel_index; i++)
	//	alpha_ind += gp_model.sparse_descriptors[i].n_clusters;

	// Loop over types.
	for (int s = 0; s < n_species; s++) {

		int n_types = gp_model.sparse_descriptors[kernel_index].n_clusters_by_type[s];
		CPKMatrixD pi = gp_model.sparse_descriptors[kernel_index].descriptors[s];

		// Loop over clusters within each type.
		for (int i = 0; i < n_types; i++) {

			double pi_norm = gp_model.sparse_descriptors[kernel_index].descriptor_norms[s](i);

			// Skip empty environments.
			if (pi_norm < empty_thresh)
				continue;

			//pi.row(i) /= pi_norm; // normalize descriptor by norm
			pi.ScaleRow( i, 1.0 / pi_norm ); // normalize descriptor by norm
		}

		CPKMatrixD A = CPKMatrixD::Zero( p_size + n_types, n_types );

		//A.block(0, 0, p_size, n_types) = pi.transpose();
		A.AssignBlock( pi.Transpose(), p_size, n_types, 0, 0, 0, 0 );

		//A.block(p_size, 0, n_types, n_types) = jitter_root * CPKMatrixD::Identity(n_types, n_types) / sigma;
		A.AssignBlock( PK_MatScale( jitter_root / sigma, CPKMatrixD::Identity( n_types, n_types ) ), n_types, n_types, 0, 0, p_size, 0 );

		//Eigen::HouseholderQR<CPKMatrixD> qr(A);
		//CPKMatrixD Q = qr.householderQ(); // (p_size + n_types, n_types)
		CPKMatrixD Q = A.HouseholderQ();

		int beta_count = 0;
		for (int i = 0; i < p_size; i++) {
			for (int j = 0; j < p_size; j++) {
				if (j < n_types)
					mapping_coeffs(s, beta_count) += Q(i, j);
				beta_count++;
			}
		}
	}

	return mapping_coeffs;
}



void NormalizedDotProduct::write_info( std::ofstream & coeff_file ) {

	coeff_file << std::fixed << std::setprecision( 0 );
	coeff_file << power << " NormalizedDotProduct\n";
}



#ifdef XXX // PK_FLARE_LOWMEM



#ifdef LOWMEM_MATRIX
	int g_iLowMemMaxLocal = 0;
#endif




CPKMatrixD NormalizedDotProduct::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc,
		const Structure & str, const int species
	) {

	PK_TIMER_START_2( FLARE_KERNEL_NDP_comp_force_dot );

	const int nos = desc.descriptor_settings[0];
	//const int n_atoms = desc.n_atoms;
	const int N = desc.descriptor_settings[1];
	const int lmax = desc.descriptor_settings[2];
	const int n_neighbors = desc.n_neighbors_by_type[species];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);

	// Error: That's only for B2!
	//const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);
	const int n_d = desc.n_descriptors;

	pkprintf( "@ n_d = %d\n", n_d );

	//pkprintf( "@ descriptor_settings %d %d %d, n_d %d, n_neigh %d\n",
	//	desc.descriptor_settings[0], desc.descriptor_settings[1], desc.descriptor_settings[2],
	//	n_d, n_neighbors );

	//pkprintf( "@ descriptor_force_dervs( %d x %d ), env_descriptors (%d x %d )\n",
	//	n_d, n_neighbors*3, env_descriptors.GetRows(), env_descriptors.GetCols() );

	//pkprintf( "@ env_descriptors (%d x %d )\n",
	//	env_descriptors.GetRows(), env_descriptors.GetCols() );

	//pkprintf( "@ force_dot (%d x %d)\n", env_descriptors.GetRows(), n_neighbors*3 );

	//const int n_bond = n_radial * n_harmonics;
	//int col_counter = 0;



	#ifdef LOWMEM_MATRIX

		// MB 18.09.2025: Replace many Matrix-Vector products by one Matrix-Matrix product.
		// Faster, but slightly more (local) memory usage.

/*		FILE *a = fopen( "debug_lowmem.csv", "a+b" );
		fprintf( a, "#######################################################\n" );
		fprintf( a, "Part;  Dest_Row;  Dest_Col;  SBV_Row;  SBV_Col;  SBFD_Row; SBFD_Col\n" );*/

		//pkprintf( "@@@@@@@@@@@@@@@@@@@@@@@\n" );
		//pkprintf( "@ Output %d x %d = %d\n", n_d, n_neighbors*3, n_d*n_neighbors*3 );
		//int t=0;

		CPKMatrixD descriptor_force_dervs = CPKMatrixD::Zero( n_d, n_neighbors*3 );

		if (n_d*n_neighbors*3 > g_iLowMemMaxLocal)
			g_iLowMemMaxLocal = n_d*n_neighbors*3;

PK_PRAGMA_OMP( "omp parallel for" )
		//for (int atom = 0; atom < n_atoms; atom++) {
		for (int cluster = 0; cluster < (int)desc.atom_indices[species].size(); cluster++) {

			const int atom = desc.atom_indices[species][cluster];

			if (species != str.species[atom])
				continue;

			//int col_counter = 0;
			//for (int atom_i=0; atom_i < atom; atom_i++)
			//	if (str.species[atom_i] == species)
			//		col_counter += str.neighbor_count[atom_i] * 3;

			int col_counter = desc.cumulative_neighbor_counts[species][cluster] * 3;

			//const int force_start = str.cumulative_neighbor_count[atom] * 3;
			int force_start = 0;
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.atom_indices[ts].size();ti++)
					if (desc.atom_indices[ts][ti] < atom)
						force_start += desc.neighbor_counts[ts][ti] * 3;

			if (col_counter + (desc.neighbor_counts[species][cluster]-1)*3 + 2 >= descriptor_force_dervs.GetCols()) {
				pkprintf_err( "\nNormalizedDotProduct::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (desc.neighbor_counts[species][cluster]-1)*3 + 2, descriptor_force_dervs.GetCols() );
				pkprintf( "species = %d\n", species );
				pkprintf( "atom = %d\n", atom );
				pkprintf( "col_counter = %d\n", col_counter );
				pkprintf( "env_descriptors dimensions: (%d x %d)\n", env_descriptors.GetRows(), env_descriptors.GetCols() );
				pkprintf( "force_dot dimensions: (%d x %d)\n", env_descriptors.GetRows(), n_neighbors*3 );
				pkprintf( "descriptor_force_dervs dimension: (%d x %d)\n", descriptor_force_dervs.GetRows(), descriptor_force_dervs.GetCols() );
				PKABORT;
			}


			//for (int n = 0; n < str.neighbor_count[atom]; n++) {
			for (int n = 0; n < desc.neighbor_counts[species][cluster]; n++) {

				for (int comp = 0; comp < 3; comp++) {

					const int ind = force_start + n * 3 + comp;  // row of force_dervs
					int counter = 0;  // descriptor, column of force_dervs

					// References to equations from Drautz PRB 99 014104 2019
					for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
						for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
							for (int l = 0; l < (lmax + 1); l++) {
								for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
									const int n1_l = n1 * n_harmonics + l * l + m;
									const int n2_l = n2 * n_harmonics + l * l + m;
/*									if ((atom < 3) && (n < 3) && (n1 < 3) && (n2 < 3) && (l == 0)) {
										fprintf( a, "A;  %d;  %d;  %d;  %d;  %d;  %d\n", counter, col_counter + n*3 + comp, atom, n1_l, ind, n2_l );
										fprintf( a, "B;  %d;  %d;  %d;  %d;  %d;  %d\n", counter, col_counter + n*3 + comp, atom, n2_l, ind, n1_l );
									}*/
									//t++;
									descriptor_force_dervs( counter, col_counter + n * 3 + comp ) +=
										desc.single_bond_vals( atom, n1_l ) * desc.single_bond_force_dervs( ind, n2_l ) +
										desc.single_bond_vals( atom, n2_l ) * desc.single_bond_force_dervs( ind, n1_l );
								} // descriptor
								counter++;
							} // l
						} // n2
					} // n1


/*					// This was a simple attempt for optimization by MB, but it was not faster at all with g++ "-Ofast"...

					const int tcol = col_counter + n * 3 + comp;

					// References to equations from Drautz PRB 99 014104 2019
					for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
						const int n1_tmp = n1 * n_harmonics;
						for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
							const int n2_tmp = n2 * n_harmonics;
							for (int l = 0; l < (lmax + 1); l++) {
								const int lsq = l * l;
								int n1_l = n1_tmp + lsq;
								int n2_l = n2_tmp + lsq;
								for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
									descriptor_force_dervs( counter, tcol ) +=
										desc.single_bond_vals( atom, n1_l ) * desc.single_bond_force_dervs( ind, n2_l ) +
										desc.single_bond_vals( atom, n2_l ) * desc.single_bond_force_dervs( ind, n1_l );
									n1_l++;
									n2_l++;
								} // descriptor
								counter++;
							} // l
						} // n2
					} // n1
*/

				} // force component

			} // neighbor

		} // atom

		pkprintf( "@ n_d = %d, n_neighbors = %d\n", n_d, n_neighbors );
		pkprintf( "@ Matrix product: ( %d x %d ) * ( %d x %d )\n",
			env_descriptors.GetRows(), env_descriptors.GetCols(),
			descriptor_force_dervs.GetRows(), descriptor_force_dervs.GetCols() );

		const CPKMatrixD force_dot = PK_MatMatMul( env_descriptors, descriptor_force_dervs );

		PK_TIMER_STOP_2( FLARE_KERNEL_NDP_comp_force_dot );

		//pkprintf( "@ Did %d operations\n", t );

		//fclose( a );

		return force_dot;

	#else // not LOWMEM_MATRIX *********************************************************************************************************

		#define MB_NEXT_TRY

		#ifdef MB_NEXT_TRY

			CPKMatrixD force_dot = CPKMatrixD::Zero( env_descriptors.GetRows(), n_neighbors*3 );

/*			pkprintf( ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> s=%d, force_dot( %d x %d ), desc.single_bond_force_dervs( %d x %d)\n",
				species,
				force_dot.GetRows(), force_dot.GetCols(),
				desc.single_bond_force_dervs.GetRows(), desc.single_bond_force_dervs.GetCols() );

			pkprintf( "env_descriptors dimensions: (%d x %d)\n", env_descriptors.GetRows(), env_descriptors.GetCols() );
*/

PK_PRAGMA_OMP( "omp parallel for" )
			//for (int atom = 0; atom < n_atoms; atom++) {
			for (int cluster = 0; cluster < (int)desc.atom_indices[species].size(); cluster++) {

				const int atom = desc.atom_indices[species][cluster];

				//if (species != str.species[atom])
				//	continue;

				// Find cluster ID
				//int cluster_id = -1;
				//for (int i=0;i<(int)desc.atom_indices[species].size();i++) {
				//	if (desc.atom_indices[species][i] == atom) {
				//		cluster_id = i;
				//		break;
				//	}
				//}

				//if (cluster_id == -1) {
				//	pkprintf_err( "Cluster for species %d atom %d not found.\n", species+1, atom+1 );
				//	PKABORT;
				//}

				//int col_counter = 0;
				//for (int atom_i=0; atom_i < atom; atom_i++) {
				//	if (str.species[atom_i] == species) {
				//		int tcid = -1;
				//		for (int i=0;i<(int)desc.atom_indices[species].size();i++) {
				//			if (desc.atom_indices[species][i] == atom_i) {
				//				tcid = i;
				//				break;
				//			}
				//		}
				//		//col_counter += str.neighbor_count[atom_i] * 3;
				//		col_counter += desc.neighbor_counts[species][tcid] * 3;
				//	}
				//}

				int col_counter = desc.cumulative_neighbor_counts[species][cluster] * 3;

				//const int force_start = str.cumulative_neighbor_count[atom] * 3;
				//const int force_start = desc.cumulative_neighbor_counts[species][cluster] * 3;

				int force_start = 0;
				for (int ts=0;ts<nos;ts++)
					for (int ti=0;ti<(int)desc.atom_indices[ts].size();ti++)
						if (desc.atom_indices[ts][ti] < atom)
							force_start += desc.neighbor_counts[ts][ti] * 3;

/*				if (species == 0)
					pkprintf( "@ s=%d, atom %3d/%d, col_counter=%5d, force_start=%5d, str.n_count=%3d, cols=%5d..%5d, sbfd_rows=%5d..%5d\n",
						species, atom+1, n_atoms, col_counter, force_start, desc.neighbor_counts[species][cluster],
						col_counter,
						col_counter + (desc.neighbor_counts[species][cluster]-1)*3 + 2,
						force_start, force_start + (desc.neighbor_counts[species][cluster]-1)*3 + 2 );
*/

				//for (int n = 0; n < str.neighbor_count[atom]; n++) {
				for (int n = 0; n < desc.neighbor_counts[species][cluster]; n++) {

					for (int comp = 0; comp < 3; comp++) {

						const int ind = force_start + n * 3 + comp;  // row of force_dervs
						int counter = 0;  // descriptor, column of force_dervs
						CPKVectorD descriptor_force_dervs_row = CPKVectorD::Zero( n_d );

						// References to equations from Drautz PRB 99 014104 2019
						for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
							for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
								for (int l = 0; l < (lmax + 1); l++) {
									for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
										const int n1_l = n1 * n_harmonics + l * l + m;
										const int n2_l = n2 * n_harmonics + l * l + m;
										descriptor_force_dervs_row( counter ) +=
											desc.single_bond_vals( atom, n1_l ) * desc.single_bond_force_dervs( ind, n2_l ) +
											desc.single_bond_vals( atom, n2_l ) * desc.single_bond_force_dervs( ind, n1_l );
									} // descriptor
									counter++;
								} // l
							} // n2
						} // n1

						force_dot.AssignColumn( PK_MatVecMul( env_descriptors, descriptor_force_dervs_row ), col_counter + n * 3 + comp );

					} // force component

				} // neighbor

			} // atom

			PK_TIMER_STOP_2( FLARE_KERNEL_NDP_comp_force_dot );

			return force_dot;

		#else

			// Hossam's original LOWMEM implementation

			const int n_atoms = desc.n_atoms;

			CPKMatrixD force_dot = CPKMatrixD::Zero( env_descriptors.GetRows(), n_neighbors*3 );

/*			pkprintf( ">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> s=%d, force_dot( %d x %d ), desc.single_bond_force_dervs( %d x %d)\n",
				species,
				force_dot.GetRows(), force_dot.GetCols(),
				desc.single_bond_force_dervs.GetRows(), desc.single_bond_force_dervs.GetCols() );
*/

PK_PRAGMA_OMP( "omp parallel for" )
			for (int atom = 0; atom < n_atoms; atom++) {

				if (species != str.species[atom])
					continue;

				int col_counter = 0;

				for (int atom_i=0; atom_i < atom; atom_i++)
					if (str.species[atom_i] == species)
						col_counter += str.neighbor_count[atom_i] * 3;

				const int force_start = str.cumulative_neighbor_count[atom] * 3;

/*				if (species == 0)
					pkprintf( "@ s=%d, atom %3d/%d, col_counter=%5d, force_start=%5d, str.n_count=%3d, cols=%5d..%5d, sbfd_rows=%5d..%5d\n",
						species, atom+1, n_atoms, col_counter, force_start, str.neighbor_count[atom],
						col_counter,
						col_counter + (str.neighbor_count[atom]-1)*3 + 2,
						force_start, force_start + (str.neighbor_count[atom]-1)*3 + 2 );
*/

				if (col_counter + (str.neighbor_count[atom]-1)*3 + 2 >= force_dot.GetCols()) {
					pkprintf_err( "\nNormalizedDotProduct::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
						col_counter + (str.neighbor_count[atom]-1)*3 + 2, force_dot.GetCols() );
					pkprintf( "species = %d\n", species );
					pkprintf( "atom = %d\n", atom );
					pkprintf( "col_counter = %d\n", col_counter );
					pkprintf( "env_descriptors dimensions: (%d x %d)\n", env_descriptors.GetRows(), env_descriptors.GetCols() );
					pkprintf( "force_dot dimensions: (%d x %d)\n", env_descriptors.GetRows(), n_neighbors*3 );
					pkprintf( "descriptor_force_dervs_row dimension: %d\n", n_d );
					PKABORT;
				}

				for (int n = 0; n < str.neighbor_count[atom]; n++) {

					for (int comp = 0; comp < 3; comp++) {

						const int ind = force_start + n * 3 + comp;  // row of force_dervs
						int counter = 0;  // descriptor, column of force_dervs
						CPKVectorD descriptor_force_dervs_row = CPKVectorD::Zero( n_d );

						// References to equations from Drautz PRB 99 014104 2019
						for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
							for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
								for (int l = 0; l < (lmax + 1); l++) {
									for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
										const int n1_l = n1 * n_harmonics + l * l + m;
										const int n2_l = n2 * n_harmonics + l * l + m;
										descriptor_force_dervs_row( counter ) +=
											desc.single_bond_vals( atom, n1_l ) * desc.single_bond_force_dervs( ind, n2_l ) +
											desc.single_bond_vals( atom, n2_l ) * desc.single_bond_force_dervs( ind, n1_l );
									} // descriptor
									counter++;
								} // l
							} // n2
						} // n1

						//assert(counter == n_d);

						//force_dot.block(0,col_counter,force_dot.rows(),1) = env_descriptors * descriptor_force_dervs_row;
						//col_counter++;

						//force_dot.block(0,col_counter + n*3 + comp,force_dot.rows(),1) = env_descriptors * descriptor_force_dervs_row;
						force_dot.AssignColumn( PK_MatVecMul( env_descriptors, descriptor_force_dervs_row ), col_counter + n * 3 + comp );

					} // force component

				} // neighbor

			} // atom

			//pkprintf( "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n" );

			PK_TIMER_STOP_2( FLARE_KERNEL_NDP_comp_force_dot );

			return force_dot;

		#endif

	#endif
}



#endif




// END  #ifdef PK_BUILD_xxx
#endif


