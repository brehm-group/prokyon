

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE



// This kernel is not yet adapted for LOWMEM...
#ifndef PK_FLARE_LOWMEM



#include "norm_dot_icm.h"
#include "../descriptors/descriptor.h"
#include "../sparse_gp.h"
#include "../structure.h"
#include <algorithm>
#include <assert.h>
#include <cmath>
#include <iostream>



NormalizedDotProduct_ICM::NormalizedDotProduct_ICM() {
}



NormalizedDotProduct_ICM::NormalizedDotProduct_ICM( double sigma, double power, CPKMatrixD icm_coeffs ) {

	this->sigma = sigma;
	sig2 = sigma * sigma;
	this->power = power;
	this->icm_coeffs = icm_coeffs;
	kernel_name = "NormalizedDotProduct_ICM";

	// Set kernel hyperparameters.
	no_types = icm_coeffs.GetRows();
	n_icm_coeffs = no_types * (no_types + 1) / 2;
	std::vector<double> hyps( 1 + n_icm_coeffs, 0 );
	hyps[0] = sigma;
	int icm_counter = 0;
	for (int i = 0; i < no_types; i++) {
		for (int j = i; j < no_types; j++) {
			hyps[1 + icm_counter] = icm_coeffs(i, j);
			icm_counter ++;
		}
	}
	kernel_hyperparameters = hyps;
}



CPKMatrixD NormalizedDotProduct_ICM::envs_envs( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	// Set square of the signal variance.
	double sig_sq = hyps[0] * hyps[0];

	// Check types.
	int n_types_1 = envs1.n_types;
	int n_types_2 = envs2.n_types;
	assert(n_types_1 == n_types_2);

	// Check descriptor size.
	int n_descriptors_1 = envs1.n_descriptors;
	int n_descriptors_2 = envs2.n_descriptors;
	assert(n_descriptors_1 == n_descriptors_2);

	CPKMatrixD kern_mat = CPKMatrixD::Zero(envs1.n_clusters, envs2.n_clusters);
	int n_types = n_types_1;
	double empty_thresh = 1.0e-8;

	for (int s1 = 0; s1 < n_types; s1++) {

		for (int s2 = 0; s2 < n_types; s2++) {

			int icm_index = get_icm_index(s1, s2, n_types);
			double icm_val = hyps[1 + icm_index];

			// Compute dot products. (Should be done in parallel with MKL.)
			//CPKMatrixD dot_vals = envs1.descriptors[s1] * envs2.descriptors[s2].transpose();
			CPKMatrixD dot_vals = PK_MatMatMul_NT( envs1.descriptors[s1], envs2.descriptors[s2] );

			// Compute kernels.
			int n_sparse_1 = envs1.n_clusters_by_type[s1];
			int c_sparse_1 = envs1.cumulative_type_count[s1];
			int n_sparse_2 = envs2.n_clusters_by_type[s2];
			int c_sparse_2 = envs2.cumulative_type_count[s2];

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_sparse_1; i++) {

				double norm_i = envs1.descriptor_norms[s1](i);

				// Continue if sparse environment i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				int ind1 = c_sparse_1 + i;

				for (int j = 0; j < n_sparse_2; j++) {

					double norm_j = envs2.descriptor_norms[s2](j);
					double norm_ij = norm_i * norm_j;

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					int ind2 = c_sparse_2 + j;

					// Energy kernel.
					double norm_dot = dot_vals(i, j) / norm_ij;
					double kern_val = sig_sq * icm_val * pow(norm_dot, power);
					kern_mat(ind1, ind2) += kern_val;
				}
			}
		}
	}

	return kern_mat;
}



std::vector<CPKMatrixD> NormalizedDotProduct_ICM::envs_envs_grad( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps ) {

	std::vector<CPKMatrixD> grad_mats;

	CPKMatrixD kern = envs_envs( envs1, envs2, hyps );
	CPKMatrixD grad = PK_MatScale( 2.0 / hyps[0], kern );

	grad_mats.push_back(kern);
	grad_mats.push_back(grad);

	// Initialize ICM gradients.
	CPKMatrixD init_mat =
		CPKMatrixD::Zero(envs1.n_clusters, envs2.n_clusters);
	std::vector<CPKMatrixD> icm_mats;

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

			//icm_mats[icm_index].block(c_sparse_1, c_sparse_2, n_sparse_1, n_sparse_2) = kern.block(c_sparse_1, c_sparse_2, n_sparse_1, n_sparse_2) / icm_val;
			icm_mats[icm_index].AssignBlock_Scale( kern, 1.0/icm_val, n_sparse_1, n_sparse_2, c_sparse_1, c_sparse_2, c_sparse_1, c_sparse_2 );
		}
	}

	for (int i = 0; i < n_icm_coeffs; i++)
		grad_mats.push_back(icm_mats[i]);

	return grad_mats;
}



std::vector<CPKMatrixD> NormalizedDotProduct_ICM::envs_struc_grad( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps ) {

	// Set square of the signal variance.
	double sig_new = hyps[0];
	double sig_sq = sig_new * sig_new;

	// Check types.
	int n_types_1 = envs.n_types;
	int n_types_2 = struc.n_types;
	assert(n_types_1 == n_types_2);

	// Check descriptor size.
	int n_descriptors_1 = envs.n_descriptors;
	int n_descriptors_2 = struc.n_descriptors;
	assert(n_descriptors_1 == n_descriptors_2);

	CPKMatrixD init_mat = CPKMatrixD::Zero(envs.n_clusters, 1 + struc.n_atoms * 3 + 6);
	CPKMatrixD kern_mat = init_mat;
	CPKMatrixD sig_mat = init_mat;
	std::vector<CPKMatrixD> icm_mats;

	for (int i = 0; i < n_icm_coeffs; i++)
		icm_mats.push_back(init_mat);

	int n_types = envs.n_types;
	double vol_inv = 1.0 / struc.volume;
	double empty_thresh = 1.0e-8;

	for (int s1 = 0; s1 < n_types; s1++) {

		for (int s2 = 0; s2 < n_types; s2++) {

			int icm_index = get_icm_index(s1, s2, n_types);
			double icm_val = hyps[1 + icm_index];

			// Compute dot products. (Should be done in parallel with MKL.)
			//CPKMatrixD dot_vals = envs.descriptors[s1] * struc.descriptors[s2].transpose();
			//CPKMatrixD force_dot = envs.descriptors[s1] * struc.descriptor_force_dervs[s2].transpose();
			CPKMatrixD dot_vals = PK_MatMatMul_NT( envs.descriptors[s1], struc.descriptors[s2] );
			CPKMatrixD force_dot = PK_MatMatMul_NT( envs.descriptors[s1], struc.descriptor_force_dervs[s2] );

			CPKVectorD struc_force_dot = struc.descriptor_force_dots[s2];

			// Compute kernels. Can parallelize over environments.
			int n_sparse = envs.n_clusters_by_type[s1];
			int n_struc = struc.n_clusters_by_type[s2];
			int c_sparse = envs.cumulative_type_count[s1];

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_sparse; i++) {

				double norm_i = envs.descriptor_norms[s1](i);

				// Continue if sparse environment i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				int sparse_index = c_sparse + i;

				for (int j = 0; j < n_struc; j++) {

					double norm_j = struc.descriptor_norms[s2](j);
					double norm_ij = norm_i * norm_j;
					double norm_ij3 = norm_ij * norm_j * norm_j;

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					// Energy kernel.
					double norm_dot = dot_vals(i, j) / norm_ij;
					double dval = power * pow(norm_dot, power - 1);
					kern_mat(sparse_index, 0) += sig_sq * icm_val * pow(norm_dot, power);
					sig_mat(sparse_index, 0) += 2 * sig_new * icm_val * pow(norm_dot, power);
					icm_mats[icm_index](sparse_index, 0) += sig_sq * pow(norm_dot, power);

					// Force kernel.
					int n_neigh = struc.neighbor_counts[s2][j];
					int c_neigh = struc.cumulative_neighbor_counts[s2][j];
					int atom_index = struc.atom_indices[s2][j];

					for (int k = 0; k < n_neigh; k++) {

						int neighbor_index = struc.neighbor_indices[s2][c_neigh + k];
						int stress_counter = 0;

						for (int comp = 0; comp < 3; comp++) {

							int ind = c_neigh + k;
							int force_index = 3 * ind + comp;
							double f1 = force_dot(i, force_index) / norm_ij;
							double f2 = dot_vals(i, j) * struc_force_dot(force_index) / norm_ij3;
							double f3 = f1 - f2;
							double force_kern_val = sig_sq * icm_val * dval * f3;
							double sig_force_derv = 2 * sig_new * icm_val * dval * f3;
							double icm_force_derv = sig_sq * dval * f3;

							kern_mat(sparse_index, 1 + 3 * neighbor_index + comp) -= force_kern_val;
							kern_mat(sparse_index, 1 + 3 * atom_index + comp) += force_kern_val;

							sig_mat(sparse_index, 1 + 3 * neighbor_index + comp) -= sig_force_derv;
							sig_mat(sparse_index, 1 + 3 * atom_index + comp) += sig_force_derv;

							icm_mats[icm_index](sparse_index, 1 + 3 * neighbor_index + comp) -= icm_force_derv;
							icm_mats[icm_index](sparse_index, 1 + 3 * atom_index + comp) += icm_force_derv;

							for (int comp2 = comp; comp2 < 3; comp2++) {
								double coord = struc.neighbor_coordinates[s2](ind, comp2);
								kern_mat(sparse_index, 1 + 3 * struc.n_atoms + stress_counter) -= force_kern_val * coord * vol_inv;
								sig_mat(sparse_index, 1 + 3 * struc.n_atoms + stress_counter) -= sig_force_derv * coord * vol_inv;
								icm_mats[icm_index](sparse_index, 1 + 3 * struc.n_atoms + stress_counter) -= icm_force_derv * coord * vol_inv;
								stress_counter++;
							}
						}
					}
				}
			}
		}
	}

	std::vector<CPKMatrixD> kernel_gradients;
	kernel_gradients.push_back(kern_mat);
	kernel_gradients.push_back(sig_mat);

	for (int i = 0; i < n_icm_coeffs; i++)
		kernel_gradients.push_back(icm_mats[i]);

	return kernel_gradients;
}



CPKMatrixD NormalizedDotProduct_ICM::envs_struc( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps ) {

	// Set square of the signal variance.
	double sig_sq = hyps[0] * hyps[0];

	// Check types.
	int n_types_1 = envs.n_types;
	int n_types_2 = struc.n_types;
	assert(n_types_1 == n_types_2);

	// Check descriptor size.
	int n_descriptors_1 = envs.n_descriptors;
	int n_descriptors_2 = struc.n_descriptors;
	assert(n_descriptors_1 == n_descriptors_2);

	CPKMatrixD kern_mat = CPKMatrixD::Zero(envs.n_clusters, 1 + struc.n_atoms * 3 + 6);
	int n_types = envs.n_types;
	double vol_inv = 1.0 / struc.volume;
	double empty_thresh = 1.0e-8;

	for (int s1 = 0; s1 < n_types; s1++) {

		for (int s2 = 0; s2 < n_types; s2++) {

			int icm_index = get_icm_index(s1, s2, n_types);
			double icm_val = hyps[1 + icm_index];

			// Compute dot products. (Should be done in parallel with MKL.)
			//CPKMatrixD dot_vals = envs.descriptors[s1] * struc.descriptors[s2].transpose();
			//CPKMatrixD force_dot = envs.descriptors[s1] * struc.descriptor_force_dervs[s2].transpose();
			CPKMatrixD dot_vals = PK_MatMatMul_NT( envs.descriptors[s1], struc.descriptors[s2] );
			CPKMatrixD force_dot = PK_MatMatMul_NT( envs.descriptors[s1], struc.descriptor_force_dervs[s2] );

			CPKVectorD struc_force_dot = struc.descriptor_force_dots[s2];

			// Compute kernels. Can parallelize over environments.
			int n_sparse = envs.n_clusters_by_type[s1];
			int n_struc = struc.n_clusters_by_type[s2];
			int c_sparse = envs.cumulative_type_count[s1];

PK_PRAGMA_OMP( "omp parallel for" )
			for (int i = 0; i < n_sparse; i++) {

				double norm_i = envs.descriptor_norms[s1](i);

				// Continue if sparse environment i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				int sparse_index = c_sparse + i;

				for (int j = 0; j < n_struc; j++) {

					double norm_j = struc.descriptor_norms[s2](j);
					double norm_ij = norm_i * norm_j;
					double norm_ij3 = norm_ij * norm_j * norm_j;

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					// Energy kernel.
					double norm_dot = dot_vals(i, j) / norm_ij;
					double dval = power * pow(norm_dot, power - 1);
					kern_mat(sparse_index, 0) += sig_sq * icm_val * pow(norm_dot, power);

					// Force kernel.
					int n_neigh = struc.neighbor_counts[s2][j];
					int c_neigh = struc.cumulative_neighbor_counts[s2][j];
					int atom_index = struc.atom_indices[s2][j];

					for (int k = 0; k < n_neigh; k++) {

						int neighbor_index = struc.neighbor_indices[s2][c_neigh + k];
						int stress_counter = 0;

						for (int comp = 0; comp < 3; comp++) {

							int ind = c_neigh + k;
							int force_index = 3 * ind + comp;
							double f1 = force_dot(i, force_index) / norm_ij;
							double f2 = dot_vals(i, j) * struc_force_dot(force_index) / norm_ij3;
							double f3 = f1 - f2;
							double force_kern_val = sig_sq * icm_val * dval * f3;

							kern_mat(sparse_index, 1 + 3 * neighbor_index + comp) -= force_kern_val;
							kern_mat(sparse_index, 1 + 3 * atom_index + comp) += force_kern_val;

							for (int comp2 = comp; comp2 < 3; comp2++) {
								double coord = struc.neighbor_coordinates[s2](ind, comp2);
								kern_mat(sparse_index, 1 + 3 * struc.n_atoms + stress_counter) -= force_kern_val * coord * vol_inv;
								stress_counter++;
							}
						}
					}
				}
			}
		}
	}

	return kern_mat;
}



CPKMatrixD NormalizedDotProduct_ICM::struc_struc( const DescriptorValues & struc1, const DescriptorValues & struc2, const std::vector<double> & hyps ) {

	// Set square of the signal variance.
	double sig_sq = hyps[0] * hyps[0];

	int n_elements_1 = 1 + 3 * struc1.n_atoms + 6;
	int n_elements_2 = 1 + 3 * struc2.n_atoms + 6;
	CPKMatrixD kernel_matrix = CPKMatrixD::Zero(n_elements_1, n_elements_2);

	// Check types.
	int n_types_1 = struc1.n_types;
	int n_types_2 = struc2.n_types;
	//bool type_check = (n_types_1 == n_types_2);
	assert(n_types_1 == n_types_2);

	// Check descriptor size.
	int n_descriptors_1 = struc1.n_descriptors;
	int n_descriptors_2 = struc2.n_descriptors;
	assert(n_descriptors_1 == n_descriptors_2);

	double vol_inv_1 = 1.0 / struc1.volume;
	double vol_inv_2 = 1.0 / struc2.volume;

	double empty_thresh = 1.0e-8;
	std::vector<int> stress_inds{0, 3, 5};

	for (int s1 = 0; s1 < n_types_1; s1++) {

		for (int s2 = 0; s2 < n_types_1; s2++) {

			int icm_index = get_icm_index(s1, s2, n_types_1);
			double icm_val = hyps[1 + icm_index];

			// Compute dot products.
			//CPKMatrixD dot_vals = struc1.descriptors[s1] * struc2.descriptors[s2].transpose();
			//CPKMatrixD force_dot_1 = struc1.descriptor_force_dervs[s1] * struc2.descriptors[s2].transpose();
			//CPKMatrixD force_dot_2 = struc2.descriptor_force_dervs[s2] * struc1.descriptors[s1].transpose();
			//CPKMatrixD force_force = struc1.descriptor_force_dervs[s1] * struc2.descriptor_force_dervs[s2].transpose();
			CPKMatrixD dot_vals = PK_MatMatMul_NT( struc1.descriptors[s1], struc2.descriptors[s2] );
			CPKMatrixD force_dot_1 = PK_MatMatMul_NT( struc1.descriptor_force_dervs[s1], struc2.descriptors[s2] );
			CPKMatrixD force_dot_2 = PK_MatMatMul_NT( struc2.descriptor_force_dervs[s2], struc1.descriptors[s1] );
			CPKMatrixD force_force = PK_MatMatMul_NT( struc1.descriptor_force_dervs[s1], struc2.descriptor_force_dervs[s2] );

			CPKVectorD struc_force_dot_1 = struc1.descriptor_force_dots[s1];
			CPKVectorD struc_force_dot_2 = struc2.descriptor_force_dots[s2];

			// Compute kernels.
			int n_struc1 = struc1.n_clusters_by_type[s1];
			int n_struc2 = struc2.n_clusters_by_type[s2];

			// TODO: Parallelize.
			for (int i = 0; i < n_struc1; i++) {

				double norm_i = struc1.descriptor_norms[s1](i);

				// Continue if atom i has no neighbors.
				if (norm_i < empty_thresh)
					continue;

				double norm_i2 = norm_i * norm_i;
				double norm_i3 = norm_i2 * norm_i;

				for (int j = 0; j < n_struc2; j++) {

					double norm_j = struc2.descriptor_norms[s2](j);

					// Continue if atom j has no neighbors.
					if (norm_j < empty_thresh)
						continue;

					double norm_j2 = norm_j * norm_j;
					double norm_j3 = norm_j2 * norm_j;
					double norm_ij = norm_i * norm_j;

					// Energy/energy kernel.
					double norm_dot = dot_vals(i, j) / norm_ij;
					double c1 = (power - 1) * power * pow(norm_dot, power - 2);
					double c2 = power * pow(norm_dot, power - 1);
					kernel_matrix(0, 0) += sig_sq * icm_val * pow(norm_dot, power);

					int n_neigh_1 = struc1.neighbor_counts[s1][i];
					int c_neigh_1 = struc1.cumulative_neighbor_counts[s1][i];
					int c_ind_1 = struc1.atom_indices[s1][i];

					int n_neigh_2 = struc2.neighbor_counts[s2][j];
					int c_neigh_2 = struc2.cumulative_neighbor_counts[s2][j];
					int c_ind_2 = struc2.atom_indices[s2][j];

					// Energy/force and energy/stress kernels.
					for (int k = 0; k < n_neigh_2; k++) {

						int ind = c_neigh_2 + k;
						int neighbor_index = struc2.neighbor_indices[s2][ind];
						int stress_counter = 0;

						for (int comp = 0; comp < 3; comp++) {

							int force_index = 3 * ind + comp;
							double f1 = force_dot_2(force_index, i) / norm_ij;
							double f2 = dot_vals(i, j) * struc_force_dot_2(force_index) / (norm_i * norm_j3);
							double f3 = f1 - f2;
							double force_kern_val = sig_sq * icm_val * c2 * f3;

							// Energy/force.
							kernel_matrix(0, 1 + 3 * neighbor_index + comp) -= force_kern_val;
							kernel_matrix(0, 1 + 3 * c_ind_2 + comp) += force_kern_val;

							// Energy/stress.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								double coord = struc2.neighbor_coordinates[s2](ind, comp2);
								kernel_matrix(0, 1 + 3 * struc2.n_atoms + stress_counter) -= force_kern_val * coord * vol_inv_2;
								stress_counter++;
							}
						}
					}

					// Force/energy and stress/energy kernels.
					for (int k = 0; k < n_neigh_1; k++) {

						int ind = c_neigh_1 + k;
						int neighbor_index = struc1.neighbor_indices[s1][ind];
						int stress_counter = 0;

						for (int comp = 0; comp < 3; comp++) {

							int force_index = 3 * ind + comp;
							double f1 = force_dot_1(force_index, j) / norm_ij;
							double f2 = dot_vals(i, j) * struc_force_dot_1(force_index) / (norm_j * norm_i3);
							double f3 = f1 - f2;
							double force_kern_val = sig_sq * icm_val * c2 * f3;

							// Force/energy.
							kernel_matrix(1 + 3 * neighbor_index + comp, 0) -= force_kern_val;
							kernel_matrix(1 + 3 * c_ind_1 + comp, 0) += force_kern_val;

							// Stress/energy.
							for (int comp2 = comp; comp2 < 3; comp2++) {
								double coord = struc1.neighbor_coordinates[s1](ind, comp2);
								kernel_matrix(1 + 3 * struc1.n_atoms + stress_counter, 0) -= force_kern_val * coord * vol_inv_1;
								stress_counter++;
							}
						}
					}

					// Force/force, force/stress, stress/force, and stress/stress kernels.
					for (int k = 0; k < n_neigh_1; k++) {

						int ind1 = c_neigh_1 + k;
						int n_ind_1 = struc1.neighbor_indices[s1][ind1];

						for (int l = 0; l < n_neigh_2; l++) {

							int ind2 = c_neigh_2 + l;
							int n_ind_2 = struc2.neighbor_indices[s2][ind2];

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

									double kern_val = sig_sq * icm_val * (c1 * v1 * v2 + c2 * (v3 - v4 - v5 + v6));

									// Force/force.
									kernel_matrix(1 + c_ind_1 * 3 + m, 1 + c_ind_2 * 3 + n) += kern_val;
									kernel_matrix(1 + c_ind_1 * 3 + m, 1 + n_ind_2 * 3 + n) -= kern_val;
									kernel_matrix(1 + n_ind_1 * 3 + m, 1 + c_ind_2 * 3 + n) -= kern_val;
									kernel_matrix(1 + n_ind_1 * 3 + m, 1 + n_ind_2 * 3 + n) += kern_val;

									// Stress/force.
									int stress_ind_1 = stress_inds[m];

									for (int p = m; p < 3; p++) {
										double coord = struc1.neighbor_coordinates[s1](ind1, p);
										kernel_matrix(1 + 3 * struc1.n_atoms + stress_ind_1, 1 + c_ind_2 * 3 + n) -= kern_val * coord * vol_inv_1;
										kernel_matrix(1 + 3 * struc1.n_atoms + stress_ind_1, 1 + n_ind_2 * 3 + n) += kern_val * coord * vol_inv_1;
										stress_ind_1++;
									}

									// Force/stress.
									int stress_ind_2 = stress_inds[n];
									for (int p = n; p < 3; p++) {
										double coord = struc2.neighbor_coordinates[s2](ind2, p);
										kernel_matrix(1 + c_ind_1 * 3 + m, 1 + 3 * struc2.n_atoms + stress_ind_2) -= kern_val * coord * vol_inv_2;
										kernel_matrix(1 + n_ind_1 * 3 + m, 1 + 3 * struc2.n_atoms + stress_ind_2) += kern_val * coord * vol_inv_2;
										stress_ind_2++;
									}

									// Stress/stress.
									stress_ind_1 = stress_inds[m];
									for (int p = m; p < 3; p++) {
										double coord1 = struc1.neighbor_coordinates[s1](ind1, p);
										stress_ind_2 = stress_inds[n];
										for (int q = n; q < 3; q++) {
											double coord2 = struc2.neighbor_coordinates[s2](ind2, q);
											kernel_matrix(1 + 3 * struc1.n_atoms + stress_ind_1, 1 + 3 * struc2.n_atoms + stress_ind_2) += kern_val * coord1 * coord2 * vol_inv_1 * vol_inv_2;
											stress_ind_2++;
										}
										stress_ind_1++;
									}
								}
							}
						}
					}
				}
			}
		}
	}

	return kernel_matrix;
}



CPKVectorD NormalizedDotProduct_ICM::self_kernel_struc( const DescriptorValues & struc, const std::vector<double> & hyps ) {

	// Note: This can be made slightly faster by ignoring off-diagonal
	// kernel values (see normalized dot product implementation))
	//int n_elements = 1 + 3 * struc.n_atoms + 6;
	CPKMatrixD kernel_matrix = struc_struc( struc, struc, hyps );
	//CPKVectorD kernel_vector = kernel_matrix.diagonal();
	CPKVectorD kernel_vector = kernel_matrix.GetDiagonalVector();

	return kernel_vector;
}



void NormalizedDotProduct_ICM::set_hyperparameters( std::vector<double> new_hyps ) {

	sigma = new_hyps[0];
	sig2 = sigma * sigma;
	kernel_hyperparameters = new_hyps;

	// Store ICM coefficients.
	int icm_counter = 0;
	for (int i = 0; i < no_types; i++) {
		for (int j = i; j < no_types; j++) {
			icm_coeffs(i, j) = new_hyps[1 + icm_counter];
			icm_coeffs(j, i) = new_hyps[1 + icm_counter];
			icm_counter += 1;
		}
	}
}



// TODO: Implement.
CPKMatrixD NormalizedDotProduct_ICM::compute_mapping_coefficients( const SparseGP & gp_model, int kernel_index ) {

	UNUSED(kernel_index); UNUSED(gp_model);

	pkprintf_err( "\nNormalizedDotProduct_ICM::compute_mapping_coefficients(): Error: Not implemented yet.\n\n" );
	PKABORT;
}



CPKMatrixD NormalizedDotProduct_ICM::compute_varmap_coefficients( const SparseGP & gp_model, int kernel_index ) {

	UNUSED(kernel_index); UNUSED(gp_model);

	pkprintf_err( "\nNormalizedDotProduct_ICM::compute_varmap_coefficients(): Error: Mapping coefficients are not implemented for the squared exponential kernel. And never will be, because there are infinitely many of them.\n\n" );
	PKABORT;
}



void NormalizedDotProduct_ICM::write_info( std::ofstream & coeff_file ) {

	UNUSED(coeff_file);

	pkprintf_err( "\nNormalizedDotProduct_ICM::write_info(): Error: Not implemented.\n\n" );
	PKABORT;
}



int get_icm_index( int s1, int s2, int n_types ) {

	int s_min = std::min(s1, s2);
	int diff_1 = n_types - s_min;
	int diff_2 = abs(s1 - s2);
	int index_1 = (n_types * (n_types + 1) / 2) - (diff_1 * (diff_1 + 1) / 2);
	int icm_index = index_1 + diff_2;
	return icm_index;
}



// END #ifndef LOWMEM
#endif



// END  #ifdef PK_BUILD_xxx
#endif



