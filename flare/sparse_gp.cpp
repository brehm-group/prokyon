

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include <algorithm> // Random shuffle
#include <chrono>
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <numeric> // Iota
#include <assert.h>
#define _USE_MATH_DEFINES
#include <math.h>

#include "sparse_gp.h"

#include "debugprint.h"




SparseGP::SparseGP() {
}



SparseGP::SparseGP( std::vector<Kernel*> kernels, double energy_noise, double force_noise, double stress_noise ) {

	this->kernels = kernels;
	n_kernels = (int)kernels.size();
	Kuu_jitter = 1.0e-8; // default value
	//label_count = CPKVectorD::Zero(1);
	//label_count = Eigen::VectorXi::Zero( 1 );
	label_count = std::vector<int>( 1, 0 );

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
	this->force_noise = force_noise;
	this->stress_noise = stress_noise;

	// Initialize kernel lists.
	CPKMatrixD empty_matrix;
	for (int i = 0; i < (int)kernels.size(); i++) {
		Kuu_kernels.push_back( empty_matrix );
		Kuf_kernels.push_back( empty_matrix );
	}
}



void SparseGP::initialize_sparse_descriptors( const Structure & structure ) {

	if (sparse_descriptors.size() != 0)
		return;

	for (int i = 0; i < (int)structure.descriptors.size(); i++) {
		ClusterDescriptor empty_descriptor;
		empty_descriptor.initialize_cluster( structure.descriptors[ i ].n_types, structure.descriptors[ i ].n_descriptors );
		sparse_descriptors.push_back( empty_descriptor );
		std::vector<std::vector<int> > empty_indices;
		sparse_indices.push_back( empty_indices ); // NOTE: the sparse_indices should be of size n_kernels
	}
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
		CPKVectorD v = variances[i];
		stable_sort( indices.begin(), indices.end(), [&v](int i1, int i2) { return v(i1) > v(i2); } );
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
		CPKVectorD v = variances[i];
		stable_sort( indices.begin(), indices.end(), [&v](int i1, int i2) { return v(i1) > v(i2); } );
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



void SparseGP::add_specific_environments( const Structure & structure, const std::vector<int> atoms ) {

	PK_TIMER_START_2( FLARE_add_specific_envs );

	initialize_sparse_descriptors( structure );

	// Gather clusters with central atom in the given list.
	std::vector<std::vector<std::vector<int> > > indices_1;

	for (int i = 0; i < n_kernels; i++) {

		sparse_indices[i].push_back( atoms ); // for each kernel the added atoms are the same

		const int n_types = structure.descriptors[ i ].n_types;
		std::vector<std::vector<int> > indices_2;
		for (int j = 0; j < n_types; j++){
			const int n_clusters = structure.descriptors[ i ].n_clusters_by_type[ j ];
			std::vector<int> indices_3;
			for (int k = 0; k < n_clusters; k++){
				const int atom_index_1 = structure.descriptors[ i ].atom_indices[ j ][ k ];
				for (int l = 0; l < (int)atoms.size(); l++) {
					const int atom_index_2 = atoms[ l ];
					if (atom_index_1 == atom_index_2)
						indices_3.push_back( k );
				}
			}
			indices_2.push_back( indices_3 );
		}
		indices_1.push_back( indices_2 );
	}

	// Create cluster descriptors.
	std::vector<ClusterDescriptor> cluster_descriptors;
	for (int i = 0; i < n_kernels; i++)
		cluster_descriptors.push_back( ClusterDescriptor( structure.descriptors[ i ], indices_1[ i ] ) );

	// Update Kuu and Kuf.
	update_Kuu( cluster_descriptors );
	update_Kuf( cluster_descriptors );
	stack_Kuu();
	stack_Kuf();

	// Store sparse environments.
	for (int i = 0; i < n_kernels; i++)
		sparse_descriptors[ i ].add_clusters_by_type( structure.descriptors[ i ], indices_1[ i ] );

	PK_TIMER_STOP_2( FLARE_add_specific_envs );
}



//TODO different thresholds for different kernels
void SparseGP::add_uncertain_environments(
		const Structure & structure, const std::vector<int> & n_added, const double threshold
	) {

	PK_TIMER_START_2( FLARE_add_uncertain_envs );

	if ((int)n_added.size() != n_kernels) {
		pkprintf_err( "\nSparseGP::add_uncertain_environments(): Error: n_added must have the same size as the number of kernels.\n\n" );
		PKABORT;
	}

	m_iaEnvsAdded = std::vector<unsigned int>( structure.noa, 0 );

	initialize_sparse_descriptors( structure );

	// Compute cluster uncertainties.

	std::vector<CPKVectorD> variances( n_kernels );
	const std::vector<std::vector<int> > sorted_indices = sort_clusters_by_uncertainty( structure, variances );

	//std::stable_sort(variances[0].begin(), variances[0].end(), std::greater<double>());

	std::vector<std::vector<int> > n_sorted_indices;

	for (int i = 0; i < n_kernels; i++) {

		StableSortVector( variances[ i ], true );

		// Take the first N indices.
		int n_curr = n_added[ i ];
		if ((n_curr > (int)sorted_indices[ i ].size()) || (n_curr == 0))
			n_curr = (int)sorted_indices[ i ].size();

		std::vector<int> n_indices;

		for (int j = 0; j < n_curr; j++) {
			// only accept envs with variances > threshold
			if (variances[ i ]( j ) < threshold)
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
	stack_Kuu();
	stack_Kuf();

	// Store sparse environments.
	for (int i = 0; i < n_kernels; i++) {

		sparse_descriptors[ i ].add_clusters( structure.descriptors[ i ], n_sorted_indices[ i ] );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)n_sorted_indices[ i ].size(); k++) {
			const int cluster_val = n_sorted_indices[ i ][ k ];
			for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
				const int ccount = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
					const int val = cluster_val - ccount;
					const int atom_index = structure.descriptors[ i ].atom_indices[ j ][ val ];
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i+1 );
					break;
				}
			}
		}

		sparse_indices[i].push_back( added_indices );
	}

	PK_TIMER_STOP_2( FLARE_add_uncertain_envs );
}



void SparseGP::add_uncertain_environments( const Structure & structure, const std::vector<int> & n_added ) {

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
	stack_Kuu();
	stack_Kuf();

	// Store sparse environments.
	for (int i = 0; i < n_kernels; i++) {

		sparse_descriptors[ i ].add_clusters( structure.descriptors[ i ], n_sorted_indices[ i ] );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)n_sorted_indices[ i ].size(); k++) {
			const int cluster_val = n_sorted_indices[ i ][ k ];
			for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
				const int ccount = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
					const int val = cluster_val - ccount;
					const int atom_index = structure.descriptors[ i ].atom_indices[ j ][ val ];
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i+1 );
					break;
				}
			}
		}

		sparse_indices[i].push_back( added_indices );
	}

	PK_TIMER_STOP_2( FLARE_add_uncertain_envs );
}



void SparseGP::add_random_environments( const Structure & structure, const std::vector<int> & n_added ) {

	PK_TIMER_START_2( FLARE_add_random_envs );

	m_iaEnvsAdded = std::vector<unsigned int>( structure.noa, 0 );

	initialize_sparse_descriptors( structure );

	// Randomly select environments without replacement.
	std::vector<std::vector<int> > envs1;
	for (int i = 0; i < (int)structure.descriptors.size(); i++) { // NOTE: n_kernels might be diff from descriptors number
		std::vector<int> envs2;
		const int n_clusters = structure.descriptors[ i ].n_clusters;
		std::vector<int> clusters( n_clusters );
		std::iota( clusters.begin(), clusters.end(), 0 );
		std::random_shuffle( clusters.begin(), clusters.end() );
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
	stack_Kuu();
	stack_Kuf();

	// Store sparse environments.
	for (int i = 0; i < n_kernels; i++) {

		sparse_descriptors[ i ].add_clusters( structure.descriptors[ i ], envs1[ i ] );

		// find the atom index of added sparse env
		std::vector<int> added_indices;
		for (int k = 0; k < (int)envs1[ i ].size(); k++) {
			const int cluster_val = envs1[ i ][ k ];
			for (int j = 0; j < structure.descriptors[ i ].n_types; j++) {
				const int ccount = structure.descriptors[ i ].cumulative_type_count[ j ];
				const int ccount_p1 = structure.descriptors[ i ].cumulative_type_count[ j + 1 ];
				if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
					const int val = cluster_val - ccount;
					const int atom_index = structure.descriptors[ i ].atom_indices[ j ][ val ];
					added_indices.push_back( atom_index );
					bit_set_inplace( m_iaEnvsAdded[ atom_index ], i+1 );
					break;
				}
			}
		}

		sparse_indices[i].push_back( added_indices );
	}

	PK_TIMER_STOP_2( FLARE_add_random_envs );
}



void SparseGP::add_all_environments( const Structure & structure ) {

	PK_TIMER_START_2( FLARE_add_all_envs );

	unsigned int ti = 0;

	for (int i=0;i<n_kernels;i++)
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
	stack_Kuu();
	stack_Kuf();

	// Store sparse environments.
	std::vector<int> added_indices;
	for (int j = 0; j < structure.noa; j++)
		added_indices.push_back( j );

	for (int i = 0; i < n_kernels; i++) {
		sparse_descriptors[ i ].add_all_clusters( structure.descriptors[ i ] );
		sparse_indices[ i ].push_back( added_indices );
	}

	PK_TIMER_STOP_2( FLARE_add_all_envs );
}



void SparseGP::update_Kuu( const std::vector<ClusterDescriptor> & cluster_descriptors ) {

	PK_TIMER_START_2( FLARE_update_Kuu );

	// Update Kuu matrices.
	for (int i = 0; i < n_kernels; i++) {

		const CPKMatrixD prev_block = kernels[ i ]->envs_envs( sparse_descriptors[ i ], cluster_descriptors[ i ], kernels[ i ]->kernel_hyperparameters );
		const CPKMatrixD self_block = kernels[ i ]->envs_envs( cluster_descriptors[ i ], cluster_descriptors[ i ], kernels[ i ]->kernel_hyperparameters );

		const int n_sparse = sparse_descriptors[ i ].n_clusters;
		const int n_envs = cluster_descriptors[ i ].n_clusters;
		const int n_types = cluster_descriptors[ i ].n_types;

		CPKMatrixD kern_mat = CPKMatrixD::Zero( n_sparse + n_envs, n_sparse + n_envs );

		int n1 = 0; // Sparse descriptor counter 1
		int n2 = 0; // Cluster descriptor counter 1

		// TODO: Generalize to allow comparisons across types.
		for (int j = 0; j < n_types; j++) {

			int n3 = 0; // Sparse descriptor counter 2
			int n4 = 0; // Cluster descriptor counter 2
			const int n5 = sparse_descriptors[ i ].n_clusters_by_type[ j ];
			const int n6 = cluster_descriptors[ i ].n_clusters_by_type[ j ];

			for (int k = 0; k < n_types; k++){

				const int n7 = sparse_descriptors[ i ].n_clusters_by_type[ k ];
				const int n8 = cluster_descriptors[ i ].n_clusters_by_type[ k ];

				// This can be optimized by merging the "GetBlock()" into "AssignBlock()" below...
				const CPKMatrixD prev_vals_1 = prev_block.GetBlock( n1, n4, n5, n8 );
				const CPKMatrixD prev_vals_2 = prev_block.GetBlock( n3, n2, n7, n6 );
				const CPKMatrixD self_vals   = self_block.GetBlock( n2, n4, n6, n8 );

				//kern_mat.block(n1 + n2, n3 + n4, n5, n7) = Kuu_kernels[i].block(n1, n3, n5, n7);
				//kern_mat.block(n1 + n2, n3 + n4 + n7, n5, n8) = prev_vals_1;
				//kern_mat.block(n1 + n2 + n5, n3 + n4, n6, n7) = prev_vals_2.transpose();
				//kern_mat.block(n1 + n2 + n5, n3 + n4 + n7, n6, n8) = self_vals;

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
	for (int i = 0; i < n_kernels; i++) {

		const int n_sparse = sparse_descriptors[ i ].n_clusters;
		const int n_envs = cluster_descriptors[ i ].n_clusters;
		const int n_types = cluster_descriptors[ i ].n_types;

		// Precompute indices.
		//Eigen::ArrayXi inds = Eigen::ArrayXi::Zero( n_types + 1 );
		std::vector<int> inds( n_types + 1, 0 );
		int counter = 0;

		for (int j = 0; j < n_types; j++) {
			const int t1 = sparse_descriptors[ i ].n_clusters_by_type[ j ];
			const int t2 = cluster_descriptors[ i ].n_clusters_by_type[ j ];
			counter += t1 + t2;
			inds[ j + 1 ] = counter;
		}

		CPKMatrixD kern_mat = CPKMatrixD::Zero( n_sparse + n_envs, n_labels );

//PK_PRAGMA_OMP( "omp parallel for" )
		for (int j = 0; j < n_strucs; j++) {

			const int n_atoms = training_structures[ j ].noa;

//#ifdef PK_FLARE_LOWMEM
//			const CPKMatrixD envs_struc_kernels = kernels[i]->envs_struc( cluster_descriptors[i], training_structures[j].descriptors[i], kernels[i]->kernel_hyperparameters, training_structures[j]);
//#else
			const CPKMatrixD envs_struc_kernels = kernels[ i ]->envs_struc( cluster_descriptors[ i ], training_structures[ j ].descriptors[ i ], kernels[ i ]->kernel_hyperparameters);
//#endif

			int n1 = 0; // Sparse descriptor count
			int n2 = 0; // Cluster descriptor count

			for (int k = 0; k < n_types; k++) {

				int current_count = 0;
				const int u_ind = inds[ k ];
				const int n3 = sparse_descriptors[i].n_clusters_by_type[ k ];
				const int n4 = cluster_descriptors[i].n_clusters_by_type[ k ];

				if (training_structures[ j ].energy.GetDim() != 0) {

					// Fix MB 23.09.2024
					//if (n3 != 0)
						//kern_mat.block(u_ind, label_count(j), n3, 1) = Kuf_kernels[i].block(n1, label_count(j), n3, 1);
					kern_mat.AssignBlock( Kuf_kernels[ i ], n3, 1, n1, label_count[ j ], u_ind, label_count[ j ] );

					// Fix MB 23.09.2024
					//if (n4 != 0)
						//kern_mat.block(u_ind + n3, label_count(j), n4, 1) = envs_struc_kernels.block(n2, 0, n4, 1);
					kern_mat.AssignBlock( envs_struc_kernels, n4, 1, n2, 0, u_ind + n3, label_count[ j ] );

					current_count++;
				}

				if (training_structures[ j ].forces.GetDim() != 0) {

					const std::vector<int> atom_indices = training_atom_indices[ j ];

					for (int a = 0; a < (int)atom_indices.size(); a++) {  // Allow adding a subset of force labels

						// Fix MB 23.09.2024
						//if (n3 != 0) {
						//kern_mat.block(u_ind, label_count(j) + current_count, n3, 3) = Kuf_kernels[i].block(n1, label_count(j) + current_count, n3, 3);
						kern_mat.AssignBlock( Kuf_kernels[ i ], n3, 3, n1, label_count[ j ] + current_count, u_ind, label_count[ j ] + current_count );

						//kern_mat.block(u_ind + n3, label_count(j) + current_count, n4, 3) = envs_struc_kernels.block(n2, 1 + atom_indices[a] * 3, n4, 3);
						kern_mat.AssignBlock( envs_struc_kernels, n4, 3, n2, 1 + atom_indices[ a ] * 3, u_ind + n3, label_count[ j ] + current_count );
						//}
						current_count += 3;
					}
				}

				if (training_structures[j].stresses.GetDim() != 0) {

					// Fix MB 23.09.2024
					//if (n3 != 0)
						//kern_mat.block(u_ind, label_count(j) + current_count, n3, 6) = Kuf_kernels[i].block(n1, label_count(j) + current_count, n3, 6);
						kern_mat.AssignBlock( Kuf_kernels[ i ], n3, 6, n1, label_count[ j ] + current_count, u_ind, label_count[ j ] + current_count );

					// Fix MB 23.09.2024
					//if (n4 != 0)
						//kern_mat.block(u_ind + n3, label_count(j) + current_count, n4, 6) = envs_struc_kernels.block(n2, 1 + n_atoms * 3, n4, 6);
						kern_mat.AssignBlock( envs_struc_kernels, n4, 6, n2, 1 + n_atoms * 3, u_ind + n3, label_count[ j ] + current_count );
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
		double rel_e_noise, double rel_f_noise, double rel_s_noise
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

	// Update labels.
	//label_count.conservativeResize( training_structures.size() + 2 );
	label_count.resize( training_structures.size() + 2 );
	label_count[ training_structures.size() + 1 ] = n_labels + n_struc_labels;
	y.ConservativeResize( n_labels + n_struc_labels );

	//y.segment(n_labels, n_energy) = structure.energy;
	y.AssignSegment( structure.energy, n_energy, 0, n_labels );

	//y.segment(n_labels + n_energy + n_force, n_stress) = structure.stresses;
	y.AssignSegment( structure.stresses, n_stress, 0, n_labels + n_energy + n_force );

	for (int a = 0; a < (int)atoms.size(); a++)
		y.AssignSegment( structure.forces, 3, atoms[ a ] * 3, n_labels + n_energy + a * 3 );
		//y.segment(n_labels + n_energy + a * 3, 3) = structure.forces.segment(atoms[a] * 3, 3);

	// Update noise.
	noise_vector.ConservativeResize( n_labels + n_struc_labels );
	//noise_vector.segment(n_labels, n_energy) = CPKVectorD::Constant(n_energy, 1 / (energy_noise * energy_noise * rel_e_noise * rel_e_noise));
	//noise_vector.segment(n_labels + n_energy, n_force) = CPKVectorD::Constant(n_force, 1 / (force_noise * force_noise * rel_f_noise * rel_f_noise));
	//noise_vector.segment(n_labels + n_energy + n_force, n_stress) = CPKVectorD::Constant(n_stress, 1 / (stress_noise * stress_noise * rel_s_noise * rel_s_noise));
	noise_vector.AssignSegment( CPKVectorD::Constant( n_energy, 1.0 / (energy_noise * energy_noise * rel_e_noise * rel_e_noise) ), n_energy, 0, n_labels );
	noise_vector.AssignSegment( CPKVectorD::Constant( n_force, 1.0 / (force_noise * force_noise * rel_f_noise * rel_f_noise) ), n_force, 0, n_labels + n_energy );
	noise_vector.AssignSegment( CPKVectorD::Constant( n_stress, 1.0 / (stress_noise * stress_noise * rel_s_noise * rel_s_noise) ), n_stress, 0, n_labels + n_energy + n_force );

	// Save "1" vector for energy, force and stress noise, for likelihood gradient calculation
	e_noise_one.ConservativeResize( n_labels + n_struc_labels );
	f_noise_one.ConservativeResize( n_labels + n_struc_labels );
	s_noise_one.ConservativeResize( n_labels + n_struc_labels );

	//e_noise_one.segment(n_labels, n_struc_labels) = CPKVectorD::Zero(n_struc_labels);
	//f_noise_one.segment(n_labels, n_struc_labels) = CPKVectorD::Zero(n_struc_labels);
	//s_noise_one.segment(n_labels, n_struc_labels) = CPKVectorD::Zero(n_struc_labels);
	e_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
	f_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
	s_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );

	//e_noise_one.segment(n_labels, n_energy) = CPKVectorD::Constant(n_energy, 1 / (rel_e_noise * rel_e_noise));
	//f_noise_one.segment(n_labels + n_energy, n_force) = CPKVectorD::Constant(n_force, 1 / (rel_f_noise * rel_f_noise));
	//s_noise_one.segment(n_labels + n_energy + n_force, n_stress) = CPKVectorD::Constant(n_stress, 1 / (rel_s_noise * rel_s_noise));
	e_noise_one.AssignSegment( CPKVectorD::Constant( n_energy, 1.0 / (rel_e_noise * rel_e_noise) ), n_energy, 0, n_labels );
	f_noise_one.AssignSegment( CPKVectorD::Constant( n_force, 1.0 / (rel_f_noise * rel_f_noise) ), n_force, 0, n_labels + n_energy );
	s_noise_one.AssignSegment( CPKVectorD::Constant( n_stress, 1.0 / (rel_s_noise * rel_s_noise) ), n_stress, 0, n_labels + n_energy + n_force );

	inv_e_noise_one.ConservativeResize( n_labels + n_struc_labels );
	inv_f_noise_one.ConservativeResize( n_labels + n_struc_labels );
	inv_s_noise_one.ConservativeResize( n_labels + n_struc_labels );

	//inv_e_noise_one.segment(n_labels, n_struc_labels) = CPKVectorD::Zero(n_struc_labels);
	//inv_f_noise_one.segment(n_labels, n_struc_labels) = CPKVectorD::Zero(n_struc_labels);
	//inv_s_noise_one.segment(n_labels, n_struc_labels) = CPKVectorD::Zero(n_struc_labels);
	inv_e_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
	inv_f_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );
	inv_s_noise_one.AssignSegment( CPKVectorD::Zero( n_struc_labels ), n_struc_labels, 0, n_labels );

	//inv_e_noise_one.segment(n_labels, n_energy) = CPKVectorD::Constant(n_energy, rel_e_noise * rel_e_noise);
	//inv_f_noise_one.segment(n_labels + n_energy, n_force) = CPKVectorD::Constant(n_force, rel_f_noise * rel_f_noise);
	//inv_s_noise_one.segment(n_labels + n_energy + n_force, n_stress) = CPKVectorD::Constant(n_stress, rel_s_noise * rel_s_noise);
	inv_e_noise_one.AssignSegment( CPKVectorD::Constant( n_energy, rel_e_noise * rel_e_noise ), n_energy, 0, n_labels );
	inv_f_noise_one.AssignSegment( CPKVectorD::Constant( n_force, rel_f_noise * rel_f_noise ), n_force, 0, n_labels + n_energy );
	inv_s_noise_one.AssignSegment( CPKVectorD::Constant( n_stress, rel_s_noise * rel_s_noise ), n_stress, 0, n_labels + n_energy + n_force );

	// Update Kuf kernels.
	CPKMatrixD envs_struc_kernels;

	for (int i = 0; i < n_kernels; i++) {

		const int n_sparse = sparse_descriptors[i].n_clusters;

//#ifdef PK_FLARE_LOWMEM
//		envs_struc_kernels = kernels[i]->envs_struc( sparse_descriptors[i], structure.descriptors[i], kernels[i]->kernel_hyperparameters, structure );
//#else
		envs_struc_kernels = kernels[ i ]->envs_struc( sparse_descriptors[ i ], structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters );
//#endif

		Kuf_kernels[ i ].ConservativeResize( n_sparse, n_labels + n_struc_labels );

		//Kuf_kernels[i].block(0, n_labels, n_sparse, n_energy) = envs_struc_kernels.block(0, 0, n_sparse, n_energy);
		Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_energy, 0, 0, 0, n_labels );

		//Kuf_kernels[i].block(0, n_labels + n_energy + n_force, n_sparse, n_stress) = envs_struc_kernels.block(0, 1 + n_atoms * 3, n_sparse, n_stress);
		Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_stress, 0, 1 + n_atoms * 3, 0, n_labels + n_energy + n_force );

		// Only add forces from `atoms`
		for (int a = 0; a < (int)atoms.size(); a++)
			Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, 3, 0, 1 + atoms[ a ] * 3, 0, n_labels + n_energy + a * 3 ); // if n_energy=0, we can not use n_energy but 1
			//Kuf_kernels[i].block(0, n_labels + n_energy + a * 3, n_sparse, 3) = envs_struc_kernels.block(0, 1 + atoms[a] * 3, n_sparse, 3); // if n_energy=0, we can not use n_energy but 1
	}

	// Update label count.
	n_energy_labels += n_energy;
	n_force_labels += n_force;
	n_stress_labels += n_stress;
	n_labels += n_struc_labels;

	// Store training structure.
	training_structures.push_back( structure );
	n_strucs++;

	// Update Kuf.
	stack_Kuf();

	PK_TIMER_STOP_2( FLARE_add_training_structure );
}



void SparseGP::stack_Kuu() {

	PK_TIMER_START_2( FLARE_stack_Kuu );

	// Update Kuu.
	Kuu = CPKMatrixD::Zero( n_sparse, n_sparse );
	int count = 0;

	for (int i = 0; i < (int)Kuu_kernels.size(); i++) {

		const int size = Kuu_kernels[ i ].GetRows();

		//Kuu.block(count, count, size, size) = Kuu_kernels[i];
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

		//Kuf.block(count, 0, size, n_labels) = Kuf_kernels[i];
		Kuf.AssignBlock( Kuf_kernels[ i ], size, n_labels, 0, 0, count, 0 );
		count += size;
	}

	PK_TIMER_STOP_2( FLARE_stack_Kuf );
}



void SparseGP::update_matrices_QR() {

	PK_TIMER_START_2( FLARE_update_matrices_QR );

	// Store square root of noise vector.
	//CPKVectorD noise_vector_sqrt = sqrt(noise_vector.array());
	CPKVectorD noise_vector_sqrt( noise_vector.GetDim() );

	for (int z=0;z<noise_vector.GetDim();z++)
		noise_vector_sqrt( z ) = sqrt( noise_vector( z ) );

	// Cholesky decompose Kuu.
	//Eigen::LLT<CPKMatrixD> chol( Kuu + Kuu_jitter * CPKMatrixD::Identity(Kuu.GetRows(), Kuu.GetCols()));
	//L_inv = chol.matrixL().solve(Kuu_eye);

	CPKMatrixD L;

	// Get the inverse of Kuu from Cholesky decomposition.
	const CPKMatrixD Kuu_eye = CPKMatrixD::Identity( Kuu.GetRows(), Kuu.GetCols() );

	PK_Cholesky_Solve( PK_MatAdd( Kuu, PK_MatScale( Kuu_jitter, CPKMatrixD::Identity( Kuu.GetRows(), Kuu.GetCols() ) ) ), L, Kuu_eye, L_inv );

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
	//b.segment(0, Kuf.GetCols()) = noise_vector_sqrt.asDiagonal() * y;
	b.AssignSegment( PK_MatVecMul( noise_vector_sqrt.ToDiagonalMatrix(), y ), Kuf.GetCols(), 0, 0 );

	// QR decompose A.
	//Eigen::HouseholderQR<CPKMatrixD> qr(A);
	//CPKVectorD Q_b = qr.householderQ().transpose() * b;
	//R_inv = qr.matrixQR().block(0, 0, Kuu.GetCols(), Kuu.GetCols()).triangularView<Eigen::Upper>().solve(Kuu_eye);

	CPKVectorD Q_b;
	PK_QR_Stuff( A, b, Q_b, Kuu_eye, R_inv );

	R_inv_diag = R_inv.GetDiagonalVector();

/*	if (R_inv.GetCols() != Q_b.GetDim()) {
		pkprintf_err( "Error: Mismatch (%dx%d) * (%d).\n\n", R_inv.GetRows(), R_inv.GetCols(), Q_b.GetDim() );
		pkprintf_err( "Alpha before %d.\n", alpha.GetDim() );
		//alpha = R_inv * Q_b.head( R_inv.GetCols() );
		pkprintf_err( "Alpha after %d.\n", alpha.GetDim() );
	} else {
	//if ((Q_b.rows() != 0) && (Q_b.cols() != 0))
		alpha = PK_MatVecMul( R_inv, Q_b );
	}*/

	alpha = PK_MatVecMul( R_inv, Q_b.GetSegment( 0, R_inv.GetCols() ) );

	//Sigma = R_inv * R_inv.transpose();
	Sigma = PK_MatMatMul_NT( R_inv, R_inv );

	PK_TIMER_STOP_2( FLARE_update_matrices_QR );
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

//#ifdef PK_FLARE_LOWMEM
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure);
//		kernel_mat.AssignBlock( kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure ), size, n_out, 0, 0, count, 0 );
//#else
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters );
		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters ),
			size, n_out, 0, 0, count, 0 );
//#endif

		count += size;
	}

	//test_structure.mean_efs = kernel_mat.transpose() * alpha;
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

//#ifdef PK_FLARE_LOWMEM
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure);
//		kernel_mat.AssignBlock( kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure), size, n_out, 0, 0, count, 0 );
//#else
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters);
		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters),
			size, n_out, 0, 0, count, 0 );
//#endif

		count += size;
	}

	//test_structure.mean_efs = kernel_mat.transpose() * alpha;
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

//#ifdef PK_FLARE_LOWMEM
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure);
//		kernel_mat.AssignBlock( kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure ), size, n_out, 0, 0, count, 0 );
//#else
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters);
		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters ),
			size, n_out, 0, 0, count, 0 );
//#endif

		count += size;
	}

	//test_structure.mean_efs = kernel_mat.transpose() * alpha;
	test_structure.mean_efs = PK_MatVecMul_T( kernel_mat, alpha );

	//CPKMatrixD variance_sqrt = kernel_mat.transpose() * R_inv;
	const CPKMatrixD variance_sqrt = PK_MatMatMul_TN( kernel_mat, R_inv );

	//test_structure.variance_efs = (variance_sqrt * variance_sqrt.transpose()).diagonal();
	test_structure.variance_efs = PK_MatMatMul_NT( variance_sqrt, variance_sqrt ).GetDiagonalVector();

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

//#ifdef PK_FLARE_LOWMEM
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure);
//		kernel_mat.AssignBlock( kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure), size, n_out, 0, 0, count, 0 );
//#else
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters);
		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters),
			size, n_out, 0, 0, count, 0 );
//#endif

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
		test_structure.variance_efs = PK_MatMatMul_NT( variance_sqrt, variance_sqrt ).GetDiagonalVector();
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

//#ifdef PK_FLARE_LOWMEM
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure );
//		kernel_mat.AssignBlock( kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters, test_structure ), size, n_out, 0, 0, count, 0 );
//#else
		//kernel_mat.block(count, 0, size, n_out) = kernels[i]->envs_struc( sparse_descriptors[i], test_structure.descriptors[i], kernels[i]->kernel_hyperparameters );
		kernel_mat.AssignBlock( kernels[ i ]->envs_struc( sparse_descriptors[ i ], test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters ),
			size, n_out, 0, 0, count, 0 );
//#endif

		count += size;
	}

	//test_structure.mean_efs = kernel_mat.transpose() * alpha;
	test_structure.mean_efs = PK_MatVecMul_T( kernel_mat, alpha );

	// Compute variances.
	CPKVectorD K_self = CPKVectorD::Zero( n_out );

	for (int i = 0; i < n_kernels; i++)
		K_self = PK_VecAdd( K_self, kernels[ i ]->self_kernel_struc( test_structure.descriptors[ i ], kernels[ i ]->kernel_hyperparameters ) );
		//K_self += kernels[i]->self_kernel_struc( test_structure.descriptors[i], kernels[i]->kernel_hyperparameters );

	//Q_self = (kernel_mat.transpose() * Kuu_inverse * kernel_mat).diagonal();
	const CPKVectorD Q_self = PK_MatMatMatMul_TNN( kernel_mat, Kuu_inverse, kernel_mat ).GetDiagonalVector();

	//V_SOR = (kernel_mat.transpose() * Sigma * kernel_mat).diagonal();
	const CPKVectorD V_SOR = PK_MatMatMatMul_TNN( kernel_mat, Sigma, kernel_mat ).GetDiagonalVector();

	//test_structure.variance_efs = K_self - Q_self + V_SOR;
	test_structure.variance_efs = PK_VecAdd( PK_VecDiff( K_self, Q_self ), V_SOR );

	PK_TIMER_STOP_2( FLARE_predict_DTC );
}



void SparseGP::compute_likelihood_stable() {

	PK_TIMER_START_2( FLARE_compute_lkh_stable );

	// Compute inverse of Qff from Sigma.
	const CPKMatrixD noise_diag = noise_vector.ToDiagonalMatrix();

	//data_fit = -(1. / 2.) * y.transpose() * noise_diag * (y - Kuf.transpose() * alpha);
	data_fit = -(1.0 / 2.0) * PK_DotP( y, PK_MatVecMul( noise_diag, PK_VecDiff( y, PK_MatVecMul_T( Kuf, alpha ) ) ) );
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

	pkprintf( "like comp data %f %f\n", complexity_penalty, data_fit );
	pkprintf( "noise_det Kuu_inv_det sigma_inv_det %f %f %f\n", noise_det, Kuu_inv_det, sigma_inv_det );

	log_marginal_likelihood = complexity_penalty + data_fit + constant_term;

	PK_TIMER_STOP_2( FLARE_compute_lkh_stable );
}



double SparseGP::compute_likelihood_gradient_stable( bool precomputed_KnK ) {

	PK_TIMER_START_2( FLARE_compute_lkh_grad_stable );

	// Compute training data fitting loss
	//CPKVectorD K_alpha = Kuf.transpose() * alpha;
	const CPKVectorD K_alpha = PK_MatVecMul_T( Kuf, alpha );
	//CPKVectorD y_K_alpha = y - K_alpha;
	const CPKVectorD y_K_alpha = PK_VecDiff( y, K_alpha );
	//data_fit = -(1. / 2.) * y.transpose() * noise_vector.cwiseProduct(y_K_alpha);
	//data_fit = -(1. / 2.) * PK_MatVecMul( y.Transpose(), PK_VecVecCWMul( noise_vector, y_K_alpha ) )( 0 );
	data_fit = -(1.0 / 2.0) * PK_DotP( y, PK_VecVecCWMul( noise_vector, y_K_alpha ) );
	constant_term = -(1.0 / 2.0) * n_labels * log( 2.0 * M_PI );

	// Compute complexity penalty.
	double noise_det = 0;
	for (int i = 0; i < noise_vector.GetDim(); i++)
		noise_det += log(noise_vector(i));

	assert( L_diag.GetDim() == R_inv_diag.GetDim() );
	double Kuu_inv_det = 0;
	double sigma_inv_det = 0;
//PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < L_diag.GetDim(); i++) {
		Kuu_inv_det -= 2.0 * log( abs( L_diag( i ) ) );
		sigma_inv_det += 2.0 * log( abs( R_inv_diag( i ) ) );
	}

	complexity_penalty = (1. / 2.) * (noise_det + Kuu_inv_det + sigma_inv_det);
	log_marginal_likelihood = complexity_penalty + data_fit + constant_term;

	// Compute Kuu and Kuf matrices and gradients.
	const int n_hyps_total = (int)hyperparameters.size();

	//CPKMatrixD Kuu_mat = CPKMatrixD::Zero(n_sparse, n_sparse);
	//CPKMatrixD Kuf_mat = CPKMatrixD::Zero(n_sparse, n_labels);

	std::vector<CPKMatrixD> Kuu_grad, Kuf_grad, Kuu_grads, Kuf_grads;

	int n_hyps, hyp_index = 0 /*, grad_index = 0*/;
	std::vector<double> hyps_curr;

	int count = 0;
	CPKVectorD complexity_grad = CPKVectorD::Zero( n_hyps_total );
	CPKVectorD datafit_grad = CPKVectorD::Zero( n_hyps_total );
	likelihood_gradient = CPKVectorD::Zero( n_hyps_total );

	for (int i = 0; i < n_kernels; i++) {

		n_hyps = (int)kernels[i]->kernel_hyperparameters.size();

		//hyps_curr = hyperparameters.segment(hyp_index, n_hyps);
		//hyps_curr = hyperparameters.GetSegment( hyp_index, n_hyps );
		hyps_curr = std::vector<double>( n_hyps );
		for (int z=0;z<n_hyps;z++)
			hyps_curr[ z ] = hyperparameters[ hyp_index + z ];

		const int size = Kuu_kernels[i].GetRows();

		Kuu_grad = kernels[i]->Kuu_grad( sparse_descriptors[ i ], Kuu_kernels[ i ], hyps_curr );
		if (!precomputed_KnK)
			Kuf_grad = kernels[ i ]->Kuf_grad( sparse_descriptors[ i ], training_structures, i, Kuf_kernels[ i ], hyps_curr );

		//Kuu_mat.block(count, count, size, size) = Kuu_grad[0];
		//Kuf_mat.block(count, 0, size, n_labels) = Kuf_grad[0];
		CPKMatrixD Kuu_i = Kuu_grad[ 0 ];

		for (int j = 0; j < n_hyps; j++) {

			Kuu_grads.push_back( CPKMatrixD::Zero(n_sparse, n_sparse) );

			//Kuu_grads[hyp_index + j].block(count, count, size, size) = Kuu_grad[j + 1];
			Kuu_grads[ hyp_index + j ].AssignBlock( Kuu_grad[ j + 1 ], size, size, 0, 0, count, count );

			if (!precomputed_KnK) {
				Kuf_grads.push_back( CPKMatrixD::Zero(n_sparse, n_labels) );
				//Kuf_grads[hyp_index + j].block(count, 0, size, n_labels) = Kuf_grad[j + 1];
				Kuf_grads[ hyp_index + j ].AssignBlock( Kuf_grad[ j + 1 ], size, n_labels, 0, 0, count, 0 );
			}

			// Compute Pi matrix and save as an intermediate variable for derivative of complexity
			CPKMatrixD dK_noise_K;
			if (precomputed_KnK) {
				dK_noise_K = compute_dKnK( i );
			} else {
				//CPKMatrixD noise_diag = noise_vector.asDiagonal();
				const CPKMatrixD noise_diag = noise_vector.ToDiagonalMatrix();
				//dK_noise_K = Kuf_grads[hyp_index + j] * noise_diag * Kuf.transpose();
				dK_noise_K = PK_MatMatMatMul_NNT( Kuf_grads[ hyp_index + j ], noise_diag, Kuf );
			}

			//CPKMatrixD Pi_mat = dK_noise_K + dK_noise_K.transpose() + Kuu_grads[hyp_index + j];
			const CPKMatrixD Pi_mat = PK_MatAdd( dK_noise_K, PK_MatAdd( dK_noise_K.Transpose(), Kuu_grads[ hyp_index + j ] ) );

			// Derivative of complexity over sigma
			// TODO: the 2nd term is not very stable numerically, because dK_noise_K is very large, and Kuu_grads is small
			//complexity_grad(hyp_index + j) += 1./2. * (Kuu_i.inverse() * Kuu_grad[j + 1]).trace() - 1./2. * (Pi_mat * Sigma).trace();
			complexity_grad( hyp_index + j ) += 1.0/2.0 * PK_MatMatMul( Kuu_i.Inverse(), Kuu_grad[ j + 1 ]).Trace() - 1./2. * PK_MatMatMul( Pi_mat, Sigma).Trace();

			// Derivative of data_fit over sigma
			CPKVectorD dK_alpha;
			if (precomputed_KnK) {
				CPKMatrixD dKuf = CPKMatrixD::Zero( n_sparse, n_labels );
				//dKuf.block(count, 0, size, n_labels) = Kuf.block(count, 0, size, n_labels);
				dKuf.AssignBlock( Kuf, size, n_labels, count, 0, count, 0 );
				//dK_alpha = (2. / hyps_curr(j)) * dKuf.transpose() * alpha;
				dK_alpha = PK_VecScale( (2.0 / hyps_curr[ j ]), PK_MatVecMul_T( dKuf, alpha ) );
			} else
				dK_alpha = PK_MatVecMul_T( Kuf_grads[ hyp_index + j ], alpha );
				//dK_alpha = Kuf_grads[hyp_index + j].transpose() * alpha;

			//datafit_grad(hyp_index + j) += dK_alpha.transpose() * noise_vector.cwiseProduct(y_K_alpha);
			datafit_grad( hyp_index + j ) += PK_DotP( dK_alpha, PK_VecVecCWMul( noise_vector, y_K_alpha) );

			//datafit_grad(hyp_index + j) += - 1./2. * alpha.transpose() * Kuu_grads[hyp_index + j] * alpha;
			datafit_grad( hyp_index + j ) += - 1.0/2.0 * PK_DotP( alpha, PK_MatVecMul( Kuu_grads[ hyp_index + j] , alpha ) );

			likelihood_gradient( hyp_index + j ) += complexity_grad( hyp_index + j ) + datafit_grad( hyp_index + j );
		}

		count += size;
		hyp_index += n_hyps;
	}

	// Derivative of complexity over noise
	const double en3 = energy_noise * energy_noise * energy_noise;
	const double fn3 = force_noise  * force_noise  * force_noise;
	const double sn3 = stress_noise * stress_noise * stress_noise;

	compute_KnK( precomputed_KnK );
	complexity_grad( hyp_index     ) = - n_energy_labels / energy_noise + PK_MatMatMul( KnK_e, Sigma ).Trace() / en3;
	complexity_grad( hyp_index + 1 ) = - n_force_labels  / force_noise  + PK_MatMatMul( KnK_f, Sigma ).Trace() / fn3;
	complexity_grad( hyp_index + 2 ) = - n_stress_labels / stress_noise + PK_MatMatMul( KnK_s, Sigma ).Trace() / sn3;

	// Derivative of data_fit over noise
	//datafit_grad(hyp_index    ) = y_K_alpha.transpose() * e_noise_one.cwiseProduct(y_K_alpha);
	datafit_grad( hyp_index     ) = PK_DotP( y_K_alpha, PK_VecVecCWMul( e_noise_one, y_K_alpha ) );
	datafit_grad( hyp_index     ) /= en3;
	//datafit_grad(hyp_index + 1) = y_K_alpha.transpose() * f_noise_one.cwiseProduct(y_K_alpha);
	datafit_grad( hyp_index + 1 ) = PK_DotP( y_K_alpha, PK_VecVecCWMul( f_noise_one, y_K_alpha) );
	datafit_grad( hyp_index + 1 ) /= fn3;
	//datafit_grad(hyp_index + 2) = y_K_alpha.transpose() * s_noise_one.cwiseProduct(y_K_alpha);
	datafit_grad( hyp_index + 2 ) = PK_DotP( y_K_alpha, PK_VecVecCWMul( s_noise_one, y_K_alpha) );
	datafit_grad( hyp_index + 2 ) /= sn3;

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
	//Kuf_e_noise_Kfu = {};
	//Kuf_f_noise_Kfu = {};
	//Kuf_s_noise_Kfu = {};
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

			//Kuf_e_noise_Kfu.push_back(Kuf_kernels[i] * e_noise_one.asDiagonal() * Kuf_kernels[j].transpose() / sig4);
			//Kuf_f_noise_Kfu.push_back(Kuf_kernels[i] * f_noise_one.asDiagonal() * Kuf_kernels[j].transpose() / sig4);
			//Kuf_s_noise_Kfu.push_back(Kuf_kernels[i] * s_noise_one.asDiagonal() * Kuf_kernels[j].transpose() / sig4);
			Kuf_e_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatMatMatMul_NNT( Kuf_kernels[ i ], e_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
			Kuf_f_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatMatMatMul_NNT( Kuf_kernels[ i ], f_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
			Kuf_s_noise_Kfu.push_back( PK_MatScale( 1.0/sig4, PK_MatMatMatMul_NNT( Kuf_kernels[ i ], s_noise_one.ToDiagonalMatrix(), Kuf_kernels[ j ] ) ) );
		}
	}
}



void SparseGP::compute_KnK( bool precomputed ) {

	// Compute Kuf * noise_vector * Kfu sperately for energy, force and stress noises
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

				//KnK_e.block(count_i, count_j, size_i, size_j) += Kuf_e_noise_Kfu[count_ij] * sig4;
				//KnK_f.block(count_i, count_j, size_i, size_j) += Kuf_f_noise_Kfu[count_ij] * sig4;
				//KnK_s.block(count_i, count_j, size_i, size_j) += Kuf_s_noise_Kfu[count_ij] * sig4;
				KnK_e.AssignBlock( PK_MatScale( sig4, Kuf_e_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
				KnK_f.AssignBlock( PK_MatScale( sig4, Kuf_f_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
				KnK_s.AssignBlock( PK_MatScale( sig4, Kuf_s_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );

				count_ij += 1;
				count_j += size_j;
			}

			count_i += size_i;
		}

	} else {

		//KnK_e = Kuf * e_noise_one.asDiagonal() * Kuf.transpose();
		//KnK_f = Kuf * f_noise_one.asDiagonal() * Kuf.transpose();
		//KnK_s = Kuf * s_noise_one.asDiagonal() * Kuf.transpose();
		KnK_e = PK_MatMatMatMul_NNT( Kuf, e_noise_one.ToDiagonalMatrix(), Kuf );
		KnK_f = PK_MatMatMatMul_NNT( Kuf, f_noise_one.ToDiagonalMatrix(), Kuf );
		KnK_s = PK_MatMatMatMul_NNT( Kuf, s_noise_one.ToDiagonalMatrix(), Kuf );
	}
}



CPKMatrixD SparseGP::compute_dKnK( int i ) {

	// Compute Kuf_gra * noise_vector * Kfu sperately for energy, force and stress noises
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
		const double sig3f = sig3 / (force_noise * force_noise);
		const double sig3s = sig3 / (stress_noise * stress_noise);

		//dKnK.block(count_i, count_j, size_i, size_j) += Kuf_e_noise_Kfu[count_ij] * sig3e;
		//dKnK.block(count_i, count_j, size_i, size_j) += Kuf_f_noise_Kfu[count_ij] * sig3f;
		//dKnK.block(count_i, count_j, size_i, size_j) += Kuf_s_noise_Kfu[count_ij] * sig3s;
		dKnK.AssignBlock( PK_MatScale( sig3e, Kuf_e_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
		dKnK.AssignBlock( PK_MatScale( sig3f, Kuf_f_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );
		dKnK.AssignBlock( PK_MatScale( sig3s, Kuf_s_noise_Kfu[ count_ij ] ), size_i, size_j, 0, 0, count_i, count_j );

		count_ij++;
		count_j += size_j;
	}

	return dKnK;
}



void SparseGP::compute_likelihood() {

	pkprintf_err( "\nSparseGP::compute_likelihood(): Currently not implemented.\n\n" );
	PKABORT;

/*  if (n_labels == 0) {
		pkprintf_err( PK_COL_PINK, "\nSparseGP::compute_likelihood(): Warning: The likelihood is being computed without any labels in the training set. The result won't be meaningful.\n\n" );
		return;
	}

	// Construct noise vector.
	//CPKVectorD noise = 1 / noise_vector.array();
	CPKVectorD noise( noise_vector.GetDim() );
	for (int z=0;z<noise_vector.GetDim();z++)
			noise(z) = 1.0 / noise_vector(z);

	//CPKMatrixD Qff_plus_lambda =
	//    Kuf.transpose() * Kuu_inverse * Kuf +
	//    noise.asDiagonal() * CPKMatrixD::Identity(n_labels, n_labels);

	CPKMatrixD Qff_plus_lambda = PK_MatAdd(
			PK_MatMatMatMul_TNN( Kuf, Kuu_inverse, Kuf ),
			PK_MatMatMul( noise.ToDiagonalMatrix(), CPKMatrixD::Identity(n_labels, n_labels) ) );

	// Decompose the matrix. Use QR decomposition instead of LLT/LDLT becaues Qff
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
	//data_fit = -(1. / 2.) * PK_MatVecMul( y.Transpose(), Q_inv_y )( 0 );
	data_fit = -(1. / 2.) * PK_DotP( y, Q_inv_y );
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
		likelihood_gradient(i) = (complexity_grad + datafit_grad) / 2.;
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
		//new_hyps = hyps.GetSegment( hyp_index, n_hyps );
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
			PK_VecScale( 1.0 / (force_noise * force_noise), f_noise_one ),
			PK_VecScale( 1.0 / (stress_noise * stress_noise), s_noise_one ) );

	// Update remaining matrices.
	update_matrices_QR();
}



void SparseGP::write_mapping_coefficients( std::string file_name, std::string contributor, int kernel_index ) {

	// Compute mapping coefficients.
	CPKMatrixD mapping_coeffs = kernels[kernel_index]->compute_mapping_coefficients( *this, kernel_index );

	// Make beta file.
	std::ofstream coeff_file;
	coeff_file.open( file_name );

	// Record the date.
	time_t now = std::time(0);
	std::string t(ctime(&now));
	coeff_file << "DATE: ";
	coeff_file << t.substr(0, t.length() - 1) << " ";

	// Record the contributor.
	coeff_file << "CONTRIBUTOR: ";
	coeff_file << contributor << "\n";

	// Write the kernel power
	kernels[kernel_index]->write_info(coeff_file);

	// Write descriptor information to file.
	int coeff_size = mapping_coeffs.GetRowVector(0).GetDim();
	training_structures[0].descriptor_calculators[kernel_index]->write_to_file( coeff_file, coeff_size);

	// Write beta vectors to file.
	coeff_file << std::scientific << std::setprecision(16);

	int count = 0;

	for (int i = 0; i < mapping_coeffs.GetRows(); i++) {

		CPKVectorD coeff_vals = mapping_coeffs.GetRowVector(i);

		// Start a new line for each beta.
		if (count != 0)
			coeff_file << "\n";

		for (int j = 0; j < coeff_vals.GetDim(); j++) {
			double coeff_val = coeff_vals(j);

			// Pad with 2 spaces if positive, 1 if negative.
			if (coeff_val > 0)
				coeff_file << "  ";
			else
				coeff_file << " ";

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
	training_structures[0].descriptor_calculators[kernel_index]->write_to_file(coeff_file, coeff_size);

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
		training_structures[0].descriptor_calculators[i]->write_to_file( coeff_file, n_kernels );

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



double SparseGP::ReportMem( int depth ) {

	double ret=0.0, tf;
	int z;

	pkprintf( ">>> SparseGP >>>\n" );

	//ret += ReportMemVar( hyperparameters, "hyperparameters" );
	ret += ReportMemVar( Kuu_kernels, "Kuu_kernels" );
	ret += ReportMemVar( Kuf_kernels, "Kuf_kernels" );
	ret += ReportMemVar( Kuu, "Kuu" );
	ret += ReportMemVar( Kuf, "Kuf" );
	ret += ReportMemVar( Kuf_e_noise_Kfu, "Kuf_e_noise_Kfu" );
	ret += ReportMemVar( Kuf_f_noise_Kfu, "Kuf_f_noise_Kfu" );
	ret += ReportMemVar( Kuf_s_noise_Kfu, "Kuf_s_noise_Kfu" );
	ret += ReportMemVar( KnK_e, "KnK_e" );
	ret += ReportMemVar( KnK_f, "KnK_f" );
	ret += ReportMemVar( KnK_s, "KnK_s" );
	ret += ReportMemVar( Sigma, "Sigma" );
	ret += ReportMemVar( Kuu_inverse, "Kuu_inverse" );
	ret += ReportMemVar( R_inv, "R_inv" );
	ret += ReportMemVar( L_inv, "L_inv" );
/*	ret += ReportMemVar( alpha, "alpha" );
	ret += ReportMemVar( R_inv_diag, "R_inv_diag" );
	ret += ReportMemVar( L_diag, "L_diag" );
	ret += ReportMemVar( noise_vector, "noise_vector" );
	ret += ReportMemVar( y, "y" );*/
	ret += ReportMemVar_int( label_count, "label_count" );
/*	ret += ReportMemVar( e_noise_one, "e_noise_one" );
	ret += ReportMemVar( f_noise_one, "f_noise_one" );
	ret += ReportMemVar( s_noise_one, "s_noise_one" );
	ret += ReportMemVar( inv_e_noise_one, "inv_e_noise_one" );
	ret += ReportMemVar( inv_f_noise_one, "inv_f_noise_one" );
	ret += ReportMemVar( inv_s_noise_one, "inv_s_noise_one" );
	ret += ReportMemVar( likelihood_gradient, "likelihood_gradient" );*/
	//ret += ReportMemVar( varmap_coeffs, "varmap_coeffs" );
	ret += ReportMemVar( sparse_indices, "sparse_indices" );
	ret += ReportMemVar( training_atom_indices, "training_atom_indices" );

	tf = 0;
	pkprintf("    ### %d sparse descriptors:\n",(int)sparse_descriptors.size());
	for (z=0;z<(int)sparse_descriptors.size();z++)
		tf += sparse_descriptors[z].ReportMem( (z==0)?(depth+1):(-1) );
	pkprintf("    ### Total %s\n",FormatBytes_MB(tf).c_str());
	ret += tf;

	tf = 0;
	pkprintf("    ### %d training structures:\n",(int)training_structures.size());
	for (z=0;z<(int)training_structures.size();z++)
		tf += training_structures[z].ReportMem( (z==0)?(depth+1):(-1) );
	pkprintf("    ### Total %s\n",FormatBytes_MB(tf).c_str());
	ret += tf;
#ifndef PK_FLARE_LOWMEM
	char buf[256];
	for (z=0;z<(int)training_structures[0].descriptors[0].descriptor_force_dervs.size();z++) {
		sprintf( buf, "descriptor_force_dervs_%d", z+1 );
		PlotMatrix( training_structures[0].descriptors[0].descriptor_force_dervs[z], buf );
	}
#endif
	PlotMatrix( Kuf_kernels[0], "kuf_kernels_1" );
	PlotMatrix( Kuf, "kuf" );

	pkprintf( "<<< SparseGP <<<, Total %s\n", FormatBytes_MB( ret ).c_str() );

	return ret;
}



// END  #ifdef PK_BUILD_xxx
#endif


