#include <gtest/gtest.h>

#include <memory>

#ifdef _OPENMP
	#include <omp.h>
#endif

#include "test_sparse_gp.h"



// ------------------------------------------------------------
// Addition Commutativity
// ------------------------------------------------------------
// The order in which we add the training structures (the columns of Kuf)
// and the sparse environments (the rows of Kuf, and rows/columns of Kuu)
// should not matter.
TEST_F(SparseGPTest, AddOrderCommutativity) {
	// Initialize a second identical GP
	CXF_SparseGP sparse_gp_2(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);

	// GP 1: Add Structure FIRST, then Environments
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// GP 2: Add Environments FIRST, then Structure
	sparse_gp_2.add_all_environments(*struc_1, false); // No CUR
	sparse_gp_2.add_training_structure(*struc_2);
	sparse_gp_2.update_matrices_QR();

	// std::string filename = "test_sgp_add_order.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Kuu_GP1, Kuu_GP2\n";

	// Check that Kuu matrices match
	ASSERT_EQ(sparse_gp->m_Kuu.GetRows(), sparse_gp_2.m_Kuu.GetRows());
	ASSERT_EQ(sparse_gp->m_Kuu.GetCols(), sparse_gp_2.m_Kuu.GetCols());
	for (int i = 0; i < sparse_gp->m_Kuu.GetRows(); i++) {
		for (int j = 0; j < sparse_gp->m_Kuu.GetCols(); j++) {
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu(i, j), sparse_gp_2.m_Kuu(i, j))
				<< "Kuu matrices do not match at (" << i << "," << j << ")";
			// out_file << sparse_gp->m_Kuu(i, j) << ", " << sparse_gp_2.m_Kuu(i, j) << "\n";
		}
	}

	// out_file << "Kuf_GP1, Kuf_GP2\n";

	// Check that Kuf matrices match
	const CPKLAMatrixD Kuf_1 = stacked_Kuf(*sparse_gp);
	const CPKLAMatrixD Kuf_2 = stacked_Kuf(sparse_gp_2);
	ASSERT_EQ(Kuf_1.GetRows(), Kuf_2.GetRows());
	ASSERT_EQ(Kuf_1.GetCols(), Kuf_2.GetCols());
	#ifdef PK_NDP_FAST_BRANCH
		double scale = 0.0;
		for (int i = 0; i < Kuf_2.GetRows(); i++)
			for (int j = 0; j < Kuf_2.GetCols(); j++)
				scale = std::max(scale, std::abs(Kuf_2(i, j)));
	#endif
	for (int i = 0; i < Kuf_1.GetRows(); i++) {
		for (int j = 0; j < Kuf_1.GetCols(); j++) {
			#ifdef PK_NDP_FAST_BRANCH
				EXPECT_NEAR(Kuf_1(i, j), Kuf_2(i, j), fast_branch_tolerance * scale)
			#else
				EXPECT_DOUBLE_EQ(Kuf_1(i, j), Kuf_2(i, j))
			#endif
				<< "Kuf matrices do not match at (" << i << "," << j << ")";
			// out_file << sparse_gp->m_Kuf(i, j) << ", " << sparse_gp_2.m_Kuf(i, j) << "\n";
		}
	}

	// out_file.close();

}


// ------------------------------------------------------------
// Add Full and Partial Training Structures
// ------------------------------------------------------------
TEST_F(SparseGPTest, AddTrainingStructure) {

	sparse_gp->add_training_structure(*struc_1); // Adds all atoms/labels by default

	// Expected number of labels per structure:
	// energy + (atoms * force-components) + stress-components
	int labels_count = 1 + (struc_1->m_noa * 3) + 6;

	// Assert vector sizes
	EXPECT_EQ(sparse_gp->m_n_labels, labels_count);
	EXPECT_EQ(sparse_gp->m_y.GetDim(), labels_count);
	EXPECT_EQ(sparse_gp->m_noise_vector.GetDim(), labels_count);

	// Add selected atoms from Structure 2
	std::vector<int> atoms = {0, 3, 4};
	sparse_gp->add_training_structure(*struc_2, atoms);

	// Expected number of added labels
	int added_labels = 1 + (atoms.size() * 3) + 6;

	// Assert vector sizes
	EXPECT_EQ(sparse_gp->m_n_labels, labels_count + added_labels);
	EXPECT_EQ(sparse_gp->m_y.GetDim(), labels_count + added_labels);
	EXPECT_EQ(sparse_gp->m_noise_vector.GetDim(), labels_count + added_labels);

	// Validate the Energy index of the second structure
	EXPECT_DOUBLE_EQ(sparse_gp->m_y(labels_count), struc_2->m_energy(0));
}


// ------------------------------------------------------------
// Add Specific Environments
// ------------------------------------------------------------
// Verifies that passing a specific list of atom indices successfully
// extracts their descriptors, adds them to the GP, and correctly sizes
// the Kuu and Kuf matrices.
TEST_F(SparseGPTest, AddSpecificEnvs) {

	// Add the first structure and all its atoms/envs
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	// Add the second structure
	sparse_gp->add_training_structure(*struc_2);
	// Add a subset of atoms/envs from the second structure
	std::vector<int> atoms = {0, 2, 4};
	sparse_gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR

	// Verify that correct number of clusters were added to the descriptors of each kernel
	int num_clusters = struc_1->m_noa + atoms.size();
	for (size_t k = 0; k < kernels.size(); k++) {
		EXPECT_EQ(sparse_gp->m_sparse_descriptors[k].m_n_clusters, num_clusters)
			<< "Number of clusters do not match for Kernel " << k;
	}

	// Verify Kuu and Kuf matrix dimensions
	int sparse_count = num_clusters * kernels.size();
	int labels_count = 1 + (struc_1->m_noa * 3) + 6; // Per structure

	EXPECT_EQ(sparse_gp->m_Kuu.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->m_Kuu.GetCols(), sparse_count);

	const CPKLAMatrixD Kuf = stacked_Kuf(*sparse_gp);
	EXPECT_EQ(Kuf.GetRows(), sparse_count);
	EXPECT_EQ(Kuf.GetCols(), labels_count * 2);

	// std::string filename = "test_sgp_add_specific_envs.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Kuf, Kuf_Block, Difference\n";

	// Compute the Kuf block for the second structure and first kernel
	CPKLAMatrixD kuf_block_0 = kernels[0]->envs_struc(sparse_gp->m_sparse_descriptors[0], struc_2->m_descriptors[0], kernels[0]->m_kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int col_offset = labels_count;
	for (int row = 0; row < num_clusters; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(Kuf(row, col + col_offset), kuf_block_0(row, col), tolerance);
			// out_file << sparse_gp->m_Kuf(row, col + col_offset) << ", "
			// 		 << kuf_block_0(row, col) <<  ", "
			// 		 << std::abs(sparse_gp->m_Kuf(row, col + col_offset) - kuf_block_0(row, col))
			// 		 << "\n";
		}
	}

	// Compute the Kuf block for the second structure and second kernel
	CPKLAMatrixD kuf_block_1 = kernels[1]->envs_struc(sparse_gp->m_sparse_descriptors[1], struc_2->m_descriptors[1], kernels[1]->m_kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int row_offset = num_clusters;
	for (int row = 0; row < num_clusters; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(Kuf(row + row_offset, col + col_offset), kuf_block_1(row, col), tolerance);
			// out_file << sparse_gp->m_Kuf(row + row_offset, col + col_offset) << ", "
			// 		 << kuf_block_1(row, col) <<  ", "
			// 		 << std::abs(sparse_gp->m_Kuf(row + row_offset, col + col_offset) - kuf_block_1(row, col))
			// 		 << "\n";
		}
	}

	// out_file.close();
}


// ------------------------------------------------------------
// update_Kuf() Against a Fresh Build
// ------------------------------------------------------------
// update_Kuf() inserts the rows of new environments into the existing Kuf of each kernel.
// Built that way, Kuf must equal the one built by add_training_structure() alone, with all
// environments added first. Covers old rows over two frames, a force-label subset, and a
// kernel without new environments.
TEST_F(SparseGPTest, UpdateKufMatchesFreshBuild) {

	const std::vector<int> subset = {0, 3, 4};
	const std::vector<std::vector<int>> atoms_2 = {{0, 2, 4}, {}}; // kernel 2 gets no new envs

	// GP A: frames first, so the envs go through update_Kuf()
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_training_structure(*struc_2, subset);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->add_specific_environments(*struc_2, atoms_2, false);

	// GP B: envs first, so Kuf is only built by add_training_structure()
	CXF_SparseGP sparse_gp_2(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
	sparse_gp_2.add_all_environments(*struc_1, false);
	sparse_gp_2.add_specific_environments(*struc_2, atoms_2, false);
	sparse_gp_2.add_training_structure(*struc_1);
	// add_training_structure() reuses the last frame's dot products in the fast branch
	sparse_gp_2.InvalidateEnvCaches();
	sparse_gp_2.add_training_structure(*struc_2, subset);

	ASSERT_EQ(sparse_gp->m_sparse_descriptors[1].m_n_clusters, struc_1->m_noa);

	// GP A computes the kernels of the new envs in a smaller batch, which rounds differently.
	// A misplaced block differs by the size of the entries.
	for (size_t k = 0; k < kernels.size(); k++) {
		const CPKLAMatrixD& K_1 = sparse_gp->m_Kuf_kernels[k];
		const CPKLAMatrixD& K_2 = sparse_gp_2.m_Kuf_kernels[k];
		ASSERT_EQ(K_1.GetRows(), K_2.GetRows()) << "kernel " << k;
		ASSERT_EQ(K_1.GetCols(), K_2.GetCols()) << "kernel " << k;
		double scale = 0.0;
		for (int i = 0; i < K_2.GetRows(); i++)
			for (int j = 0; j < K_2.GetCols(); j++)
				scale = std::max(scale, std::abs(K_2(i, j)));
		for (int i = 0; i < K_1.GetRows(); i++)
			for (int j = 0; j < K_1.GetCols(); j++)
				EXPECT_NEAR(K_1(i, j), K_2(i, j), 1.0e-12 * scale) << "Kuf of kernel " << k << " differs at (" << i << "," << j << ")";
	}

	ASSERT_EQ(sparse_gp->m_Kuu.GetRows(), sparse_gp_2.m_Kuu.GetRows());
	for (int i = 0; i < sparse_gp->m_Kuu.GetRows(); i++)
		for (int j = 0; j < sparse_gp->m_Kuu.GetCols(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu(i, j), sparse_gp_2.m_Kuu(i, j)) << "Kuu differs at (" << i << "," << j << ")";
}


// A frame without forces has no force labels, so a list of atoms for force labels is refused
TEST_F(SparseGPTest, AtomSubsetNeedsForces) {

	struc_1->m_forces = CPKLAVectorD::Zero(m_IN, 0);

	EXPECT_DEATH(sparse_gp->add_training_structure(*struc_1, {0, 3, 4}), "has no forces");
}


// A frame without forces gets only its energy and stress columns, also when update_Kuf() adds envs later
TEST_F(SparseGPTest, FrameWithoutForces) {

	struc_1->m_forces = CPKLAVectorD::Zero(m_IN, 0);

	sparse_gp->add_training_structure(*struc_1);
	EXPECT_EQ(sparse_gp->m_n_labels, 1 + 6);

	sparse_gp->add_all_environments(*struc_1, false); // No CUR; aborts if a label column stays unwritten

	CXF_SparseGP sparse_gp_2(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
	sparse_gp_2.add_all_environments(*struc_1, false);
	sparse_gp_2.add_training_structure(*struc_1);

	for (size_t k = 0; k < kernels.size(); k++) {
		const CPKLAMatrixD& K_1 = sparse_gp->m_Kuf_kernels[k];
		const CPKLAMatrixD& K_2 = sparse_gp_2.m_Kuf_kernels[k];
		ASSERT_EQ(K_1.GetRows(), K_2.GetRows()) << "kernel " << k;
		ASSERT_EQ(K_1.GetCols(), 1 + 6) << "kernel " << k;
		ASSERT_EQ(K_2.GetCols(), 1 + 6) << "kernel " << k;
		#ifdef PK_NDP_FAST_BRANCH
			double scale = 0.0;
			for (int i = 0; i < K_2.GetRows(); i++)
				for (int j = 0; j < K_2.GetCols(); j++)
					scale = std::max(scale, std::abs(K_2(i, j)));
		#endif
		for (int i = 0; i < K_1.GetRows(); i++)
			for (int j = 0; j < K_1.GetCols(); j++)
				#ifdef PK_NDP_FAST_BRANCH
					EXPECT_NEAR(K_1(i, j), K_2(i, j), fast_branch_tolerance * scale) << "Kuf of kernel " << k << " differs at (" << i << "," << j << ")";
				#else
					EXPECT_DOUBLE_EQ(K_1(i, j), K_2(i, j)) << "Kuf of kernel " << k << " differs at (" << i << "," << j << ")";
				#endif
	}
}


// ------------------------------------------------------------
// Add Uncertain Environments
// ------------------------------------------------------------
// Verifies that if the threshold is 0.0, the function successfully extracts
// exactly the `n_added` most uncertain atoms and extend the matrices with
// correct counts per kernel.
TEST_F(SparseGPTest, AddUncertainEnvsCap) {

	// Build the GP using the first structure and all its atoms/envs
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Add uncertain environments from the 2nd structure
	std::vector<int> n_added = {2, 4}; // Maximum limit per kernel
	std::vector<double> thresholds = {0.0, 0.0}; // Accept all clusters

	sparse_gp->add_uncertain_environments(*struc_2, n_added, thresholds, false); // No CUR

	// Verify cluster counts
	EXPECT_EQ(sparse_gp->m_sparse_descriptors[0].m_n_clusters, struc_1->m_noa + n_added[0])
		<< "Number of clusters do not match for Kernel 0";

	EXPECT_EQ(sparse_gp->m_sparse_descriptors[1].m_n_clusters, struc_1->m_noa + n_added[1])
		<< "Number of clusters do not match for Kernel 1";

	// Verify Kuu and Kuf dimensions
	int sparse_count = 2 * struc_1->m_noa + n_added[0] + n_added[1];
	int labels_count = 1 + (struc_1->m_noa * 3) + 6;

	EXPECT_EQ(sparse_gp->m_Kuu.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->m_Kuu.GetCols(), sparse_count);

	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetRows(), sparse_count);
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetCols(), labels_count);
}


// ------------------------------------------------------------
// Add Uncertain Environments (Threshold)
// ------------------------------------------------------------
// Directly calculates cluster variances to dynamically set a threshold
// to add half of clusters. Verifies the function correctly rejects all
// atoms/clusters with variance below the threshold.
TEST_F(SparseGPTest, AddUncertainEnvsThreshold) {

	// Build the GP using the first structure and all its atoms/envs
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Directly compute the uncertainties for the second structure
	std::vector<CPKLAVectorD> variances;
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(*struc_2, variances);

	// Calculate a dynamic threshold that includes half of clusters from second structure
	ASSERT_GE(struc_2->m_noa, 2);
	int expected_count_k0 = struc_2->m_noa / 2;

	int last_included  = sorted_indices[0][expected_count_k0 - 1];
	int first_excluded = sorted_indices[0][expected_count_k0];

	// - Place the threshold between the last accepted and first rejected atom
	double threshold = (variances[0](last_included) + variances[0](first_excluded)) / 2.0;
	std::vector<double> thresholds = {threshold, threshold};

	// - Count how many environments should pass this threshold for the second kernel
	int expected_count_k1 = 0;
	for (int i = 0; i < variances[1].GetDim(); i++)
		if (variances[1](i) >= threshold)
			expected_count_k1++;

	// Add the second structure
	sparse_gp->add_training_structure(*struc_2);
	// Add uncertain environments from the 2nd structure
	std::vector<int> n_added = {struc_2->m_noa, struc_2->m_noa}; // No limit
	sparse_gp->add_uncertain_environments(*struc_2, n_added, thresholds, false); // No CUR

	// Verify cluster counts
	EXPECT_EQ(sparse_gp->m_sparse_descriptors[0].m_n_clusters, struc_1->m_noa + expected_count_k0)
		<< "The expected number of clusters not added for Kernel 0";

	EXPECT_EQ(sparse_gp->m_sparse_descriptors[1].m_n_clusters, struc_1->m_noa + expected_count_k1)
		<< "The expected number of clusters not added for Kernel 1";

	// Verify Kuu and Kuf dimensions
	int sparse_count = 2 * struc_1->m_noa + expected_count_k0 + expected_count_k1;
	int labels_count = 1 + (struc_1->m_noa * 3) + 6; // Per structure

	EXPECT_EQ(sparse_gp->m_Kuu.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->m_Kuu.GetCols(), sparse_count);

	const CPKLAMatrixD Kuf = stacked_Kuf(*sparse_gp);
	EXPECT_EQ(Kuf.GetRows(), sparse_count);
	EXPECT_EQ(Kuf.GetCols(), labels_count * 2);

	// std::string filename = "test_sgp_add_uncertain_envs.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Kuf, Kuf_Block, Difference\n";

	// Compute the Kuf block for the second structure and first kernel
	CPKLAMatrixD kuf_block_0 = kernels[0]->envs_struc(sparse_gp->m_sparse_descriptors[0], struc_2->m_descriptors[0], kernels[0]->m_kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int num_clusters_0 = struc_1->m_noa + expected_count_k0;
	int col_offset = labels_count;
	for (int row = 0; row < num_clusters_0; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(Kuf(row, col + col_offset), kuf_block_0(row, col), tolerance);
			// out_file << sparse_gp->m_Kuf(row, col + col_offset) << ", "
			// 		 << kuf_block_0(row, col) <<  ", "
			// 		 << std::abs(sparse_gp->m_Kuf(row, col + col_offset) - kuf_block_0(row, col))
			// 		 << "\n";
		}
	}

	// Compute the Kuf block for the second structure and second kernel
	CPKLAMatrixD kuf_block_1 = kernels[1]->envs_struc(sparse_gp->m_sparse_descriptors[1], struc_2->m_descriptors[1], kernels[1]->m_kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int num_clusters_1 = struc_1->m_noa + expected_count_k1;
	int row_offset = num_clusters_0;
	for (int row = 0; row < num_clusters_1; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(Kuf(row + row_offset, col + col_offset), kuf_block_1(row, col), tolerance);
			// out_file << sparse_gp->m_Kuf(row + row_offset, col + col_offset) << ", "
			// 		 << kuf_block_1(row, col) <<  ", "
			// 		 << std::abs(sparse_gp->m_Kuf(row + row_offset, col + col_offset) - kuf_block_1(row, col))
			// 		 << "\n";
		}
	}

	// out_file.close();
}


// ------------------------------------------------------------
// Add Mix Environments (Overlap)
// ------------------------------------------------------------
// Intentionally forces the specific addition of the MOST uncertain atom.
// Verifies that the function recognizes the overlap, skips adding it a
// second time, and successfully pulls the next most uncertain atoms to
// fulfill the max uncertain limit. The skipped overlap must NOT consume
// the n_added budget, so the full quota of uncertain envs is still added.
TEST_F(SparseGPTest, AddMixEnvsOverlap) {

	// Build the GP using the first structure and all its atoms/envs
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Directly compute the uncertainties for the second structure
	std::vector<CPKLAVectorD> variances;
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(*struc_2, variances);

	// Identify the most uncertain cluster for the first kernel
	int first_candidate = sorted_indices[0][0];

	// Find the atom index of first_candidate
	int atom_idx = -1;
	for (int t = 0; t < struc_2->m_descriptors[0].m_n_types; t++) {
		int c0 = struc_2->m_descriptors[0].m_cumulative_type_count[t];
		int c1 = struc_2->m_descriptors[0].m_cumulative_type_count[t + 1];
		if (first_candidate >= c0 && first_candidate < c1) {
			atom_idx = struc_2->m_descriptors[0].m_atom_indices[t][first_candidate - c0];
			break;
		}
	}

	// Add the second structure
	sparse_gp->add_training_structure(*struc_2);
	// Force specific addition of the first_candidate
	std::vector<int> atoms = {atom_idx};
	// Add max two most uncertain clusters
	std::vector<int> n_added = {2, 2};
	std::vector<double> thresholds = {0.0, 0.0};
	// Add mixed two most uncertain and the given atom (with overlap) from the second structure
	sparse_gp->add_mix_environments(*struc_2, n_added, thresholds, per_kernel(atoms), false); // No CUR

	// Expecting exactly 3 new envs for first kernel:
	// (1 given [atom_idx]) + (2 uncertain [second and third candidates]).
	// The top candidate overlaps the given list and is skipped, but it does not
	// count against n_added, so both remaining slots are still filled
	EXPECT_EQ(sparse_gp->m_sparse_descriptors[0].m_n_clusters, struc_1->m_noa + 3) << "Overlap logic failed!";

	// Verify the overlap was handled correctly and the quota was refilled
	const std::vector<int>& frame0 = sparse_gp->m_sparse_indices[0].back();

	// The overlap atom must appear EXACTLY ONCE (not double-added)
	int count_specified = 0;
	for (int a : frame0) if (a == atom_idx) count_specified++;
	EXPECT_EQ(count_specified, 1) << "Overlap atom not added or added multiple times!";

	// The kernel-0 bit must be set for the specified atom
	EXPECT_TRUE(bit_check(sparse_gp->m_iaEnvsAdded[atom_idx], 1))
		<< "Kernel-0 bit not set for the specified atom!";

	// The function should have pulled the NEXT uncertain candidate to fill the quota
	// (the third candidate fills the slot freed by the skipped overlap)
	const int second_cluster = sorted_indices[0][1];
	int second_atom = -1;
	for (int t = 0; t < struc_2->m_descriptors[0].m_n_types; t++) {
		int c0 = struc_2->m_descriptors[0].m_cumulative_type_count[t];
		int c1 = struc_2->m_descriptors[0].m_cumulative_type_count[t + 1];
		if (second_cluster >= c0 && second_cluster < c1) {
			second_atom = struc_2->m_descriptors[0].m_atom_indices[t][second_cluster - c0];
			break;
		}
	}
	EXPECT_NE(second_atom, atom_idx);
	bool found_second = false;
	for (int a : frame0) if (a == second_atom) { found_second = true; break; }
	EXPECT_TRUE(found_second) << "Next uncertain candidate was not pulled in to fill the quota!";

	// NOTE: kernel 1's exact count is only loosely checked;
	// its overlap depends on kernel 1's own uncertainty ranking, which differs.

	// Verify Kuu and Kuf dimensions
	int sparse_count = struc_1->m_noa + 3 + 1; // At least one added cluster for kernel 1
	int labels_count = 1 + (struc_1->m_noa * 3) + 6; // Per structure

	EXPECT_GE(sparse_gp->m_Kuu.GetRows(), sparse_count);
	EXPECT_GE(sparse_gp->m_Kuu.GetCols(), sparse_count);

	const CPKLAMatrixD Kuf = stacked_Kuf(*sparse_gp);
	EXPECT_GE(Kuf.GetRows(), sparse_count);
	EXPECT_EQ(Kuf.GetCols(), labels_count * 2);

	// std::string filename = "test_sgp_add_mix_envs.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Kuf, Kuf_Block, Difference\n";

	// Compute the Kuf block for the second structure and first kernel
	CPKLAMatrixD kuf_block_0 = kernels[0]->envs_struc(sparse_gp->m_sparse_descriptors[0], struc_2->m_descriptors[0], kernels[0]->m_kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int row_offset = struc_1->m_noa;
	int col_offset = labels_count;
	for (int row = 0; row < 2; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(Kuf(row + row_offset, col + col_offset), kuf_block_0(row + row_offset, col), tolerance);
			// out_file << sparse_gp->m_Kuf(row + row_offset, col + col_offset) << ", "
			// 		 << kuf_block_0(row + row_offset, col) <<  ", "
			// 		 << std::abs(sparse_gp->m_Kuf(row + row_offset, col + col_offset) - kuf_block_0(row + row_offset, col))
			// 		 << "\n";
		}
	}

	// out_file.close();
}


// ------------------------------------------------------------
// Add Mix Environments (No Overlap)
// ------------------------------------------------------------
// When the specified atom is NOT among the most uncertain,
// the specified and uncertain environments must BOTH be added.
TEST_F(SparseGPTest, AddMixEnvsNoOverlap) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	std::vector<CPKLAVectorD> variances;
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(*struc_2, variances);

	// The LEAST uncertain cluster cannot be among the top n_added candidates
	const int last_cluster = sorted_indices[0].back();
	int atom_idx = -1;
	for (int t = 0; t < struc_2->m_descriptors[0].m_n_types; t++) {
		int c0 = struc_2->m_descriptors[0].m_cumulative_type_count[t];
		int c1 = struc_2->m_descriptors[0].m_cumulative_type_count[t + 1];
		if (last_cluster >= c0 && last_cluster < c1) {
			atom_idx = struc_2->m_descriptors[0].m_atom_indices[t][last_cluster - c0];
			break;
		}
	}

	sparse_gp->add_training_structure(*struc_2);
	std::vector<int> atoms = {atom_idx}; // Least uncertain atom
	std::vector<int> n_added = {2, 2};
	std::vector<double> thresholds = {0.0, 0.0};
	sparse_gp->add_mix_environments(*struc_2, n_added, thresholds, per_kernel(atoms), false); // No CUR

	// 1 specified + 2 uncertain envs must be added for kernel 0
	EXPECT_EQ(sparse_gp->m_sparse_descriptors[0].m_n_clusters, struc_1->m_noa + 3)
		<< "The specified and uncertain clusters should all be added!";
}


// ------------------------------------------------------------
// Add Mix Environments (Threshold Rejection)
// ------------------------------------------------------------
// With no cap, a threshold between the top two variances must admit exactly
// one uncertain env, and a high threshold must reject every uncertain env.
TEST_F(SparseGPTest, AddMixEnvsThreshold) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	std::vector<CPKLAVectorD> variances;
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(*struc_2, variances);

	// Threshold between the top two variances -> only the most uncertain passes
	double threshold = (variances[0](sorted_indices[0][0]) + variances[0](sorted_indices[0][1])) / 2.0;

	sparse_gp->add_training_structure(*struc_2);
	std::vector<int> atoms = {}; // No specified atom
	std::vector<int> n_added = {struc_2->m_noa, struc_2->m_noa}; // No limit
	std::vector<double> thresholds = {threshold, 1.0e8}; // Reject all envs for kernel 1
	sparse_gp->add_mix_environments(*struc_2, n_added, thresholds, per_kernel(atoms), false); // No CUR

	EXPECT_EQ(sparse_gp->m_sparse_descriptors[0].m_n_clusters, struc_1->m_noa + 1)
		<< "Uncertainty threshold admitted the wrong cluster count!";
	EXPECT_EQ(sparse_gp->m_sparse_descriptors[1].m_n_clusters, struc_1->m_noa)
		<< "Threshold should reject every cluster for this kernel!";
}


// ------------------------------------------------------------
// Add Mix Environments (Unlimited)
// ------------------------------------------------------------
// Verifies that n_added == 0 disables the per-kernel cap
// (i.e., every environment above threshold is added).
TEST_F(SparseGPTest, AddMixEnvsNoLimit) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	sparse_gp->add_training_structure(*struc_2);
	std::vector<int> atoms = {}; // No specified atom
	std::vector<int> n_added = {0, 0}; // No limit
	std::vector<double> thresholds = {0.0, 0.0}; // Accept all
	sparse_gp->add_mix_environments(*struc_2, n_added, thresholds, per_kernel(atoms), false); // No CUR

	// Every cluster of struc_2 added for each kernel
	for (size_t k = 0; k < kernels.size(); k++)
		EXPECT_EQ(sparse_gp->m_sparse_descriptors[k].m_n_clusters, struc_1->m_noa + struc_2->m_noa)
			<< "n_added == 0 should add every cluster for kernel " << k;
}


// ------------------------------------------------------------
// CUR Per-Type Caps (Flat Cap When avg_env_per_type == 0)
// ------------------------------------------------------------
// avg_env_per_type == 0 means "cap every type at the floor", regardless of
// the system composition.
TEST_F(SparseGPTest, CURTypeCapsFlatWhenAvgZero) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const int n_types = sparse_gp->m_sparse_descriptors[0].m_n_types;

	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), 7);
	// A composition is set, but it must be ignored entirely
	sparse_gp->m_counts_per_type = std::vector<int>(n_types, 3);

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> caps = sparse_gp->CUR_type_caps((int)k);
		ASSERT_EQ((int)caps.size(), sparse_gp->m_sparse_descriptors[k].m_n_types);
		for (size_t t = 0; t < caps.size(); t++)
			EXPECT_EQ(caps[t], 7) << "kernel " << k << ", type " << t;
	}
}


// ------------------------------------------------------------
// CUR Per-Type Caps (All-Zero Composition)
// ------------------------------------------------------------
// A composition of the right size but with no atoms leaves both the atom count and
// the mean weight at zero; the caps must fall back to the reference value rather
// than divide by 0.
TEST_F(SparseGPTest, CURTypeCapsAllZeroCounts) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const int n_types = sparse_gp->m_sparse_descriptors[0].m_n_types;

	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 12);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), 3);

	sparse_gp->m_counts_per_type = std::vector<int>(n_types, 0);

	const std::vector<int> caps = sparse_gp->CUR_type_caps(0);
	for (size_t t = 0; t < caps.size(); t++)
		EXPECT_EQ(caps[t], 12) << "type " << t;
}


// ------------------------------------------------------------
// CUR Per-Type Caps (An Average Type Keeps avg_env_per_type)
// ------------------------------------------------------------
// The weighting is anchored on the abundance-weighted mean of sqrt(N_t): with a
// perfectly uniform composition every sqrt(N_t) equals that mean, whatever weights
// it carries, so every cap lands exactly on avg_env_per_type.
TEST_F(SparseGPTest, CURTypeCapsAnchorsAtMean) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const int n_types = sparse_gp->m_sparse_descriptors[0].m_n_types;

	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 10);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), 3);
	sparse_gp->m_counts_per_type = std::vector<int>(n_types, 1); // s_avg == 1.0 exactly

	const std::vector<int> caps = sparse_gp->CUR_type_caps(0);
	for (size_t t = 0; t < caps.size(); t++)
		EXPECT_EQ(caps[t], 10) << "type " << t;
}


// ------------------------------------------------------------
// CUR Per-Type Caps (Floor)
// ------------------------------------------------------------
// A rare type would score far below the reference value,
// min_env_per_type must clamp it.
TEST_F(SparseGPTest, CURTypeCapsFloorBites) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const int n_types = sparse_gp->m_sparse_descriptors[0].m_n_types;
	if (n_types < 2)
		GTEST_SKIP() << "Needs at least 2 atom types";

	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 100);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), 20);
	sparse_gp->m_counts_per_type = std::vector<int>(n_types, 1);
	sparse_gp->m_counts_per_type[0] = 100; // one dominant type carries s_avg close to sqrt(100)

	const std::vector<int> caps = sparse_gp->CUR_type_caps(0);

	EXPECT_GT(caps[0], sparse_gp->m_min_env_per_type[0]) << "The dominant type must exceed the floor";
	for (int t = 1; t < n_types; t++)
		EXPECT_EQ(caps[t], sparse_gp->m_min_env_per_type[0]) << "Rare type " << t << " was not floored";
}


// ------------------------------------------------------------
// CUR Per-Type Caps (Each Kernel Has Its Own Values)
// ------------------------------------------------------------
// CUR_type_caps(k) must use kernel k's own avg_env_per_type and min_env_per_type:
// a flat cap for kernel 0, the composition-anchored cap for kernel 1.
TEST_F(SparseGPTest, CURTypeCapsPerKernel) {

	ASSERT_GE((int)kernels.size(), 2) << "Needs at least two kernels";

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const int n_types = sparse_gp->m_sparse_descriptors[0].m_n_types;

	sparse_gp->m_counts_per_type = std::vector<int>(n_types, 1); // s_avg == 1.0 exactly
	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), 4);
	sparse_gp->m_avg_env_per_type[1] = 10;
	sparse_gp->m_min_env_per_type[1] = 3;

	const std::vector<int> caps_0 = sparse_gp->CUR_type_caps(0);
	const std::vector<int> caps_1 = sparse_gp->CUR_type_caps(1);
	ASSERT_EQ((int)caps_0.size(), n_types);
	ASSERT_EQ((int)caps_1.size(), n_types);
	for (int t = 0; t < n_types; t++) {
		EXPECT_EQ(caps_0[t], 4)  << "Kernel 0 (flat cap) at type " << t;
		EXPECT_EQ(caps_1[t], 10) << "Kernel 1 (anchored at its own avg) at type " << t;
	}
}


// ------------------------------------------------------------
// Kuu CUR Sparsification (Drops the Most Redundant Env First)
// ------------------------------------------------------------
// One environment is added twice, making it an exact duplicate. The per-type cap
// forces exactly one removal, and the graded redundancy score must pick a member
// of the duplicate pair rather than an arbitrary environment.
TEST_F(SparseGPTest, CURKuuDropsMostRedundantFirst) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	if (before[tmax] < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";

	// Snapshot the distinct descriptor rows of the most populated type
	std::vector<CPKLAMatrixD> before_descriptors;
	for (size_t k = 0; k < kernels.size(); k++)
		before_descriptors.push_back(desc_to_d(sparse_gp->m_sparse_descriptors[k].m_descriptors[tmax]));

	// Re-add one environment of that type -> an exact duplicate
	const int duplicate_atom = first_atom_of_type(*struc_1, tmax);
	ASSERT_GE(duplicate_atom, 0);

	sparse_gp->add_training_structure(*struc_1);
	std::vector<int> atoms = {duplicate_atom};
	sparse_gp->add_specific_environments(*struc_1, per_kernel(atoms), false); // No CUR

	// Only tmax may have grown (guards the "descriptor type == species" assumption)
	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> now = counts((int)k);
		for (size_t t = 0; t < now.size(); t++)
			ASSERT_EQ(now[t], before[t] + ((int)t == tmax ? 1 : 0))
				<< "Adding atom " << duplicate_atom << " changed type " << t;
	}

	// Flat cap at the old maximum: tmax is now the only over-cap type
	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), before[tmax]);

	sparse_gp->CUR_Kuu();

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> after = counts((int)k);
		for (size_t t = 0; t < after.size(); t++)
			EXPECT_EQ(after[t], before[t]) << "Mismatch at kernel " << k << ", type " << t;

		// The survivors must be exactly the original distinct envs, i.e. the
		// duplicate was dropped and no unique environment was lost.
		EXPECT_TRUE(same_row_multiset(desc_to_d(sparse_gp->m_sparse_descriptors[k].m_descriptors[tmax]),
		                              before_descriptors[k]))
			<< "CUR dropped a unique environment instead of the duplicate, kernel " << k;
	}
}


// ------------------------------------------------------------
// Kuu CUR Sparsification (No-Op When No Type Is Over Its Cap)
// ------------------------------------------------------------
// CUR now prunes only down to the per-type caps. With every type under its cap
// it must leave the counts, n_sparse, and Kuu untouched.
TEST_F(SparseGPTest, CURKuuNoOpBelowCaps) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	// Default caps (avg_env_per_type == 0 -> flat cap at min_env_per_type)
	const std::vector<int> before = counts(0);
	ASSERT_LT(before[argmax_type(before)], sparse_gp->m_min_env_per_type[0])
		<< "The fixture must stay below the default cap for this to be a no-op";

	// Snapshot before CUR
	std::vector<int> old_counts;
	for (size_t k = 0; k < kernels.size(); k++)
		old_counts.push_back(sparse_gp->m_sparse_descriptors[k].m_n_clusters);
	const int old_n_sparse = sparse_gp->m_n_sparse;
	const CPKLAMatrixD old_Kuu = sparse_gp->m_Kuu;

	sparse_gp->CUR_Kuu();

	// Cluster counts and n_sparse are unchanged
	for (size_t k = 0; k < kernels.size(); k++)
		EXPECT_EQ(sparse_gp->m_sparse_descriptors[k].m_n_clusters, old_counts[k])
			<< "CUR pruned an under-cap kernel " << k;
	EXPECT_EQ(sparse_gp->m_n_sparse, old_n_sparse);

	// Kuu must stay unchanged
	ASSERT_EQ(sparse_gp->m_Kuu.GetRows(), old_Kuu.GetRows());
	ASSERT_EQ(sparse_gp->m_Kuu.GetCols(), old_Kuu.GetCols());
	for (int i = 0; i < sparse_gp->m_Kuu.GetRows(); i++)
		for (int j = 0; j < sparse_gp->m_Kuu.GetCols(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu(i, j), old_Kuu(i, j))
				<< "Kuu modified by CUR at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// Kuu CUR Sparsification (Every Type Capped)
// ------------------------------------------------------------
// A flat cap of 1 must leave exactly one environment per atom type and
// leave the empty types empty.
TEST_F(SparseGPTest, CURKuuCapsAllTypes) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	if (before[argmax_type(before)] < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";

	const int n_present = count_present_types(before);
	const int initial_kuf_cols = stacked_Kuf(*sparse_gp).GetCols();

	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), 1); // flat cap of one env per type

	sparse_gp->CUR_Kuu();

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> after = counts((int)k);
		for (size_t t = 0; t < after.size(); t++)
			EXPECT_EQ(after[t], before[t] > 0 ? 1 : 0) << "Mismatch at kernel " << k << ", type " << t;
		EXPECT_EQ(sparse_gp->m_sparse_descriptors[k].m_n_clusters, n_present);
	}

	const int rows = n_present * (int)kernels.size();
	EXPECT_EQ(sparse_gp->m_Kuu.GetRows(), rows);
	EXPECT_EQ(sparse_gp->m_Kuu.GetCols(), rows);
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetRows(), rows);
	// The only frame is the last one, so it is never dropped
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetCols(), initial_kuf_cols);
}


// ------------------------------------------------------------
// Kuu CUR Sparsification (After Prune)
// ------------------------------------------------------------
// After pruning, the total n_sparse must agree with the per-kernel cluster
// counts and the stacked Kuu, and the model must still produce valid
// (non-negative) uncertainties.
TEST_F(SparseGPTest, CURKuuAfterPrune) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int n_max = before[argmax_type(before)];
	if (n_max < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";

	// Trim the most populated type(s) by one env; the survivors stay distinct
	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), n_max - 1);

	sparse_gp->CUR_Kuu();

	// Total n_sparse must equal the sum of per-kernel cluster counts
	int sum_clusters = 0;
	for (size_t k = 0; k < kernels.size(); k++)
		sum_clusters += sparse_gp->m_sparse_descriptors[k].m_n_clusters;
	EXPECT_LT(sum_clusters, (int)kernels.size() * struc_1->m_noa) << "CUR pruned nothing!";
	EXPECT_EQ(sparse_gp->m_n_sparse, sum_clusters) << "n_sparse out of sync with cluster counts!";
	EXPECT_EQ(sparse_gp->m_Kuu.GetRows(), sum_clusters);
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetRows(), sum_clusters);
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetCols(), sparse_gp->m_n_labels);

	// The pruned model must still yield valid uncertainties
	sparse_gp->update_matrices_QR();
	sparse_gp->predict_SOR(*struc_2);
	for (int i = 0; i < struc_2->m_variance_efs.GetDim(); i++)
		EXPECT_GE(struc_2->m_variance_efs(i), 0.0) << "Negative variance after CUR at index " << i;
}


// ------------------------------------------------------------
// cap_sparse_envs (Discards the Highest Scores of an Over-Cap Type)
// ------------------------------------------------------------
// Testing cap_sparse_envs with synthetic scores without the selection logic.
TEST_F(SparseGPTest, CapSparseEnvsDropsHighestScoresPerType) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[0];
	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int size = before[tmax];
	if (size < 3)
		GTEST_SKIP() << "Needs a type with at least 3 atoms (environments)";

	const int offset = sd.m_cumulative_type_count[tmax];
	const int n_env  = sd.m_n_clusters;

	// Rank the envs of tmax by ascending score, everything else scores 0
	std::vector<double> scores(n_env, 0.0);
	for (int j = 0; j < size; j++)
		scores[offset + j] = (double)j;

	// Only tmax is over its cap, and only by two envs
	std::vector<int> caps(sd.m_n_types, n_env + 1);
	caps[tmax] = size - 2;

	const CPKLAMatrixD old_Kuu_0 = sparse_gp->m_Kuu_kernels[0];
	const CPKLAMatrixD old_Kuu_1 = sparse_gp->m_Kuu_kernels[1];
	const int old_kuf_cols = sparse_gp->m_Kuf_kernels[0].GetCols();

	sparse_gp->cap_sparse_envs(0, scores, caps);

	// The two highest scores of tmax are the last two envs of its block
	std::vector<int> keep;
	for (int e = 0; e < n_env; e++)
		if ((e < offset + size - 2) || (e >= offset + size))
			keep.push_back(e);

	const std::vector<int> after = counts(0);
	EXPECT_EQ(after[tmax], size - 2);
	for (size_t t = 0; t < after.size(); t++)
		if ((int)t != tmax) {
			EXPECT_EQ(after[t], before[t]) << "Type " << t << " was pruned but was under its cap";
		}

	// Kuu is sliced to the surviving envs, in order
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[0].GetRows(), (int)keep.size());
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[0].GetCols(), (int)keep.size());
	for (size_t i = 0; i < keep.size(); i++)
		for (size_t j = 0; j < keep.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu_kernels[0](i, j), old_Kuu_0(keep[i], keep[j]))
				<< "Wrong Kuu entry kept at (" << i << "," << j << ")";

	// Kuf loses the same rows and keeps all its label columns
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[0].GetRows(), (int)keep.size());
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[0].GetCols(), old_kuf_cols);

	// The second kernel is untouched
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[1].GetRows(), old_Kuu_1.GetRows());
	for (int i = 0; i < old_Kuu_1.GetRows(); i++)
		for (int j = 0; j < old_Kuu_1.GetCols(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu_kernels[1](i, j), old_Kuu_1(i, j))
				<< "Kernel 1 was modified at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// cap_sparse_envs (Ties Break on the Environment Id)
// ------------------------------------------------------------
// Duplicate envs score identically. Ranking must then fall back to ascending
// env id, so the discarded set is reproducible across runs.
TEST_F(SparseGPTest, CapSparseEnvsTieBreaksByEnvId) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[0];
	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int size = before[tmax];
	if (size < 3)
		GTEST_SKIP() << "Needs a type with at least 3 atoms (environments)";

	const int offset = sd.m_cumulative_type_count[tmax];
	const int n_env  = sd.m_n_clusters;

	// Every env scores the same: only the id tie-break decides
	const std::vector<double> scores(n_env, 1.0);

	std::vector<int> caps(sd.m_n_types, n_env + 1);
	caps[tmax] = size - 2;

	const CPKLAMatrixD old_Kuu = sparse_gp->m_Kuu_kernels[0];

	sparse_gp->cap_sparse_envs(0, scores, caps);

	// The two LOWEST ids of tmax rank first among equals and are dropped
	std::vector<int> keep;
	for (int e = 0; e < n_env; e++)
		if ((e < offset) || (e >= offset + 2))
			keep.push_back(e);

	EXPECT_EQ(counts(0)[tmax], size - 2);
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[0].GetRows(), (int)keep.size());
	for (size_t i = 0; i < keep.size(); i++)
		for (size_t j = 0; j < keep.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu_kernels[0](i, j), old_Kuu(keep[i], keep[j]))
				<< "Tie was not broken by ascending env id at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// cap_sparse_envs (Near-Ties Group and Keep the Newest Env)
// ------------------------------------------------------------
// The NEWEST env of the over-cap type scores slightly HIGHER than an old one,
// but by less than the tolerance, so the old env must be the one discarded.
TEST_F(SparseGPTest, CapSparseEnvsGroupsNearTiesKeepsNewest) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[0];
	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int size = before[tmax];
	if (size < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";

	const int offset = sd.m_cumulative_type_count[tmax];
	const int n_env  = sd.m_n_clusters;

	// Oldest and newest env of tmax are near-tied (gap < tie_rel_tol), the rest are far below
	std::vector<double> scores(n_env, 0.5);
	scores[offset]            = 1.0 - 1.0e-4; // oldest
	scores[offset + size - 1] = 1.0;          // newest, nominally the most redundant

	// tmax is over its cap by exactly one env
	std::vector<int> caps(sd.m_n_types, n_env + 1);
	caps[tmax] = size - 1;

	const CPKLAMatrixD old_Kuu = sparse_gp->m_Kuu_kernels[0];

	sparse_gp->cap_sparse_envs(0, scores, caps);

	// The OLDEST member of the tie group is dropped; everything else survives
	std::vector<int> keep;
	for (int e = 0; e < n_env; e++)
		if (e != offset)
			keep.push_back(e);

	EXPECT_EQ(counts(0)[tmax], size - 1);
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[0].GetRows(), (int)keep.size());
	for (size_t i = 0; i < keep.size(); i++)
		for (size_t j = 0; j < keep.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu_kernels[0](i, j), old_Kuu(keep[i], keep[j]))
				<< "The newest near-tied env was dropped instead of the oldest at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// cap_sparse_envs (Tie Groups Are Anchored to Their Leader)
// ------------------------------------------------------------
// The middle env joins the leader's group (gap < tie_rel_tol) but the oldest env does not
// (gap > tie_rel_tol). With one env to drop, the middle one is discarded.
TEST_F(SparseGPTest, CapSparseEnvsGroupBoundedByLeader) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[0];
	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int size = before[tmax];
	if (size < 3)
		GTEST_SKIP() << "Needs a type with at least 3 atoms (environments)";

	const int offset = sd.m_cumulative_type_count[tmax];
	const int n_env  = sd.m_n_clusters;

	std::vector<double> scores(n_env, 0.5);
	scores[offset + size - 1] = 1.0;          // newest: group leader
	scores[offset + 1]        = 1.0 - 0.5e-2; // within tolerance of the leader
	scores[offset]            = 1.0 - 1.5e-2; // outside the leader's group

	std::vector<int> caps(sd.m_n_types, n_env + 1);
	caps[tmax] = size - 1;

	const CPKLAMatrixD old_Kuu = sparse_gp->m_Kuu_kernels[0];

	sparse_gp->cap_sparse_envs(0, scores, caps);

	// The group is {newest, middle}; its oldest member (the middle env) drops
	std::vector<int> keep;
	for (int e = 0; e < n_env; e++)
		if (e != offset + 1)
			keep.push_back(e);

	EXPECT_EQ(counts(0)[tmax], size - 1);
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[0].GetRows(), (int)keep.size());
	for (size_t i = 0; i < keep.size(); i++)
		for (size_t j = 0; j < keep.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu_kernels[0](i, j), old_Kuu(keep[i], keep[j]))
				<< "Tie group was not anchored to its leader at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// cap_sparse_envs (No-Op When Every Type Is At Its Cap)
// ------------------------------------------------------------
TEST_F(SparseGPTest, CapSparseEnvsNoOpWhenUnderCap) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int n_env = sparse_gp->m_sparse_descriptors[0].m_n_clusters;

	// caps == counts: `survivors > cap` is never true
	const std::vector<double> scores(n_env, 1.0);
	const CPKLAMatrixD old_Kuu = sparse_gp->m_Kuu_kernels[0];

	sparse_gp->cap_sparse_envs(0, scores, before);

	EXPECT_EQ(counts(0), before);
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[0].GetRows(), old_Kuu.GetRows());
	for (int i = 0; i < old_Kuu.GetRows(); i++)
		for (int j = 0; j < old_Kuu.GetCols(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu_kernels[0](i, j), old_Kuu(i, j));
}


// ------------------------------------------------------------
// run_CUR (Every Scoring Method Respects the Per-Type Caps)
// ------------------------------------------------------------
// CUR_method selects which matrix is scored (1 = Kuu, 2 = KnK, 3 = Kuu + KnK),
// and CUR_seq_scores selects whether the scoring is one-shot or sequential.
// The scores differ, but the caps and the bookkeeping invariants must not.
TEST_F(SparseGPTest, RunCURRespectsCapsAllMethods) {

	for (int seq = 0; seq <= 1; seq++) {
		for (int method = 1; method <= 3; method++) {

			CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
			gp.m_CUR_method = method;
			gp.m_CUR_seq_scores = (seq != 0);
			gp.m_avg_env_per_type.assign(kernels.size(), 0);
			gp.m_min_env_per_type.assign(kernels.size(), 1); // flat cap of one env per type

			// KnK is built from Kuf, so the labels must be present
			gp.add_training_structure(*struc_1);
			gp.add_all_environments(*struc_1, false); // No CUR

			const std::vector<int> before = gp.m_sparse_descriptors[0].m_n_clusters_by_type;
			if (before[argmax_type(before)] < 2)
				GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";
			const int n_present = count_present_types(before);

			gp.run_CUR();

			int sum_clusters = 0;
			for (size_t k = 0; k < kernels.size(); k++) {
				const std::vector<int>& after = gp.m_sparse_descriptors[k].m_n_clusters_by_type;
				for (size_t t = 0; t < after.size(); t++)
					EXPECT_LE(after[t], 1) << "method " << method << " (seq " << seq << ") exceeded the cap for type " << t;
				EXPECT_EQ(gp.m_sparse_descriptors[k].m_n_clusters, n_present)
					<< "Mismatch for method " << method << " (seq " << seq << "), kernel " << k;
				sum_clusters += gp.m_sparse_descriptors[k].m_n_clusters;
			}

			EXPECT_EQ(gp.m_n_sparse, sum_clusters)      << "Number of clusters do not match for method " << method << " (seq " << seq << ")";
			EXPECT_EQ(gp.m_Kuu.GetRows(), sum_clusters) << "Number of Kuu rows do not match for method " << method << " (seq " << seq << ")";
			EXPECT_EQ(stacked_Kuf(gp).GetRows(), sum_clusters) << "Number of Kuf rows do not match for method " << method << " (seq " << seq << ")";
			EXPECT_EQ(stacked_Kuf(gp).GetCols(), gp.m_n_labels)  << "Number of Kuf cols do not match for method " << method << " (seq " << seq << ")";
		}
	}
}


// ------------------------------------------------------------
// CUR Buffer (Each Kernel Has Its Own Threshold)
// ------------------------------------------------------------
// With the same buffer content, a kernel counts as full only when its buffer reaches
// its own entry of CUR_buffer_threshold.
TEST_F(SparseGPTest, CURBufferThresholdPerKernel) {

	ASSERT_GE((int)kernels.size(), 2) << "Needs at least two kernels";

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	std::vector<int> buffer(kernels.size(), 0);
	for (size_t k = 0; k < kernels.size(); k++)
		for (size_t t = 0; t < sparse_gp->m_CUR_buffer[k].size(); t++)
			buffer[k] += sparse_gp->m_CUR_buffer[k][t];
	ASSERT_GT(buffer[0], 0) << "add_all_environments() did not fill the buffer of kernel 0";
	ASSERT_GT(buffer[1], 0) << "add_all_environments() did not fill the buffer of kernel 1";

	// Kernel 0 at its threshold, kernel 1 one env below its threshold
	sparse_gp->m_CUR_buffer_threshold = buffer;
	sparse_gp->m_CUR_buffer_threshold[1] = buffer[1] + 1;

	std::vector<bool> full = sparse_gp->CUR_full_buffer();
	EXPECT_TRUE(full[0])  << "Kernel 0 reached its threshold, it must be full";
	EXPECT_FALSE(full[1]) << "Kernel 1 is below its threshold, it must not be full";

	// And the other way round
	sparse_gp->m_CUR_buffer_threshold = buffer;
	sparse_gp->m_CUR_buffer_threshold[0] = buffer[0] + 1;

	full = sparse_gp->CUR_full_buffer();
	EXPECT_FALSE(full[0]) << "Kernel 0 is below its threshold, it must not be full";
	EXPECT_TRUE(full[1])  << "Kernel 1 reached its threshold, it must be full";
}


// ------------------------------------------------------------
// CUR Buffer (Only the Kernels With a Full Buffer Are Pruned)
// ------------------------------------------------------------
// The CUR buffer is tracked per kernel, and each kernel has its own CUR_buffer_threshold.
// A kernel whose own buffer has not filled up yet keeps every sparse env,
// even while another kernel of the same model is being sparsified.
TEST_F(SparseGPTest, CURPrunesKernelsWithFullBuffer) {

	ASSERT_GE((int)kernels.size(), 2) << "Needs at least two kernels";

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	// Kernel 0 counts as full, kernel 1 as empty
	int buffer_0 = 0;
	for (size_t t = 0; t < sparse_gp->m_CUR_buffer[0].size(); t++)
		buffer_0 += sparse_gp->m_CUR_buffer[0][t];
	ASSERT_GT(buffer_0, 0) << "add_all_environments() did not fill the buffer of kernel 0";
	sparse_gp->m_CUR_buffer_threshold.assign(kernels.size(), buffer_0);
	std::fill(sparse_gp->m_CUR_buffer[1].begin(), sparse_gp->m_CUR_buffer[1].end(), 0);

	const std::vector<bool> prune_kernel = sparse_gp->CUR_full_buffer();
	ASSERT_EQ((int)prune_kernel.size(), (int)kernels.size());
	EXPECT_TRUE(prune_kernel[0])  << "Kernel 0 is at the threshold, it must be pruned";
	EXPECT_FALSE(prune_kernel[1]) << "The buffer of kernel 1 is empty, it must not be pruned";

	const std::vector<int> before_0 = counts(0);
	const std::vector<int> before_1 = counts(1);
	if (before_0[argmax_type(before_0)] < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";
	const CPKLAMatrixD old_Kuu_1 = sparse_gp->m_Kuu_kernels[1];

	// Flat cap of one env per type
	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), 1);

	sparse_gp->run_CUR(prune_kernel);

	// Kernel 0 is pruned down to the cap
	const std::vector<int> after_0 = counts(0);
	for (size_t t = 0; t < after_0.size(); t++)
		EXPECT_LE(after_0[t], 1) << "Kernel 0 exceeded the cap for type " << t;
	EXPECT_EQ(sparse_gp->m_sparse_descriptors[0].m_n_clusters, count_present_types(before_0));

	// Kernel 1 is left untouched
	EXPECT_EQ(counts(1), before_1) << "Kernel 1 was pruned although its buffer is not full";
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[1].GetRows(), old_Kuu_1.GetRows());
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[1].GetCols(), old_Kuu_1.GetCols());
	for (int i = 0; i < old_Kuu_1.GetRows(); i++)
		for (int j = 0; j < old_Kuu_1.GetCols(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu_kernels[1](i, j), old_Kuu_1(i, j))
				<< "Kuu of kernel 1 changed at (" << i << "," << j << ")";

	// The global restack still lines up when only one kernel was pruned
	int sum_clusters = 0;
	for (size_t k = 0; k < kernels.size(); k++)
		sum_clusters += sparse_gp->m_sparse_descriptors[k].m_n_clusters;

	EXPECT_EQ(sparse_gp->m_n_sparse, sum_clusters)      << "Number of clusters do not match";
	EXPECT_EQ(sparse_gp->m_Kuu.GetRows(), sum_clusters) << "Number of Kuu rows do not match";
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetRows(), sum_clusters) << "Number of Kuf rows do not match";
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetCols(), sparse_gp->m_n_labels) << "Number of Kuf cols do not match";
}


// ------------------------------------------------------------
// CUR (Each Kernel Is Pruned to Its Own Caps)
// ------------------------------------------------------------
// With a flat cap of 1 for kernel 0 and n_max - 1 for kernel 1, every CUR method
// and scoring path must prune each kernel to its own cap.
TEST_F(SparseGPTest, CURPrunesToEachKernelsCaps) {

	ASSERT_GE((int)kernels.size(), 2) << "Needs at least two kernels";

	for (int seq = 0; seq <= 1; seq++) {
		for (int method = 1; method <= 3; method++) {

			CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
			gp.m_CUR_method = method;
			gp.m_CUR_seq_scores = (seq != 0);

			// KnK is built from Kuf, so the labels must be present
			gp.add_training_structure(*struc_1);
			gp.add_all_environments(*struc_1, false); // No CUR

			std::vector<std::vector<int> > before(kernels.size());
			for (size_t k = 0; k < kernels.size(); k++)
				before[k] = gp.m_sparse_descriptors[k].m_n_clusters_by_type;
			const int n_max = before[1][argmax_type(before[1])];
			if (n_max < 3)
				GTEST_SKIP() << "Needs a type with at least 3 atoms (environments)";

			// Flat caps: 1 for kernel 0, n_max - 1 for the other kernels
			std::vector<int> caps(kernels.size(), n_max - 1);
			caps[0] = 1;
			gp.m_avg_env_per_type.assign(kernels.size(), 0);
			gp.m_min_env_per_type = caps;

			gp.run_CUR();

			int sum_clusters = 0;
			for (size_t k = 0; k < kernels.size(); k++) {
				const std::vector<int>& after = gp.m_sparse_descriptors[k].m_n_clusters_by_type;
				for (size_t t = 0; t < after.size(); t++)
					EXPECT_EQ(after[t], std::min(before[k][t], caps[k]))
						<< "method " << method << " (seq " << seq << "), kernel " << k << ", type " << t;
				sum_clusters += gp.m_sparse_descriptors[k].m_n_clusters;
			}

			EXPECT_EQ(gp.m_n_sparse, sum_clusters)      << "Number of clusters do not match for method " << method << " (seq " << seq << ")";
			EXPECT_EQ(gp.m_Kuu.GetRows(), sum_clusters) << "Number of Kuu rows do not match for method " << method << " (seq " << seq << ")";
			EXPECT_EQ(stacked_Kuf(gp).GetRows(), sum_clusters) << "Number of Kuf rows do not match for method " << method << " (seq " << seq << ")";
		}
	}
}


// ------------------------------------------------------------
// One-Shot CUR (Erases a Whole Duplicate Group)
// ------------------------------------------------------------
// The limitation that motivates sequential scoring. Re-adding atom X twice and atom Y
// once makes a duplicate triplet and a duplicate pair of the same type, and the cap
// then forces exactly 3 removals.
//
// A k-fold duplicate group puts a weight (k-1)/k on the near-zero directions, so the
// triplet scores 2/3 eps^-1 against the pair's 1/2 eps^-1, well outside the tie
// tolerance. A one-shot ranking is computed once and consumed greedily, so all 3
// removals land on the triplet: X is erased from the sparse set entirely, while Y
// stays duplicated.
TEST_F(SparseGPTest, CUROneShotScoresEraseWholeFamily) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const std::vector<int> atoms = atoms_of_type(*struc_1, tmax);
	if ((int)atoms.size() < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms";
	const int atom_x = atoms[0];
	const int atom_y = atoms[1];

	// X and Y must become the ONLY duplicate families of this type, so the base frame
	// environments have to be pairwise distinct (a structure with symmetry-equivalent
	// sites would add families of its own and change which one the ranking empties first)
	for (size_t k = 0; k < kernels.size(); k++)
		if (has_duplicate_rows(desc_to_d(sparse_gp->m_sparse_descriptors[k].m_descriptors[tmax])))
			GTEST_SKIP() << "The structure already holds duplicate atom environments of type " << tmax;

	// Snapshot the distinct descriptor rows of the most populated type. Clusters are added
	// in atom order, so X is local row 0 and Y local row 1 of this type block.
	std::vector<CPKLAMatrixD> before_descriptors;
	for (size_t k = 0; k < kernels.size(); k++)
		before_descriptors.push_back(desc_to_d(sparse_gp->m_sparse_descriptors[k].m_descriptors[tmax]));

	// X becomes a triplet (original + 2 copies), Y a pair (original + 1 copy)
	sparse_gp->add_training_structure(*struc_1);
	std::vector<int> add_1 = {atom_x};
	sparse_gp->add_specific_environments(*struc_1, per_kernel(add_1), false); // No CUR

	sparse_gp->add_training_structure(*struc_1);
	std::vector<int> add_2 = {atom_x, atom_y};
	sparse_gp->add_specific_environments(*struc_1, per_kernel(add_2), false); // No CUR

	// Only tmax type may have grown
	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> now = counts((int)k);
		for (size_t t = 0; t < now.size(); t++)
			ASSERT_EQ(now[t], before[t] + ((int)t == tmax ? 3 : 0))
				<< "Re-adding atoms " << atom_x << "/" << atom_y << " changed type " << t;
	}

	// Flat cap at the old count: exactly the 3 duplicate copies must go
	sparse_gp->m_CUR_seq_scores = false;
	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), before[tmax]);

	sparse_gp->CUR_Kuu();

	// Legacy CUR also erases the whole triplet and leaves the pair untouched.
	// const int max_n = 3;
	// const double cutoff = 1.0e-9; // must isolate the exact-duplicates
	// sparse_gp->CUR_Kuu_legacy(max_n, cutoff);

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> after = counts((int)k);
		for (size_t t = 0; t < after.size(); t++)
			EXPECT_EQ(after[t], before[t]) << "kernel " << k << ", type " << t;

		// The whole triplet is gone, and the pair is untouched
		const CPKLAMatrixD& rows = desc_to_d(sparse_gp->m_sparse_descriptors[k].m_descriptors[tmax]);
		EXPECT_EQ(count_rows_equal_to(rows, before_descriptors[k], 0), 0)
			<< "One-shot CUR kept a copy of the triplet, kernel " << k;
		EXPECT_EQ(count_rows_equal_to(rows, before_descriptors[k], 1), 2)
			<< "One-shot CUR pruned the pair, kernel " << k;
	}
}


// ------------------------------------------------------------
// Sequential CUR (Keeps One Copy Per Duplicate Group)
// ------------------------------------------------------------
// The behavior that separates sequential from one-shot scoring,
// a duplicate triplet (atom X) and a duplicate pair (atom Y)
// of the same type, with the cap forcing exactly 3 removals.
//
// Re-scoring after each removal collapses the partners' scores as soon as the first
// copy goes (a 3-fold group drops from 2/3 eps^-1 to the 1/2 eps^-1 of a pair), so the
// ranking moves on to the other group instead of emptying the triplet. Two triplet
// copies and one pair copy are removed, and every original environment survives once.
TEST_F(SparseGPTest, CURSeqScoresKeepsOneCopyPerFamily) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const std::vector<int> atoms = atoms_of_type(*struc_1, tmax);
	if ((int)atoms.size() < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms";
	const int atom_x = atoms[0];
	const int atom_y = atoms[1];

	// X and Y must become the ONLY duplicate families of this type, otherwise a base frame
	// group would lose a member too and the surviving rows could not match the base set
	for (size_t k = 0; k < kernels.size(); k++)
		if (has_duplicate_rows(desc_to_d(sparse_gp->m_sparse_descriptors[k].m_descriptors[tmax])))
			GTEST_SKIP() << "The structure already holds duplicate atom environments of type " << tmax;

	// Snapshot the distinct descriptor rows of the most populated type
	std::vector<CPKLAMatrixD> before_descriptors;
	for (size_t k = 0; k < kernels.size(); k++)
		before_descriptors.push_back(desc_to_d(sparse_gp->m_sparse_descriptors[k].m_descriptors[tmax]));

	// X becomes a triplet (original + 2 copies), Y a pair (original + 1 copy)
	sparse_gp->add_training_structure(*struc_1);
	std::vector<int> add_1 = {atom_x};
	sparse_gp->add_specific_environments(*struc_1, per_kernel(add_1), false); // No CUR

	sparse_gp->add_training_structure(*struc_1);
	std::vector<int> add_2 = {atom_x, atom_y};
	sparse_gp->add_specific_environments(*struc_1, per_kernel(add_2), false); // No CUR

	// Only tmax type may have grown
	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> now = counts((int)k);
		for (size_t t = 0; t < now.size(); t++)
			ASSERT_EQ(now[t], before[t] + ((int)t == tmax ? 3 : 0))
				<< "Re-adding atoms " << atom_x << "/" << atom_y << " changed type " << t;
	}

	// Flat cap at the old count: exactly the 3 duplicate copies must go
	sparse_gp->m_CUR_seq_scores = true;
	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), before[tmax]);

	sparse_gp->CUR_Kuu();

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> after = counts((int)k);
		for (size_t t = 0; t < after.size(); t++)
			EXPECT_EQ(after[t], before[t]) << "kernel " << k << ", type " << t;

		// Every original env survives exactly once: no env erased, no duplicate kept
		EXPECT_TRUE(same_row_multiset(desc_to_d(sparse_gp->m_sparse_descriptors[k].m_descriptors[tmax]),
		                              before_descriptors[k]))
			<< "Sequential CUR erased an environment or kept a duplicate, kernel " << k;
	}
}


// ------------------------------------------------------------
// Sequential CUR (Agrees With One-Shot Where It Should)
// ------------------------------------------------------------
// Two age-interleaved duplicate pairs (each an original + a later re-add) are
// handled correctly by BOTH paths: one-shot resolves them via its oldest-first
// tie groups, sequential via re-scoring. Both must restore the original env set.
TEST_F(SparseGPTest, CURSeqScoresMatchesOneShotOnPairs) {

	// Preconditions probed on the fixture's member instance
	const int probe_kernel = 0;
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	const std::vector<int> before = counts(probe_kernel);
	const int tmax = argmax_type(before);
	const std::vector<int> atoms = atoms_of_type(*struc_1, tmax);
	if ((int)atoms.size() < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms";

	for (int seq = 0; seq <= 1; seq++) {

		CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
		gp.m_CUR_seq_scores = (seq != 0);
		gp.m_avg_env_per_type.assign(kernels.size(), 0);
		gp.m_min_env_per_type.assign(kernels.size(), before[tmax]);

		gp.add_training_structure(*struc_1);
		gp.add_all_environments(*struc_1, false); // No CUR

		const CPKLAMatrixD before_rows = desc_to_d(gp.m_sparse_descriptors[0].m_descriptors[tmax]);

		// Two duplicate pairs, each an original (frame 0) plus a re-add (frame 1)
		gp.add_training_structure(*struc_1);
		std::vector<int> add = {atoms[0], atoms[1]};
		gp.add_specific_environments(*struc_1, per_kernel(add), false); // No CUR

		gp.CUR_Kuu();

		EXPECT_EQ(gp.m_sparse_descriptors[0].m_n_clusters_by_type[tmax], before[tmax])
			<< "Mismatch for seq " << seq;
		EXPECT_TRUE(same_row_multiset(desc_to_d(gp.m_sparse_descriptors[0].m_descriptors[tmax]), before_rows))
			<< "One copy per pair was not restored, seq " << seq;
	}
}


// ------------------------------------------------------------
// Remove Sparse Environments (Bookkeeping Consistency)
// ------------------------------------------------------------
// This test removes the first environment of every present atom type
// and verifies that all counts and per-type containers stay consistent.
TEST_F(SparseGPTest, RemoveSparseEnvsBookkeeping) {

	const int k = 0; // Kernel ID

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[k];

	// Counts before removing envs
	const int old_n_sparse   = sparse_gp->m_n_sparse;
	const int old_n_clusters = sd.m_n_clusters;
	const std::vector<int> old_counts = sd.m_n_clusters_by_type;

	// Discard the FIRST cluster of every non-empty type
	std::vector<int> id_discard;
	for (int t = 0; t < sd.m_n_types; t++)
		if (sd.m_n_clusters_by_type[t] > 0)
			id_discard.push_back(sd.m_cumulative_type_count[t]);
	ASSERT_FALSE(id_discard.empty());
	const int n_removed = (int)id_discard.size();

	// Remove the sparse envs
	sparse_gp->remove_sparse_envs(id_discard, k);

	// Global counters shrink by exactly the number discarded
	EXPECT_EQ(sparse_gp->m_n_sparse, old_n_sparse - n_removed);
	EXPECT_EQ(sd.m_n_clusters, old_n_clusters - n_removed);

	// Each affected type lost exactly one environment
	int sum_counts = 0;
	for (int t = 0; t < sd.m_n_types; t++) {
		const int expected = old_counts[t] - (old_counts[t] > 0 ? 1 : 0);
		EXPECT_EQ(sd.m_n_clusters_by_type[t], expected) << "Wrong count for type " << t;
		sum_counts += sd.m_n_clusters_by_type[t];
	}
	EXPECT_EQ(sum_counts, sd.m_n_clusters) << "Per-type counts do not sum to n_clusters!";

	// cumulative_type_count must remain the exclusive sum of the counts
	int running = 0;
	for (int t = 0; t < sd.m_n_types; t++) {
		EXPECT_EQ(sd.m_cumulative_type_count[t], running) // start offset == sum of all earlier counts
			<< "cumulative_type_count broken at type " << t;
		running += sd.m_n_clusters_by_type[t];
	}

	// Per-type containers must be resized consistent with the counts
	for (int t = 0; t < sd.m_n_types; t++) {
		EXPECT_EQ(sd.m_descriptors[t].GetRows(),     sd.m_n_clusters_by_type[t])
			<< "descriptors rows, type " << t;
		EXPECT_EQ(sd.m_descriptor_norms[t].GetDim(), sd.m_n_clusters_by_type[t])
			<< "descriptor_norms, type " << t;
		EXPECT_EQ(sd.m_cutoff_values[t].GetDim(),    sd.m_n_clusters_by_type[t])
			<< "cutoff_values, type " << t;
	}

	// sparse_indices must hold exactly n_clusters indices in total
	int total_indices = 0;
	for (size_t i = 0; i < sparse_gp->m_sparse_indices[k].size(); i++)
		total_indices += (int)sparse_gp->m_sparse_indices[k][i].size();
	EXPECT_EQ(total_indices, sd.m_n_clusters) << "sparse_indices size inconsistent with n_clusters!";

	// Kuu/Kuf are sliced along with the bookkeeping, and the CUR buffer is reset
	EXPECT_EQ(sparse_gp->m_Kuu_kernels[k].GetRows(), sd.m_n_clusters) << "Kuu rows out of sync with n_clusters!";
	EXPECT_EQ(sparse_gp->m_Kuu_kernels[k].GetCols(), sd.m_n_clusters) << "Kuu cols out of sync with n_clusters!";
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetRows(), sd.m_n_clusters) << "Kuf rows out of sync with n_clusters!";
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetCols(), sparse_gp->m_n_labels) << "Kuf cols were accidentally modified!";
	for (size_t t = 0; t < sparse_gp->m_CUR_buffer[k].size(); t++)
		EXPECT_EQ(sparse_gp->m_CUR_buffer[k][t], 0) << "CUR buffer not reset for type " << t;
}


// ------------------------------------------------------------
// Remove Sparse Environments (Keeps the Correct Rows)
// ------------------------------------------------------------
// Removes a couple of clusters from a single type and verifies that the
// remaining descriptor/norm/cutoff rows are exactly the originals minus the
// discarded ones (in order).
TEST_F(SparseGPTest, RemoveSparseEnvsKeepsCorrectRows) {

	const int k = 0; // Kernel ID

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[k];

	// Pick the type with the most clusters so we can remove a couple and keep some
	int t = 0;
	for (int i = 1; i < sd.m_n_types; i++)
		if (sd.m_n_clusters_by_type[i] > sd.m_n_clusters_by_type[t])
			t = i;
	const int count_t = sd.m_n_clusters_by_type[t];
	ASSERT_GE(count_t, 3) << "Fixture type has too few clusters for this test.";

	const int cum_t = sd.m_cumulative_type_count[t];

	// Discard local cluster indices {1, 2} of this type (keep 0, 3, ...)
	const std::vector<int> remove_local = {1, 2};
	std::vector<int> id_discard;
	for (int i : remove_local)
		id_discard.push_back(cum_t + i); // already ascending

	// Snapshot containers before removing envs
	const CPKLAMatrixD old_desc = desc_to_d(sd.m_descriptors[t]);
	const CPKLAVectorD old_norm = sd.m_descriptor_norms[t];
	const CPKLAVectorD old_cut  = sd.m_cutoff_values[t];
	const CPKLAMatrixD old_Kuu  = sparse_gp->m_Kuu_kernels[k];

	// Expected surviving local indices (in order)
	std::vector<int> kept_local;
	for (int i = 0; i < count_t; i++) {
		bool removed = false;
		for (int r : remove_local) if (r == i) { removed = true; break; }
		if (!removed) kept_local.push_back(i);
	}

	// Remove the sparse envs
	sparse_gp->remove_sparse_envs(id_discard, k);

	// The kept rows must match the originals
	ASSERT_EQ(sd.m_descriptors[t].GetRows(), (int)kept_local.size());
	for (int j = 0; j < (int)kept_local.size(); j++) {
		const int src = kept_local[j];
		for (int col = 0; col < sd.m_descriptors[t].GetCols(); col++)
			EXPECT_DOUBLE_EQ((double)sd.m_descriptors[t](j, col), old_desc(src, col))
				<< "Wrong descriptor row kept (type " << t << ", new row " << j << ")";
		EXPECT_DOUBLE_EQ(sd.m_descriptor_norms[t](j), old_norm(src));
		EXPECT_DOUBLE_EQ(sd.m_cutoff_values[t](j), old_cut(src));
	}

	// Kuu must be sliced to exactly the surviving envs, in order
	std::vector<int> kept_global;
	for (int e = 0; e < old_Kuu.GetRows(); e++) {
		bool removed = false;
		for (int id : id_discard) if (id == e) { removed = true; break; }
		if (!removed) kept_global.push_back(e);
	}
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[k].GetRows(), (int)kept_global.size());
	ASSERT_EQ(sparse_gp->m_Kuu_kernels[k].GetCols(), (int)kept_global.size());
	for (size_t i = 0; i < kept_global.size(); i++)
		for (size_t j = 0; j < kept_global.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->m_Kuu_kernels[k](i, j), old_Kuu(kept_global[i], kept_global[j]))
				<< "Wrong Kuu entry kept at (" << i << "," << j << ")";
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetRows(), (int)kept_global.size());
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetCols(), sparse_gp->m_n_labels);
}


// ------------------------------------------------------------
// Remove Sparse Environments (Multi-Frame Indices + Restart Flag)
// ------------------------------------------------------------
// With two training structures, discarding environments that belong to an
// earlier (non-last) frame must (a) flip the `new_restart` flag and (b) erase
// exactly those atoms from the earlier frame's sparse_indices while leaving the
// last frame untouched.
TEST_F(SparseGPTest, RemoveSparseEnvsMultiFrameIndices) {

	const int k = 0; // Kernel ID

	// Frame 0 and frame 1 (both share the same species ordering)
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // frame 0
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->add_all_environments(*struc_2, false); // frame 1

	CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[k];

	ASSERT_EQ((int)sparse_gp->m_sparse_indices[k].size(), 2);
	const int old_frame0 = (int)sparse_gp->m_sparse_indices[k][0].size();
	const int old_frame1 = (int)sparse_gp->m_sparse_indices[k][1].size();
	EXPECT_FALSE(sparse_gp->m_new_restart) << "new_restart should start cleared.";

	// The first cluster of every non-empty type is, by construction, a frame-0
	// environment (frame 0 was added before frame 1 within each type block)
	std::vector<int> id_discard;
	for (int t = 0; t < sd.m_n_types; t++)
		if (sd.m_n_clusters_by_type[t] > 0)
			id_discard.push_back(sd.m_cumulative_type_count[t]);
	ASSERT_FALSE(id_discard.empty());
	const int n_removed = (int)id_discard.size();

	// Remove the sparse envs
	sparse_gp->remove_sparse_envs(id_discard, k);

	// Removing from a non-last frame must request a new restart
	EXPECT_TRUE(sparse_gp->m_new_restart)
		<< "Discarding an earlier frame's env must set new_restart.";

	// Only the earlier frame shrinks; the last frame is untouched
	EXPECT_EQ((int)sparse_gp->m_sparse_indices[k][0].size(), old_frame0 - n_removed);
	EXPECT_EQ((int)sparse_gp->m_sparse_indices[k][1].size(), old_frame1);

	// Total indices stay consistent with the cluster count
	int total_indices = 0;
	for (size_t i = 0; i < sparse_gp->m_sparse_indices[k].size(); i++)
		total_indices += (int)sparse_gp->m_sparse_indices[k][i].size();
	EXPECT_EQ(total_indices, sd.m_n_clusters);

	// Kuu/Kuf shrink with the counts; the label columns (both frames) are untouched
	EXPECT_EQ(sparse_gp->m_Kuu_kernels[k].GetRows(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuu_kernels[k].GetCols(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetRows(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetCols(), sparse_gp->m_n_labels);
}


// ------------------------------------------------------------
// Remove Sparse Environments (Several Envs of One Type in One Frame)
// ------------------------------------------------------------
// Discarding more than one environment of the same type from the same frame is
// the case the per-type location map and the deferred compaction have to get
// right: every marked entry must leave the frame, no marker may survive, and the
// surviving atoms must be exactly the complement, in their original order.
TEST_F(SparseGPTest, RemoveSparseEnvsSameFrameSameType) {

	const int k = 0; // Kernel ID

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // frame 0
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->add_all_environments(*struc_2, false); // frame 1

	CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[k];
	ASSERT_EQ((int)sparse_gp->m_sparse_indices[k].size(), 2);

	// The most populated type. add_all_environments() appends per type, so within that
	// type's block frame 0's envs come before frame 1's
	int t1 = 0;
	for (int i = 1; i < sd.m_n_types; i++)
		if (sd.m_n_clusters_by_type[i] > sd.m_n_clusters_by_type[t1])
			t1 = i;

	int n_frame0_t1 = 0;
	for (size_t i = 0; i < sparse_gp->m_sparse_indices[k][0].size(); i++)
		if (struc_1->m_species[sparse_gp->m_sparse_indices[k][0][i]] == t1)
			n_frame0_t1++;
	ASSERT_GE(n_frame0_t1, 2) << "Need at least two envs of one type in one frame";

	// A second populated type, so the removal spans more than one type block
	int t2 = -1;
	for (int i = 0; i < sd.m_n_types; i++)
		if ((i != t1) && (sd.m_n_clusters_by_type[i] > 0)) {
			t2 = i;
			break;
		}
	ASSERT_GE(t2, 0);

	// Several frame-0 envs of t1, plus the first frame-0 env of t2
	const int n_same = (n_frame0_t1 < 3) ? n_frame0_t1 : 3;

	std::vector<int> id_discard;
	for (int i = 0; i < n_same; i++)
		id_discard.push_back(sd.m_cumulative_type_count[t1] + i);
	id_discard.push_back(sd.m_cumulative_type_count[t2]);
	std::sort(id_discard.begin(), id_discard.end()); // remove_sparse_envs wants them ascending

	const int n_removed  = (int)id_discard.size();
	const int old_frame0 = (int)sparse_gp->m_sparse_indices[k][0].size();
	const int old_frame1 = (int)sparse_gp->m_sparse_indices[k][1].size();

	// Snapshot frame 0 to derive the expected survivors
	const std::vector<int> old_indices_0 = sparse_gp->m_sparse_indices[k][0];

	// Remove the sparse envs
	sparse_gp->remove_sparse_envs(id_discard, k);

	// Only frame 0 shrinks, by exactly the number discarded
	EXPECT_EQ((int)sparse_gp->m_sparse_indices[k][0].size(), old_frame0 - n_removed);
	EXPECT_EQ((int)sparse_gp->m_sparse_indices[k][1].size(), old_frame1);

	// No compaction marker may survive, in any frame
	for (size_t f = 0; f < sparse_gp->m_sparse_indices[k].size(); f++)
		for (size_t i = 0; i < sparse_gp->m_sparse_indices[k][f].size(); i++)
			EXPECT_GE(sparse_gp->m_sparse_indices[k][f][i], 0)
				<< "A compaction marker survived in frame " << f;

	// The survivors are the original frame-0 list minus the first n_same envs of type t1
	// and the first env of type t2, with the relative order preserved
	std::vector<int> expected;
	int seen_t1 = 0, seen_t2 = 0;
	for (size_t i = 0; i < old_indices_0.size(); i++) {
		const int sp = struc_1->m_species[old_indices_0[i]];
		if ((sp == t1) && (seen_t1 < n_same)) { seen_t1++; continue; }
		if ((sp == t2) && (seen_t2 < 1))      { seen_t2++; continue; }
		expected.push_back(old_indices_0[i]);
	}
	EXPECT_EQ(sparse_gp->m_sparse_indices[k][0], expected) << "The wrong frame-0 envs were removed!";

	// Total indices stay consistent with the cluster count
	int total_indices = 0;
	for (size_t i = 0; i < sparse_gp->m_sparse_indices[k].size(); i++)
		total_indices += (int)sparse_gp->m_sparse_indices[k][i].size();
	EXPECT_EQ(total_indices, sd.m_n_clusters);

	// Discarding an earlier frame's env must request a new restart
	EXPECT_TRUE(sparse_gp->m_new_restart);

	// Kuu/Kuf shrink with the counts
	EXPECT_EQ(sparse_gp->m_Kuu_kernels[k].GetRows(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuu_kernels[k].GetCols(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetRows(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetCols(), sparse_gp->m_n_labels);
}


// ------------------------------------------------------------
// Remove Sparse Environments (Empty an Entire Type)
// ------------------------------------------------------------
// Discarding every cluster of a single type must drive that type's count and
// containers to zero without disturbing the other types, and must keep
// cumulative_type_count a valid sum (this forces the type to have 0 clusters,
// the case that `CUR_Kuu`'s per-type scoring must skip).
TEST_F(SparseGPTest, RemoveSparseEnvsEmptyType) {

	const int k = 0; // Kernel ID

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR

	CXF_ClusterDescriptor& sd = sparse_gp->m_sparse_descriptors[k];

	// Target the most populated type and remove ALL of its clusters
	int t = 0;
	for (int i = 1; i < sd.m_n_types; i++)
		if (sd.m_n_clusters_by_type[i] > sd.m_n_clusters_by_type[t])
			t = i;
	const int count_t = sd.m_n_clusters_by_type[t];
	ASSERT_GE(count_t, 1);

	const int old_n_clusters = sd.m_n_clusters;
	const std::vector<int> old_counts = sd.m_n_clusters_by_type;

	std::vector<int> id_discard;
	for (int i = 0; i < count_t; i++)
		id_discard.push_back(sd.m_cumulative_type_count[t] + i);

	// Remove the sparse envs
	sparse_gp->remove_sparse_envs(id_discard, k);

	// The emptied type collapses to zero everywhere
	EXPECT_EQ(sd.m_n_clusters_by_type[t], 0);
	EXPECT_EQ(sd.m_descriptors[t].GetRows(), 0);
	EXPECT_EQ(sd.m_descriptor_norms[t].GetDim(), 0);
	EXPECT_EQ(sd.m_cutoff_values[t].GetDim(), 0);

	// Other types are unchanged in size
	for (int i = 0; i < sd.m_n_types; i++)
		if (i != t) {
			EXPECT_EQ(sd.m_n_clusters_by_type[i], old_counts[i]) << "Type " << i << " cluster count has changed!";
		}

	EXPECT_EQ(sd.m_n_clusters, old_n_clusters - count_t);

	// cumulative_type_count remains a valid exclusive sum
	int running = 0;
	for (int i = 0; i < sd.m_n_types; i++) {
		EXPECT_EQ(sd.m_cumulative_type_count[i], running) << "Prefix-sum broken at type " << i;
		running += sd.m_n_clusters_by_type[i];
	}

	// Kuu/Kuf shrink with the counts
	EXPECT_EQ(sparse_gp->m_Kuu_kernels[k].GetRows(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuu_kernels[k].GetCols(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetRows(), sd.m_n_clusters);
	EXPECT_EQ(sparse_gp->m_Kuf_kernels[k].GetCols(), sparse_gp->m_n_labels);
}


// ------------------------------------------------------------
// Remove Reference Structures (Drop an Unused Frame)
// ------------------------------------------------------------
// Dropping a frame that contributes no sparse environment must slice its
// label columns out of Kuf and every label vector, shrink the label counts
// and the label_count prefix-sum, and erase its per-structure slot,
// all without touching the sparse rows (n_sparse / per-kernel cluster counts).
TEST_F(SparseGPTest, RemoveReferenceStrucsDropsFrame) {

	std::vector<int> no_atoms;

	// Frame 0: labels only, no sparse env
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false);

	// Frame 1: a normal, populated frame
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->add_all_environments(*struc_2, false);

	ASSERT_EQ(sparse_gp->m_n_strucs, 2);
	ASSERT_EQ((int)sparse_gp->m_training_structures.size(), 2);

	const int frame0_width = sparse_gp->m_label_count[1] - sparse_gp->m_label_count[0];
	const int frame1_width = sparse_gp->m_label_count[2] - sparse_gp->m_label_count[1];
	const int old_n_labels = sparse_gp->m_n_labels;
	const int old_n_sparse = sparse_gp->m_n_sparse;
	ASSERT_EQ(old_n_labels, frame0_width + frame1_width);

	// Snapshots before removing structure
	std::vector<CPKLAMatrixD> old_Kuf;
	std::vector<int> old_clusters;
	for (size_t k = 0; k < kernels.size(); k++) {
		old_Kuf.push_back(sparse_gp->m_Kuf_kernels[k]);
		old_clusters.push_back(sparse_gp->m_sparse_descriptors[k].m_n_clusters);
	}
	const CPKLAVectorD old_y = sparse_gp->m_y;

	// Drop frame 0
	sparse_gp->remove_reference_strucs({0});

	// Structural bookkeeping
	EXPECT_EQ(sparse_gp->m_n_strucs, 1);
	EXPECT_EQ((int)sparse_gp->m_training_structures.size(), 1);
	EXPECT_EQ((int)sparse_gp->m_training_atom_indices.size(), 1);
	for (size_t k = 0; k < kernels.size(); k++)
		EXPECT_EQ((int)sparse_gp->m_sparse_indices[k].size(), 1) << "Frame slot not erased for kernel " << k;

	// removed_frames + restart flag
	ASSERT_EQ((int)sparse_gp->m_removed_frames.size(), 1);
	EXPECT_EQ(sparse_gp->m_removed_frames[0], 0);
	EXPECT_TRUE(sparse_gp->m_new_restart);

	// Label bookkeeping
	EXPECT_EQ(sparse_gp->m_n_labels, frame1_width);
	EXPECT_EQ(sparse_gp->m_y.GetDim(), frame1_width);
	EXPECT_EQ(sparse_gp->m_noise_vector.GetDim(), frame1_width);
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetCols(), sparse_gp->m_n_labels);

	// label_count is a valid prefix-sum of size n_strucs+1 ending at n_labels
	ASSERT_EQ((int)sparse_gp->m_label_count.size(), sparse_gp->m_n_strucs + 1);
	EXPECT_EQ(sparse_gp->m_label_count[0], 0);
	EXPECT_EQ(sparse_gp->m_label_count[1], sparse_gp->m_n_labels);

	// Sparse rows are untouched by a frame removal
	EXPECT_EQ(sparse_gp->m_n_sparse, old_n_sparse);
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetRows(), old_n_sparse);
	for (size_t k = 0; k < kernels.size(); k++)
		EXPECT_EQ(sparse_gp->m_sparse_descriptors[k].m_n_clusters, old_clusters[k]);

	// Surviving columns are exactly frame 1's original block
	for (size_t k = 0; k < kernels.size(); k++) {
		const CPKLAMatrixD& K = sparse_gp->m_Kuf_kernels[k];
		ASSERT_EQ(K.GetCols(), frame1_width);
		ASSERT_EQ(K.GetRows(), old_Kuf[k].GetRows());
		for (int i = 0; i < K.GetRows(); i++)
			for (int col = 0; col < frame1_width; col++)
				EXPECT_DOUBLE_EQ(K(i, col), old_Kuf[k](i, frame0_width + col))
					<< "Kuf column mismatch (kernel " << k << ", row " << i << ", col " << col << ")";
	}
	for (int col = 0; col < frame1_width; col++)
		EXPECT_DOUBLE_EQ(sparse_gp->m_y(col), old_y(frame0_width + col));
}


// ------------------------------------------------------------
// Remove Reference Structures (Drop a Middle Frame)
// ------------------------------------------------------------
// Dropping a middle frame must keep the earlier block in place, shift the later
// block, and rebuild label_count as the prefix-sum over the remaining frames.
TEST_F(SparseGPTest, RemoveReferenceStrucsMiddleFrame) {

	std::vector<int> no_atoms;

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false);                // frame 0 (populated)
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->add_specific_environments(*struc_2, per_kernel(no_atoms), false); // frame 1 (unused)
	// add_training_structure() reuses the last frame's dot products in the fast branch
	sparse_gp->InvalidateEnvCaches();
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false);                // frame 2 (populated)

	ASSERT_EQ(sparse_gp->m_n_strucs, 3);

	const int w0 = sparse_gp->m_label_count[1] - sparse_gp->m_label_count[0];
	const int w1 = sparse_gp->m_label_count[2] - sparse_gp->m_label_count[1];
	const int w2 = sparse_gp->m_label_count[3] - sparse_gp->m_label_count[2];
	const int old_n_labels = sparse_gp->m_n_labels;

	std::vector<CPKLAMatrixD> old_Kuf;
	for (size_t k = 0; k < kernels.size(); k++)
		old_Kuf.push_back(sparse_gp->m_Kuf_kernels[k]);

	// Drop the middle frame
	sparse_gp->remove_reference_strucs({1});

	EXPECT_EQ(sparse_gp->m_n_strucs, 2);
	EXPECT_EQ((int)sparse_gp->m_training_structures.size(), 2);
	EXPECT_EQ(sparse_gp->m_n_labels, old_n_labels - w1);
	EXPECT_EQ(sparse_gp->m_n_labels, w0 + w2);

	// label_count prefix-sum over remaining frames {frame 0, frame 2}
	ASSERT_EQ((int)sparse_gp->m_label_count.size(), 3);
	EXPECT_EQ(sparse_gp->m_label_count[0], 0);
	EXPECT_EQ(sparse_gp->m_label_count[1], w0);
	EXPECT_EQ(sparse_gp->m_label_count[2], w0 + w2);

	// Kuf columns are [frame-0 block | frame-2 block] of the original
	for (size_t k = 0; k < kernels.size(); k++) {
		const CPKLAMatrixD& K = sparse_gp->m_Kuf_kernels[k];
		ASSERT_EQ(K.GetCols(), w0 + w2);
		for (int i = 0; i < K.GetRows(); i++) {
			for (int col = 0; col < w0; col++)
				EXPECT_DOUBLE_EQ(K(i, col), old_Kuf[k](i, col))
					<< "frame-0 block mismatch (kernel " << k << ", row " << i << ", col " << col << ")";
			for (int col = 0; col < w2; col++)
				EXPECT_DOUBLE_EQ(K(i, w0 + col), old_Kuf[k](i, w0 + w1 + col))
					<< "frame-2 block mismatch (kernel " << k << ", row " << i << ", col " << col << ")";
		}
	}
}


// ------------------------------------------------------------
// Remove Reference Structures (Drop Several Frames at Once)
// ------------------------------------------------------------
// Removing more than one frame in a single call must erase them in descending
// order (no index shift) and leave only the surviving frame.
TEST_F(SparseGPTest, RemoveReferenceStrucsMultiple) {

	std::vector<int> no_atoms;

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false); // frame 0 (unused)
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->add_all_environments(*struc_2, false);                // frame 1 (populated)
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false); // frame 2 (unused)

	ASSERT_EQ(sparse_gp->m_n_strucs, 3);
	const int w1 = sparse_gp->m_label_count[2] - sparse_gp->m_label_count[1];
	const int f1_start = sparse_gp->m_label_count[1];
	std::vector<CPKLAMatrixD> old_Kuf;
	for (size_t k = 0; k < kernels.size(); k++)
		old_Kuf.push_back(sparse_gp->m_Kuf_kernels[k]);

	// Drop frames 0 and 2, keep the middle one
	sparse_gp->remove_reference_strucs({0, 2});

	EXPECT_EQ(sparse_gp->m_n_strucs, 1);
	EXPECT_EQ((int)sparse_gp->m_training_structures.size(), 1);
	EXPECT_EQ(sparse_gp->m_n_labels, w1);
	ASSERT_EQ((int)sparse_gp->m_label_count.size(), 2);
	EXPECT_EQ(sparse_gp->m_label_count[1], w1);

	ASSERT_EQ((int)sparse_gp->m_removed_frames.size(), 2);
	EXPECT_EQ(sparse_gp->m_removed_frames[0], 0);
	EXPECT_EQ(sparse_gp->m_removed_frames[1], 2);

	// Surviving columns are exactly frame 1's original block
	for (size_t k = 0; k < kernels.size(); k++) {
		const CPKLAMatrixD& K = sparse_gp->m_Kuf_kernels[k];
		ASSERT_EQ(K.GetCols(), w1);
		for (int i = 0; i < K.GetRows(); i++)
			for (int col = 0; col < w1; col++)
				EXPECT_DOUBLE_EQ(K(i, col), old_Kuf[k](i, f1_start + col))
					<< "Kuf column mismatch (kernel " << k << ", row " << i << ", col " << col << ")";
	}
}


// ------------------------------------------------------------
// Kuu CUR (Removes a Frame Left Empty)
// ------------------------------------------------------------
// `CUR_Kuu` must detect an earlier frame that contributes no sparse env in any
// kernel and drop it through remove_reference_strucs, keeping Kuf consistent.
// This runs even when no type is over its cap and nothing is pruned.
TEST_F(SparseGPTest, CURKuuPrunesEmptyFrame) {

	std::vector<int> no_atoms;

	// Frame 0: labels only, no sparse env
	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false);

	// Frame 1 (last) populated normally
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->add_all_environments(*struc_2, false);

	ASSERT_EQ(sparse_gp->m_n_strucs, 2);
	const int frame1_width = sparse_gp->m_label_count[2] - sparse_gp->m_label_count[1];

	sparse_gp->CUR_Kuu();

	// Frame 0 (empty, non-last) is removed; frame 1 survives
	ASSERT_EQ((int)sparse_gp->m_removed_frames.size(), 1);
	EXPECT_EQ(sparse_gp->m_removed_frames[0], 0);
	EXPECT_TRUE(sparse_gp->m_new_restart);
	EXPECT_EQ(sparse_gp->m_n_strucs, 1);
	EXPECT_EQ((int)sparse_gp->m_training_structures.size(), 1);
	EXPECT_EQ(sparse_gp->m_n_labels, frame1_width);
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetCols(), sparse_gp->m_n_labels);
	ASSERT_EQ((int)sparse_gp->m_label_count.size(), 2);
	EXPECT_EQ(sparse_gp->m_label_count[1], frame1_width);
}


// ------------------------------------------------------------
// Kuu CUR (Keeps Frames That Still Contribute Envs)
// ------------------------------------------------------------
// When `CUR_Kuu` caps a type but every frame keeps at least one env (and the last
// frame is never dropped), no frame must be removed.
TEST_F(SparseGPTest, CURKuuKeepsPopulatedFrames) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // frame 0: all envs

	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int tmin = argmin_present_type(before);
	if (before[tmax] < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";
	if ((tmin < 0) || (before[tmin] >= before[tmax]))
		GTEST_SKIP() << "Needs a second, less abundant atom type";

	// Frame 1 duplicates one env of the most populated type (which the cap will
	// trim) and one of the least populated type (which it will not), so frame 1
	// keeps at least one env no matter which copy of the duplicate is dropped.
	const int duplicate_atom  = first_atom_of_type(*struc_1, tmax);
	const int keep_atom = first_atom_of_type(*struc_1, tmin);
	ASSERT_GE(duplicate_atom, 0);
	ASSERT_GE(keep_atom, 0);

	sparse_gp->add_training_structure(*struc_1);
	std::vector<int> atoms = {duplicate_atom, keep_atom};
	sparse_gp->add_specific_environments(*struc_1, per_kernel(atoms), false); // frame 1: 2 duplicate envs

	ASSERT_EQ(sparse_gp->m_n_strucs, 2);

	// Flat cap at the old maximum: only tmax is over cap, by exactly one env
	sparse_gp->m_avg_env_per_type.assign(kernels.size(), 0);
	sparse_gp->m_min_env_per_type.assign(kernels.size(), before[tmax]);

	sparse_gp->CUR_Kuu();

	// Exactly one env was dropped, so both frames still contribute
	EXPECT_EQ(counts(0)[tmax], before[tmax]);
	EXPECT_EQ(counts(0)[tmin], before[tmin] + 1);

	// Frame 0 keeps its remaining envs and frame 1 keeps its tmin env
	EXPECT_TRUE(sparse_gp->m_removed_frames.empty());
	EXPECT_EQ(sparse_gp->m_n_strucs, 2);
	EXPECT_EQ((int)sparse_gp->m_training_structures.size(), 2);
	EXPECT_EQ(stacked_Kuf(*sparse_gp).GetCols(), sparse_gp->m_n_labels);
}


// ------------------------------------------------------------
// Frame Cap
// ------------------------------------------------------------
// cap_reference_frames() removes whole frames (their envs in every kernel and their labels) once
// frame_buffer frames are above frame_cap, in a CUR pass or without one.

namespace {

// The per-frame bookkeeping, Kuu and Kuf must agree after frames are removed
void expect_frames_consistent(const CXF_SparseGP& gp, const std::string& what) {
	EXPECT_EQ((int)gp.m_training_structures.size(), gp.m_n_strucs) << what;
	EXPECT_EQ((int)gp.m_ref_frame_ids.size(), gp.m_n_strucs) << what;
	ASSERT_EQ((int)gp.m_label_count.size(), gp.m_n_strucs + 1) << what;
	EXPECT_EQ(gp.m_label_count.back(), gp.m_n_labels) << what;
	EXPECT_EQ(gp.m_y.GetDim(), gp.m_n_labels) << what;

	int n_sparse = 0;
	for (int k = 0; k < gp.m_n_kernels; k++) {
		ASSERT_EQ((int)gp.m_sparse_indices[k].size(), gp.m_n_strucs) << what << ", kernel " << k;
		int n_envs = 0;
		for (const std::vector<int>& f : gp.m_sparse_indices[k])
			n_envs += (int)f.size();
		EXPECT_EQ(gp.m_sparse_descriptors[k].m_n_clusters, n_envs) << what << ", kernel " << k;
		EXPECT_EQ(gp.m_Kuu_kernels[k].GetRows(), n_envs) << what << ", kernel " << k;
		EXPECT_EQ(gp.m_Kuf_kernels[k].GetRows(), n_envs) << what << ", kernel " << k;
		EXPECT_EQ(gp.m_Kuf_kernels[k].GetCols(), gp.m_n_labels) << what << ", kernel " << k;
		n_sparse += n_envs;
	}
	EXPECT_EQ(gp.m_n_sparse, n_sparse) << what;
	EXPECT_EQ(gp.m_Kuu.GetRows(), n_sparse) << what;
}


// Sparse envs of a frame over all kernels
int frame_envs(const CXF_SparseGP& gp, int frame) {
	int n = 0;
	for (int k = 0; k < gp.m_n_kernels; k++)
		n += (int)gp.m_sparse_indices[k][frame].size();
	return n;
}

} // namespace


TEST_F(SparseGPTest, FrameCapPrunesToCap) {

	ASSERT_GE(struc_1->m_noa, 5) << "Needs at least 5 atoms";

	// Frame 0 holds all envs, so it holds the only env of atom 4's type; frame 4 is the newest
	const std::vector<std::vector<int> > frame_atoms = { {}, {0, 1, 2}, {3}, {1, 2, 3}, {0} };
	ASSERT_EQ(first_atom_of_type(*struc_1, struc_1->m_species[4]), 4) << "Atom 4 must be the only one of its type in frames 1-4";

	// cur_method 0: no CUR pass; otherwise a pass of that scoring matrix, so each CUR_* function's call is reached
	for (int method : {XFLARE_FRAME_CAP_SCALED_LOCAL, XFLARE_FRAME_CAP_FEWEST_ENVS}) {
		for (int cur_method : {0, XFLARE_CUR_KUU, XFLARE_CUR_KNK, XFLARE_CUR_KUU_KNK}) {

			const bool with_cur = (cur_method != 0);
			const std::string what = std::string((method == XFLARE_FRAME_CAP_SCALED_LOCAL) ? "scaled_local" : "fewest_envs") +
				(with_cur ? ", in a CUR pass of method " + std::to_string(cur_method) : std::string(", without CUR"));

			CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
			gp.m_frame_cap = 3;
			gp.m_frame_buffer = 2;
			gp.m_frame_cap_method = method;
			if (with_cur)
				gp.m_CUR_method = cur_method;

			// With CUR: a pass at every frame that prunes no env, the caps are far above the env counts
			gp.m_CUR_buffer_threshold.assign(kernels.size(), 1);
			gp.m_avg_env_per_type.assign(kernels.size(), 0);
			gp.m_min_env_per_type.assign(kernels.size(), 1000);

			// Scale factors for kernel 0 only, kernel 1 takes c = 1
			if (method == XFLARE_FRAME_CAP_SCALED_LOCAL) {
				gp.m_frame_cap_scale.assign(kernels.size(), std::vector<double>());
				for (int a = 0; a < struc_1->m_noa; a++)
					gp.m_frame_cap_scale[0].push_back(1.0 + a);
			}

			for (int f = 0; f < 5; f++) {
				const CXF_Structure& s = ((f == 0) || (f == 4)) ? *struc_1 : *struc_2;
				gp.add_training_structure(s);
				if (f == 0)
					gp.add_all_environments(s, with_cur != 0);
				else
					gp.add_specific_environments(s, per_kernel(frame_atoms[f]), with_cur != 0);

				// One frame above the cap is below frame_buffer
				if (f == 3) {
					ASSERT_EQ(gp.m_n_strucs, 4) << what;
					EXPECT_TRUE(gp.m_removed_frames.empty()) << what;
					// The fewest_envs order below relies on these counts
					ASSERT_LT(frame_envs(gp, 2), frame_envs(gp, 1)) << what;
					ASSERT_EQ(frame_envs(gp, 1), frame_envs(gp, 3)) << what;
				}
			}

			// frame_buffer frames above the cap: two frames go, frame 0 stays (the only env of a type)
			EXPECT_EQ(gp.m_n_strucs, 3) << what;
			EXPECT_EQ(gp.m_ref_frame_ids.front(), 0) << what;
			EXPECT_EQ(gp.m_ref_frame_ids.back(), 4) << what << ": the newest frame was removed";
			EXPECT_EQ((int)gp.m_removed_frames.size(), 2) << what;
			EXPECT_TRUE(gp.m_new_restart) << what;
			expect_frames_consistent(gp, what);

			// Frame 2 has the fewest envs, then frames 1 and 3 tie and the older goes
			if (method == XFLARE_FRAME_CAP_FEWEST_ENVS) {
				EXPECT_EQ(gp.m_ref_frame_ids, std::vector<int>({0, 3, 4})) << what;
				EXPECT_EQ(gp.m_removed_frames, std::vector<int>({1, 2})) << what;
			}
		}
	}
}


TEST_F(SparseGPTest, FrameCapUsesScaleFactors) {

	ASSERT_GE(struc_1->m_noa, 5) << "Needs at least 5 atoms";

	// Frames 1-3 are from struc_2: atoms 1 and 2 of frames 1 and 3 are exact copies, and so is atom 3 of frames 2 and 3
	const std::vector<std::vector<int> > frame_atoms = { {}, {0, 1, 2}, {3}, {1, 2, 3}, {0} };

	// c = 0 on these atoms, 1 elsewhere
	const std::vector<std::vector<int> > zero_c = { {0, 1, 2}, {3} };

	// Zero on frame 1's atoms: frame 1 scores 0 and goes, then frames 2 and 3 tie on their copied atom 3 and the older goes.
	// Zero on atom 3: frame 2 scores 0 and goes, then frame 3, whose other envs are copies, scores below frame 1
	const std::vector<std::vector<int> > expected = { {0, 3, 4}, {0, 1, 4} };

	for (int v = 0; v < 2; v++) {

		CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
		gp.m_frame_cap = 3;
		gp.m_frame_buffer = 2;
		gp.m_frame_cap_method = XFLARE_FRAME_CAP_SCALED_LOCAL;

		gp.m_frame_cap_scale.assign(kernels.size(), std::vector<double>(struc_1->m_noa, 1.0));
		for (size_t k = 0; k < kernels.size(); k++)
			for (int a : zero_c[v])
				gp.m_frame_cap_scale[k][a] = 0.0;

		for (int f = 0; f < 5; f++) {
			const CXF_Structure& s = ((f == 0) || (f == 4)) ? *struc_1 : *struc_2;
			gp.add_training_structure(s);
			if (f == 0)
				gp.add_all_environments(s, false);
			else
				gp.add_specific_environments(s, per_kernel(frame_atoms[f]), false);
		}

		EXPECT_EQ(gp.m_ref_frame_ids, expected[v]) << "c = 0 on variant " << v;
		expect_frames_consistent(gp, "variant " + std::to_string(v));
	}
}


TEST_F(SparseGPTest, FrameCapAfterEnvCURPrune) {

	ASSERT_GE(struc_1->m_noa, 5) << "Needs at least 5 atoms";

	const std::vector<std::vector<int> > frame_atoms = { {}, {0, 1, 2}, {3}, {1, 2, 3}, {0} };

	for (int method : {XFLARE_FRAME_CAP_SCALED_LOCAL, XFLARE_FRAME_CAP_FEWEST_ENVS}) {

		const std::string what = (method == XFLARE_FRAME_CAP_SCALED_LOCAL) ? "scaled_local" : "fewest_envs";

		// A pass as soon as there are 3 frames, so from frame 2 on every step has one
		CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
		gp.m_frame_cap = 2;
		gp.m_frame_buffer = 1;
		gp.m_frame_cap_method = method;

		// A CUR pass at every frame, with a flat cap of 3 envs per type, so env CUR prunes before the frame cap
		gp.m_CUR_buffer_threshold.assign(kernels.size(), 1);
		gp.m_avg_env_per_type.assign(kernels.size(), 0);
		gp.m_min_env_per_type.assign(kernels.size(), 3);

		for (int f = 0; f < 5; f++) {
			const CXF_Structure& s = ((f == 0) || (f == 4)) ? *struc_1 : *struc_2;
			gp.add_training_structure(s);
			if (f == 0)
				gp.add_all_environments(s, true);
			else
				gp.add_specific_environments(s, per_kernel(frame_atoms[f]), true);

			// Frame 0 has more than 3 atoms of a type, so env CUR prunes that type to 3 at once
			if (f == 0)
				for (size_t k = 0; k < kernels.size(); k++) {
					const std::vector<int> & n = gp.m_sparse_descriptors[k].m_n_clusters_by_type;
					ASSERT_EQ(n[argmax_type(n)], 3) << what << ", kernel " << k << ": env CUR did not prune";
				}

			EXPECT_LE(gp.m_n_strucs, 2) << what << ", after frame " << f;
		}

		// Frame 0 holds the only env of atom 4's type, the others go one per step
		EXPECT_EQ(gp.m_ref_frame_ids, std::vector<int>({0, 4})) << what;
		expect_frames_consistent(gp, what);

		// Neither env CUR nor the frame cap empties a type
		for (size_t k = 0; k < kernels.size(); k++) {
			const std::vector<int> & n = gp.m_sparse_descriptors[k].m_n_clusters_by_type;
			for (size_t t = 0; t < n.size(); t++) {
				if (first_atom_of_type(*struc_1, (int)t) >= 0) {
					EXPECT_GT(n[t], 0) << what << ", kernel " << k << ", type " << t;
				}
			}
		}
	}
}


TEST_F(SparseGPTest, FrameCapRemovesEmptyFrameFirst) {

	for (int method : {XFLARE_FRAME_CAP_SCALED_LOCAL, XFLARE_FRAME_CAP_FEWEST_ENVS}) {

		CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
		gp.m_frame_cap = 3;
		gp.m_frame_buffer = 1;
		gp.m_frame_cap_method = method;

		gp.add_training_structure(*struc_1);
		gp.add_all_environments(*struc_1, false);
		gp.add_training_structure(*struc_2);
		gp.add_specific_environments(*struc_2, per_kernel({0, 1}), false);
		gp.add_training_structure(*struc_2);
		gp.add_specific_environments(*struc_2, per_kernel({}), false); // No envs
		gp.add_training_structure(*struc_2);
		gp.add_specific_environments(*struc_2, per_kernel({2}), false);

		// Without a CUR pass the empty frame 2 stays until the cap. Frame 0 holds the only env of atom 4's type,
		// and of frames 1 and 2 the empty one costs nothing, so it goes although frame 1 is older
		EXPECT_EQ(gp.m_ref_frame_ids, std::vector<int>({0, 1, 3})) << "method " << method;
		EXPECT_EQ(gp.m_removed_frames, std::vector<int>({2})) << "method " << method;
		expect_frames_consistent(gp, "method " + std::to_string(method));
	}
}


TEST_F(SparseGPTest, FrameCapKeepsLastEnvOfType) {

	ASSERT_GE(struc_1->m_noa, 5) << "Needs at least 5 atoms";
	ASSERT_EQ(first_atom_of_type(*struc_1, struc_1->m_species[4]), 4) << "Atom 4 must be the only one of its type in frames 0 and 2";
	ASSERT_NE(struc_1->m_species[1], struc_1->m_species[0]) << "Atom 0 must be the only one of its type in frames 0 and 2";
	ASSERT_EQ(struc_1->m_species[2], struc_1->m_species[1]) << "Atoms 1-3 must have the same type";
	ASSERT_EQ(struc_1->m_species[3], struc_1->m_species[1]) << "Atoms 1-3 must have the same type";

	for (int method : {XFLARE_FRAME_CAP_SCALED_LOCAL, XFLARE_FRAME_CAP_FEWEST_ENVS}) {
		for (int frame_2_has_atom_0 = 0; frame_2_has_atom_0 <= 1; frame_2_has_atom_0++) {

			const std::string what = "method " + std::to_string(method) + ", atom 0 in frame 2: " + std::to_string(frame_2_has_atom_0);

			CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
			gp.m_frame_cap = 2;
			gp.m_frame_buffer = 1;
			gp.m_frame_cap_method = method;

			// Atom 4 scores 0, so frame 1 would be the first to go with scaled_local too
			std::vector<double> scale(struc_1->m_noa, 1.0);
			scale[4] = 0.0;
			gp.m_frame_cap_scale.assign(kernels.size(), scale);

			// Frame 1 has the fewest envs, but the only ones of atom 4's type; frame 0 the only ones of atom 0's type,
			// unless the newest frame 2 has atom 0 too
			gp.add_training_structure(*struc_1);
			gp.add_specific_environments(*struc_1, per_kernel({0, 1, 2, 3}), false);
			gp.add_training_structure(*struc_1);
			gp.add_specific_environments(*struc_1, per_kernel({4}), false);
			gp.add_training_structure(*struc_1);
			gp.add_specific_environments(*struc_1, frame_2_has_atom_0 ? per_kernel({0, 1, 2}) : per_kernel({1, 2, 3}), false);

			if (frame_2_has_atom_0) {
				// Frame 0 goes instead of frame 1
				EXPECT_EQ(gp.m_ref_frame_ids, std::vector<int>({1, 2})) << what;
				EXPECT_EQ(gp.m_removed_frames, std::vector<int>({0})) << what;
			} else {
				// Both hold the last env of a type: the cap is missed and nothing goes
				EXPECT_EQ(gp.m_n_strucs, 3) << what;
				EXPECT_TRUE(gp.m_removed_frames.empty()) << what;
			}
			expect_frames_consistent(gp, what);
		}
	}
}


TEST_F(SparseGPTest, FrameCapSubtractsFromCURBuffer) {

	ASSERT_GE((int)kernels.size(), 2) << "Needs at least two kernels";

	CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
	gp.m_frame_cap = 2;
	gp.m_frame_buffer = 1;
	gp.m_frame_cap_method = XFLARE_FRAME_CAP_FEWEST_ENVS;

	gp.add_training_structure(*struc_1);
	gp.add_all_environments(*struc_1, false);
	gp.add_training_structure(*struc_2);
	gp.add_specific_environments(*struc_2, per_kernel({0, 1, 2}), false);

	// Kernel 0 subtracts from 5 per type, kernel 1 from 0, where the subtraction stops at 0
	std::vector<std::vector<int> > before(kernels.size()), n_before(kernels.size());
	for (size_t k = 0; k < kernels.size(); k++) {
		gp.m_CUR_buffer[k].assign(gp.m_CUR_buffer[k].size(), (k == 0) ? 5 : 0);
		before[k] = gp.m_CUR_buffer[k];
		n_before[k] = gp.m_sparse_descriptors[k].m_n_clusters_by_type;
	}

	// The newest frame triggers a pass, which removes frame 1
	gp.add_training_structure(*struc_2);
	gp.add_specific_environments(*struc_2, per_kernel({3}), false);
	ASSERT_EQ(gp.m_removed_frames, std::vector<int>({1}));

	bool clamped = false;
	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int>& n_after = gp.m_sparse_descriptors[k].m_n_clusters_by_type;
		std::vector<int> added(n_after.size(), 0);
		for (int atom : gp.m_sparse_indices[k].back())
			added[gp.m_training_structures.back()->m_species[atom]]++;
		for (size_t t = 0; t < n_after.size(); t++) {
			const int removed = n_before[k][t] + added[t] - n_after[t];
			const int expected = std::max(0, before[k][t] + added[t] - removed);
			if (before[k][t] + added[t] - removed < 0)
				clamped = true;
			EXPECT_EQ(gp.m_CUR_buffer[k][t], expected) << "kernel " << k << ", type " << t;
		}
	}
	EXPECT_TRUE(clamped) << "No type exercised the stop at 0";
}


TEST_F(SparseGPTest, FrameCapMergesRemovedFramesWithEmptyFrameDrop) {

	CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
	gp.m_frame_cap_method = XFLARE_FRAME_CAP_FEWEST_ENVS;
	gp.m_CUR_buffer_threshold.assign(kernels.size(), 1);
	gp.m_avg_env_per_type.assign(kernels.size(), 0);
	gp.m_min_env_per_type.assign(kernels.size(), 1000);

	// No cap yet: frame 0 all envs, frame 1 none, frames 2 and 3 a few
	gp.add_training_structure(*struc_1);
	gp.add_all_environments(*struc_1, false);
	gp.add_training_structure(*struc_2);
	gp.add_specific_environments(*struc_2, per_kernel({}), false);
	gp.add_training_structure(*struc_2);
	gp.add_specific_environments(*struc_2, per_kernel({0, 1}), false);
	gp.add_training_structure(*struc_2);
	gp.add_specific_environments(*struc_2, per_kernel({0, 1, 2}), false);
	ASSERT_EQ(gp.m_n_strucs, 4);

	// A cap far below the frame count, as after a restart with a lower frame_cap
	gp.m_frame_cap = 2;
	gp.m_frame_buffer = 1;
	gp.add_training_structure(*struc_1);
	gp.add_specific_environments(*struc_1, per_kernel({2}), true);

	// The CUR pass drops the empty frame 1, then the cap frames 2 and 3: all numbered before both removals
	EXPECT_EQ(gp.m_removed_frames, std::vector<int>({1, 2, 3}));
	EXPECT_EQ(gp.m_ref_frame_ids, std::vector<int>({0, 4}));
	expect_frames_consistent(gp, "merged removal");
}


// ------------------------------------------------------------
// Remove Reference Structures (After Frame Drop)
// ------------------------------------------------------------
// After dropping a frame the matrix sizes must stay mutually consistent, and the
// model must still train (QR) and predict with non-negative variances.
TEST_F(SparseGPTest, RemoveReferenceStrucsAfterPrune) {

	std::vector<int> no_atoms;

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false); // frame 0 (unused)
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->add_all_environments(*struc_2, false);                // frame 1

	sparse_gp->remove_reference_strucs({0});

	// Sizes consistent for the solver
	ASSERT_EQ(stacked_Kuf(*sparse_gp).GetCols(), sparse_gp->m_n_labels);
	ASSERT_EQ(sparse_gp->m_y.GetDim(), sparse_gp->m_n_labels);
	ASSERT_EQ(stacked_Kuf(*sparse_gp).GetRows(), sparse_gp->m_n_sparse);

	// The pruned model still trains and predicts with valid variances
	sparse_gp->update_matrices_QR();
	sparse_gp->predict_SOR(*struc_2);
	for (int i = 0; i < struc_2->m_variance_efs.GetDim(); i++)
		EXPECT_GE(struc_2->m_variance_efs(i), 0.0) << "Negative variance after frame prune at index " << i;
}


// ------------------------------------------------------------
// Kept Kernel in add_training_structure()
// ------------------------------------------------------------
// Adding a frame with the kernel kept from its prediction must give the same
// model, bitwise, as computing that kernel in add_training_structure().
// The fast branch computes it with its own code, so there only to round-off.
TEST_F(SparseGPTest, KeptKernelMatAddTrainingStructure) {

	CXF_SparseGP sparse_gp_2(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
	// The kept kernel is used only by the original training code
	sparse_gp_2.m_bBranchTrainFast = false;

	for (CXF_SparseGP* gp : {sparse_gp, &sparse_gp_2}) {
		gp->add_training_structure(*struc_1);
		gp->add_all_environments(*struc_1, false); // No CUR
	}

	// GP 1 computes the kernel of struc_2 itself, GP 2 uses the kept one
	sparse_gp->add_training_structure(*struc_2);
	sparse_gp->update_matrices_QR();

	sparse_gp_2.keep_kernel_mat(*struc_2);
	ASSERT_TRUE(sparse_gp_2.has_kernel_mat(*struc_2));
	sparse_gp_2.add_training_structure(*struc_2);
	sparse_gp_2.free_kernel_mat(*struc_2);
	sparse_gp_2.update_matrices_QR();

	const CPKLAMatrixD Kuf_1 = stacked_Kuf(*sparse_gp);
	const CPKLAMatrixD Kuf_2 = stacked_Kuf(sparse_gp_2);
	ASSERT_EQ(Kuf_1.GetRows(), Kuf_2.GetRows());
	ASSERT_EQ(Kuf_1.GetCols(), Kuf_2.GetCols());
	#ifdef PK_NDP_FAST_BRANCH
		double scale = 0.0;
		for (int i = 0; i < Kuf_2.GetRows(); i++)
			for (int j = 0; j < Kuf_2.GetCols(); j++)
				scale = std::max(scale, std::abs(Kuf_2(i, j)));
	#endif
	for (int i = 0; i < Kuf_1.GetRows(); i++)
		for (int j = 0; j < Kuf_1.GetCols(); j++)
			#ifdef PK_NDP_FAST_BRANCH
				EXPECT_NEAR(Kuf_1(i, j), Kuf_2(i, j), fast_branch_tolerance * scale) << "Kuf differs at (" << i << "," << j << ")";
			#else
				EXPECT_EQ(Kuf_1(i, j), Kuf_2(i, j)) << "Kuf differs at (" << i << "," << j << ")";
			#endif

	ASSERT_EQ(sparse_gp->m_alpha.GetDim(), sparse_gp_2.m_alpha.GetDim());
	#ifdef PK_NDP_FAST_BRANCH
		double scale_alpha = 0.0;
		for (int i = 0; i < sparse_gp_2.m_alpha.GetDim(); i++)
			scale_alpha = std::max(scale_alpha, std::abs(sparse_gp_2.m_alpha(i)));
	#endif
	for (int i = 0; i < sparse_gp->m_alpha.GetDim(); i++)
		#ifdef PK_NDP_FAST_BRANCH
			EXPECT_NEAR(sparse_gp->m_alpha(i), sparse_gp_2.m_alpha(i), fast_branch_tolerance * scale_alpha) << "alpha differs at " << i;
		#else
			EXPECT_EQ(sparse_gp->m_alpha(i), sparse_gp_2.m_alpha(i)) << "alpha differs at " << i;
		#endif
}


// ------------------------------------------------------------
// Kept Kernel in the Predictions
// ------------------------------------------------------------
// The mean, SOR and DTC must not change, bitwise, when they use the kept kernel.
// The fast branch predicts the mean without the kernel, and reproduces it only to round-off.
TEST_F(SparseGPTest, KeptKernelMatPredictions) {

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Without a kept kernel
	sparse_gp->predict_mean(*struc_2);
	const CPKLAVectorD mean = struc_2->m_mean_efs;
	sparse_gp->predict_SOR(*struc_2);
	const CPKLAVectorD sor = struc_2->m_variance_efs;
	sparse_gp->predict_DTC(*struc_2);
	const CPKLAVectorD dtc = struc_2->m_variance_efs;

	sparse_gp->keep_kernel_mat(*struc_2);
	ASSERT_TRUE(sparse_gp->has_kernel_mat(*struc_2));

	sparse_gp->predict_mean(*struc_2);
	ASSERT_EQ(struc_2->m_mean_efs.GetDim(), mean.GetDim());
	#ifdef PK_NDP_FAST_BRANCH
		double scale = 0.0;
		for (int i = 0; i < mean.GetDim(); i++)
			scale = std::max(scale, std::abs(mean(i)));
	#endif
	for (int i = 0; i < mean.GetDim(); i++)
		#ifdef PK_NDP_FAST_BRANCH
			EXPECT_NEAR(struc_2->m_mean_efs(i), mean(i), fast_branch_tolerance * scale) << "Mean differs at " << i;
		#else
			EXPECT_EQ(struc_2->m_mean_efs(i), mean(i)) << "Mean differs at " << i;
		#endif

	sparse_gp->predict_SOR(*struc_2);
	ASSERT_EQ(struc_2->m_variance_efs.GetDim(), sor.GetDim());
	for (int i = 0; i < sor.GetDim(); i++)
		EXPECT_EQ(struc_2->m_variance_efs(i), sor(i)) << "SOR differs at " << i;

	sparse_gp->predict_DTC(*struc_2);
	ASSERT_EQ(struc_2->m_variance_efs.GetDim(), dtc.GetDim());
	for (int i = 0; i < dtc.GetDim(); i++)
		EXPECT_EQ(struc_2->m_variance_efs(i), dtc(i)) << "DTC differs at " << i;

	sparse_gp->free_kernel_mat(*struc_2);
	EXPECT_FALSE(sparse_gp->has_kernel_mat(*struc_2));
}


// ------------------------------------------------------------
// Stale Kept Kernel
// ------------------------------------------------------------
// A kept kernel is not used once the sparse set or the hyperparameters changed;
// the prediction then equals one without a kept kernel (to round-off in the fast branch).
TEST_F(SparseGPTest, KeptKernelMatStale) {

	std::vector<int> one_atom = {0};

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// New sparse environments
	sparse_gp->keep_kernel_mat(*struc_2);
	sparse_gp->add_specific_environments(*struc_2, per_kernel(one_atom), false);
	EXPECT_FALSE(sparse_gp->has_kernel_mat(*struc_2)) << "after new sparse environments";

	// New hyperparameters (the signal amplitude of kernel 1)
	sparse_gp->keep_kernel_mat(*struc_2);
	ASSERT_TRUE(sparse_gp->has_kernel_mat(*struc_2));
	std::vector<double> hyps = sparse_gp->m_hyperparameters;
	hyps[0] *= 1.5;
	sparse_gp->set_hyperparameters(hyps);
	sparse_gp->update_matrices_QR();
	EXPECT_FALSE(sparse_gp->has_kernel_mat(*struc_2)) << "after new hyperparameters";

	sparse_gp->predict_mean(*struc_2);
	const CPKLAVectorD mean_stale = struc_2->m_mean_efs;

	sparse_gp->free_kernel_mat(*struc_2);
	sparse_gp->predict_mean(*struc_2);
	ASSERT_EQ(struc_2->m_mean_efs.GetDim(), mean_stale.GetDim());
	#ifdef PK_NDP_FAST_BRANCH
		double scale = 0.0;
		for (int i = 0; i < mean_stale.GetDim(); i++)
			scale = std::max(scale, std::abs(mean_stale(i)));
	#endif
	for (int i = 0; i < mean_stale.GetDim(); i++)
		#ifdef PK_NDP_FAST_BRANCH
			EXPECT_NEAR(struc_2->m_mean_efs(i), mean_stale(i), fast_branch_tolerance * scale) << "Mean differs at " << i;
		#else
			EXPECT_EQ(struc_2->m_mean_efs(i), mean_stale(i)) << "Mean differs at " << i;
		#endif
}


// ------------------------------------------------------------
// Fewer Threads Than Requested
// ------------------------------------------------------------
// OpenMP can start fewer threads than a parallel region asks for (nested regions, OMP_THREAD_LIMIT, OMP_DYNAMIC).
// Descriptors, mean and local uncertainties must then match a run with all threads, to round-off.
TEST_F(SparseGPTest, FewerThreadsThanRequested) {

#ifdef _OPENMP

	if (omp_get_max_threads() < 2)
		GTEST_SKIP() << "Needs at least 2 OpenMP threads";

	// The summation order differs with the number of threads
	constexpr double tolerance = 1.0e-12;

	sparse_gp->add_training_structure(*struc_1);
	sparse_gp->add_all_environments(*struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Inside an active outer region with nesting off, every inner region gets one thread,
	// while omp_get_max_threads() still asks for more
	const int saved_levels = omp_get_max_active_levels();
	omp_set_max_active_levels(1);
	int outer_threads = 0;

	// B2 descriptor with all threads, then right away with one thread per region, so that freed
	// per-thread buffers likely come back filled. compute_struc() directly, because the structure
	// recomputes the norms from the stored values below 64 bits.
	const CXF_DescriptorValues desc_all = descriptor->compute_struc(*struc_2);
	std::unique_ptr<CXF_DescriptorValues> desc_one;
	#pragma omp parallel num_threads(2)
	{
		if (omp_get_thread_num() == 0) {
			outer_threads = omp_get_num_threads();
			desc_one = std::make_unique<CXF_DescriptorValues>(descriptor->compute_struc(*struc_2));
		}
	}

	// Mean and local uncertainties with all threads, which leaves values in the buffers of every thread,
	// then with one thread per region
	sparse_gp->predict_local_uncertainties(*struc_2);
	sparse_gp->predict_mean(*struc_2);
	const CPKLAVectorD mean = struc_2->m_mean_efs;
	const std::vector<CPKLAVectorD> unc = struc_2->m_local_uncertainties;
	#pragma omp parallel num_threads(2)
	{
		if (omp_get_thread_num() == 0) {
			sparse_gp->predict_local_uncertainties(*struc_2);
			sparse_gp->predict_mean(*struc_2);
		}
	}
	omp_set_max_active_levels(saved_levels);

	if (outer_threads < 2)
		GTEST_SKIP() << "The outer region got only one thread";

	// B2 norms
	ASSERT_EQ(desc_one->m_descriptor_norms.size(), desc_all.m_descriptor_norms.size());
	for (size_t s = 0; s < desc_all.m_descriptor_norms.size(); s++) {
		const CPKLAVectorD& norms_all = desc_all.m_descriptor_norms[s];
		const CPKLAVectorD& norms_one = desc_one->m_descriptor_norms[s];
		ASSERT_EQ(norms_one.GetDim(), norms_all.GetDim());
		for (int i = 0; i < norms_all.GetDim(); i++)
			EXPECT_NEAR(norms_one(i), norms_all(i), tolerance * std::abs(norms_all(i)))
				<< "B2 norm of species " << s << " differs at " << i;
	}

	// Mean
	ASSERT_EQ(struc_2->m_mean_efs.GetDim(), mean.GetDim());
	double scale = 0.0;
	for (int i = 0; i < mean.GetDim(); i++)
		scale = std::max(scale, std::abs(mean(i)));
	for (int i = 0; i < mean.GetDim(); i++)
		EXPECT_NEAR(struc_2->m_mean_efs(i), mean(i), tolerance * scale) << "Mean differs at " << i;

	// Local uncertainties
	ASSERT_EQ(struc_2->m_local_uncertainties.size(), unc.size());
	for (size_t k = 0; k < unc.size(); k++) {
		const CPKLAVectorD& unc_one = struc_2->m_local_uncertainties[k];
		ASSERT_EQ(unc_one.GetDim(), unc[k].GetDim());
		double scale_unc = 0.0;
		for (int i = 0; i < unc[k].GetDim(); i++)
			scale_unc = std::max(scale_unc, std::abs(unc[k](i)));
		for (int i = 0; i < unc[k].GetDim(); i++)
			EXPECT_NEAR(unc_one(i), unc[k](i), tolerance * scale_unc) << "Local uncertainty of kernel " << k << " differs at " << i;
	}

#else

	GTEST_SKIP() << "OpenMP builds only";

#endif
}



#ifdef PK_XFLARE_STRESS

// ------------------------------------------------------------
// Stress
// ------------------------------------------------------------
// The kernels' stress rows are -(1/V) dE/d(strain) in the order xx, xy, xz, yy, yz, zz.
// The fast branch computes them with its own code.
class SparseGPStressTest : public SparseGPTest {
protected:

	// The strain (m, n) applied to the cell and the positions of base, without labels
	CXF_Structure strained(const CXF_Structure& base, const std::vector<CXF_Descriptor*>& calcs, int m, int n, double delta) {
		std::vector<CPKVector3> positions = base.m_positions;
		CPKMatrix3 new_cell = base.m_cell;
		// Cell vectors are the columns, so the strain acts on component m of each one
		for (int k = 0; k < 3; k++)
			new_cell(m, k) += base.m_cell(n, k) * delta;
		for (int k = 0; k < base.m_noa; k++)
			positions[k][m] += base.m_positions[k][n] * delta;
		return CXF_Structure(m_IN, new_cell, base.m_species, positions, base.m_cutoff, calcs);
	}

	// The frame of src described by calcs, with its labels
	CXF_Structure copy_frame(const CXF_Structure& src, const std::vector<CXF_Descriptor*>& calcs) {
		CXF_Structure s(m_IN, src.m_cell, src.m_species, src.m_positions, src.m_cutoff, calcs);
		copy_labels(s, src);
		return s;
	}

	void copy_labels(CXF_Structure& dst, const CXF_Structure& src) {
		dst.m_energy   = src.m_energy;
		dst.m_forces   = src.m_forces;
		dst.m_stresses = src.m_stresses;
	}

	// struc_2 shifted once more, a frame that is not trained on
	CXF_Structure test_frame(const std::vector<CXF_Descriptor*>& calcs) {
		std::vector<CPKVector3> positions = struc_2->m_positions;
		for (int k = 0; k < (int)positions.size(); k++)
			positions[k][k % 3] += 0.11 * ((k % 2) ? 1.0 : -1.0);
		return CXF_Structure(m_IN, cell, species, positions, cutoff, calcs);
	}

	void train(CXF_SparseGP& gp, CXF_Structure& s1, CXF_Structure& s2) {
		gp.add_training_structure(s1);
		gp.add_all_environments(s1, false); // No CUR
		gp.add_training_structure(s2);
		gp.add_all_environments(s2, false); // update_Kuf() fills the new rows of the first frame
		gp.update_matrices_QR();
	}

	// The predicted stress is the strain derivative of the predicted energy
	void check_stress_fd(CXF_SparseGP& gp, const std::vector<CXF_Descriptor*>& calcs, CXF_Structure& s3) {
		const int sb = 1 + 3 * s3.m_noa; // First stress row
		const double delta = 1e-5;

		gp.predict_mean(s3);
		const CPKLAVectorD mean = s3.m_mean_efs;

		int idx = 0;
		for (int i = 0; i < 3; i++) {
			for (int j = i; j < 3; j++) {
				CXF_Structure frwd = strained(s3, calcs, i, j,  delta);
				CXF_Structure bkwd = strained(s3, calcs, i, j, -delta);
				gp.predict_mean(frwd);
				gp.predict_mean(bkwd);
				const double num_val = -(frwd.m_mean_efs(0) - bkwd.m_mean_efs(0)) / (2.0 * delta) / s3.m_volume;
				EXPECT_NEAR(mean(sb + idx), num_val, 1e-7 + 1e-6 * std::abs(num_val)) << "Strain component " << idx;
				idx++;
			}
		}
	}

#ifdef PK_NDP_FAST_BRANCH

	// a and b agree to round-off in the given columns, relative to the largest entry of b there
	void expect_same_cols(const CPKLAMatrixD& a, const CPKLAMatrixD& b, const std::vector<int>& cols, const std::string& what) {
		ASSERT_EQ(a.GetRows(), b.GetRows()) << what;
		double scale = 0.0;
		for (int i = 0; i < b.GetRows(); i++)
			for (int c : cols)
				scale = std::max(scale, std::abs(b(i, c)));
		EXPECT_GT(scale, 0.0) << what << ": the stress columns are zero";
		for (int i = 0; i < b.GetRows(); i++)
			for (int c : cols)
				EXPECT_NEAR(a(i, c), b(i, c), fast_branch_tolerance * scale) << what << " differs at (" << i << "," << c << ")";
	}

	// Stress rows of the kernel, stress columns of Kuf and the predicted stress: fast branch vs original code
	void check_fast_stress(const std::vector<CXF_Descriptor*>& calcs, CXF_Structure& s1, CXF_Structure& s2, CXF_Structure& s3) {

		CXF_SparseGP gp_fast(m_IN, kernels, calcs, sigma_e, sigma_f, sigma_s);
		CXF_SparseGP gp_orig(m_IN, kernels, calcs, sigma_e, sigma_f, sigma_s);
		gp_orig.m_bBranchTrainFast    = false;
		gp_orig.m_bBranchPredMeanFast = false;

		train(gp_fast, s1, s2);
		train(gp_orig, s1, s2);

		ASSERT_TRUE(CXF_FastPredContext::is_supported(gp_fast));

		const int sb = 1 + 3 * s3.m_noa; // First stress row
		std::vector<int> stress_rows;
		for (int c = 0; c < 6; c++)
			stress_rows.push_back(sb + c);

		// Kernel of a frame not trained on (columns of envs_struc are the rows of the frame)
		for (int k = 0; k < gp_fast.m_n_kernels; k++) {
			const CPKLAMatrixD K_orig = gp_fast.m_kernels[k]->envs_struc(gp_fast.m_sparse_descriptors[k], s3.m_descriptors[k],
				gp_fast.m_kernels[k]->m_kernel_hyperparameters);
			const CPKLAMatrixD K_fast = gp_fast.m_fast_pred.envs_struc_cached(gp_fast, k, s3.m_descriptors[k], false);
			expect_same_cols(K_fast, K_orig, stress_rows, "envs_struc of kernel " + std::to_string(k));
		}

		// The stress labels are the last 6 columns of each frame
		std::vector<int> stress_cols;
		for (int j = 0; j < 2; j++)
			for (int c = 0; c < 6; c++)
				stress_cols.push_back(gp_fast.m_label_count[j + 1] - 6 + c);
		ASSERT_EQ(gp_fast.m_n_stress_labels, 12);
		expect_same_cols(stacked_Kuf(gp_fast), stacked_Kuf(gp_orig), stress_cols, "Kuf");

		gp_fast.predict_mean(s3);
		const CPKLAVectorD mean_fast = s3.m_mean_efs;
		gp_fast.m_bBranchPredMeanFast = false;
		gp_fast.predict_mean(s3);
		double scale = 0.0;
		for (int c = 0; c < 6; c++)
			scale = std::max(scale, std::abs(s3.m_mean_efs(sb + c)));
		EXPECT_GT(scale, 0.0);
		for (int c = 0; c < 6; c++)
			EXPECT_NEAR(mean_fast(sb + c), s3.m_mean_efs(sb + c), fast_branch_tolerance * scale) << "Predicted stress differs at " << c;
	}

#endif
};


TEST_F(SparseGPStressTest, FastMatchesOriginalB2B1) {
#ifdef PK_NDP_FAST_BRANCH
	std::vector<CXF_Descriptor*> calcs = {descriptor, descriptor_2};
	CXF_Structure s3 = test_frame(calcs);
	check_fast_stress(calcs, *struc_1, *struc_2, s3);
#else
	GTEST_SKIP() << "Fast branch builds only";
#endif
}


TEST_F(SparseGPStressTest, FastMatchesOriginalB2B3) {
#ifdef PK_NDP_FAST_BRANCH
	CXF_B3 descriptor_3(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, {nos, 4, 2});
	std::vector<CXF_Descriptor*> calcs = {descriptor, &descriptor_3};
	CXF_Structure s1 = copy_frame(*struc_1, calcs);
	CXF_Structure s2 = copy_frame(*struc_2, calcs);
	CXF_Structure s3 = test_frame(calcs);
	check_fast_stress(calcs, s1, s2, s3);
#else
	GTEST_SKIP() << "Fast branch builds only";
#endif
}


// Hosts can send a different cell in each step
TEST_F(SparseGPStressTest, FastMatchesOriginalDifferentCells) {
#ifdef PK_NDP_FAST_BRANCH
	std::vector<CXF_Descriptor*> calcs = {descriptor, descriptor_2};
	CXF_Structure s2 = strained(strained(*struc_2, calcs, 0, 0, 0.04), calcs, 0, 1, 0.03);
	copy_labels(s2, *struc_2);
	CXF_Structure s3 = strained(test_frame(calcs), calcs, 1, 1, -0.02);
	check_fast_stress(calcs, *struc_1, s2, s3);
#else
	GTEST_SKIP() << "Fast branch builds only";
#endif
}


TEST_F(SparseGPStressTest, StrainFiniteDifferenceB2B1) {
#ifdef SKIP_FD_TESTS
	GTEST_SKIP() << "Finite differences need full-precision storage";
#endif
	std::vector<CXF_Descriptor*> calcs = {descriptor, descriptor_2};
	// Trained on two different cells
	CXF_Structure s2 = strained(*struc_2, calcs, 0, 1, 0.03);
	copy_labels(s2, *struc_2);
	train(*sparse_gp, *struc_1, s2);
	CXF_Structure s3 = test_frame(calcs);
#ifdef PK_NDP_FAST_BRANCH
	for (bool fast : {false, true}) {
		sparse_gp->m_bBranchPredMeanFast = fast;
		check_stress_fd(*sparse_gp, calcs, s3);
	}
#else
	check_stress_fd(*sparse_gp, calcs, s3);
#endif
}


TEST_F(SparseGPStressTest, StrainFiniteDifferenceB2B3) {
#ifdef SKIP_FD_TESTS
	GTEST_SKIP() << "Finite differences need full-precision storage";
#endif
	CXF_B3 descriptor_3(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, {nos, 4, 2});
	std::vector<CXF_Descriptor*> calcs = {descriptor, &descriptor_3};
	CXF_Structure s1 = copy_frame(*struc_1, calcs);
	CXF_Structure s2 = copy_frame(*struc_2, calcs);
	CXF_Structure s3 = test_frame(calcs);
	CXF_SparseGP gp(m_IN, kernels, calcs, sigma_e, sigma_f, sigma_s);
	train(gp, s1, s2);
#ifdef PK_NDP_FAST_BRANCH
	for (bool fast : {false, true}) {
		gp.m_bBranchPredMeanFast = fast;
		check_stress_fd(gp, calcs, s3);
	}
#else
	check_stress_fd(gp, calcs, s3);
#endif
}


// Non-periodic frames (volume 0) get zero stress rows, not NaN
TEST_F(SparseGPStressTest, NonPeriodicZeroStress) {
	std::vector<CXF_Descriptor*> calcs = {descriptor, descriptor_2};
	CXF_Structure s1(m_IN, species, struc_1->m_positions, cutoff, calcs);
	CXF_Structure s2(m_IN, species, struc_2->m_positions, cutoff, calcs);
	s1.m_energy = struc_1->m_energy;
	s1.m_forces = struc_1->m_forces;
	s2.m_energy = struc_2->m_energy;
	s2.m_forces = struc_2->m_forces;
	CXF_SparseGP gp(m_IN, kernels, calcs, sigma_e, sigma_f, sigma_s);
	train(gp, s1, s2);

	auto expect_zero_stress = [&]() {
		gp.predict_mean(s2);
		const int sb = 1 + 3 * s2.m_noa; // First stress row
		for (int c = 0; c < 6; c++)
			EXPECT_EQ(s2.m_mean_efs(sb + c), 0.0) << "Stress component " << c;
	};

#ifdef PK_NDP_FAST_BRANCH
	for (bool fast : {false, true}) {
		gp.m_bBranchPredMeanFast = fast;
		expect_zero_stress();
	}
#else
	expect_zero_stress();
#endif
}

#endif // PK_XFLARE_STRESS

