#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../flare/descriptors/b1.h"
#include "../../flare/descriptors/b3.h"
#include "../../flare/kernels/normalized_dot_product.h"
#include "../../flare/kernels/norm_dot_icm.h"
#include "../../flare/sparse_gp.h"



class SparseGPTest : public KernelTest {
protected:
	double sigma_e, sigma_f, sigma_s;
	CPKMatrixD icm_coeffs;

	B1* descriptor_2 = nullptr;

	NormalizedDotProduct* kernel_1 = nullptr;
	NormalizedDotProduct* kernel_2 = nullptr;

	// NormalizedDotProduct_ICM* kernel_1 = nullptr;
	// NormalizedDotProduct_ICM* kernel_2 = nullptr;

	std::vector<Kernel*> kernels;

	SparseGP* sparse_gp = nullptr;

	void SetUp() override {
		// Run KernelTest SetUP (Structure -> Descriptor (B2))
		KernelTest::SetUp();

		// Initialize a second descriptor (B1)
		int N = 12;
		std::vector<int> settings = {nos, N};
		descriptor_2 = new B1(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, settings);

		// Initialize a second descriptor (B3)
		// int N    = 4;
		// int lmax = 3;
		// std::vector<int> settings = {nos, N, lmax};
		// descriptor_2 = new B3(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, settings);

		// Re-initialize structures with two descriptors
		// Structure constructor will automatically compute both descriptors!
		std::vector<Descriptor*> calcs_2 = {descriptor, descriptor_2};
		// Positions from the KernelTest Setup
		struc_1 = Structure(cell, species, struc_1.positions, cutoff, calcs_2);
		struc_2 = Structure(cell, species, struc_2.positions, cutoff, calcs_2);

		// Setup an ICM coefficients matrix for NDP_ICM kernel
		int n_types = descriptor->compute_struc(struc_1).n_types;
		icm_coeffs = CPKMatrixD::Identity(n_types, n_types);
		// Set the cross-species coefficients
		for (int i = 0; i < n_types; i++)
			for (int j = 0; j < n_types; j++)
				if (i != j)
					icm_coeffs(i, j) += 0.01;

		// Initialize 2 Kernels (one for each descriptor)
		double sigma = 1.0, power = 2.0; // kernel hyps
		kernel_1 = new NormalizedDotProduct(sigma, power);
		kernel_2 = new NormalizedDotProduct(sigma, power);

		// For using kernels other than (Normalized)DotProduct, comment-out the `PrecomputedKnK` test!
		// kernel_1 = new NormalizedDotProduct_ICM(sigma, power, icm_coeffs);
		// kernel_2 = new NormalizedDotProduct_ICM(sigma, power, icm_coeffs);

		kernels = {kernel_1, kernel_2};

		// Baseline noise hyperparameters
		sigma_e = 0.5;
		sigma_f = 0.1;
		sigma_s = 0.3;

		// Initialize GP
		sparse_gp = new SparseGP(kernels, sigma_e, sigma_f, sigma_s);

		// Attach labels to the structures
		// - Initialize deterministic random number generator
		std::mt19937 rng(42);
		std::uniform_real_distribution<double> dist(-1.0, 1.0);

		// - Helper to generate random force and stress labels
		auto gen_rand_vec = [&rng, &dist](int size) {
			CPKVectorD vec = CPKVectorD::Constant(size, 0.0);
			for (int i = 0; i < size; ++i) {
				vec(i) = dist(rng);
			}
			return vec;
		};

		// - Labels for Structure 1 from StructureTest:SetUp()
		struc_1.energy   = energy;
		struc_1.forces   = forces;
		struc_1.stresses = stress;

		// - Labels for Structure 2 (randomly shift Structure 1 labels)
		struc_2.energy   = PK_VecAdd(energy, CPKVectorD::Constant(1, 15.0));
		struc_2.forces   = PK_VecAdd(forces, gen_rand_vec(struc_1.noa * 3));
		struc_2.stresses = PK_VecAdd(stress, gen_rand_vec(6));

		// - Random labels for Structure 1
		// struc_1.energy   = CPKVectorD::Constant(1, -150.0);
		// struc_1.forces   = gen_rand_vec(struc_1.noa * 3);
		// struc_1.stresses = PK_VecScale(2.0, gen_rand_vec(6));

		// - Random labels for Structure 2
		// struc_2.energy   = CPKVectorD::Constant(1, -145.0);
		// struc_2.forces   = gen_rand_vec(struc_2.noa * 3);
		// struc_2.stresses = PK_VecScale(2.0, gen_rand_vec(6));
	}

	void TearDown() override {
		delete sparse_gp;
		delete kernel_1;
		delete kernel_2;
		delete descriptor_2;
		KernelTest::TearDown();
	}

	// Helper Functions -------------------------------------------

	// Sparse envs per-atom-type for one kernel
	std::vector<int> counts(int k) const {
		return sparse_gp->sparse_descriptors[k].n_clusters_by_type;
	}

	// The most populated atom type (ties resolve to the lowest type index)
	static int argmax_type(const std::vector<int>& c) {
		int best = 0;
		for (size_t t = 1; t < c.size(); t++)
			if (c[t] > c[best])
				best = (int)t;
		return best;
	}

	// The least populated atom type that is actually present
	static int argmin_present_type(const std::vector<int>& c) {
		int best = -1;
		for (size_t t = 0; t < c.size(); t++)
			if ((c[t] > 0) && ((best < 0) || (c[t] < c[best])))
				best = (int)t;
		return best;
	}

	// Number of present atom types
	static int count_present_types(const std::vector<int>& c) {
		int n = 0;
		for (size_t t = 0; t < c.size(); t++)
			if (c[t] > 0)
				n++;
		return n;
	}

	// The index of the first atom of the given type, or -1 if the structure has none
	static int first_atom_of_type(const Structure& s, int type) {
		for (size_t i = 0; i < s.species.size(); i++)
			if (s.species[i] == type)
				return (int)i;
		return -1;
	}

	// The indices of all atoms of the given type
	static std::vector<int> atoms_of_type(const Structure& s, int type) {
		std::vector<int> atoms;
		for (size_t i = 0; i < s.species.size(); i++)
			if (s.species[i] == type)
				atoms.push_back((int)i);
		return atoms;
	}

	// Whether row `ia` of `a` and row `ib` of `b` hold identical entries
	static bool rows_equal(const CPKMatrixD& a, int ia, const CPKMatrixD& b, int ib) {
		if (a.GetCols() != b.GetCols())
			return false;
		for (int c = 0; c < a.GetCols(); c++)
			if (a(ia, c) != b(ib, c))
				return false;
		return true;
	}

	// Do the two matrices hold the same rows, ignoring order?
	static bool same_row_multiset(const CPKMatrixD& a, const CPKMatrixD& b) {
		if ((a.GetRows() != b.GetRows()) || (a.GetCols() != b.GetCols()))
			return false;
		std::vector<bool> taken(b.GetRows(), false);
		for (int ia = 0; ia < a.GetRows(); ia++) {
			int match = -1;
			for (int ib = 0; ib < b.GetRows(); ib++)
				if (!taken[ib] && rows_equal(a, ia, b, ib)) {
					match = ib;
					break;
				}
			if (match < 0)
				return false;
			taken[match] = true;
		}
		return true;
	}

	// How many rows of `a` are identical to row `ib` of `b`?
	static int count_rows_equal_to(const CPKMatrixD& a, const CPKMatrixD& b, int ib) {
		int count = 0;
		for (int ia = 0; ia < a.GetRows(); ia++)
			if (rows_equal(a, ia, b, ib))
				count++;
		return count;
	}

	// Does the matrix hold two identical rows?
	static bool has_duplicate_rows(const CPKMatrixD& a) {
		for (int i = 0; i < a.GetRows(); i++)
			for (int j = i + 1; j < a.GetRows(); j++)
				if (rows_equal(a, i, a, j))
					return true;
		return false;
	}
};


// ------------------------------------------------------------
// Addition Commutativity
// ------------------------------------------------------------
// The order in which we add the training structures (the columns of Kuf)
// and the sparse environments (the rows of Kuf, and rows/columns of Kuu)
// should not matter.
TEST_F(SparseGPTest, AddOrderCommutativity) {
	// Initialize a second identical GP
	SparseGP sparse_gp_2(kernels, sigma_e, sigma_f, sigma_s);

	// GP 1: Add Structure FIRST, then Environments
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// GP 2: Add Environments FIRST, then Structure
	sparse_gp_2.add_all_environments(struc_1, false); // No CUR
	sparse_gp_2.add_training_structure(struc_2);
	sparse_gp_2.update_matrices_QR();

	// std::string filename = "test_sgp_add_order.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Kuu_GP1, Kuu_GP2\n";

	// Check that Kuu matrices match
	ASSERT_EQ(sparse_gp->Kuu.GetRows(), sparse_gp_2.Kuu.GetRows());
	ASSERT_EQ(sparse_gp->Kuu.GetCols(), sparse_gp_2.Kuu.GetCols());
	for (int i = 0; i < sparse_gp->Kuu.GetRows(); i++) {
		for (int j = 0; j < sparse_gp->Kuu.GetCols(); j++) {
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu(i, j), sparse_gp_2.Kuu(i, j))
				<< "Kuu matrices do not match at (" << i << "," << j << ")";
			// out_file << sparse_gp->Kuu(i, j) << ", " << sparse_gp_2.Kuu(i, j) << "\n";
		}
	}

	// out_file << "Kuf_GP1, Kuf_GP2\n";

	// Check that Kuf matrices match
	ASSERT_EQ(sparse_gp->Kuf.GetRows(), sparse_gp_2.Kuf.GetRows());
	ASSERT_EQ(sparse_gp->Kuf.GetCols(), sparse_gp_2.Kuf.GetCols());
	for (int i = 0; i < sparse_gp->Kuf.GetRows(); i++) {
		for (int j = 0; j < sparse_gp->Kuf.GetCols(); j++) {
			EXPECT_DOUBLE_EQ(sparse_gp->Kuf(i, j), sparse_gp_2.Kuf(i, j))
				<< "Kuf matrices do not match at (" << i << "," << j << ")";
			// out_file << sparse_gp->Kuf(i, j) << ", " << sparse_gp_2.Kuf(i, j) << "\n";
		}
	}

	// out_file.close();

}


// ------------------------------------------------------------
// Matrix Dimensionality
// ------------------------------------------------------------
// Verifies that matrices stay completely empty until explicitly updated, and
// that adding selected subsets of environments properly sizes the Kuu and Sigma
// matrices based on the total number of clusters.
TEST_F(SparseGPTest, MatUpdateAndDimension) {

	sparse_gp->add_training_structure(struc_1);

	// Before matrix update, global matrices should be uninitialized
	EXPECT_EQ(sparse_gp->Sigma.GetRows(), 0) << "Uninitialized Sigma matrix is not empty!";
	EXPECT_EQ(sparse_gp->Kuu_inverse.GetRows(), 0) << "Uninitialized Kuu_inverse matrix is not empty!";

	// Add specified subset of environments
	std::vector<int> atoms = {0, 2, 4};
	sparse_gp->add_specific_environments(struc_1, atoms, false); // No CUR
	sparse_gp->update_matrices_QR();

	// The total number of sparse envs should be the sum of clusters across all kernels
	int sparse_size = sparse_gp->sparse_descriptors[0].n_clusters +
					  sparse_gp->sparse_descriptors[1].n_clusters;

	EXPECT_EQ(sparse_gp->Sigma.GetRows(), sparse_size) << "Incorrect Sigma matrix dimensionality!";
	EXPECT_EQ(sparse_gp->Kuu_inverse.GetRows(), sparse_size) << "Incorrect Kuu_inverse matrix dimensionality!";
}


// ------------------------------------------------------------
// Positive Variances
// ------------------------------------------------------------
// Constructs a GP on Structure 1, and predicts the energy/forces/stress
// uncertainties on Structure 2. Variances and cluster uncertainties must
// be strictly positive.
TEST_F(SparseGPTest, PositiveUncertainties) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Predict variances on Structure 2
	sparse_gp->predict_SOR(struc_2); // or predict_DTC

	// std::string filename = "test_sgp_positive_var.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Variance\n";

	// Check that variances on all labels are positive
	int size = struc_2.variance_efs.GetDim();
	for (int i = 0; i < size; i++) {
		EXPECT_GE(struc_2.variance_efs(i), 0.0) << "Negative variance at index " << i;
		// out_file << struc_2.variance_efs(i) << "\n";
	}

	// out_file << "Variance\n";

	// Compute cluster uncertainties
	std::vector<CPKVectorD> cluster_variances = sparse_gp->compute_cluster_uncertainties(struc_2);

	for (int i = 0; i < (int)cluster_variances.size(); i++) {
		for (int j = 0; j < cluster_variances[i].GetDim(); j++) {
			EXPECT_GE(cluster_variances[i](j), 0.0)
				<< "Negative cluster variance at (" << i << "," << j << ")";
			// out_file << cluster_variances[i](j) << "\n";
		}
	}

	// out_file.close();
}


// ------------------------------------------------------------
// Uncertainty Sorting
// ------------------------------------------------------------
// Verifies that the index sorting function produces a strictly monotonically
// decreasing list of uncertainties.
TEST_F(SparseGPTest, SortClustersByUncertainty) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Calculate and sort uncertainties for Structure 2
	std::vector<CPKVectorD> variances;
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(struc_2, variances);

	// Ensure we got a sorting array for each kernel
	ASSERT_EQ(sorted_indices.size(), kernels.size());
	ASSERT_EQ(variances.size(),      kernels.size());

	// std::string filename = "test_sgp_sort_uncertain.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Variance, Variance\n";

	// Validate the sorting for each kernel
	for (size_t k = 0; k < kernels.size(); k++) {
		int n_clusters = sorted_indices[k].size();
		ASSERT_EQ(n_clusters, variances[k].GetDim());

		for (int i = 0; i < n_clusters - 1; i++) {
			int curr_idx = sorted_indices[k][i];
			int next_idx = sorted_indices[k][i+1];

			EXPECT_GE(variances[k](curr_idx), 0.0);

			// Assert monotonically decreasing variances
			EXPECT_GE(variances[k](curr_idx), variances[k](next_idx))
				<< "Sorting failed for kernel " << k << " at rank " << i;
			// out_file << variances[k](curr_idx) << ", " << variances[k](next_idx) << "\n";
		}
	}

	// out_file.close();
}


// ------------------------------------------------------------
// Set Hyperparameters
// ------------------------------------------------------------
TEST_F(SparseGPTest, SetHyperparameters) {

	// GP1
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();
	sparse_gp->compute_likelihood_stable();

	double likelihood_1 = sparse_gp->log_marginal_likelihood;

	// Initialize a second GP with different noise hyperparameters
	SparseGP sparse_gp_2(kernels, sigma_e + 0.5, sigma_f + 0.5, sigma_s + 0.5);

	sparse_gp_2.add_training_structure(struc_1);
	sparse_gp_2.add_all_environments(struc_1, false); // No CUR
	sparse_gp_2.update_matrices_QR();
	sparse_gp_2.compute_likelihood_stable();

	double likelihood_2 = sparse_gp_2.log_marginal_likelihood;

	// std::string filename = "test_sgp_set_hyps.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "likelihood_1, likelihood_2\n";

	EXPECT_NE(likelihood_1, likelihood_2);
	// out_file << likelihood_1 << ", " << likelihood_2 << "\n";

	// Set GP2 hyperparameters equal to GP1
	std::vector<double> gp1_hyps = sparse_gp->hyperparameters;
	sparse_gp_2.set_hyperparameters(gp1_hyps);

	sparse_gp_2.update_matrices_QR();
	sparse_gp_2.compute_likelihood_stable();

	double likelihood_new = sparse_gp_2.log_marginal_likelihood;

	double tolerance = 1e-10;

	EXPECT_NEAR(likelihood_1, likelihood_new, tolerance);
	// out_file << likelihood_1 << ", " << likelihood_new << "\n";

	// out_file.close();
}


// ------------------------------------------------------------
// Likelihood Gradient Stable
// ------------------------------------------------------------
// Central Finite Difference check on the log-marginal-likelihood gradient.
TEST_F(SparseGPTest, LikelihoodGradientStable) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	std::vector<int> atoms = {0, 3, 4};
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_specific_environments(struc_2, atoms, false); // No CUR

	sparse_gp->update_matrices_QR();

	// Compute analytical gradient
	sparse_gp->compute_likelihood_gradient_stable(false); // No precomputed KnK
	CPKVectorD anal_grad = sparse_gp->likelihood_gradient;

	// Setup Finite Difference
	std::vector<double> base_hyps = sparse_gp->hyperparameters;

	ASSERT_EQ(anal_grad.GetDim(), base_hyps.size())
		<< "Gradient dimension mismatch!";

	double delta         = 1e-4;
	double abs_tolerance = 1e-5;
	double rel_tolerance = 1e-3;

	// std::string filename = "test_sgp_likelihood_grad.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Analytical, Numerical, Difference\n";

	// Loop over every hyperparameter (Kernels + Noises)
	for (size_t i = 0; i < base_hyps.size(); i++) {

		// Forward step
		std::vector<double> hyps_frwd = base_hyps;
		hyps_frwd[i] += delta;
		sparse_gp->set_hyperparameters(hyps_frwd);
		sparse_gp->update_matrices_QR();
		sparse_gp->compute_likelihood_stable();
		double likelihood_frwd = sparse_gp->log_marginal_likelihood;

		// Backward step
		std::vector<double> hyps_bkwd = base_hyps;
		hyps_bkwd[i] -= delta;
		sparse_gp->set_hyperparameters(hyps_bkwd);
		sparse_gp->update_matrices_QR();
		sparse_gp->compute_likelihood_stable();
		double likelihood_bkwd = sparse_gp->log_marginal_likelihood;

		// Central Finite Difference
		double num_grad = (likelihood_frwd - likelihood_bkwd) / (2.0 * delta);

		// Compute a dynamic tolerance (some gradient values are very large!)
		double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_grad(i));

		// Compare analytical and numerical gradients
		EXPECT_NEAR(anal_grad(i), num_grad, tolerance)
			<< "Gradient mismatch on hyperparameter index " << i;
		// out_file << anal_grad(i) << ", " << num_grad <<  ", " << std::abs(anal_grad(i) - num_grad) << "\n";
	}

	// out_file.close();
}


// ------------------------------------------------------------
// Precomputed KnK
// ------------------------------------------------------------
// Verifies that the `precomputed_KnK` optimization yields the exact same
// log-marginal-likelihood and gradients as the standard path.
// NOTE: This test only works with the DotProduct and NormalizedDotProduct kernels.
TEST_F(SparseGPTest, PrecomputedKnK) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	std::vector<int> atoms = {0, 3, 4};
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_specific_environments(struc_2, atoms, false); // No CUR

	sparse_gp->update_matrices_QR();

	// Precompute the KnK matrices
	sparse_gp->precompute_KnK();

	// Standard path (precomputed_KnK = false)
	sparse_gp->compute_likelihood_gradient_stable(false);
	double likelihood_standard = sparse_gp->log_marginal_likelihood;
	CPKVectorD grad_standard = sparse_gp->likelihood_gradient;

	// Precomputed path (precomputed_KnK = true)
	sparse_gp->compute_likelihood_gradient_stable(true);
	double likelihood_precomputed = sparse_gp->log_marginal_likelihood;
	CPKVectorD grad_precomputed = sparse_gp->likelihood_gradient;

	double tolerance = 1e-5;

	// std::string filename = "test_sgp_precompute_knk.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Standard, Precomputed, Difference\n";

	// Assert Log Marginal Likelihoods match
	EXPECT_NEAR(likelihood_standard, likelihood_precomputed, tolerance)
		<< "Log Marginal Likelihood mismatch between standard and precomputed paths!";
	// out_file << likelihood_standard << ", " << likelihood_precomputed <<  ", " << std::abs(likelihood_standard - likelihood_precomputed) << "\n";

	// Assert Gradients match
	ASSERT_EQ(grad_standard.GetDim(), grad_precomputed.GetDim())
		<< "Gradient dimensions do not match!";

	for (int i = 0; i < grad_standard.GetDim(); i++) {
		EXPECT_NEAR(grad_standard(i), grad_precomputed(i), tolerance)
			<< "Gradient mismatch at index " << i;
		// out_file << grad_standard(i) << ", " << grad_precomputed(i) <<  ", " << std::abs(grad_standard(i) - grad_precomputed(i)) << "\n";
	}
	// out_file.close();
}


// ------------------------------------------------------------
// Add Full and Partial Training Structures
// ------------------------------------------------------------
TEST_F(SparseGPTest, AddTrainingStructure) {

	sparse_gp->add_training_structure(struc_1); // Adds all atoms/labels by default

	// Expected number of labels per structure:
	// energy + (atoms * force-components) + stress-components
	int labels_count = 1 + (struc_1.noa * 3) + 6;

	// Assert vector sizes
	EXPECT_EQ(sparse_gp->n_labels, labels_count);
	EXPECT_EQ(sparse_gp->y.GetDim(), labels_count);
	EXPECT_EQ(sparse_gp->noise_vector.GetDim(), labels_count);

	// Add selected atoms from Structure 2
	std::vector<int> atoms = {0, 3, 4};
	sparse_gp->add_training_structure(struc_2, atoms);

	// Expected number of added labels
	int added_labels = 1 + (atoms.size() * 3) + 6;

	// Assert vector sizes
	EXPECT_EQ(sparse_gp->n_labels, labels_count + added_labels);
	EXPECT_EQ(sparse_gp->y.GetDim(), labels_count + added_labels);
	EXPECT_EQ(sparse_gp->noise_vector.GetDim(), labels_count + added_labels);

	// Validate the Energy index of the second structure
	EXPECT_DOUBLE_EQ(sparse_gp->y(labels_count), struc_2.energy(0));
}


// ------------------------------------------------------------
// Add Specific Environments
// ------------------------------------------------------------
// Verifies that passing a specific list of atom indices successfully
// extracts their descriptors, adds them to the GP, and correctly sizes
// the Kuu and Kuf matrices.
TEST_F(SparseGPTest, AddSpecificEnvs) {

	// Add the first structure and all its atoms/envs
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	// Add the second structure
	sparse_gp->add_training_structure(struc_2);
	// Add a subset of atoms/envs from the second structure
	std::vector<int> atoms = {0, 2, 4};
	sparse_gp->add_specific_environments(struc_2, atoms, false); // No CUR

	// Verify that correct number of clusters were added to the descriptors of each kernel
	int num_clusters = struc_1.noa + atoms.size();
	for (size_t k = 0; k < kernels.size(); k++) {
		EXPECT_EQ(sparse_gp->sparse_descriptors[k].n_clusters, num_clusters)
			<< "Number of clusters do not match for Kernel " << k;
	}

	// Verify Kuu and Kuf matrix dimensions
	int sparse_count = num_clusters * kernels.size();
	int labels_count = 1 + (struc_1.noa * 3) + 6; // Per structure

	EXPECT_EQ(sparse_gp->Kuu.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->Kuu.GetCols(), sparse_count);

	EXPECT_EQ(sparse_gp->Kuf.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), labels_count * 2);

	// std::string filename = "test_sgp_add_specific_envs.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Kuf, Kuf_Block, Difference\n";

	// Compute the Kuf block for the second structure and first kernel
	CPKMatrixD kuf_block_0 = kernels[0]->envs_struc(sparse_gp->sparse_descriptors[0], struc_2.descriptors[0], kernels[0]->kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int col_offset = labels_count;
	for (int row = 0; row < num_clusters; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(sparse_gp->Kuf(row, col + col_offset), kuf_block_0(row, col), tolerance);
			// out_file << sparse_gp->Kuf(row, col + col_offset) << ", "
			// 		 << kuf_block_0(row, col) <<  ", "
			// 		 << std::abs(sparse_gp->Kuf(row, col + col_offset) - kuf_block_0(row, col))
			// 		 << "\n";
		}
	}

	// Compute the Kuf block for the second structure and second kernel
	CPKMatrixD kuf_block_1 = kernels[1]->envs_struc(sparse_gp->sparse_descriptors[1], struc_2.descriptors[1], kernels[1]->kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int row_offset = num_clusters;
	for (int row = 0; row < num_clusters; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(sparse_gp->Kuf(row + row_offset, col + col_offset), kuf_block_1(row, col), tolerance);
			// out_file << sparse_gp->Kuf(row + row_offset, col + col_offset) << ", "
			// 		 << kuf_block_1(row, col) <<  ", "
			// 		 << std::abs(sparse_gp->Kuf(row + row_offset, col + col_offset) - kuf_block_1(row, col))
			// 		 << "\n";
		}
	}

	// out_file.close();
}


// ------------------------------------------------------------
// Add Uncertain Environments
// ------------------------------------------------------------
// Verifies that if the threshold is 0.0, the function successfully extracts
// exactly the `n_added` most uncertain atoms and extend the matrices with
// correct counts per kernel.
TEST_F(SparseGPTest, AddUncertainEnvsCap) {

	// Build the GP using the first structure and all its atoms/envs
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Add uncertain environments from the 2nd structure
	std::vector<int> n_added = {2, 4}; // Maximum limit per kernel
	std::vector<double> thresholds = {0.0, 0.0}; // Accept all clusters

	sparse_gp->add_uncertain_environments(struc_2, n_added, thresholds, false); // No CUR

	// Verify cluster counts
	EXPECT_EQ(sparse_gp->sparse_descriptors[0].n_clusters, struc_1.noa + n_added[0])
		<< "Number of clusters do not match for Kernel 0";

	EXPECT_EQ(sparse_gp->sparse_descriptors[1].n_clusters, struc_1.noa + n_added[1])
		<< "Number of clusters do not match for Kernel 1";

	// Verify Kuu and Kuf dimensions
	int sparse_count = 2 * struc_1.noa + n_added[0] + n_added[1];
	int labels_count = 1 + (struc_1.noa * 3) + 6;

	EXPECT_EQ(sparse_gp->Kuu.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->Kuu.GetCols(), sparse_count);

	EXPECT_EQ(sparse_gp->Kuf.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), labels_count);
}


// ------------------------------------------------------------
// Add Uncertain Environments (Threshold)
// ------------------------------------------------------------
// Directly calculates cluster variances to dynamically set a threshold
// to add half of clusters. Verifies the function correctly rejects all
// atoms/clusters with variance below the threshold.
TEST_F(SparseGPTest, AddUncertainEnvsThreshold) {

	// Build the GP using the first structure and all its atoms/envs
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Directly compute the uncertainties for the second structure
	std::vector<CPKVectorD> variances(kernels.size());
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(struc_2, variances);

	// Calculate a dynamic threshold that includes half of clusters from second structure
	ASSERT_GE(struc_2.noa, 2);
	int expected_count_k0 = struc_2.noa / 2;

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
	sparse_gp->add_training_structure(struc_2);
	// Add uncertain environments from the 2nd structure
	std::vector<int> n_added = {struc_2.noa, struc_2.noa}; // No limit
	sparse_gp->add_uncertain_environments(struc_2, n_added, thresholds, false); // No CUR

	// Verify cluster counts
	EXPECT_EQ(sparse_gp->sparse_descriptors[0].n_clusters, struc_1.noa + expected_count_k0)
		<< "The expected number of clusters not added for Kernel 0";

	EXPECT_EQ(sparse_gp->sparse_descriptors[1].n_clusters, struc_1.noa + expected_count_k1)
		<< "The expected number of clusters not added for Kernel 1";

	// Verify Kuu and Kuf dimensions
	int sparse_count = 2 * struc_1.noa + expected_count_k0 + expected_count_k1;
	int labels_count = 1 + (struc_1.noa * 3) + 6; // Per structure

	EXPECT_EQ(sparse_gp->Kuu.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->Kuu.GetCols(), sparse_count);

	EXPECT_EQ(sparse_gp->Kuf.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), labels_count * 2);

	// std::string filename = "test_sgp_add_uncertain_envs.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Kuf, Kuf_Block, Difference\n";

	// Compute the Kuf block for the second structure and first kernel
	CPKMatrixD kuf_block_0 = kernels[0]->envs_struc(sparse_gp->sparse_descriptors[0], struc_2.descriptors[0], kernels[0]->kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int num_clusters_0 = struc_1.noa + expected_count_k0;
	int col_offset = labels_count;
	for (int row = 0; row < num_clusters_0; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(sparse_gp->Kuf(row, col + col_offset), kuf_block_0(row, col), tolerance);
			// out_file << sparse_gp->Kuf(row, col + col_offset) << ", "
			// 		 << kuf_block_0(row, col) <<  ", "
			// 		 << std::abs(sparse_gp->Kuf(row, col + col_offset) - kuf_block_0(row, col))
			// 		 << "\n";
		}
	}

	// Compute the Kuf block for the second structure and second kernel
	CPKMatrixD kuf_block_1 = kernels[1]->envs_struc(sparse_gp->sparse_descriptors[1], struc_2.descriptors[1], kernels[1]->kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int num_clusters_1 = struc_1.noa + expected_count_k1;
	int row_offset = num_clusters_0;
	for (int row = 0; row < num_clusters_1; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(sparse_gp->Kuf(row + row_offset, col + col_offset), kuf_block_1(row, col), tolerance);
			// out_file << sparse_gp->Kuf(row + row_offset, col + col_offset) << ", "
			// 		 << kuf_block_1(row, col) <<  ", "
			// 		 << std::abs(sparse_gp->Kuf(row + row_offset, col + col_offset) - kuf_block_1(row, col))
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
// second time, and successfully pulls the next most uncertain atom to
// fulfill the max uncertain limit.
TEST_F(SparseGPTest, AddMixEnvsOverlap) {

	// Build the GP using the first structure and all its atoms/envs
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	// Directly compute the uncertainties for the second structure
	std::vector<CPKVectorD> variances(kernels.size());
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(struc_2, variances);

	// Identify the most uncertain cluster for the first kernel
	int first_candidate = sorted_indices[0][0];

	// Find the atom index of first_candidate
	int atom_idx = -1;
	for (int t = 0; t < struc_2.descriptors[0].n_types; t++) {
		int c0 = struc_2.descriptors[0].cumulative_type_count[t];
		int c1 = struc_2.descriptors[0].cumulative_type_count[t + 1];
		if (first_candidate >= c0 && first_candidate < c1) {
			atom_idx = struc_2.descriptors[0].atom_indices[t][first_candidate - c0];
			break;
		}
	}

	// Add the second structure
	sparse_gp->add_training_structure(struc_2);
	// Force specific addition of the first_candidate
	std::vector<int> atoms = {atom_idx};
	// Add max two most uncertain clusters
	std::vector<int> n_added = {2, 2};
	std::vector<double> thresholds = {0.0, 0.0};
	// Add mixed two most uncertain and the given atom (with overlap) from the second structure
	sparse_gp->add_mix_environments(struc_2, n_added, thresholds, atoms, false); // No CUR

	// Expecting exactly 2 new envs for first kernel:
	// (1 given [atom_idx]) + (1 uncertain [second_candidate])
	EXPECT_EQ(sparse_gp->sparse_descriptors[0].n_clusters, struc_1.noa + 2) << "Overlap logic failed!";

	// Verify the overlap was handled correctly and the quota was refilled
	const std::vector<int>& frame0 = sparse_gp->sparse_indices[0].back();

	// The overlap atom must appear EXACTLY ONCE (not double-added)
	int count_specified = 0;
	for (int a : frame0) if (a == atom_idx) count_specified++;
	EXPECT_EQ(count_specified, 1) << "Overlap atom not added or added multiple times!";

	// The kernel-0 bit must be set for the specified atom
	EXPECT_TRUE(bit_check(sparse_gp->m_iaEnvsAdded[atom_idx], 1))
		<< "Kernel-0 bit not set for the specified atom!";

	// The function should have pulled the NEXT uncertain candidate to fill the quota
	const int second_cluster = sorted_indices[0][1];
	int second_atom = -1;
	for (int t = 0; t < struc_2.descriptors[0].n_types; t++) {
		int c0 = struc_2.descriptors[0].cumulative_type_count[t];
		int c1 = struc_2.descriptors[0].cumulative_type_count[t + 1];
		if (second_cluster >= c0 && second_cluster < c1) {
			second_atom = struc_2.descriptors[0].atom_indices[t][second_cluster - c0];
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
	int sparse_count = struc_1.noa + 2 + 1; // At least one added cluster for kernel 1
	int labels_count = 1 + (struc_1.noa * 3) + 6; // Per structure

	EXPECT_GE(sparse_gp->Kuu.GetRows(), sparse_count);
	EXPECT_GE(sparse_gp->Kuu.GetCols(), sparse_count);

	EXPECT_GE(sparse_gp->Kuf.GetRows(), sparse_count);
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), labels_count * 2);

	// std::string filename = "test_sgp_add_mix_envs.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << std::fixed << std::setprecision(15);
	// out_file << "Kuf, Kuf_Block, Difference\n";

	// Compute the Kuf block for the second structure and first kernel
	CPKMatrixD kuf_block_0 = kernels[0]->envs_struc(sparse_gp->sparse_descriptors[0], struc_2.descriptors[0], kernels[0]->kernel_hyperparameters);

	// Verify that this block sits at the right row/col offsets in Kuf
	int row_offset = struc_1.noa;
	int col_offset = labels_count;
	for (int row = 0; row < 2; row++) {
		for (int col = 0; col < labels_count; col++) {
			EXPECT_NEAR(sparse_gp->Kuf(row + row_offset, col + col_offset), kuf_block_0(row + row_offset, col), tolerance);
			// out_file << sparse_gp->Kuf(row + row_offset, col + col_offset) << ", "
			// 		 << kuf_block_0(row + row_offset, col) <<  ", "
			// 		 << std::abs(sparse_gp->Kuf(row + row_offset, col + col_offset) - kuf_block_0(row + row_offset, col))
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

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	std::vector<CPKVectorD> variances(kernels.size());
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(struc_2, variances);

	// The LEAST uncertain cluster cannot be among the top n_added candidates
	const int last_cluster = sorted_indices[0].back();
	int atom_idx = -1;
	for (int t = 0; t < struc_2.descriptors[0].n_types; t++) {
		int c0 = struc_2.descriptors[0].cumulative_type_count[t];
		int c1 = struc_2.descriptors[0].cumulative_type_count[t + 1];
		if (last_cluster >= c0 && last_cluster < c1) {
			atom_idx = struc_2.descriptors[0].atom_indices[t][last_cluster - c0];
			break;
		}
	}

	sparse_gp->add_training_structure(struc_2);
	std::vector<int> atoms = {atom_idx}; // Least uncertain atom
	std::vector<int> n_added = {2, 2};
	std::vector<double> thresholds = {0.0, 0.0};
	sparse_gp->add_mix_environments(struc_2, n_added, thresholds, atoms, false); // No CUR

	// 1 specified + 2 uncertain envs must be added for kernel 0
	EXPECT_EQ(sparse_gp->sparse_descriptors[0].n_clusters, struc_1.noa + 3)
		<< "The specified and uncertain clusters should all be added!";
}


// ------------------------------------------------------------
// Add Mix Environments (Threshold Rejection)
// ------------------------------------------------------------
// With no cap, a threshold between the top two variances must admit exactly
// one uncertain env, and a high threshold must reject every uncertain env.
TEST_F(SparseGPTest, AddMixEnvsThreshold) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	std::vector<CPKVectorD> variances(kernels.size());
	std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(struc_2, variances);

	// Threshold between the top two variances -> only the most uncertain passes
	double threshold = (variances[0](sorted_indices[0][0]) + variances[0](sorted_indices[0][1])) / 2.0;

	sparse_gp->add_training_structure(struc_2);
	std::vector<int> atoms = {}; // No specified atom
	std::vector<int> n_added = {struc_2.noa, struc_2.noa}; // No limit
	std::vector<double> thresholds = {threshold, 1.0e8}; // Reject all envs for kernel 1
	sparse_gp->add_mix_environments(struc_2, n_added, thresholds, atoms, false); // No CUR

	EXPECT_EQ(sparse_gp->sparse_descriptors[0].n_clusters, struc_1.noa + 1)
		<< "Uncertainty threshold admitted the wrong cluster count!";
	EXPECT_EQ(sparse_gp->sparse_descriptors[1].n_clusters, struc_1.noa)
		<< "Threshold should reject every cluster for this kernel!";
}


// ------------------------------------------------------------
// Add Mix Environments (Unlimited)
// ------------------------------------------------------------
// Verifies that n_added == 0 disables the per-kernel cap
// (i.e., every environment above threshold is added).
TEST_F(SparseGPTest, AddMixEnvsNoLimit) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR
	sparse_gp->update_matrices_QR();

	sparse_gp->add_training_structure(struc_2);
	std::vector<int> atoms = {}; // No specified atom
	std::vector<int> n_added = {0, 0}; // No limit
	std::vector<double> thresholds = {0.0, 0.0}; // Accept all
	sparse_gp->add_mix_environments(struc_2, n_added, thresholds, atoms, false); // No CUR

	// Every cluster of struc_2 added for each kernel
	for (size_t k = 0; k < kernels.size(); k++)
		EXPECT_EQ(sparse_gp->sparse_descriptors[k].n_clusters, struc_1.noa + struc_2.noa)
			<< "n_added == 0 should add every cluster for kernel " << k;
}


// ------------------------------------------------------------
// CUR Per-Type Caps (Flat Cap When avg_env_per_type == 0)
// ------------------------------------------------------------
// avg_env_per_type == 0 means "cap every type at the floor", regardless of
// the system composition.
TEST_F(SparseGPTest, CURTypeCapsFlatWhenAvgZero) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const int n_types = sparse_gp->sparse_descriptors[0].n_types;

	sparse_gp->avg_env_per_type = 0;
	sparse_gp->min_env_per_type = 7;
	// A composition is set, but it must be ignored entirely
	sparse_gp->counts_per_type = std::vector<int>(n_types, 3);

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> caps = sparse_gp->CUR_type_caps((int)k);
		ASSERT_EQ((int)caps.size(), sparse_gp->sparse_descriptors[k].n_types);
		for (size_t t = 0; t < caps.size(); t++)
			EXPECT_EQ(caps[t], 7) << "kernel " << k << ", type " << t;
	}
}


// ------------------------------------------------------------
// CUR Per-Type Caps (All-Zero Composition)
// ------------------------------------------------------------
// A composition of the right size but with no atoms leaves the mean weight at
// zero; the caps must fall back to the reference value rather than divide by 0.
TEST_F(SparseGPTest, CURTypeCapsAllZeroCounts) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const int n_types = sparse_gp->sparse_descriptors[0].n_types;

	sparse_gp->avg_env_per_type = 12;
	sparse_gp->min_env_per_type = 3;

	sparse_gp->counts_per_type = std::vector<int>(n_types, 0);

	const std::vector<int> caps = sparse_gp->CUR_type_caps(0);
	for (size_t t = 0; t < caps.size(); t++)
		EXPECT_EQ(caps[t], 12) << "type " << t;
}


// ------------------------------------------------------------
// CUR Per-Type Caps (An Average Type Keeps avg_env_per_type)
// ------------------------------------------------------------
// The weighting is mean-anchored: with a perfectly uniform composition every
// sqrt(N_t) equals the mean, so every cap lands exactly on avg_env_per_type.
TEST_F(SparseGPTest, CURTypeCapsAnchorsAtMean) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const int n_types = sparse_gp->sparse_descriptors[0].n_types;

	sparse_gp->avg_env_per_type = 10;
	sparse_gp->min_env_per_type = 3;
	sparse_gp->counts_per_type = std::vector<int>(n_types, 1); // s_avg == 1.0 exactly

	const std::vector<int> caps = sparse_gp->CUR_type_caps(0);
	for (size_t t = 0; t < caps.size(); t++)
		EXPECT_EQ(caps[t], 10) << "type " << t;
}


// ------------------------------------------------------------
// CUR Per-Type Caps (Cap Scales With sqrt of Abundance)
// ------------------------------------------------------------
// A type that is 4x more abundant must get a 2x larger cap (sqrt(4)/sqrt(1)).
TEST_F(SparseGPTest, CURTypeCapsScalesWithSqrtAbundance) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const int n_types = sparse_gp->sparse_descriptors[0].n_types;
	if (n_types < 2)
		GTEST_SKIP() << "Needs at least 2 atom types";

	sparse_gp->avg_env_per_type = 100; // large, so lround() noise is negligible
	sparse_gp->min_env_per_type = 1;   // floor must not interfere
	sparse_gp->counts_per_type = std::vector<int>(n_types, 1);
	sparse_gp->counts_per_type[0] = 4;

	const std::vector<int> caps = sparse_gp->CUR_type_caps(0);

	EXPECT_GT(caps[0], caps[1]) << "The more abundant type must get the larger cap";
	for (int t = 1; t < n_types; t++) {
		EXPECT_EQ(caps[t], caps[1]) << "Equally abundant types must share a cap, type " << t;
		EXPECT_GE(caps[t], sparse_gp->min_env_per_type);
	}
	// sqrt(4) / sqrt(1) == 2
	EXPECT_EQ((double)caps[0], 2.0 * caps[1]);
}


// ------------------------------------------------------------
// CUR Per-Type Caps (Floor)
// ------------------------------------------------------------
// A rare type would score far below the reference value,
// min_env_per_type must clamp it.
TEST_F(SparseGPTest, CURTypeCapsFloorBites) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const int n_types = sparse_gp->sparse_descriptors[0].n_types;
	if (n_types < 2)
		GTEST_SKIP() << "Needs at least 2 atom types";

	sparse_gp->avg_env_per_type = 10;
	sparse_gp->min_env_per_type = 10;
	sparse_gp->counts_per_type = std::vector<int>(n_types, 1);
	sparse_gp->counts_per_type[0] = 100; // one dominant type drags s_avg above 1

	const std::vector<int> caps = sparse_gp->CUR_type_caps(0);

	EXPECT_GT(caps[0], sparse_gp->min_env_per_type) << "The dominant type must exceed the floor";
	for (int t = 1; t < n_types; t++)
		EXPECT_EQ(caps[t], sparse_gp->min_env_per_type) << "Rare type " << t << " was not floored";
}


// ------------------------------------------------------------
// Kuu CUR Sparsification (Drops the Most Redundant Env First)
// ------------------------------------------------------------
// One environment is added twice, making it an exact duplicate. The per-type cap
// forces exactly one removal, and the graded redundancy score must pick a member
// of the duplicate pair rather than an arbitrary environment.
TEST_F(SparseGPTest, CURKuuDropsMostRedundantFirst) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	if (before[tmax] < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";

	// Snapshot the distinct descriptor rows of the most populated type
	std::vector<CPKMatrixD> before_descriptors;
	for (size_t k = 0; k < kernels.size(); k++)
		before_descriptors.push_back(sparse_gp->sparse_descriptors[k].descriptors[tmax]);

	// Re-add one environment of that type -> an exact duplicate
	const int duplicate_atom = first_atom_of_type(struc_1, tmax);
	ASSERT_GE(duplicate_atom, 0);

	sparse_gp->add_training_structure(struc_1);
	std::vector<int> atoms = {duplicate_atom};
	sparse_gp->add_specific_environments(struc_1, atoms, false); // No CUR

	// Only tmax may have grown (guards the "descriptor type == species" assumption)
	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> now = counts((int)k);
		for (size_t t = 0; t < now.size(); t++)
			ASSERT_EQ(now[t], before[t] + ((int)t == tmax ? 1 : 0))
				<< "Adding atom " << duplicate_atom << " changed type " << t;
	}

	// Flat cap at the old maximum: tmax is now the only over-cap type
	sparse_gp->avg_env_per_type = 0;
	sparse_gp->min_env_per_type = before[tmax];

	sparse_gp->CUR_Kuu();

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> after = counts((int)k);
		for (size_t t = 0; t < after.size(); t++)
			EXPECT_EQ(after[t], before[t]) << "Mismatch at kernel " << k << ", type " << t;

		// The survivors must be exactly the original distinct envs, i.e. the
		// duplicate was dropped and no unique environment was lost.
		EXPECT_TRUE(same_row_multiset(sparse_gp->sparse_descriptors[k].descriptors[tmax],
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

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	// Default caps (avg_env_per_type == 0 -> flat cap at min_env_per_type)
	const std::vector<int> before = counts(0);
	ASSERT_LT(before[argmax_type(before)], sparse_gp->min_env_per_type)
		<< "The fixture must stay below the default cap for this to be a no-op";

	// Snapshot before CUR
	std::vector<int> old_counts;
	for (size_t k = 0; k < kernels.size(); k++)
		old_counts.push_back(sparse_gp->sparse_descriptors[k].n_clusters);
	const int old_n_sparse = sparse_gp->n_sparse;
	const CPKMatrixD old_Kuu = sparse_gp->Kuu;

	sparse_gp->CUR_Kuu();

	// Cluster counts and n_sparse are unchanged
	for (size_t k = 0; k < kernels.size(); k++)
		EXPECT_EQ(sparse_gp->sparse_descriptors[k].n_clusters, old_counts[k])
			<< "CUR pruned an under-cap kernel " << k;
	EXPECT_EQ(sparse_gp->n_sparse, old_n_sparse);

	// Kuu must stay unchanged
	ASSERT_EQ(sparse_gp->Kuu.GetRows(), old_Kuu.GetRows());
	ASSERT_EQ(sparse_gp->Kuu.GetCols(), old_Kuu.GetCols());
	for (int i = 0; i < sparse_gp->Kuu.GetRows(); i++)
		for (int j = 0; j < sparse_gp->Kuu.GetCols(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu(i, j), old_Kuu(i, j))
				<< "Kuu modified by CUR at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// Kuu CUR Sparsification (Every Type Capped)
// ------------------------------------------------------------
// A flat cap of 1 must leave exactly one environment per atom type and
// leave the empty types empty.
TEST_F(SparseGPTest, CURKuuCapsAllTypes) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	if (before[argmax_type(before)] < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";

	const int n_present = count_present_types(before);
	const int initial_kuf_cols = sparse_gp->Kuf.GetCols();

	sparse_gp->avg_env_per_type = 0;
	sparse_gp->min_env_per_type = 1; // flat cap of one env per type

	sparse_gp->CUR_Kuu();

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> after = counts((int)k);
		for (size_t t = 0; t < after.size(); t++)
			EXPECT_EQ(after[t], before[t] > 0 ? 1 : 0) << "Mismatch at kernel " << k << ", type " << t;
		EXPECT_EQ(sparse_gp->sparse_descriptors[k].n_clusters, n_present);
	}

	const int rows = n_present * (int)kernels.size();
	EXPECT_EQ(sparse_gp->Kuu.GetRows(), rows);
	EXPECT_EQ(sparse_gp->Kuu.GetCols(), rows);
	EXPECT_EQ(sparse_gp->Kuf.GetRows(), rows);
	// The only frame is the last one, so it is never dropped
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), initial_kuf_cols);
}


// ------------------------------------------------------------
// Kuu CUR Sparsification (After Prune)
// ------------------------------------------------------------
// After pruning, the total n_sparse must agree with the per-kernel cluster
// counts and the stacked Kuu, and the model must still produce valid
// (non-negative) uncertainties.
TEST_F(SparseGPTest, CURKuuAfterPrune) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int n_max = before[argmax_type(before)];
	if (n_max < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";

	// Trim the most populated type(s) by one env; the survivors stay distinct
	sparse_gp->avg_env_per_type = 0;
	sparse_gp->min_env_per_type = n_max - 1;

	sparse_gp->CUR_Kuu();

	// Total n_sparse must equal the sum of per-kernel cluster counts
	int sum_clusters = 0;
	for (size_t k = 0; k < kernels.size(); k++)
		sum_clusters += sparse_gp->sparse_descriptors[k].n_clusters;
	EXPECT_LT(sum_clusters, (int)kernels.size() * struc_1.noa) << "CUR pruned nothing!";
	EXPECT_EQ(sparse_gp->n_sparse, sum_clusters) << "n_sparse out of sync with cluster counts!";
	EXPECT_EQ(sparse_gp->Kuu.GetRows(), sum_clusters);
	EXPECT_EQ(sparse_gp->Kuf.GetRows(), sum_clusters);
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), sparse_gp->n_labels);

	// The pruned model must still yield valid uncertainties
	sparse_gp->update_matrices_QR();
	sparse_gp->predict_SOR(struc_2);
	for (int i = 0; i < struc_2.variance_efs.GetDim(); i++)
		EXPECT_GE(struc_2.variance_efs(i), 0.0) << "Negative variance after CUR at index " << i;
}


// ------------------------------------------------------------
// cap_sparse_envs (Discards the Highest Scores of an Over-Cap Type)
// ------------------------------------------------------------
// Testing cap_sparse_envs with synthetic scores without the selection logic.
TEST_F(SparseGPTest, CapSparseEnvsDropsHighestScoresPerType) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const ClusterDescriptor& sd = sparse_gp->sparse_descriptors[0];
	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int size = before[tmax];
	if (size < 3)
		GTEST_SKIP() << "Needs a type with at least 3 atoms (environments)";

	const int offset = sd.cumulative_type_count[tmax];
	const int n_env  = sd.n_clusters;

	// Rank the envs of tmax by ascending score, everything else scores 0
	std::vector<double> scores(n_env, 0.0);
	for (int j = 0; j < size; j++)
		scores[offset + j] = (double)j;

	// Only tmax is over its cap, and only by two envs
	std::vector<int> caps(sd.n_types, n_env + 1);
	caps[tmax] = size - 2;

	const CPKMatrixD old_Kuu_0 = sparse_gp->Kuu_kernels[0];
	const CPKMatrixD old_Kuu_1 = sparse_gp->Kuu_kernels[1];
	const int old_kuf_cols = sparse_gp->Kuf_kernels[0].GetCols();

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
	ASSERT_EQ(sparse_gp->Kuu_kernels[0].GetRows(), (int)keep.size());
	ASSERT_EQ(sparse_gp->Kuu_kernels[0].GetCols(), (int)keep.size());
	for (size_t i = 0; i < keep.size(); i++)
		for (size_t j = 0; j < keep.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu_kernels[0](i, j), old_Kuu_0(keep[i], keep[j]))
				<< "Wrong Kuu entry kept at (" << i << "," << j << ")";

	// Kuf loses the same rows and keeps all its label columns
	EXPECT_EQ(sparse_gp->Kuf_kernels[0].GetRows(), (int)keep.size());
	EXPECT_EQ(sparse_gp->Kuf_kernels[0].GetCols(), old_kuf_cols);

	// The second kernel is untouched
	ASSERT_EQ(sparse_gp->Kuu_kernels[1].GetRows(), old_Kuu_1.GetRows());
	for (int i = 0; i < old_Kuu_1.GetRows(); i++)
		for (int j = 0; j < old_Kuu_1.GetCols(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu_kernels[1](i, j), old_Kuu_1(i, j))
				<< "Kernel 1 was modified at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// cap_sparse_envs (Ties Break on the Environment Id)
// ------------------------------------------------------------
// Duplicate envs score identically. Ranking must then fall back to ascending
// env id, so the discarded set is reproducible across runs.
TEST_F(SparseGPTest, CapSparseEnvsTieBreaksByEnvId) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const ClusterDescriptor& sd = sparse_gp->sparse_descriptors[0];
	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int size = before[tmax];
	if (size < 3)
		GTEST_SKIP() << "Needs a type with at least 3 atoms (environments)";

	const int offset = sd.cumulative_type_count[tmax];
	const int n_env  = sd.n_clusters;

	// Every env scores the same: only the id tie-break decides
	const std::vector<double> scores(n_env, 1.0);

	std::vector<int> caps(sd.n_types, n_env + 1);
	caps[tmax] = size - 2;

	const CPKMatrixD old_Kuu = sparse_gp->Kuu_kernels[0];

	sparse_gp->cap_sparse_envs(0, scores, caps);

	// The two LOWEST ids of tmax rank first among equals and are dropped
	std::vector<int> keep;
	for (int e = 0; e < n_env; e++)
		if ((e < offset) || (e >= offset + 2))
			keep.push_back(e);

	EXPECT_EQ(counts(0)[tmax], size - 2);
	ASSERT_EQ(sparse_gp->Kuu_kernels[0].GetRows(), (int)keep.size());
	for (size_t i = 0; i < keep.size(); i++)
		for (size_t j = 0; j < keep.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu_kernels[0](i, j), old_Kuu(keep[i], keep[j]))
				<< "Tie was not broken by ascending env id at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// cap_sparse_envs (Near-Ties Group and Keep the Newest Env)
// ------------------------------------------------------------
// The NEWEST env of the over-cap type scores slightly HIGHER than an old one,
// but by less than the tolerance, so the old env must be the one discarded.
TEST_F(SparseGPTest, CapSparseEnvsGroupsNearTiesKeepsNewest) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const ClusterDescriptor& sd = sparse_gp->sparse_descriptors[0];
	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int size = before[tmax];
	if (size < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";

	const int offset = sd.cumulative_type_count[tmax];
	const int n_env  = sd.n_clusters;

	// Oldest and newest env of tmax are near-tied (gap < tie_rel_tol), the rest are far below
	std::vector<double> scores(n_env, 0.5);
	scores[offset]            = 1.0 - 1.0e-4; // oldest
	scores[offset + size - 1] = 1.0;          // newest, nominally the most redundant

	// tmax is over its cap by exactly one env
	std::vector<int> caps(sd.n_types, n_env + 1);
	caps[tmax] = size - 1;

	const CPKMatrixD old_Kuu = sparse_gp->Kuu_kernels[0];

	sparse_gp->cap_sparse_envs(0, scores, caps);

	// The OLDEST member of the tie group is dropped; everything else survives
	std::vector<int> keep;
	for (int e = 0; e < n_env; e++)
		if (e != offset)
			keep.push_back(e);

	EXPECT_EQ(counts(0)[tmax], size - 1);
	ASSERT_EQ(sparse_gp->Kuu_kernels[0].GetRows(), (int)keep.size());
	for (size_t i = 0; i < keep.size(); i++)
		for (size_t j = 0; j < keep.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu_kernels[0](i, j), old_Kuu(keep[i], keep[j]))
				<< "The newest near-tied env was dropped instead of the oldest at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// cap_sparse_envs (Tie Groups Are Anchored to Their Leader)
// ------------------------------------------------------------
// The middle env joins the leader's group (gap < tie_rel_tol) but the oldest env does not
// (gap > tie_rel_tol). With one env to drop, the middle one is discarded.
TEST_F(SparseGPTest, CapSparseEnvsGroupBoundedByLeader) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const ClusterDescriptor& sd = sparse_gp->sparse_descriptors[0];
	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const int size = before[tmax];
	if (size < 3)
		GTEST_SKIP() << "Needs a type with at least 3 atoms (environments)";

	const int offset = sd.cumulative_type_count[tmax];
	const int n_env  = sd.n_clusters;

	std::vector<double> scores(n_env, 0.5);
	scores[offset + size - 1] = 1.0;          // newest: group leader
	scores[offset + 1]        = 1.0 - 0.5e-2; // within tolerance of the leader
	scores[offset]            = 1.0 - 1.5e-2; // outside the leader's group

	std::vector<int> caps(sd.n_types, n_env + 1);
	caps[tmax] = size - 1;

	const CPKMatrixD old_Kuu = sparse_gp->Kuu_kernels[0];

	sparse_gp->cap_sparse_envs(0, scores, caps);

	// The group is {newest, middle}; its oldest member (the middle env) drops
	std::vector<int> keep;
	for (int e = 0; e < n_env; e++)
		if (e != offset + 1)
			keep.push_back(e);

	EXPECT_EQ(counts(0)[tmax], size - 1);
	ASSERT_EQ(sparse_gp->Kuu_kernels[0].GetRows(), (int)keep.size());
	for (size_t i = 0; i < keep.size(); i++)
		for (size_t j = 0; j < keep.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu_kernels[0](i, j), old_Kuu(keep[i], keep[j]))
				<< "Tie group was not anchored to its leader at (" << i << "," << j << ")";
}


// ------------------------------------------------------------
// cap_sparse_envs (No-Op When Every Type Is At Its Cap)
// ------------------------------------------------------------
TEST_F(SparseGPTest, CapSparseEnvsNoOpWhenUnderCap) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int n_env = sparse_gp->sparse_descriptors[0].n_clusters;

	// caps == counts: `survivors > cap` is never true
	const std::vector<double> scores(n_env, 1.0);
	const CPKMatrixD old_Kuu = sparse_gp->Kuu_kernels[0];

	sparse_gp->cap_sparse_envs(0, scores, before);

	EXPECT_EQ(counts(0), before);
	ASSERT_EQ(sparse_gp->Kuu_kernels[0].GetRows(), old_Kuu.GetRows());
	for (int i = 0; i < old_Kuu.GetRows(); i++)
		for (int j = 0; j < old_Kuu.GetCols(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu_kernels[0](i, j), old_Kuu(i, j));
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

			SparseGP gp(kernels, sigma_e, sigma_f, sigma_s);
			gp.CUR_method = method;
			gp.CUR_seq_scores = (seq != 0);
			gp.avg_env_per_type = 0;
			gp.min_env_per_type = 1; // flat cap of one env per type

			// KnK is built from Kuf, so the labels must be present
			gp.add_training_structure(struc_1);
			gp.add_all_environments(struc_1, false); // No CUR

			const std::vector<int> before = gp.sparse_descriptors[0].n_clusters_by_type;
			if (before[argmax_type(before)] < 2)
				GTEST_SKIP() << "Needs a type with at least 2 atoms (environments)";
			const int n_present = count_present_types(before);

			gp.run_CUR();

			int sum_clusters = 0;
			for (size_t k = 0; k < kernels.size(); k++) {
				const std::vector<int>& after = gp.sparse_descriptors[k].n_clusters_by_type;
				for (size_t t = 0; t < after.size(); t++)
					EXPECT_LE(after[t], 1) << "method " << method << " (seq " << seq << ") exceeded the cap for type " << t;
				EXPECT_EQ(gp.sparse_descriptors[k].n_clusters, n_present)
					<< "Mismatch for method " << method << " (seq " << seq << "), kernel " << k;
				sum_clusters += gp.sparse_descriptors[k].n_clusters;
			}

			EXPECT_EQ(gp.n_sparse, sum_clusters)      << "Number of clusters do not match for method " << method << " (seq " << seq << ")";
			EXPECT_EQ(gp.Kuu.GetRows(), sum_clusters) << "Number of Kuu rows do not match for method " << method << " (seq " << seq << ")";
			EXPECT_EQ(gp.Kuf.GetRows(), sum_clusters) << "Number of Kuf rows do not match for method " << method << " (seq " << seq << ")";
			EXPECT_EQ(gp.Kuf.GetCols(), gp.n_labels)  << "Number of Kuf cols do not match for method " << method << " (seq " << seq << ")";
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

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const std::vector<int> atoms = atoms_of_type(struc_1, tmax);
	if ((int)atoms.size() < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms";
	const int atom_x = atoms[0];
	const int atom_y = atoms[1];

	// X and Y must become the ONLY duplicate families of this type, so the base frame
	// environments have to be pairwise distinct (a structure with symmetry-equivalent
	// sites would add families of its own and change which one the ranking empties first)
	for (size_t k = 0; k < kernels.size(); k++)
		if (has_duplicate_rows(sparse_gp->sparse_descriptors[k].descriptors[tmax]))
			GTEST_SKIP() << "The structure already holds duplicate environments of type " << tmax;

	// Snapshot the distinct descriptor rows of the most populated type. Clusters are added
	// in atom order, so X is local row 0 and Y local row 1 of this type block.
	std::vector<CPKMatrixD> before_descriptors;
	for (size_t k = 0; k < kernels.size(); k++)
		before_descriptors.push_back(sparse_gp->sparse_descriptors[k].descriptors[tmax]);

	// X becomes a triplet (original + 2 copies), Y a pair (original + 1 copy)
	sparse_gp->add_training_structure(struc_1);
	std::vector<int> add_1 = {atom_x};
	sparse_gp->add_specific_environments(struc_1, add_1, false); // No CUR

	sparse_gp->add_training_structure(struc_1);
	std::vector<int> add_2 = {atom_x, atom_y};
	sparse_gp->add_specific_environments(struc_1, add_2, false); // No CUR

	// Only tmax type may have grown
	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> now = counts((int)k);
		for (size_t t = 0; t < now.size(); t++)
			ASSERT_EQ(now[t], before[t] + ((int)t == tmax ? 3 : 0))
				<< "Re-adding atoms " << atom_x << "/" << atom_y << " changed type " << t;
	}

	// Flat cap at the old count: exactly the 3 duplicate copies must go
	sparse_gp->CUR_seq_scores = false;
	sparse_gp->avg_env_per_type = 0;
	sparse_gp->min_env_per_type = before[tmax];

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
		const CPKMatrixD& rows = sparse_gp->sparse_descriptors[k].descriptors[tmax];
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

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const std::vector<int> before = counts(0);
	const int tmax = argmax_type(before);
	const std::vector<int> atoms = atoms_of_type(struc_1, tmax);
	if ((int)atoms.size() < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms";
	const int atom_x = atoms[0];
	const int atom_y = atoms[1];

	// X and Y must become the ONLY duplicate families of this type, otherwise a base frame
	// group would lose a member too and the surviving rows could not match the base set
	for (size_t k = 0; k < kernels.size(); k++)
		if (has_duplicate_rows(sparse_gp->sparse_descriptors[k].descriptors[tmax]))
			GTEST_SKIP() << "The structure already holds duplicate environments of type " << tmax;

	// Snapshot the distinct descriptor rows of the most populated type
	std::vector<CPKMatrixD> before_descriptors;
	for (size_t k = 0; k < kernels.size(); k++)
		before_descriptors.push_back(sparse_gp->sparse_descriptors[k].descriptors[tmax]);

	// X becomes a triplet (original + 2 copies), Y a pair (original + 1 copy)
	sparse_gp->add_training_structure(struc_1);
	std::vector<int> add_1 = {atom_x};
	sparse_gp->add_specific_environments(struc_1, add_1, false); // No CUR

	sparse_gp->add_training_structure(struc_1);
	std::vector<int> add_2 = {atom_x, atom_y};
	sparse_gp->add_specific_environments(struc_1, add_2, false); // No CUR

	// Only tmax type may have grown
	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> now = counts((int)k);
		for (size_t t = 0; t < now.size(); t++)
			ASSERT_EQ(now[t], before[t] + ((int)t == tmax ? 3 : 0))
				<< "Re-adding atoms " << atom_x << "/" << atom_y << " changed type " << t;
	}

	// Flat cap at the old count: exactly the 3 duplicate copies must go
	sparse_gp->CUR_seq_scores = true;
	sparse_gp->avg_env_per_type = 0;
	sparse_gp->min_env_per_type = before[tmax];

	sparse_gp->CUR_Kuu();

	for (size_t k = 0; k < kernels.size(); k++) {
		const std::vector<int> after = counts((int)k);
		for (size_t t = 0; t < after.size(); t++)
			EXPECT_EQ(after[t], before[t]) << "kernel " << k << ", type " << t;

		// Every original env survives exactly once: no env erased, no duplicate kept
		EXPECT_TRUE(same_row_multiset(sparse_gp->sparse_descriptors[k].descriptors[tmax],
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
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	const std::vector<int> before = counts(probe_kernel);
	const int tmax = argmax_type(before);
	const std::vector<int> atoms = atoms_of_type(struc_1, tmax);
	if ((int)atoms.size() < 2)
		GTEST_SKIP() << "Needs a type with at least 2 atoms";

	for (int seq = 0; seq <= 1; seq++) {

		SparseGP gp(kernels, sigma_e, sigma_f, sigma_s);
		gp.CUR_seq_scores = (seq != 0);
		gp.avg_env_per_type = 0;
		gp.min_env_per_type = before[tmax];

		gp.add_training_structure(struc_1);
		gp.add_all_environments(struc_1, false); // No CUR

		const CPKMatrixD before_rows = gp.sparse_descriptors[0].descriptors[tmax];

		// Two duplicate pairs, each an original (frame 0) plus a re-add (frame 1)
		gp.add_training_structure(struc_1);
		std::vector<int> add = {atoms[0], atoms[1]};
		gp.add_specific_environments(struc_1, add, false); // No CUR

		gp.CUR_Kuu();

		EXPECT_EQ(gp.sparse_descriptors[0].n_clusters_by_type[tmax], before[tmax])
			<< "Mismatch for seq " << seq;
		EXPECT_TRUE(same_row_multiset(gp.sparse_descriptors[0].descriptors[tmax], before_rows))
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

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	ClusterDescriptor& sd = sparse_gp->sparse_descriptors[k];

	// Counts before removing envs
	const int old_n_sparse   = sparse_gp->n_sparse;
	const int old_n_clusters = sd.n_clusters;
	const std::vector<int> old_counts = sd.n_clusters_by_type;

	// Discard the FIRST cluster of every non-empty type
	std::vector<int> id_discard;
	for (int t = 0; t < sd.n_types; t++)
		if (sd.n_clusters_by_type[t] > 0)
			id_discard.push_back(sd.cumulative_type_count[t]);
	ASSERT_FALSE(id_discard.empty());
	const int n_removed = (int)id_discard.size();

	// Remove the sparse envs
	sparse_gp->remove_sparse_envs(id_discard, k);

	// Global counters shrink by exactly the number discarded
	EXPECT_EQ(sparse_gp->n_sparse, old_n_sparse - n_removed);
	EXPECT_EQ(sd.n_clusters, old_n_clusters - n_removed);

	// Each affected type lost exactly one environment
	int sum_counts = 0;
	for (int t = 0; t < sd.n_types; t++) {
		const int expected = old_counts[t] - (old_counts[t] > 0 ? 1 : 0);
		EXPECT_EQ(sd.n_clusters_by_type[t], expected) << "Wrong count for type " << t;
		sum_counts += sd.n_clusters_by_type[t];
	}
	EXPECT_EQ(sum_counts, sd.n_clusters) << "Per-type counts do not sum to n_clusters!";

	// cumulative_type_count must remain the exclusive sum of the counts
	int running = 0;
	for (int t = 0; t < sd.n_types; t++) {
		EXPECT_EQ(sd.cumulative_type_count[t], running) // start offset == sum of all earlier counts
			<< "cumulative_type_count broken at type " << t;
		running += sd.n_clusters_by_type[t];
	}

	// Per-type containers must be resized consistent with the counts
	for (int t = 0; t < sd.n_types; t++) {
		EXPECT_EQ(sd.descriptors[t].GetRows(),     sd.n_clusters_by_type[t])
			<< "descriptors rows, type " << t;
		EXPECT_EQ(sd.descriptor_norms[t].GetDim(), sd.n_clusters_by_type[t])
			<< "descriptor_norms, type " << t;
		EXPECT_EQ(sd.cutoff_values[t].GetDim(),    sd.n_clusters_by_type[t])
			<< "cutoff_values, type " << t;
	}

	// sparse_indices must hold exactly n_clusters indices in total
	int total_indices = 0;
	for (size_t i = 0; i < sparse_gp->sparse_indices[k].size(); i++)
		total_indices += (int)sparse_gp->sparse_indices[k][i].size();
	EXPECT_EQ(total_indices, sd.n_clusters) << "sparse_indices size inconsistent with n_clusters!";

	// Kuu/Kuf are sliced along with the bookkeeping, and the CUR buffer is reset
	EXPECT_EQ(sparse_gp->Kuu_kernels[k].GetRows(), sd.n_clusters) << "Kuu rows out of sync with n_clusters!";
	EXPECT_EQ(sparse_gp->Kuu_kernels[k].GetCols(), sd.n_clusters) << "Kuu cols out of sync with n_clusters!";
	EXPECT_EQ(sparse_gp->Kuf_kernels[k].GetRows(), sd.n_clusters) << "Kuf rows out of sync with n_clusters!";
	EXPECT_EQ(sparse_gp->Kuf_kernels[k].GetCols(), sparse_gp->n_labels) << "Kuf cols were accidentally modified!";
	for (size_t t = 0; t < sparse_gp->CUR_buffer[k].size(); t++)
		EXPECT_EQ(sparse_gp->CUR_buffer[k][t], 0) << "CUR buffer not reset for type " << t;
}


// ------------------------------------------------------------
// Remove Sparse Environments (Keeps the Correct Rows)
// ------------------------------------------------------------
// Removes a couple of clusters from a single type and verifies that the
// remaining descriptor/norm/cutoff rows are exactly the originals minus the
// discarded ones (in order).
TEST_F(SparseGPTest, RemoveSparseEnvsKeepsCorrectRows) {

	const int k = 0; // Kernel ID

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	ClusterDescriptor& sd = sparse_gp->sparse_descriptors[k];

	// Pick the type with the most clusters so we can remove a couple and keep some
	int t = 0;
	for (int i = 1; i < sd.n_types; i++)
		if (sd.n_clusters_by_type[i] > sd.n_clusters_by_type[t])
			t = i;
	const int count_t = sd.n_clusters_by_type[t];
	ASSERT_GE(count_t, 3) << "Fixture type has too few clusters for this test.";

	const int cum_t = sd.cumulative_type_count[t];

	// Discard local cluster indices {1, 2} of this type (keep 0, 3, ...)
	const std::vector<int> remove_local = {1, 2};
	std::vector<int> id_discard;
	for (int i : remove_local)
		id_discard.push_back(cum_t + i); // already ascending

	// Snapshot containers before removing envs
	const CPKMatrixD old_desc = sd.descriptors[t];
	const CPKVectorD old_norm = sd.descriptor_norms[t];
	const CPKVectorD old_cut  = sd.cutoff_values[t];
	const CPKMatrixD old_Kuu  = sparse_gp->Kuu_kernels[k];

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
	ASSERT_EQ(sd.descriptors[t].GetRows(), (int)kept_local.size());
	for (int j = 0; j < (int)kept_local.size(); j++) {
		const int src = kept_local[j];
		for (int col = 0; col < sd.descriptors[t].GetCols(); col++)
			EXPECT_DOUBLE_EQ(sd.descriptors[t](j, col), old_desc(src, col))
				<< "Wrong descriptor row kept (type " << t << ", new row " << j << ")";
		EXPECT_DOUBLE_EQ(sd.descriptor_norms[t](j), old_norm(src));
		EXPECT_DOUBLE_EQ(sd.cutoff_values[t](j), old_cut(src));
	}

	// Kuu must be sliced to exactly the surviving envs, in order
	std::vector<int> kept_global;
	for (int e = 0; e < old_Kuu.GetRows(); e++) {
		bool removed = false;
		for (int id : id_discard) if (id == e) { removed = true; break; }
		if (!removed) kept_global.push_back(e);
	}
	ASSERT_EQ(sparse_gp->Kuu_kernels[k].GetRows(), (int)kept_global.size());
	ASSERT_EQ(sparse_gp->Kuu_kernels[k].GetCols(), (int)kept_global.size());
	for (size_t i = 0; i < kept_global.size(); i++)
		for (size_t j = 0; j < kept_global.size(); j++)
			EXPECT_DOUBLE_EQ(sparse_gp->Kuu_kernels[k](i, j), old_Kuu(kept_global[i], kept_global[j]))
				<< "Wrong Kuu entry kept at (" << i << "," << j << ")";
	EXPECT_EQ(sparse_gp->Kuf_kernels[k].GetRows(), (int)kept_global.size());
	EXPECT_EQ(sparse_gp->Kuf_kernels[k].GetCols(), sparse_gp->n_labels);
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
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // frame 0
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_all_environments(struc_2, false); // frame 1

	ClusterDescriptor& sd = sparse_gp->sparse_descriptors[k];

	ASSERT_EQ((int)sparse_gp->sparse_indices[k].size(), 2);
	const int old_frame0 = (int)sparse_gp->sparse_indices[k][0].size();
	const int old_frame1 = (int)sparse_gp->sparse_indices[k][1].size();
	EXPECT_FALSE(sparse_gp->new_restart) << "new_restart should start cleared.";

	// The first cluster of every non-empty type is, by construction, a frame-0
	// environment (frame 0 was added before frame 1 within each type block)
	std::vector<int> id_discard;
	for (int t = 0; t < sd.n_types; t++)
		if (sd.n_clusters_by_type[t] > 0)
			id_discard.push_back(sd.cumulative_type_count[t]);
	ASSERT_FALSE(id_discard.empty());
	const int n_removed = (int)id_discard.size();

	// Remove the sparse envs
	sparse_gp->remove_sparse_envs(id_discard, k);

	// Removing from a non-last frame must request a new restart
	EXPECT_TRUE(sparse_gp->new_restart)
		<< "Discarding an earlier frame's env must set new_restart.";

	// Only the earlier frame shrinks; the last frame is untouched
	EXPECT_EQ((int)sparse_gp->sparse_indices[k][0].size(), old_frame0 - n_removed);
	EXPECT_EQ((int)sparse_gp->sparse_indices[k][1].size(), old_frame1);

	// Total indices stay consistent with the cluster count
	int total_indices = 0;
	for (size_t i = 0; i < sparse_gp->sparse_indices[k].size(); i++)
		total_indices += (int)sparse_gp->sparse_indices[k][i].size();
	EXPECT_EQ(total_indices, sd.n_clusters);

	// Kuu/Kuf shrink with the counts; the label columns (both frames) are untouched
	EXPECT_EQ(sparse_gp->Kuu_kernels[k].GetRows(), sd.n_clusters);
	EXPECT_EQ(sparse_gp->Kuu_kernels[k].GetCols(), sd.n_clusters);
	EXPECT_EQ(sparse_gp->Kuf_kernels[k].GetRows(), sd.n_clusters);
	EXPECT_EQ(sparse_gp->Kuf_kernels[k].GetCols(), sparse_gp->n_labels);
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

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // No CUR

	ClusterDescriptor& sd = sparse_gp->sparse_descriptors[k];

	// Target the most populated type and remove ALL of its clusters
	int t = 0;
	for (int i = 1; i < sd.n_types; i++)
		if (sd.n_clusters_by_type[i] > sd.n_clusters_by_type[t])
			t = i;
	const int count_t = sd.n_clusters_by_type[t];
	ASSERT_GE(count_t, 1);

	const int old_n_clusters = sd.n_clusters;
	const std::vector<int> old_counts = sd.n_clusters_by_type;

	std::vector<int> id_discard;
	for (int i = 0; i < count_t; i++)
		id_discard.push_back(sd.cumulative_type_count[t] + i);

	// Remove the sparse envs
	sparse_gp->remove_sparse_envs(id_discard, k);

	// The emptied type collapses to zero everywhere
	EXPECT_EQ(sd.n_clusters_by_type[t], 0);
	EXPECT_EQ(sd.descriptors[t].GetRows(), 0);
	EXPECT_EQ(sd.descriptor_norms[t].GetDim(), 0);
	EXPECT_EQ(sd.cutoff_values[t].GetDim(), 0);

	// Other types are unchanged in size
	for (int i = 0; i < sd.n_types; i++)
		if (i != t) {
			EXPECT_EQ(sd.n_clusters_by_type[i], old_counts[i]) << "Type " << i << " cluster count has changed!";
		}

	EXPECT_EQ(sd.n_clusters, old_n_clusters - count_t);

	// cumulative_type_count remains a valid exclusive sum
	int running = 0;
	for (int i = 0; i < sd.n_types; i++) {
		EXPECT_EQ(sd.cumulative_type_count[i], running) << "Prefix-sum broken at type " << i;
		running += sd.n_clusters_by_type[i];
	}

	// Kuu/Kuf shrink with the counts
	EXPECT_EQ(sparse_gp->Kuu_kernels[k].GetRows(), sd.n_clusters);
	EXPECT_EQ(sparse_gp->Kuu_kernels[k].GetCols(), sd.n_clusters);
	EXPECT_EQ(sparse_gp->Kuf_kernels[k].GetRows(), sd.n_clusters);
	EXPECT_EQ(sparse_gp->Kuf_kernels[k].GetCols(), sparse_gp->n_labels);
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
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_specific_environments(struc_1, no_atoms, false);

	// Frame 1: a normal, populated frame
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_all_environments(struc_2, false);

	ASSERT_EQ(sparse_gp->n_strucs, 2);
	ASSERT_EQ((int)sparse_gp->training_structures.size(), 2);

	const int frame0_width = sparse_gp->label_count[1] - sparse_gp->label_count[0];
	const int frame1_width = sparse_gp->label_count[2] - sparse_gp->label_count[1];
	const int old_n_labels = sparse_gp->n_labels;
	const int old_n_sparse = sparse_gp->n_sparse;
	ASSERT_EQ(old_n_labels, frame0_width + frame1_width);

	// Snapshots before removing structure
	std::vector<CPKMatrixD> old_Kuf;
	std::vector<int> old_clusters;
	for (size_t k = 0; k < kernels.size(); k++) {
		old_Kuf.push_back(sparse_gp->Kuf_kernels[k]);
		old_clusters.push_back(sparse_gp->sparse_descriptors[k].n_clusters);
	}
	const CPKVectorD old_y = sparse_gp->y;

	// Drop frame 0, then stack Kuf (as `CUR_Kuu` does after the call)
	sparse_gp->remove_reference_strucs({0});
	sparse_gp->stack_Kuf();

	// Structural bookkeeping
	EXPECT_EQ(sparse_gp->n_strucs, 1);
	EXPECT_EQ((int)sparse_gp->training_structures.size(), 1);
	EXPECT_EQ((int)sparse_gp->training_atom_indices.size(), 1);
	for (size_t k = 0; k < kernels.size(); k++)
		EXPECT_EQ((int)sparse_gp->sparse_indices[k].size(), 1) << "Frame slot not erased for kernel " << k;

	// removed_frames + restart flag
	ASSERT_EQ((int)sparse_gp->removed_frames.size(), 1);
	EXPECT_EQ(sparse_gp->removed_frames[0], 0);
	EXPECT_TRUE(sparse_gp->new_restart);

	// Label bookkeeping
	EXPECT_EQ(sparse_gp->n_labels, frame1_width);
	EXPECT_EQ(sparse_gp->y.GetDim(), frame1_width);
	EXPECT_EQ(sparse_gp->noise_vector.GetDim(), frame1_width);
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), sparse_gp->n_labels);

	// label_count is a valid prefix-sum of size n_strucs+1 ending at n_labels
	ASSERT_EQ((int)sparse_gp->label_count.size(), sparse_gp->n_strucs + 1);
	EXPECT_EQ(sparse_gp->label_count[0], 0);
	EXPECT_EQ(sparse_gp->label_count[1], sparse_gp->n_labels);

	// Sparse rows are untouched by a frame removal
	EXPECT_EQ(sparse_gp->n_sparse, old_n_sparse);
	EXPECT_EQ(sparse_gp->Kuf.GetRows(), old_n_sparse);
	for (size_t k = 0; k < kernels.size(); k++)
		EXPECT_EQ(sparse_gp->sparse_descriptors[k].n_clusters, old_clusters[k]);

	// Surviving columns are exactly frame 1's original block
	for (size_t k = 0; k < kernels.size(); k++) {
		const CPKMatrixD& K = sparse_gp->Kuf_kernels[k];
		ASSERT_EQ(K.GetCols(), frame1_width);
		ASSERT_EQ(K.GetRows(), old_Kuf[k].GetRows());
		for (int i = 0; i < K.GetRows(); i++)
			for (int col = 0; col < frame1_width; col++)
				EXPECT_DOUBLE_EQ(K(i, col), old_Kuf[k](i, frame0_width + col))
					<< "Kuf column mismatch (kernel " << k << ", row " << i << ", col " << col << ")";
	}
	for (int col = 0; col < frame1_width; col++)
		EXPECT_DOUBLE_EQ(sparse_gp->y(col), old_y(frame0_width + col));
}


// ------------------------------------------------------------
// Remove Reference Structures (Drop a Middle Frame)
// ------------------------------------------------------------
// Dropping a middle frame must keep the earlier block in place, shift the later
// block, and rebuild label_count as the prefix-sum over the remaining frames.
TEST_F(SparseGPTest, RemoveReferenceStrucsMiddleFrame) {

	std::vector<int> no_atoms;

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false);                // frame 0 (populated)
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_specific_environments(struc_2, no_atoms, false); // frame 1 (unused)
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false);                // frame 2 (populated)

	ASSERT_EQ(sparse_gp->n_strucs, 3);

	const int w0 = sparse_gp->label_count[1] - sparse_gp->label_count[0];
	const int w1 = sparse_gp->label_count[2] - sparse_gp->label_count[1];
	const int w2 = sparse_gp->label_count[3] - sparse_gp->label_count[2];
	const int old_n_labels = sparse_gp->n_labels;

	std::vector<CPKMatrixD> old_Kuf;
	for (size_t k = 0; k < kernels.size(); k++)
		old_Kuf.push_back(sparse_gp->Kuf_kernels[k]);

	// Drop the middle frame
	sparse_gp->remove_reference_strucs({1});
	sparse_gp->stack_Kuf();

	EXPECT_EQ(sparse_gp->n_strucs, 2);
	EXPECT_EQ((int)sparse_gp->training_structures.size(), 2);
	EXPECT_EQ(sparse_gp->n_labels, old_n_labels - w1);
	EXPECT_EQ(sparse_gp->n_labels, w0 + w2);

	// label_count prefix-sum over remaining frames {frame 0, frame 2}
	ASSERT_EQ((int)sparse_gp->label_count.size(), 3);
	EXPECT_EQ(sparse_gp->label_count[0], 0);
	EXPECT_EQ(sparse_gp->label_count[1], w0);
	EXPECT_EQ(sparse_gp->label_count[2], w0 + w2);

	// Kuf columns are [frame-0 block | frame-2 block] of the original
	for (size_t k = 0; k < kernels.size(); k++) {
		const CPKMatrixD& K = sparse_gp->Kuf_kernels[k];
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

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_specific_environments(struc_1, no_atoms, false); // frame 0 (unused)
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_all_environments(struc_2, false);                // frame 1 (populated)
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_specific_environments(struc_1, no_atoms, false); // frame 2 (unused)

	ASSERT_EQ(sparse_gp->n_strucs, 3);
	const int w1 = sparse_gp->label_count[2] - sparse_gp->label_count[1];
	const int f1_start = sparse_gp->label_count[1];
	std::vector<CPKMatrixD> old_Kuf;
	for (size_t k = 0; k < kernels.size(); k++)
		old_Kuf.push_back(sparse_gp->Kuf_kernels[k]);

	// Drop frames 0 and 2, keep the middle one
	sparse_gp->remove_reference_strucs({0, 2});
	sparse_gp->stack_Kuf();

	EXPECT_EQ(sparse_gp->n_strucs, 1);
	EXPECT_EQ((int)sparse_gp->training_structures.size(), 1);
	EXPECT_EQ(sparse_gp->n_labels, w1);
	ASSERT_EQ((int)sparse_gp->label_count.size(), 2);
	EXPECT_EQ(sparse_gp->label_count[1], w1);

	ASSERT_EQ((int)sparse_gp->removed_frames.size(), 2);
	EXPECT_EQ(sparse_gp->removed_frames[0], 0);
	EXPECT_EQ(sparse_gp->removed_frames[1], 2);

	// Surviving columns are exactly frame 1's original block
	for (size_t k = 0; k < kernels.size(); k++) {
		const CPKMatrixD& K = sparse_gp->Kuf_kernels[k];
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
	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_specific_environments(struc_1, no_atoms, false);

	// Frame 1 (last) populated normally
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_all_environments(struc_2, false);

	ASSERT_EQ(sparse_gp->n_strucs, 2);
	const int frame1_width = sparse_gp->label_count[2] - sparse_gp->label_count[1];

	sparse_gp->CUR_Kuu();

	// Frame 0 (empty, non-last) is removed; frame 1 survives
	ASSERT_EQ((int)sparse_gp->removed_frames.size(), 1);
	EXPECT_EQ(sparse_gp->removed_frames[0], 0);
	EXPECT_TRUE(sparse_gp->new_restart);
	EXPECT_EQ(sparse_gp->n_strucs, 1);
	EXPECT_EQ((int)sparse_gp->training_structures.size(), 1);
	EXPECT_EQ(sparse_gp->n_labels, frame1_width);
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), sparse_gp->n_labels);
	ASSERT_EQ((int)sparse_gp->label_count.size(), 2);
	EXPECT_EQ(sparse_gp->label_count[1], frame1_width);
}


// ------------------------------------------------------------
// Kuu CUR (Keeps Frames That Still Contribute Envs)
// ------------------------------------------------------------
// When `CUR_Kuu` caps a type but every frame keeps at least one env (and the last
// frame is never dropped), no frame must be removed.
TEST_F(SparseGPTest, CURKuuKeepsPopulatedFrames) {

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_all_environments(struc_1, false); // frame 0: all envs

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
	const int duplicate_atom  = first_atom_of_type(struc_1, tmax);
	const int keep_atom = first_atom_of_type(struc_1, tmin);
	ASSERT_GE(duplicate_atom, 0);
	ASSERT_GE(keep_atom, 0);

	sparse_gp->add_training_structure(struc_1);
	std::vector<int> atoms = {duplicate_atom, keep_atom};
	sparse_gp->add_specific_environments(struc_1, atoms, false); // frame 1: 2 duplicate envs

	ASSERT_EQ(sparse_gp->n_strucs, 2);

	// Flat cap at the old maximum: only tmax is over cap, by exactly one env
	sparse_gp->avg_env_per_type = 0;
	sparse_gp->min_env_per_type = before[tmax];

	sparse_gp->CUR_Kuu();

	// Exactly one env was dropped, so both frames still contribute
	EXPECT_EQ(counts(0)[tmax], before[tmax]);
	EXPECT_EQ(counts(0)[tmin], before[tmin] + 1);

	// Frame 0 keeps its remaining envs and frame 1 keeps its tmin env
	EXPECT_TRUE(sparse_gp->removed_frames.empty());
	EXPECT_EQ(sparse_gp->n_strucs, 2);
	EXPECT_EQ((int)sparse_gp->training_structures.size(), 2);
	EXPECT_EQ(sparse_gp->Kuf.GetCols(), sparse_gp->n_labels);
}


// ------------------------------------------------------------
// Remove Reference Structures (After Frame Drop)
// ------------------------------------------------------------
// After dropping a frame the matrix sizes must stay mutually consistent, and the
// model must still train (QR) and predict with non-negative variances.
TEST_F(SparseGPTest, RemoveReferenceStrucsAfterPrune) {

	std::vector<int> no_atoms;

	sparse_gp->add_training_structure(struc_1);
	sparse_gp->add_specific_environments(struc_1, no_atoms, false); // frame 0 (unused)
	sparse_gp->add_training_structure(struc_2);
	sparse_gp->add_all_environments(struc_2, false);                // frame 1

	sparse_gp->remove_reference_strucs({0});
	sparse_gp->stack_Kuf();

	// Sizes consistent for the solver
	ASSERT_EQ(sparse_gp->Kuf.GetCols(), sparse_gp->n_labels);
	ASSERT_EQ(sparse_gp->y.GetDim(), sparse_gp->n_labels);
	ASSERT_EQ(sparse_gp->Kuf.GetRows(), sparse_gp->n_sparse);

	// The pruned model still trains and predicts with valid variances
	sparse_gp->update_matrices_QR();
	sparse_gp->predict_SOR(struc_2);
	for (int i = 0; i < struc_2.variance_efs.GetDim(); i++)
		EXPECT_GE(struc_2.variance_efs(i), 0.0) << "Negative variance after frame prune at index " << i;
}

