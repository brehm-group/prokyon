#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../flare/descriptors/b1.h"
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
		// kernel_1 = new NormalizedDotProduct_ICM(sigma, power, icm_coeffs);
		// kernel_2 = new NormalizedDotProduct_ICM(sigma, power, icm_coeffs);

		kernels = {kernel_1, kernel_2};

		// Baseline noise hyperparameters
		sigma_e = 0.5;
		sigma_f = 0.1;
		sigma_s = 0.3;

		// Initialize GP
		sparse_gp = new SparseGP(kernels, sigma_e, sigma_f, sigma_s);

		// Attach random Mock labels to the structures
		// - Initialize deterministic random number generator
		std::mt19937 rng(42);
		std::uniform_real_distribution<double> dist(-2.0, 2.0);

		// - Helper to generate random force and stress labels
		auto gen_rand_labels = [&rng, &dist](int size) {
			CPKVectorD vec = CPKVectorD::Constant(size, 0.0);
			for (int i = 0; i < size; ++i) {
				vec(i) = dist(rng);
			}
			return vec;
		};

		// - Random labels for Structure 1
		struc_1.energy   = CPKVectorD::Constant(1, -150.0);
		struc_1.forces   = gen_rand_labels(struc_1.noa * 3);
		struc_1.stresses = PK_VecScale(2.0, gen_rand_labels(6));

		// - Random labels for Structure 2
		struc_2.energy   = CPKVectorD::Constant(1, -145.0);
		struc_2.forces   = gen_rand_labels(struc_2.noa * 3);
		struc_2.stresses = PK_VecScale(2.0, gen_rand_labels(6));
	}

	void TearDown() override {
		delete sparse_gp;
		delete kernel_1;
		delete kernel_2;
		delete descriptor_2;
		KernelTest::TearDown();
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
	double rel_tolerance = 1e-4;

	// std::string filename = "test_sgp_like_grad.csv";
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
		double dyn_tolerance = abs_tolerance + rel_tolerance * std::abs(anal_grad(i));

		// Compare analytical and numerical gradients
		EXPECT_NEAR(anal_grad(i), num_grad, dyn_tolerance)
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

	double tolerance = 1e-10;

	// Assert Log Marginal Likelihoods match
	EXPECT_NEAR(likelihood_standard, likelihood_precomputed, tolerance)
		<< "Log Marginal Likelihood mismatch between standard and precomputed paths!";

	// Assert Gradients match
	ASSERT_EQ(grad_standard.GetDim(), grad_precomputed.GetDim())
		<< "Gradient dimensions do not match!";

	for (int i = 0; i < grad_standard.GetDim(); i++) {
		EXPECT_NEAR(grad_standard(i), grad_precomputed(i), tolerance)
			<< "Gradient mismatch at index " << i;
	}
}