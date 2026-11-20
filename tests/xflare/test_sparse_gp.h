#ifndef TEST_SPARSE_GP_H
#define TEST_SPARSE_GP_H


#include <gtest/gtest.h>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <random>
#include <string>

#include "test_kernels.h"
#include "../../src/xflare/descriptors/b1.h"
#include "../../src/xflare/descriptors/b3.h"
#include "../../src/xflare/kernels/normalized_dot_product.h"
#include "../../src/xflare/kernels/norm_dot_icm.h"
#include "../../src/xflare/sparse_gp.h"



// ------------------------------------------------------------
// Factorization Policies
// ------------------------------------------------------------
// SparseGP can solve for the posterior through more than one factorization. Each of them
// gets a small policy carrying the call itself plus the two things that legitimately
// differ between them, so that the check_* helpers below stay method-agnostic.
//
// NOTE on solution_error(): the methods differ in their accuracy for ALPHA, which is a least
// squares solution, and NOT for Sigma or R_inv.

// Householder QR of the tall matrix A, with A^T A = Sigma^-1. The reference path.
struct QRUpdate_Householder {

	void update( CXF_SparseGP & gp ) const { gp.update_matrices_QR(); }

	// Backward stable QR of A keeps alpha at eps * cond2( A ) = eps * sqrt( cond2( Sigma^-1 ) ).
	double solution_error( double cond_M ) const { return DBL_EPSILON * std::sqrt( cond_M ); }

	// Householder does not normalize the sign of R's diagonal.
	bool expects_positive_R_diagonal() const { return false; }
};


// One-pass CholeskyQR of M = A^T A = Sigma^-1.
struct QRUpdate_Cholesky {

	void update( CXF_SparseGP & gp ) const { gp.update_matrices_Cholesky(); }

	// Forming Sigma^-1 explicitly costs the square root, so alpha lands at eps * cond2( Sigma^-1 ).
	double solution_error( double cond_M ) const { return DBL_EPSILON * cond_M; }

	// Cholesky always produces a positive diagonal.
	bool expects_positive_R_diagonal() const { return true; }
};



class SparseGPTest : public KernelTest {
protected:
	double sigma_e, sigma_f, sigma_s;
	CPKLAMatrixD icm_coeffs{m_IN};

	CXF_B1* descriptor_2 = nullptr;

	CXF_NormalizedDotProduct* kernel_1 = nullptr;
	CXF_NormalizedDotProduct* kernel_2 = nullptr;

	// CXF_NormalizedDotProduct_ICM* kernel_1 = nullptr;
	// CXF_NormalizedDotProduct_ICM* kernel_2 = nullptr;

	std::vector<CXF_Kernel*> kernels;

	CXF_SparseGP* sparse_gp = nullptr;

	SparseGPTest() = default;
	SparseGPTest( const SparseGPTest & ) = delete;
	SparseGPTest & operator = ( const SparseGPTest & ) = delete;

	void SetUp() override {
		// Run KernelTest SetUP (Structure -> Descriptor (B2))
		KernelTest::SetUp();

		// Initialize a second descriptor (B1)
		int N = 12;
		std::vector<int> settings = {nos, N};
		descriptor_2 = new CXF_B1(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, settings);

		// Initialize a second descriptor (B3)
		// int N    = 4;
		// int lmax = 2;
		// std::vector<int> settings = {nos, N, lmax};
		// descriptor_2 = new CXF_B3(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, settings);

		// Re-initialize structures with two descriptors
		// Structure constructor will automatically compute both descriptors!
		std::vector<CXF_Descriptor*> calcs_2 = {descriptor, descriptor_2};
		// Positions from the KernelTest Setup
		CXF_Structure* old_struc_1 = struc_1;
		CXF_Structure* old_struc_2 = struc_2;
		struc_1 = new CXF_Structure(m_IN, cell, species, old_struc_1->m_positions, cutoff, calcs_2);
		struc_2 = new CXF_Structure(m_IN, cell, species, old_struc_2->m_positions, cutoff, calcs_2);
		delete old_struc_1;
		delete old_struc_2;

		// Setup an ICM coefficients matrix for NDP_ICM kernel
		int n_types = descriptor->compute_struc(*struc_1).m_n_types;
		icm_coeffs = CPKLAMatrixD::Identity(m_IN, n_types, n_types);
		// Set the cross-species coefficients
		for (int i = 0; i < n_types; i++)
			for (int j = 0; j < n_types; j++)
				if (i != j)
					icm_coeffs(i, j) += 0.01;

		// Initialize 2 Kernels (one for each descriptor)
		double sigma = 2.0, power = 2.0; // kernel hyps
		kernel_1 = new CXF_NormalizedDotProduct(m_IN, sigma, power);
		kernel_2 = new CXF_NormalizedDotProduct(m_IN, sigma, power);

		// For using kernels other than (Normalized)DotProduct, comment-out the `PrecomputedKnK` test!
		// kernel_1 = new CXF_NormalizedDotProduct_ICM(m_IN, sigma, power, icm_coeffs);
		// kernel_2 = new CXF_NormalizedDotProduct_ICM(m_IN, sigma, power, icm_coeffs);

		kernels = {kernel_1, kernel_2};

		// Baseline noise hyperparameters
		sigma_e = 0.5;
		sigma_f = 0.1;
		sigma_s = 0.3;

		// Initialize GP
		sparse_gp = new CXF_SparseGP(m_IN, kernels, sigma_e, sigma_f, sigma_s);

		// Attach labels to the structures
		// - Initialize deterministic random number generator
		std::mt19937 rng(42);
		std::uniform_real_distribution<double> dist(-1.0, 1.0);

		// - Helper to generate random force and stress labels
		auto gen_rand_vec = [this, &rng, &dist](int size) {
			CPKLAVectorD vec = CPKLAVectorD::Constant(m_IN, size, 0.0);
			for (int i = 0; i < size; ++i) {
				vec(i) = dist(rng);
			}
			return vec;
		};

		// - Labels for Structure 1 from StructureTest:SetUp()
		struc_1->m_energy   = energy;
		struc_1->m_forces   = forces;
		struc_1->m_stresses = stress;

		// - Labels for Structure 2 (randomly shift Structure 1 labels)
		struc_2->m_energy   = LA_VecAdd(energy, CPKLAVectorD::Constant(m_IN, 1, 15.0));
		struc_2->m_forces   = LA_VecAdd(forces, gen_rand_vec(struc_1->m_noa * 3));
		struc_2->m_stresses = LA_VecAdd(stress, gen_rand_vec(6));

		// - Random labels for Structure 1
		// struc_1->m_energy   = CPKLAVectorD::Constant(m_IN, 1, -150.0);
		// struc_1->m_forces   = gen_rand_vec(struc_1->m_noa * 3);
		// struc_1->m_stresses = LA_VecScale(2.0, gen_rand_vec(6));

		// - Random labels for Structure 2
		// struc_2->m_energy   = CPKLAVectorD::Constant(m_IN, 1, -145.0);
		// struc_2->m_forces   = gen_rand_vec(struc_2->m_noa * 3);
		// struc_2->m_stresses = LA_VecScale(2.0, gen_rand_vec(6));
	}

	void TearDown() override {
		delete sparse_gp;
		delete kernel_1;
		delete kernel_2;
		delete descriptor_2;
		KernelTest::TearDown();
	}

	// Helper Functions -------------------------------------------

	// Kuf as one matrix: m_Kuf itself, or the kernel blocks stacked when PK_XFLARE_NO_KUF drops it
	static CPKLAMatrixD stacked_Kuf(const CXF_SparseGP& gp) {
	#ifdef PK_XFLARE_NO_KUF
		CPKLAMatrixD Kuf = CPKLAMatrixD::Zero(gp.m_IN, gp.m_n_sparse, gp.m_n_labels);
		int count = 0;
		for (const CPKLAMatrixD& K : gp.m_Kuf_kernels) {
			Kuf.AssignBlock(K, K.GetRows(), gp.m_n_labels, 0, 0, count, 0);
			count += K.GetRows();
		}
		return Kuf;
	#else
		return gp.m_Kuf;
	#endif
	}

	// Sparse envs per-atom-type for one kernel
	std::vector<int> counts(int k) const {
		return sparse_gp->m_sparse_descriptors[k].m_n_clusters_by_type;
	}

	// The same atom list for every kernel (add_specific/mix_environments take one per kernel)
	std::vector<std::vector<int>> per_kernel(const std::vector<int>& atoms) const {
		return std::vector<std::vector<int>>(kernels.size(), atoms);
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
	static int first_atom_of_type(const CXF_Structure& s, int type) {
		for (size_t i = 0; i < s.m_species.size(); i++)
			if (s.m_species[i] == type)
				return (int)i;
		return -1;
	}

	// The indices of all atoms of the given type
	static std::vector<int> atoms_of_type(const CXF_Structure& s, int type) {
		std::vector<int> atoms;
		for (size_t i = 0; i < s.m_species.size(); i++)
			if (s.m_species[i] == type)
				atoms.push_back((int)i);
		return atoms;
	}

	// Whether row `ia` of `a` and row `ib` of `b` hold identical entries
	static bool rows_equal(const CPKLAMatrixD& a, int ia, const CPKLAMatrixD& b, int ib) {
		if (a.GetCols() != b.GetCols())
			return false;
		for (int c = 0; c < a.GetCols(); c++)
			if (a(ia, c) != b(ib, c))
				return false;
		return true;
	}

	// Do the two matrices hold the same rows, ignoring order?
	static bool same_row_multiset(const CPKLAMatrixD& a, const CPKLAMatrixD& b) {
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
	static int count_rows_equal_to(const CPKLAMatrixD& a, const CPKLAMatrixD& b, int ib) {
		int count = 0;
		for (int ia = 0; ia < a.GetRows(); ia++)
			if (rows_equal(a, ia, b, ib))
				count++;
		return count;
	}

	// Does the matrix hold two identical rows?
	static bool has_duplicate_rows(const CPKLAMatrixD& a) {
		for (int i = 0; i < a.GetRows(); i++)
			for (int j = i + 1; j < a.GetRows(); j++)
				if (rows_equal(a, i, a, j))
					return true;
		return false;
	}

	// Reference Quantities ---------------------------------------

	// Rebuild  Sigma^-1 = Kuu + Kuu_jitter * sigma_k^2 * I + Kuf * diag( noise_vector ) * Kuf^T  from the raw inputs.
	// sigma_k is the signal amplitude of the kernel that owns the sparse env.
	CPKLAMatrixD reference_M() const {
		CPKLAVectorD jitter( m_IN, sparse_gp->m_Kuu.GetRows() );
		int row = 0;
		for (size_t k = 0; k < kernels.size(); k++) {
			const double sig = kernels[k]->m_kernel_hyperparameters[0];
			for (int i = 0; i < sparse_gp->m_Kuu_kernels[k].GetRows(); i++)
				jitter( row++ ) = sparse_gp->m_Kuu_jitter * sig * sig;
		}
		const CPKLAMatrixD Kuf = stacked_Kuf(*sparse_gp);
		return LA_MatAdd(
			LA_MatAdd( sparse_gp->m_Kuu, jitter.ToDiagonalMatrix() ),
			LA_MatMatMatMul( Kuf, sparse_gp->m_noise_vector.ToDiagonalMatrix(),
				Kuf.Transpose() ) );
	}

	// A lower bound on cond2( Sigma^-1 ), read off the diagonal of R_inv as update_matrices_Cholesky() does.
	// Returns -1 when the estimate is unavailable, i.e. a zero on the diagonal.
	double condition_estimate() const {

		double dmin = 1.0e300;
		double dmax = 0.0;

		for (int i = 0; i < sparse_gp->m_R_inv_diag.GetDim(); i++) {
			const double d = std::abs( sparse_gp->m_R_inv_diag(i) );
			if (d < dmin)
				dmin = d;
			if (d > dmax)
				dmax = d;
		}

		return (dmin > 0) ? (dmax/dmin)*(dmax/dmin) : -1.0;
	}

	// Tolerance for the checks that treat Sigma, or R_inv, as an inverse of Sigma^-1.
	double inverse_tolerance() const {

		const double cond = condition_estimate();

		/*
		const ::testing::TestInfo * const test_info = ::testing::UnitTest::GetInstance()->current_test_info();

		std::string filename = "test_sgp_condition.csv";
		std::ofstream out_file(filename, std::ios::app);
		out_file << std::scientific << std::setprecision(6);
		out_file << (test_info ? test_info->test_suite_name() : "?") << "."
			<< (test_info ? test_info->name() : "?")
			<< ", " << cond << ", " << cond * DBL_EPSILON << "\n";
		out_file.close();
		*/

		if (cond < 0)
			return 1.0e-12;

		// The bound above is a lower bound and the residual constant grows with the dimension,
		// so leave two orders of magnitude margin.
		return std::max( 1.0e-12, 100.0 * DBL_EPSILON * cond );
	}

	// Tolerance for checks on alpha. Unlike Sigma, alpha is a least squares solution, so its
	// accuracy does depend on which factorization produced it.
	template <typename UpdateMethod>
	double solution_tolerance(UpdateMethod& method) const {
		return std::max( 1.0e-12, 100.0 * method.solution_error( condition_estimate() ) );
	}


	// ------------------------------------------------------------
	// Matrix Dimensionality
	// ------------------------------------------------------------
	// Verifies that matrices stay completely empty until explicitly updated, and that
	// adding selected subsets of environments properly sizes the Kuu and R_inv matrices
	// based on the total number of clusters.
	template <typename UpdateMethod>
	void check_mat_update_and_dimension(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);

		// Before matrix update, global matrices should be uninitialized
		EXPECT_EQ(sparse_gp->m_R_inv.GetRows(), 0) << "Uninitialized R_inv matrix is not empty!";
		//EXPECT_EQ(sparse_gp->m_Kuu_inverse.GetRows(), 0) << "Uninitialized Kuu_inverse matrix is not empty!";

		// Add specified subset of environments
		std::vector<int> atoms = {0, 2, 4};
		sparse_gp->add_specific_environments(*struc_1, per_kernel(atoms), false); // No CUR
		method.update(*sparse_gp);

		// The total number of sparse envs should be the sum of clusters across all kernels
		int sparse_size = sparse_gp->m_sparse_descriptors[0].m_n_clusters +
						  sparse_gp->m_sparse_descriptors[1].m_n_clusters;

		EXPECT_EQ(sparse_gp->m_R_inv.GetRows(), sparse_size) << "Incorrect R_inv matrix dimensionality!";

		// Kuu_inverse is deliberately not built by update_matrices_QR/Cholesky() anymore: predict_DTC()
		// uses the L_inv factor instead, and the compute_likelihood*() variants build their own
		// local copy. The member is commented out.
		//EXPECT_EQ(sparse_gp->m_Kuu_inverse.GetRows(), 0) << "Kuu_inverse matrix should not be built!";
	}


	// ------------------------------------------------------------
	// Positive Variances
	// ------------------------------------------------------------
	// Constructs a GP on Structure 1, and predicts the energy/forces/stress
	// uncertainties on Structure 2. Variances and cluster uncertainties must
	// be strictly positive.
	template <typename UpdateMethod>
	void check_positive_uncertainties(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR
		method.update(*sparse_gp);

		// Predict variances on Structure 2
		sparse_gp->predict_DTC(*struc_2); // or predict_SOR()

		// Check that variances on all labels are positive
		int size = struc_2->m_variance_efs.GetDim();
		for (int i = 0; i < size; i++)
			EXPECT_GE(struc_2->m_variance_efs(i), 0.0) << "Negative variance at index " << i;

		// Compute cluster uncertainties
		std::vector<CPKLAVectorD> cluster_variances = sparse_gp->compute_cluster_uncertainties(*struc_2);

		for (int i = 0; i < (int)cluster_variances.size(); i++)
			for (int j = 0; j < cluster_variances[i].GetDim(); j++)
				EXPECT_GE(cluster_variances[i](j), 0.0)
					<< "Negative cluster variance at (" << i << "," << j << ")";
	}


	// ------------------------------------------------------------
	// Uncertainty Sorting
	// ------------------------------------------------------------
	// Verifies that the index sorting function produces a strictly monotonically
	// decreasing list of uncertainties.
	template <typename UpdateMethod>
	void check_sort_clusters_by_uncertainty(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR
		method.update(*sparse_gp);

		// Calculate and sort uncertainties for Structure 2
		std::vector<CPKLAVectorD> variances;
		std::vector<std::vector<int>> sorted_indices = sparse_gp->sort_clusters_by_uncertainty(*struc_2, variances);

		// Ensure we got a sorting array for each kernel
		ASSERT_EQ(sorted_indices.size(), kernels.size());
		ASSERT_EQ(variances.size(),      kernels.size());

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
			}
		}
	}


	// ------------------------------------------------------------
	// Set Hyperparameters
	// ------------------------------------------------------------
	template <typename UpdateMethod>
	void check_set_hyperparameters(UpdateMethod& method) {

		// GP1
		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR
		method.update(*sparse_gp);
		sparse_gp->compute_likelihood_stable();

		double likelihood_1 = sparse_gp->m_log_marginal_likelihood;

		// Initialize a second GP with different noise hyperparameters
		CXF_SparseGP sparse_gp_2(m_IN, kernels, sigma_e + 0.5, sigma_f + 0.5, sigma_s + 0.5);

		sparse_gp_2.add_training_structure(*struc_1);
		sparse_gp_2.add_all_environments(*struc_1, false); // No CUR
		method.update(sparse_gp_2);
		sparse_gp_2.compute_likelihood_stable();

		double likelihood_2 = sparse_gp_2.m_log_marginal_likelihood;

		EXPECT_NE(likelihood_1, likelihood_2);

		// Set GP2 hyperparameters equal to GP1
		std::vector<double> gp1_hyps = sparse_gp->m_hyperparameters;
		sparse_gp_2.set_hyperparameters(gp1_hyps);

		method.update(sparse_gp_2);
		sparse_gp_2.compute_likelihood_stable();

		double likelihood_new = sparse_gp_2.m_log_marginal_likelihood;

		double tolerance = 1e-10;

		EXPECT_NEAR(likelihood_1, likelihood_new, tolerance);
	}


	// ------------------------------------------------------------
	// Likelihood Gradient Stable
	// ------------------------------------------------------------
	// Central Finite Difference check on the log-marginal-likelihood gradient.
	template <typename UpdateMethod>
	void check_likelihood_gradient_stable(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR

		method.update(*sparse_gp);

		// Compute analytical gradient
		sparse_gp->compute_likelihood_gradient_stable(false); // No precomputed KnK
		CPKLAVectorD anal_grad = sparse_gp->m_likelihood_gradient;

		// Setup Finite Difference
		std::vector<double> base_hyps = sparse_gp->m_hyperparameters;

		ASSERT_EQ(anal_grad.GetDim(), base_hyps.size())
			<< "Gradient dimension mismatch!";

		double delta         = 1e-4;
		double abs_tolerance = 1e-5;
		double rel_tolerance = 1e-3;

		// The central difference divides by 2*delta, so any error in the likelihood surfaces
		// in the numerical gradient amplified by ~1/delta.
		// Without this term the check stops being a gradient test and becomes a conditioning
		// test. The analytical gradient itself carries no such amplification.
		double solve_error = method.solution_error( condition_estimate() );

		// Loop over every hyperparameter (Kernels + Noises)
		for (size_t i = 0; i < base_hyps.size(); i++) {

			// Forward step
			std::vector<double> hyps_frwd = base_hyps;
			hyps_frwd[i] += delta;
			sparse_gp->set_hyperparameters(hyps_frwd);
			method.update(*sparse_gp);
			sparse_gp->compute_likelihood_stable();
			double likelihood_frwd = sparse_gp->m_log_marginal_likelihood;

			// Backward step
			std::vector<double> hyps_bkwd = base_hyps;
			hyps_bkwd[i] -= delta;
			sparse_gp->set_hyperparameters(hyps_bkwd);
			method.update(*sparse_gp);
			sparse_gp->compute_likelihood_stable();
			double likelihood_bkwd = sparse_gp->m_log_marginal_likelihood;

			// Central Finite Difference
			double num_grad = (likelihood_frwd - likelihood_bkwd) / (2.0 * delta);

			// Compute a dynamic tolerance (some gradient values are very large!), including the
			// noise floor the central difference lifts out of the likelihood
			double fd_noise  = std::abs(likelihood_frwd) * solve_error / delta;
			double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_grad(i)) + fd_noise;

			// Compare analytical and numerical gradients
			EXPECT_NEAR(anal_grad(i), num_grad, tolerance)
				<< "Gradient mismatch on hyperparameter index " << i;
		}
	}


	// ------------------------------------------------------------
	// Precomputed KnK
	// ------------------------------------------------------------
	// Verifies that the `precomputed_KnK` optimization yields the exact same
	// log-marginal-likelihood and gradients as the standard path.
	// NOTE: This test only works with the DotProduct and NormalizedDotProduct kernels.
	template <typename UpdateMethod>
	void check_precomputed_KnK(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR

		method.update(*sparse_gp);

		// Precompute the KnK matrices
		sparse_gp->precompute_KnK();

		// Standard path (precomputed_KnK = false)
		sparse_gp->compute_likelihood_gradient_stable(false);
		double likelihood_standard = sparse_gp->m_log_marginal_likelihood;
		CPKLAVectorD grad_standard = sparse_gp->m_likelihood_gradient;

		// Precomputed path (precomputed_KnK = true)
		sparse_gp->compute_likelihood_gradient_stable(true);
		double likelihood_precomputed = sparse_gp->m_log_marginal_likelihood;
		CPKLAVectorD grad_precomputed = sparse_gp->m_likelihood_gradient;

		double tolerance = 1e-5;

		// Assert Log Marginal Likelihoods match
		EXPECT_NEAR(likelihood_standard, likelihood_precomputed, tolerance)
			<< "Log Marginal Likelihood mismatch between standard and precomputed paths!";

		// Assert Gradients match
		ASSERT_EQ(grad_standard.GetDim(), grad_precomputed.GetDim())
			<< "Gradient dimensions do not match!";

		for (int i = 0; i < grad_standard.GetDim(); i++)
			EXPECT_NEAR(grad_standard(i), grad_precomputed(i), tolerance)
				<< "Gradient mismatch at index " << i;
	}


	// ------------------------------------------------------------
	// Incremental KnK Cache
	// ------------------------------------------------------------
	// The first update_matrices_Cholesky() builds the KnK cache, the add/remove functions keep
	// it up to date from then on. After every step it must match a cache built from scratch.
	// NOTE: Like the precomputed KnK, this only works with the DotProduct and NormalizedDotProduct kernels.

	// Largest deviation of gp's KnK cache from a fresh precompute_KnK(), relative to the largest entry of each block.
	// The kept cache is restored afterwards, so the following steps keep updating it.
	double KnK_cache_deviation(CXF_SparseGP& gp) {

		const std::vector<CPKLAMatrixD> kept_e = gp.m_Kuf_e_noise_Kfu;
		const std::vector<CPKLAMatrixD> kept_f = gp.m_Kuf_f_noise_Kfu;
		const std::vector<CPKLAMatrixD> kept_s = gp.m_Kuf_s_noise_Kfu;

		gp.precompute_KnK();

		const std::vector<const std::vector<CPKLAMatrixD>*> kept  = {&kept_e, &kept_f, &kept_s};
		const std::vector<const std::vector<CPKLAMatrixD>*> fresh = {&gp.m_Kuf_e_noise_Kfu, &gp.m_Kuf_f_noise_Kfu, &gp.m_Kuf_s_noise_Kfu};

		double deviation = 0.0;

		for (size_t c = 0; c < kept.size(); c++) {

			EXPECT_EQ(kept[c]->size(), fresh[c]->size()) << "Number of KnK blocks differs";
			if (kept[c]->size() != fresh[c]->size())
				return 1.0e300;

			for (size_t b = 0; b < kept[c]->size(); b++) {

				const CPKLAMatrixD& A = (*kept[c])[b];
				const CPKLAMatrixD& B = (*fresh[c])[b];

				EXPECT_EQ(A.GetRows(), B.GetRows()) << "Rows of KnK block " << b << " differ";
				EXPECT_EQ(A.GetCols(), B.GetCols()) << "Columns of KnK block " << b << " differ";
				if ((A.GetRows() != B.GetRows()) || (A.GetCols() != B.GetCols()))
					return 1.0e300;

				double scale = 0.0, diff = 0.0;
				for (int i = 0; i < B.GetRows(); i++) {
					for (int j = 0; j < B.GetCols(); j++) {
						scale = std::max(scale, std::abs(B(i, j)));
						diff  = std::max(diff,  std::abs(A(i, j) - B(i, j)));
					}
				}

				if (scale > 0.0)
					deviation = std::max(deviation, diff / scale);
				else if (diff > 0.0)
					return 1.0e300;
			}
		}

		gp.m_Kuf_e_noise_Kfu = kept_e;
		gp.m_Kuf_f_noise_Kfu = kept_f;
		gp.m_Kuf_s_noise_Kfu = kept_s;

		return deviation;
	}

	template <typename UpdateMethod>
	void check_incremental_KnK(UpdateMethod& method) {

		const double tolerance = 1.0e-12;
		std::vector<int> no_atoms;

		// Frame 0: labels only, so that it can be dropped at the end
		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false); // No CUR

		// Frame 1: all environments. The first update builds the cache.
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_all_environments(*struc_2, false); // No CUR
		method.update(*sparse_gp);
		ASSERT_TRUE(sparse_gp->KnK_cache_usable()) << "The first update did not build the KnK cache";

		// Frame 2: labels only, so that frames 0 and 2 can be dropped together at the end
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(no_atoms), false); // No CUR
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after add_training_structure() of a frame without atom environments";

		// Frame 3: the labels first, then environments of several types, inserted between the old ones
		sparse_gp->add_training_structure(*struc_1);
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after add_training_structure()";

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_specific_environments(*struc_1, per_kernel(atoms), false); // No CUR
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after add_specific_environments()";

		// The cache holds Kuf * N * Kfu / sig^4, so new hyperparameters leave it valid
		std::vector<double> hyps = sparse_gp->m_hyperparameters;
		for (size_t i = 0; i < hyps.size(); i++)
			hyps[i] *= 1.0 + 0.1 * (i + 1);
		sparse_gp->set_hyperparameters(hyps);
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after set_hyperparameters()";

		// Discard a few environments of each kernel, then restack as CUR does
		for (size_t k = 0; k < kernels.size(); k++) {
			sparse_gp->remove_sparse_envs({0, 2}, (int)k);
			EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after remove_sparse_envs() of kernel " << k;
		}
		sparse_gp->stack_Kuu();
		#ifndef PK_XFLARE_NO_KUF
			sparse_gp->stack_Kuf();
		#endif

		check_alpha_kept_vs_fresh(method, "after remove_sparse_envs()");

		// Dropping frames 0 and 2, which are not adjacent, subtracts their label columns from the cache
		sparse_gp->remove_reference_strucs({0, 2});
		#ifndef PK_XFLARE_NO_KUF
			sparse_gp->stack_Kuf();
		#endif
		ASSERT_TRUE(sparse_gp->KnK_cache_usable()) << "remove_reference_strucs() cleared the KnK cache";
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after remove_reference_strucs()";
		check_alpha_kept_vs_fresh(method, "after remove_reference_strucs()");

		// Repeated additions and subtractions must not let the cache drift
		for (int cycle = 0; cycle < 5; cycle++) {
			sparse_gp->add_training_structure(*struc_1);
			sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false); // No CUR
			sparse_gp->remove_reference_strucs({sparse_gp->m_n_strucs - 1});
		}
		#ifndef PK_XFLARE_NO_KUF
			sparse_gp->stack_Kuf();
		#endif
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after 5 add/drop cycles";

		// Inserting more than half of the sparse set clears the cache: cut every kernel to 3 environments, then add 6 each
		for (size_t k = 0; k < kernels.size(); k++) {
			std::vector<int> id_discard;
			for (int i = 3; i < sparse_gp->m_Kuu_kernels[k].GetCols(); i++)
				id_discard.push_back(i);
			sparse_gp->remove_sparse_envs(id_discard, (int)k);
		}
		sparse_gp->stack_Kuu();
		#ifndef PK_XFLARE_NO_KUF
			sparse_gp->stack_Kuf();
		#endif
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after cutting the sparse sets";

		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_all_environments(*struc_2, false); // No CUR
		EXPECT_FALSE(sparse_gp->KnK_cache_usable()) << "Inserting more than half of the sparse set must clear the KnK cache";

		method.update(*sparse_gp);
		ASSERT_TRUE(sparse_gp->KnK_cache_usable()) << "The update did not rebuild the KnK cache";

		// The hooks resume on the rebuilt cache: a small insert keeps it
		std::vector<int> one_atom = {1};
		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_specific_environments(*struc_1, per_kernel(one_atom), false); // No CUR
		ASSERT_TRUE(sparse_gp->KnK_cache_usable()) << "A small insert cleared the KnK cache";
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after a small insert into the rebuilt cache";
	}

	// The solution from the kept cache matches the one from a fresh cache. Leaves the fresh cache in place.
	template <typename UpdateMethod>
	void check_alpha_kept_vs_fresh(UpdateMethod& method, const char* where) {

		method.update(*sparse_gp);
		const CPKLAVectorD alpha_kept = sparse_gp->m_alpha;

		sparse_gp->KnK_cache_clear();
		method.update(*sparse_gp);
		const CPKLAVectorD alpha_fresh = sparse_gp->m_alpha;

		ASSERT_EQ(alpha_kept.GetDim(), alpha_fresh.GetDim());
		double scale = 0.0, diff = 0.0;
		for (int i = 0; i < alpha_fresh.GetDim(); i++) {
			scale = std::max(scale, std::abs(alpha_fresh(i)));
			diff  = std::max(diff,  std::abs(alpha_kept(i) - alpha_fresh(i)));
		}
		EXPECT_LE(diff, solution_tolerance(method) * scale) << "alpha from the kept KnK cache differs from the one from a fresh cache, " << where;
	}


	// ------------------------------------------------------------
	// CUR Scoring From the KnK Cache
	// ------------------------------------------------------------
	// CUR with KnK scoring takes KnK from the cache when it is kept. It must discard the same
	// environments as when it computes KnK from Kuf.
	template <typename UpdateMethod>
	void check_CUR_KnK_from_cache(UpdateMethod& method) {

		for (int cur_method : {XFLARE_CUR_KNK, XFLARE_CUR_KUU_KNK}) {
			for (int seq = 0; seq <= 1; seq++) {

				std::vector<std::vector<int> > counts_cache[2];
				std::vector<CPKLAMatrixD> Kuu_cache[2];

				for (int cached = 0; cached <= 1; cached++) {

					CXF_SparseGP gp(m_IN, kernels, sigma_e, sigma_f, sigma_s);
					gp.m_CUR_method = cur_method;
					gp.m_CUR_seq_scores = (seq != 0);
					gp.m_avg_env_per_type = 0;
					gp.m_min_env_per_type = 2; // flat cap of two envs per type

					gp.add_training_structure(*struc_1);
					gp.add_all_environments(*struc_1, false); // No CUR
					method.update(gp);
					if (cached == 0)
						gp.KnK_cache_clear();
					ASSERT_EQ(gp.KnK_cache_usable(), cached != 0);

					gp.add_training_structure(*struc_2);
					gp.add_all_environments(*struc_2, false); // No CUR
					// Exactly half of the sparse set is new, so the insert keeps the cache
					ASSERT_EQ(gp.KnK_cache_usable(), cached != 0) << "The insert changed whether the KnK cache is kept";
					gp.run_CUR();

					for (size_t k = 0; k < kernels.size(); k++) {
						counts_cache[cached].push_back(gp.m_sparse_descriptors[k].m_n_clusters_by_type);
						Kuu_cache[cached].push_back(gp.m_Kuu_kernels[k]);
					}
				}

				for (size_t k = 0; k < kernels.size(); k++) {
					EXPECT_EQ(counts_cache[0][k], counts_cache[1][k])
						<< "CUR method " << cur_method << " (seq " << seq << "), kernel " << k << ": different per-type counts with the KnK cache";
					ASSERT_EQ(Kuu_cache[0][k].GetRows(), Kuu_cache[1][k].GetRows());
					for (int i = 0; i < Kuu_cache[0][k].GetRows(); i++)
						for (int j = 0; j < Kuu_cache[0][k].GetCols(); j++)
							EXPECT_DOUBLE_EQ(Kuu_cache[0][k](i, j), Kuu_cache[1][k](i, j))
								<< "CUR method " << cur_method << " (seq " << seq << "), kernel " << k << ": different atom environments kept with the KnK cache";
				}
			}
		}
	}


	// ------------------------------------------------------------
	// Sigma is the Posterior Covariance
	// ------------------------------------------------------------
	// Sigma must be the inverse of Sigma^-1 = Kuu + jitter*sigma_k^2*I + Kuf * D * Kuf^T, rebuilt
	// here independently of the factorization. This is the check that catches a factor
	// that sits at the wrong power, e.g. a Sigma that comes out as Sigma^2.
	template <typename UpdateMethod>
	void check_sigma_is_inverse(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR

		method.update(*sparse_gp);

		const CPKLAMatrixD M     = reference_M();
		const CPKLAMatrixD Sigma = LA_MatMatMul_NT(sparse_gp->m_R_inv, sparse_gp->m_R_inv); // As compute_likelihood_gradient_stable() forms it
		const CPKLAMatrixD prod  = LA_MatMatMul(Sigma, M);

		ASSERT_EQ(prod.GetRows(), M.GetRows()) << "Sigma has the wrong dimensionality!";
		ASSERT_EQ(prod.GetCols(), M.GetCols()) << "Sigma has the wrong dimensionality!";

		// The target is the identity, so an absolute tolerance is the right measure here.
		// It follows the conditioning rather than the factorization.
		double tolerance = inverse_tolerance();

		for (int i = 0; i < prod.GetRows(); i++)
			for (int j = 0; j < prod.GetCols(); j++)
				EXPECT_NEAR(prod(i, j), (i == j) ? 1.0 : 0.0, tolerance)
					<< "Sigma * Sigma^-1 is not the identity at (" << i << "," << j << ")";
	}


	// ------------------------------------------------------------
	// Alpha Solves the Normal Equations
	// ------------------------------------------------------------
	// alpha is the posterior mean weight vector, so it must satisfy
	// Sigma^-1 * alpha = Kuf * D * y.
	template <typename UpdateMethod>
	void check_alpha_solves_normal_equations(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR

		method.update(*sparse_gp);

		const CPKLAMatrixD M   = reference_M();
		const CPKLAVectorD rhs = LA_MatVecMul(stacked_Kuf(*sparse_gp), LA_VecVecCWMul(sparse_gp->m_noise_vector, sparse_gp->m_y));
		const CPKLAVectorD lhs = LA_MatVecMul(M, sparse_gp->m_alpha);

		ASSERT_EQ(lhs.GetDim(), rhs.GetDim()) << "alpha has the wrong dimensionality!";

		double abs_tolerance = solution_tolerance(method);
		double rel_tolerance = solution_tolerance(method);

		for (int i = 0; i < rhs.GetDim(); i++) {

			// The right hand side carries the scale of the labels, so the tolerance follows it
			double tolerance = abs_tolerance + rel_tolerance * std::abs(rhs(i));

			EXPECT_NEAR(lhs(i), rhs(i), tolerance)
				<< "alpha does not solve the normal equations at index " << i;
		}
	}


	// ------------------------------------------------------------
	// R_inv Inverts the Triangular Factor
	// ------------------------------------------------------------
	// R_inv is what the SoR variances are computed from, so it must be the inverse of the
	// upper triangular R with R^T R = Sigma^-1.
	template <typename UpdateMethod>
	void check_r_inv_factorizes_M(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR

		method.update(*sparse_gp);

		const int n = sparse_gp->m_Kuu.GetRows();

		// R_inv must actually have been written
		ASSERT_EQ(sparse_gp->m_R_inv.GetRows(), n) << "R_inv was not built!";
		ASSERT_EQ(sparse_gp->m_R_inv.GetCols(), n) << "R_inv is not square!";

		// The inverse of an upper triangular matrix is upper triangular
		for (int i = 0; i < n; i++)
			for (int j = 0; j < i; j++)
				EXPECT_DOUBLE_EQ(sparse_gp->m_R_inv(i, j), 0.0)
					<< "R_inv is not upper triangular at (" << i << "," << j << ")";

		// R^T R = Sigma^-1, hence R_inv^T * Sigma^-1 * R_inv = I.
		const CPKLAMatrixD M    = reference_M();
		const CPKLAMatrixD prod = LA_MatMatMatMul_TNN(sparse_gp->m_R_inv, M, sparse_gp->m_R_inv);

		// Follows the conditioning rather than the factorization
		double tolerance = inverse_tolerance();

		for (int i = 0; i < n; i++)
			for (int j = 0; j < n; j++)
				EXPECT_NEAR(prod(i, j), (i == j) ? 1.0 : 0.0, tolerance)
					<< "R_inv^T * Sigma^-1 * R_inv is not the identity at (" << i << "," << j << ")";

		// Cholesky always yields a positive diagonal, Householder does not normalize the sign.
		// Mixed signs on a Cholesky run therefore mean Cholesky_Stuff() failed and
		// update_matrices_Cholesky() silently fell back to the Householder path, which
		// would leave every check above passing without the Cholesky path being exercised.
		if (method.expects_positive_R_diagonal()) {
			for (int i = 0; i < sparse_gp->m_R_inv_diag.GetDim(); i++)
				EXPECT_GT(sparse_gp->m_R_inv_diag(i), 0.0)
					<< "R_inv diagonal not positive at " << i
					<< " -- CholeskyQR fell back to the Householder path";
		}
	}
};



#endif
