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
#include "../../contrib/Eigen/Dense"



// ------------------------------------------------------------
// Factorization Policies
// ------------------------------------------------------------
// SparseGP can solve for the posterior through more than one factorization, some with and without a cache.
// Each solver path gets a small policy carrying the call itself plus the two things that legitimately
// differ between them, so that the check_* helpers below stay method-agnostic.
//
// NOTE on solution_error(): it bounds the error of ALPHA, a least squares solution, which depends on the
// method. Sigma and R_inv are checked as residuals against inverse_tolerance(), whose bound holds for all methods.

// Householder QR of the tall matrix A, with A^T A = Sigma^-1. The reference path.
struct QRUpdate_Householder {

	void update( CXF_SparseGP & gp ) const { gp.update_matrices_QR(); }

	// Backward stable QR of A keeps alpha at eps * cond2( A ) = eps * sqrt( cond2( Sigma^-1 ) ).
	double solution_error( double cond_M ) const { return DBL_EPSILON * std::sqrt( cond_M ); }

	// Householder does not normalize the sign of R's diagonal.
	bool expects_positive_R_diagonal() const { return false; }
};


// Cholesky of M = A^T A = Sigma^-1 from the KnK cache, alpha then refined with the residual of the tall system.
struct QRUpdate_Cholesky_M {

	void update( CXF_SparseGP & gp ) const { gp.update_matrices_Cholesky_M(); }

	// Forming Sigma^-1 explicitly costs the square root, so alpha lands at eps * cond2( Sigma^-1 ) before the refinement.
	double solution_error( double cond_M ) const { return DBL_EPSILON * cond_M; }

	// Cholesky always produces a positive diagonal.
	bool expects_positive_R_diagonal() const { return true; }
};


// Cholesky of C = I + B^T B with B = D^1/2 Kfu L^-T and L L^T = Kuu + jitter, from the C_mat cache.
struct QRUpdate_Cholesky_C {

	void update( CXF_SparseGP & gp ) const { gp.update_matrices_Cholesky_C(); }

	// Without forming Sigma^-1, alpha keeps the accuracy of the Householder QR.
	double solution_error( double cond_M ) const { return DBL_EPSILON * std::sqrt( cond_M ); }

	// R = LB^T L^T, a product of two Cholesky factors, so its diagonal is positive.
	bool expects_positive_R_diagonal() const { return true; }
};


// The same without the C_mat cache: C formed from Kuf, as for kernels the cache cannot hold and in the fallback of Cholesky_M.
struct QRUpdate_Cholesky_C_uncached {

	void update( CXF_SparseGP & gp ) const { gp.update_matrices_Cholesky_C( true, false ); }

	double solution_error( double cond_M ) const { return DBL_EPSILON * std::sqrt( cond_M ); }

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
	std::vector<CXF_Descriptor*> descriptors;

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

		// For using kernels other than (Normalized)DotProduct, comment-out the KnK and C_mat cache tests!
		// kernel_1 = new CXF_NormalizedDotProduct_ICM(m_IN, sigma, power, icm_coeffs);
		// kernel_2 = new CXF_NormalizedDotProduct_ICM(m_IN, sigma, power, icm_coeffs);

		kernels = {kernel_1, kernel_2};
		descriptors = {descriptor, descriptor_2};

		// Baseline noise hyperparameters
		sigma_e = 0.5;
		sigma_f = 0.1;
		sigma_s = 0.3;

		// Initialize GP
		sparse_gp = new CXF_SparseGP(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);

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

	// Kuf as one matrix: the kernel blocks stacked
	static CPKLAMatrixD stacked_Kuf(const CXF_SparseGP& gp) {
		CPKLAMatrixD Kuf = CPKLAMatrixD::Zero(gp.m_IN, gp.m_n_sparse, gp.m_n_labels);
		int count = 0;
		for (const CPKLAMatrixD& K : gp.m_Kuf_kernels) {
			Kuf.AssignBlock(K, K.GetRows(), gp.m_n_labels, 0, 0, count, 0);
			count += K.GetRows();
		}
		return Kuf;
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

	// A lower bound on cond2( Sigma^-1 ), read off the diagonal of R_inv as update_matrices_Cholesky_M() does.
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

	// cond2 of a symmetric matrix from its eigenvalues, -1 unless it is positive definite.
	// The estimate above can be orders of magnitude lower on larger structures.
	static double condition_number(const CPKLAMatrixD& M) {

		const int n = M.GetRows();
		Eigen::MatrixXd M_eig(n, n);
		for (int i = 0; i < n; i++)
			for (int j = 0; j < n; j++)
				M_eig(i, j) = M(i, j);

		const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(M_eig, Eigen::EigenvaluesOnly).eigenvalues();

		return (ev(0) > 0) ? ev(n - 1) / ev(0) : -1.0;
	}

	// Tolerance for the checks that treat Sigma, or R_inv, as an inverse of Sigma^-1.
	double inverse_tolerance() const {

		const double cond = condition_number( reference_M() );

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

		// The residual constant grows with the dimension, so leave two orders of magnitude margin.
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
		CXF_SparseGP sparse_gp_2(m_IN, kernels, descriptors, sigma_e + 0.5, sigma_f + 0.5, sigma_s + 0.5);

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

		#ifdef PK_NDP_FAST_BRANCH
			// Deviated by up to 1.8e-13 of its value, more than the Kuf it is built from
			double tolerance = 10.0 * fast_branch_tolerance * std::abs(likelihood_1);
		#else
			double tolerance = 1e-10;
		#endif

		EXPECT_NEAR(likelihood_1, likelihood_new, tolerance);
	}


	// ------------------------------------------------------------
	// Likelihood Gradient Stable
	// ------------------------------------------------------------
	// Central Finite Difference check on the log-marginal-likelihood gradient.
	// jitter > 0 replaces the Kuu jitter: at the default 2.5e-9 its sigma derivative is below the tolerance.
	template <typename UpdateMethod>
	void check_likelihood_gradient_stable(UpdateMethod& method, double jitter = -1.0) {

		if (jitter > 0.0)
			sparse_gp->m_Kuu_jitter = jitter;

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR

		method.update(*sparse_gp);

		// Compute analytical gradient
		sparse_gp->compute_likelihood_gradient_stable();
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
	// Likelihood Gradient, Stiff Energy Direction
	// ------------------------------------------------------------
	// A tiny energy noise all but interpolates the energy labels. The complexity part of noise_e dL/dnoise_e,
	// -tr( A^-1 N_e ) with A = Kfu Kuu^-1 Kuf + N, is compared with a dense long-double reference in label space.
	// The trace form tr( Kuf D_e Kfu Sigma ) / noise_e^2 - n_e was off by ~1e-3 here.
	template <typename UpdateMethod>
	void check_likelihood_gradient_stiff_energy(UpdateMethod& method) {

		typedef Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> MatL;

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR

		// The energy noise is the third hyperparameter from the end
		std::vector<double> hyps = sparse_gp->m_hyperparameters;
		const int i_e = (int)hyps.size() - 3;
		hyps[i_e] *= 1.0e-6;
		sparse_gp->set_hyperparameters(hyps);
		method.update(*sparse_gp);

		sparse_gp->compute_likelihood_gradient_stable();

		const int m = sparse_gp->m_n_sparse;
		const int n = sparse_gp->m_n_labels;
		const CPKLAMatrixD Kuf = stacked_Kuf(*sparse_gp);
		const CPKLAMatrixD Kuu = sparse_gp->Kuu_jittered();

		MatL Kuf_L(m, n), Kuu_L(m, m);
		for (int i = 0; i < m; i++) {
			for (int j = 0; j < n; j++)
				Kuf_L(i, j) = Kuf(i, j);
			for (int j = 0; j < m; j++)
				Kuu_L(i, j) = Kuu(i, j);
		}

		// A = Kfu Kuu^-1 Kuf + N, with N = 1 / noise_vector
		MatL A = Kuf_L.transpose() * Eigen::LLT<MatL>(Kuu_L).solve(Kuf_L);
		for (int i = 0; i < n; i++)
			A(i, i) += 1.0L / sparse_gp->m_noise_vector(i);
		const MatL A_inv = Eigen::LLT<MatL>(A).solve(MatL::Identity(n, n));

		// The data-fit part from the GP's own residual, so only the complexity part is compared.
		// Summed per kernel as compute_likelihood_gradient_stable() does: in another order, its round-off
		// times the energy precision exceeds the tolerance on larger structures.
		CPKLAVectorD K_alpha = CPKLAVectorD::Zero(m_IN, n);
		int row = 0;
		for (const CPKLAMatrixD& K : sparse_gp->m_Kuf_kernels) {
			K_alpha = LA_VecAdd(K_alpha, LA_MatVecMul_T(K, sparse_gp->m_alpha.GetSegment(row, K.GetRows())));
			row += K.GetRows();
		}
		const CPKLAVectorD res = LA_VecDiff(sparse_gp->m_y, K_alpha);

		double datafit = 0.0;
		long double complexity = 0.0L;
		for (int i = 0; i < n; i++) {
			if (sparse_gp->m_e_noise_one(i) == 0.0)
				continue;
			datafit += sparse_gp->m_noise_vector(i) * res(i) * res(i);
			complexity -= A_inv(i, i) / sparse_gp->m_noise_vector(i);
		}

		const double grad_e = hyps[i_e] * sparse_gp->m_likelihood_gradient(i_e);

		EXPECT_NEAR(grad_e - datafit, (double)complexity, 1.0e-9)
			<< "Complexity part of the log-space energy noise gradient";
	}


#ifdef UNUSED_CODE
	// The gradient no longer reads the KnK cache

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
#endif // UNUSED_CODE


	// ------------------------------------------------------------
	// Incremental KnK Cache
	// ------------------------------------------------------------
	// The first update_matrices_Cholesky_M() builds the KnK cache, the add/remove functions keep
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
		// add_training_structure() reuses the last frame's dot products in the fast branch
		sparse_gp->InvalidateEnvCaches();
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

		check_alpha_kept_vs_fresh(method, "after remove_sparse_envs()");

		// Dropping frames 0 and 2, which are not adjacent, subtracts their label columns from the cache
		sparse_gp->remove_reference_strucs({0, 2});
		ASSERT_TRUE(sparse_gp->KnK_cache_usable()) << "remove_reference_strucs() cleared the KnK cache";
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after remove_reference_strucs()";
		check_alpha_kept_vs_fresh(method, "after remove_reference_strucs()");

		// Repeated additions and subtractions must not let the cache drift
		for (int cycle = 0; cycle < 5; cycle++) {
			sparse_gp->add_training_structure(*struc_1);
			sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false); // No CUR
			sparse_gp->remove_reference_strucs({sparse_gp->m_n_strucs - 1});
		}
		EXPECT_LT(KnK_cache_deviation(*sparse_gp), tolerance) << "after 5 add/drop cycles";

		// Inserting more than half of the sparse set clears the cache: cut every kernel to 3 environments, then add 6 each
		for (size_t k = 0; k < kernels.size(); k++) {
			std::vector<int> id_discard;
			for (int i = 3; i < sparse_gp->m_Kuu_kernels[k].GetCols(); i++)
				id_discard.push_back(i);
			sparse_gp->remove_sparse_envs(id_discard, (int)k);
		}
		sparse_gp->stack_Kuu();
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
	// Incremental C_mat Cache
	// ------------------------------------------------------------
	// The first update_matrices_Cholesky_C() builds the C_mat cache, the add/remove functions keep it
	// up to date from then on. Its Kuu factors differ from fresh ones by rounding, and B^T and C with them,
	// so the solution is compared: Kfu alpha, Sigma = R_inv R_inv^T and the logdet, against a fresh cache.
	// NOTE: Like the precomputed KnK, this only works with the DotProduct and NormalizedDotProduct kernels.

	static double R_inv_logdet(const CXF_SparseGP& gp) {
		double logdet = 0.0;
		for (int i = 0; i < gp.m_R_inv_diag.GetDim(); i++)
			logdet -= 2.0 * std::log(std::abs(gp.m_R_inv_diag(i)));
		return logdet;
	}

	// Largest entry difference of a and b, relative to the largest entry of b
	static double max_rel_diff(const CPKLAMatrixD& a, const CPKLAMatrixD& b) {
		double scale = 0.0, diff = 0.0;
		for (int i = 0; i < b.GetRows(); i++) {
			for (int j = 0; j < b.GetCols(); j++) {
				scale = std::max(scale, std::abs(b(i, j)));
				diff  = std::max(diff,  std::abs(a(i, j) - b(i, j)));
			}
		}
		return (scale > 0.0) ? (diff / scale) : diff;
	}

	// The solution from the kept cache against the one from a fresh cache. The kept cache is restored afterwards,
	// so the following steps keep updating it.
	template <typename UpdateMethod>
	void check_C_mat_kept_vs_fresh(UpdateMethod& method, const char* where) {

		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "No C_mat cache to compare " << where;

		// The predicted training labels, as alpha itself is ill-determined where environments nearly repeat
		const CPKLAMatrixD Kuf = stacked_Kuf(*sparse_gp);

		method.update(*sparse_gp);
		const CPKLAVectorD pred_kept = LA_MatVecMul_T(Kuf, sparse_gp->m_alpha);
		const CPKLAMatrixD Sigma_kept = LA_MatMatMul_NT(sparse_gp->m_R_inv, sparse_gp->m_R_inv);
		const double logdet_kept = R_inv_logdet(*sparse_gp);

		const std::vector<std::vector<CPKLAMatrixD>> kept_L = sparse_gp->m_C_mat_L;
		const std::vector<CPKLAMatrixD> kept_e = sparse_gp->m_C_mat_e;
		const std::vector<CPKLAMatrixD> kept_f = sparse_gp->m_C_mat_f;
		const std::vector<CPKLAMatrixD> kept_s = sparse_gp->m_C_mat_s;
		const std::vector<CPKLAVectorD> kept_ve = sparse_gp->m_C_vec_e;
		const std::vector<CPKLAVectorD> kept_vf = sparse_gp->m_C_vec_f;
		const std::vector<CPKLAVectorD> kept_vs = sparse_gp->m_C_vec_s;
		const int kept_dropped_last = sparse_gp->m_n_labels_dropped_last;
		const int kept_labels_cached = sparse_gp->m_n_labels_cached;

		sparse_gp->C_mat_cache_clear();
		method.update(*sparse_gp);
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "The update did not rebuild the C_mat cache " << where;

		const double tolerance = solution_tolerance(method);

		const CPKLAVectorD pred_fresh = LA_MatVecMul_T(Kuf, sparse_gp->m_alpha);
		ASSERT_EQ(pred_kept.GetDim(), pred_fresh.GetDim());
		double scale = 0.0, diff = 0.0;
		for (int i = 0; i < pred_fresh.GetDim(); i++) {
			scale = std::max(scale, std::abs(pred_fresh(i)));
			diff  = std::max(diff,  std::abs(pred_kept(i) - pred_fresh(i)));
		}
		EXPECT_LE(diff, tolerance * scale) << "Kfu alpha from the kept C_mat cache differs from the one from a fresh cache " << where;

		EXPECT_LE(max_rel_diff(Sigma_kept, LA_MatMatMul_NT(sparse_gp->m_R_inv, sparse_gp->m_R_inv)), tolerance)
			<< "Sigma from the kept C_mat cache differs from the one from a fresh cache " << where;

		const double logdet_fresh = R_inv_logdet(*sparse_gp);
		EXPECT_NEAR(logdet_kept, logdet_fresh, tolerance * std::max(1.0, std::abs(logdet_fresh)))
			<< "logdet from the kept C_mat cache differs from the one from a fresh cache " << where;

		sparse_gp->m_C_mat_L = kept_L;
		sparse_gp->m_C_mat_e = kept_e;
		sparse_gp->m_C_mat_f = kept_f;
		sparse_gp->m_C_mat_s = kept_s;
		sparse_gp->m_C_vec_e = kept_ve;
		sparse_gp->m_C_vec_f = kept_vf;
		sparse_gp->m_C_vec_s = kept_vs;
		sparse_gp->m_n_labels_dropped_last = kept_dropped_last;
		sparse_gp->m_n_labels_cached = kept_labels_cached;
	}

	// ------------------------------------------------------------
	// Diagonal Blocks of Kuu
	// ------------------------------------------------------------
	// The NDP kernels are zero across types, so Kuu has one diagonal block per type. The ICM kernels
	// couple the types through their coefficients, so each kernel is one block, and the solve must still match QR.
	template <typename UpdateMethod>
	void check_Kuu_diagonal_blocks(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR

		std::vector<int> per_type;
		for (size_t k = 0; k < kernels.size(); k++)
			for (int c : counts((int)k))
				if (c > 0)
					per_type.push_back(c);
		EXPECT_EQ(sparse_gp->Kuu_diagonal_blocks(), per_type) << "NDP kernels: one block per type";

		double sigma = 2.0, power = 2.0;
		CXF_NormalizedDotProduct_ICM icm_1(m_IN, sigma, power, icm_coeffs);
		CXF_NormalizedDotProduct_ICM icm_2(m_IN, sigma, power, icm_coeffs);
		CXF_SparseGP gp(m_IN, {&icm_1, &icm_2}, descriptors, sigma_e, sigma_f, sigma_s);
		gp.add_training_structure(*struc_1);
		gp.add_all_environments(*struc_1, false); // No CUR

		const std::vector<int> per_kernel = {gp.m_Kuu_kernels[0].GetRows(), gp.m_Kuu_kernels[1].GetRows()};
		EXPECT_EQ(gp.Kuu_diagonal_blocks(), per_kernel) << "ICM kernels: one block per kernel";

		method.update(gp);
		const CPKLAVectorD alpha = gp.m_alpha;

		// solution_tolerance() for gp instead of sparse_gp, from the cond2 of its Sigma^-1
		const CPKLAMatrixD Kuf = stacked_Kuf(gp);
		const CPKLAMatrixD M   = LA_MatAdd(gp.Kuu_jittered(),
			LA_MatMatMatMul(Kuf, gp.m_noise_vector.ToDiagonalMatrix(), Kuf.Transpose()));
		const double tolerance = std::max(1.0e-12, 100.0 * method.solution_error(condition_number(M)));

		gp.update_matrices_QR();
		ASSERT_EQ(alpha.GetDim(), gp.m_alpha.GetDim());
		double scale = 0.0, diff = 0.0;
		for (int i = 0; i < alpha.GetDim(); i++) {
			scale = std::max(scale, std::abs(gp.m_alpha(i)));
			diff  = std::max(diff,  std::abs(alpha(i) - gp.m_alpha(i)));
		}
		EXPECT_LE(diff, tolerance * scale) << "alpha of the ICM kernels differs from the one of QR";
	}

	// The same steps as check_incremental_KnK()
	template <typename UpdateMethod>
	void check_incremental_C_mat(UpdateMethod& method) {

		std::vector<int> no_atoms;

		// Frame 0: labels only, so that it can be dropped at the end
		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false); // No CUR

		// Frame 1: all environments. The first update builds the cache.
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_all_environments(*struc_2, false); // No CUR
		method.update(*sparse_gp);
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "The first update did not build the C_mat cache";

		// Frame 2: labels only, so that frames 0 and 2 can be dropped together at the end
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_specific_environments(*struc_2, per_kernel(no_atoms), false); // No CUR
		check_C_mat_kept_vs_fresh(method, "after add_training_structure() of a frame without atom environments");

		// Frame 3: the labels first, then environments of several types, inserted between the old ones
		sparse_gp->add_training_structure(*struc_1);
		check_C_mat_kept_vs_fresh(method, "after add_training_structure()");

		std::vector<int> atoms = {0, 3, 4};
		sparse_gp->add_specific_environments(*struc_1, per_kernel(atoms), false); // No CUR
		check_C_mat_kept_vs_fresh(method, "after add_specific_environments()");

		// The cache is normalized by sigma and the noises, so new hyperparameters leave it valid
		std::vector<double> hyps = sparse_gp->m_hyperparameters;
		for (size_t i = 0; i < hyps.size(); i++)
			hyps[i] *= 1.0 + 0.1 * (i + 1);
		sparse_gp->set_hyperparameters(hyps);
		check_C_mat_kept_vs_fresh(method, "after set_hyperparameters()");

		// Discard a few environments of each kernel, then restack as CUR does
		for (size_t k = 0; k < kernels.size(); k++)
			sparse_gp->remove_sparse_envs({0, 2}, (int)k);
		sparse_gp->stack_Kuu();
		check_C_mat_kept_vs_fresh(method, "after remove_sparse_envs()");

		// Dropping frames 0 and 2, which are not adjacent, subtracts their label columns from the cache,
		// as many as remain, so the cache is kept
		sparse_gp->remove_reference_strucs({0, 2});
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "remove_reference_strucs() cleared the C_mat cache";
		check_C_mat_kept_vs_fresh(method, "after remove_reference_strucs()");

		// Repeated additions and subtractions: the first drop subtracts more label columns than remain, which clears the cache
		for (int cycle = 0; cycle < 5; cycle++) {
			sparse_gp->add_training_structure(*struc_1);
			sparse_gp->add_specific_environments(*struc_1, per_kernel(no_atoms), false); // No CUR
			sparse_gp->remove_reference_strucs({sparse_gp->m_n_strucs - 1});
		}
		EXPECT_FALSE(sparse_gp->C_mat_cache_usable()) << "Subtracting more label columns than remain must clear the C_mat cache";

		method.update(*sparse_gp);
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "The update did not rebuild the C_mat cache";
		check_C_mat_kept_vs_fresh(method, "after 5 add/drop cycles");

		// Cut every kernel to 3 environments: the last rows of the first type, all of the others
		for (size_t k = 0; k < kernels.size(); k++) {
			std::vector<int> id_discard;
			for (int i = 3; i < sparse_gp->m_Kuu_kernels[k].GetCols(); i++)
				id_discard.push_back(i);
			sparse_gp->remove_sparse_envs(id_discard, (int)k);
		}
		sparse_gp->stack_Kuu();
		check_C_mat_kept_vs_fresh(method, "after cutting the sparse sets");

		// Inserting more than half of the sparse set clears the cache
		sparse_gp->add_training_structure(*struc_2);
		sparse_gp->add_all_environments(*struc_2, false); // No CUR
		EXPECT_FALSE(sparse_gp->C_mat_cache_usable()) << "Inserting more than half of the sparse set must clear the C_mat cache";

		method.update(*sparse_gp);
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "The update did not rebuild the C_mat cache";

		// The hooks resume on the rebuilt cache: a small insert keeps it
		std::vector<int> one_atom = {1};
		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_specific_environments(*struc_1, per_kernel(one_atom), false); // No CUR
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "A small insert cleared the C_mat cache";
		check_C_mat_kept_vs_fresh(method, "after a small insert into the rebuilt cache");
	}

	// max_k C_kk of C = I + B^T B with B^T = L^-1 Kuf D^1/2, from the stacked matrices at the current hyperparameters
	double C_max_diagonal_reference(CXF_SparseGP& gp) {
		CPKLAMatrixD L = gp.Kuu_jittered(), unused(m_IN);
		LA_Cholesky_Solve(L, CPKLAMatrixD::Zero(m_IN, L.GetRows(), 0), unused);
		CPKLAMatrixD BT = stacked_Kuf(gp);
		LA_SolveLowerTriangularInPlace(L, BT, 0);
		double c_max = 1.0;
		for (int k = 0; k < BT.GetRows(); k++) {
			double c_kk = 1.0;
			for (int l = 0; l < BT.GetCols(); l++)
				c_kk += gp.m_noise_vector(l) * BT(k, l) * BT(k, l);
			c_max = std::max(c_max, c_kk);
		}
		return c_max;
	}

	// ------------------------------------------------------------
	// Diagonal of C From the C_mat Cache
	// ------------------------------------------------------------
	// The optimizer asks the cache for max C_kk at a trial point before setting it. It must match C formed
	// at those hyperparameters, also when sigma and a noise change.
	template <typename UpdateMethod>
	void check_C_mat_max_diagonal(UpdateMethod& method) {

		sparse_gp->add_training_structure(*struc_1);
		sparse_gp->add_all_environments(*struc_1, false); // No CUR
		method.update(*sparse_gp);
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "The update did not build the C_mat cache";

		const double ref = C_max_diagonal_reference(*sparse_gp);
		EXPECT_GT(ref, 1.0);
		EXPECT_NEAR(sparse_gp->C_mat_max_diagonal(sparse_gp->m_hyperparameters), ref, 1e-10 * ref) << "at the current hyperparameters";

		// Every sigma x 3 and the force noise x 0.1, asked for before they are set
		std::vector<double> hyps = sparse_gp->m_hyperparameters;
		const int nk = sparse_gp->m_n_kernels;
		for (int i = 0; i < nk; i++)
			hyps[i] *= 3.0;
		hyps[nk + 1] *= 0.1;
		const double predicted = sparse_gp->C_mat_max_diagonal(hyps);

		sparse_gp->set_hyperparameters(hyps);
		const double ref_new = C_max_diagonal_reference(*sparse_gp);
		EXPECT_GT(ref_new, ref);
		EXPECT_NEAR(predicted, ref_new, 1e-10 * ref_new) << "at new hyperparameters, asked for before they are set";
	}

	// max |p - p_ref| / max |p_ref| for the predicted training labels p = Kfu alpha of gp
	double prediction_rel_diff(const CXF_SparseGP& gp, const CPKLAVectorD& p_ref) {
		const CPKLAVectorD p = LA_MatVecMul_T(stacked_Kuf(gp), gp.m_alpha);
		double scale = 0.0, diff = 0.0;
		for (int i = 0; i < p_ref.GetDim(); i++) {
			scale = std::max(scale, std::abs(p_ref(i)));
			diff  = std::max(diff,  std::abs(p(i) - p_ref(i)));
		}
		return (scale > 0.0) ? (diff / scale) : diff;
	}

	// The cached per-type factors against Kuu_t / sig^2 + jitter
	double C_mat_factor_error(const CXF_SparseGP& gp) {
		double e = 0.0;
		for (int i = 0; i < gp.m_n_kernels; i++) {
			const double sig = gp.m_kernels[i]->m_kernel_hyperparameters[0];
			int pos = 0;
			for (const CPKLAMatrixD& L : gp.m_C_mat_L[i]) {
				const int n = L.GetRows();
				if (n > 0) {
					const CPKLAMatrixD K = LA_MatAddDiagonalMat(LA_MatScale(1.0 / (sig * sig), gp.m_Kuu_kernels[i].GetBlock(pos, pos, n, n)),
						CPKLAVectorD::Constant(m_IN, n, gp.m_Kuu_jitter));
					e = std::max(e, max_rel_diff(LA_MatMatMul_NT(L, L), K));
				}
				pos += n;
			}
		}
		return e;
	}

	// Kfu alpha from the kept cache, without the cache and from a fresh cache against QR, and the kept factors
	void check_duplicates_vs_QR(CXF_SparseGP& fresh, const char* where) {

		const double tolerance = 1.0e-10;

		sparse_gp->update_matrices_QR();
		const CPKLAVectorD p_qr = LA_MatVecMul_T(stacked_Kuf(*sparse_gp), sparse_gp->m_alpha);

		sparse_gp->update_matrices_Cholesky_C();
		EXPECT_LE(prediction_rel_diff(*sparse_gp, p_qr), tolerance) << "Kfu alpha from the kept C_mat cache differs from QR " << where;
		EXPECT_LE(C_mat_factor_error(*sparse_gp), 1.0e-12) << "The kept factors do not reproduce Kuu / sigma^2 + jitter " << where;

		sparse_gp->update_matrices_Cholesky_C(true, false);
		EXPECT_LE(prediction_rel_diff(*sparse_gp, p_qr), tolerance) << "Kfu alpha without the C_mat cache differs from QR " << where;

		fresh.C_mat_cache_clear();
		fresh.update_matrices_Cholesky_C();
		EXPECT_LE(prediction_rel_diff(fresh, p_qr), tolerance) << "Kfu alpha from a fresh C_mat cache differs from QR " << where;
	}

	// ------------------------------------------------------------
	// Exact Duplicate Environments
	// ------------------------------------------------------------
	// Duplicates make Kuu singular up to the jitter: alpha is ill-determined, Kfu alpha is not. Cholesky_C must match QR
	// through the cache build, further duplicates inserted into the kept cache and a CUR-like removal from it. The tolerance
	// is fixed, as solution_tolerance() grows with the condition number and would check nothing here.
	void check_duplicate_environments(double jitter) {

		// The same calls as sparse_gp, but solved from a fresh cache each time
		CXF_SparseGP fresh(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
		CXF_SparseGP* gps[2] = {sparse_gp, &fresh};
		std::vector<int> atoms = {0, 3, 4};

		for (CXF_SparseGP* gp : gps) {
			gp->m_Kuu_jitter = jitter;
			gp->add_training_structure(*struc_1);
			gp->add_all_environments(*struc_1, false); // No CUR
			gp->add_training_structure(*struc_2);
			gp->add_all_environments(*struc_2, false); // No CUR
			gp->add_training_structure(*struc_2);
			gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // Duplicates, before the cache exists
		}

		bool duplicates = false;
		for (int k = 0; k < sparse_gp->m_n_kernels; k++)
			for (const auto& d : sparse_gp->m_sparse_descriptors[k].m_descriptors)
				duplicates = duplicates || has_duplicate_rows(desc_to_d(d));
		ASSERT_TRUE(duplicates) << "The sparse set holds no exact duplicates";

		check_duplicates_vs_QR(fresh, "after the cache build");

		// A third copy of the same atoms, inserted into the kept cache by the bordered Cholesky
		for (CXF_SparseGP* gp : gps) {
			gp->add_training_structure(*struc_2);
			gp->add_specific_environments(*struc_2, per_kernel(atoms), false); // No CUR
		}
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "Inserting the duplicates cleared the C_mat cache";
		check_duplicates_vs_QR(fresh, "after inserting duplicates into the kept cache");

		// CUR-like removal of every third environment, duplicates among them, through QR_RemoveRows()
		for (CXF_SparseGP* gp : gps) {
			for (int k = 0; k < gp->m_n_kernels; k++) {
				std::vector<int> id_discard;
				for (int i = 1; i < gp->m_Kuu_kernels[k].GetCols(); i += 3)
					id_discard.push_back(i);
				gp->remove_sparse_envs(id_discard, k);
			}
			gp->stack_Kuu();
		}
		ASSERT_TRUE(sparse_gp->C_mat_cache_usable()) << "The removal cleared the C_mat cache";
		check_duplicates_vs_QR(fresh, "after removing environments from the kept cache");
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

					CXF_SparseGP gp(m_IN, kernels, descriptors, sigma_e, sigma_f, sigma_s);
					gp.m_CUR_method = cur_method;
					gp.m_CUR_seq_scores = (seq != 0);
					gp.m_avg_env_per_type.assign(kernels.size(), 0);
					gp.m_min_env_per_type.assign(kernels.size(), 2); // flat cap of two envs per type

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
		// Mixed signs on a Cholesky run therefore mean the Householder path ran instead, which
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
