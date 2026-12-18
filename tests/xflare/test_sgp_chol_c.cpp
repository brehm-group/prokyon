#include <gtest/gtest.h>

#include "test_sparse_gp.h"



class SparseGPCholeskyCTest : public SparseGPTest {
protected:
	QRUpdate_Cholesky_C method;
};


// Definitional checks ----------------------------------------

TEST_F(SparseGPCholeskyCTest, SigmaIsInverse) {
	check_sigma_is_inverse(method);
}


TEST_F(SparseGPCholeskyCTest, AlphaSolvesNormalEquations) {
	check_alpha_solves_normal_equations(method);
}


TEST_F(SparseGPCholeskyCTest, RInvFactorizesSigmaInv) {
	check_r_inv_factorizes_M(method);
}


// Behavioural checks -----------------------------------------

TEST_F(SparseGPCholeskyCTest, MatUpdateAndDimension) {
	check_mat_update_and_dimension(method);
}


TEST_F(SparseGPCholeskyCTest, PositiveUncertainties) {
	check_positive_uncertainties(method);
}


TEST_F(SparseGPCholeskyCTest, SortClustersByUncertainty) {
	check_sort_clusters_by_uncertainty(method);
}


TEST_F(SparseGPCholeskyCTest, SetHyperparameters) {
	check_set_hyperparameters(method);
}


TEST_F(SparseGPCholeskyCTest, LikelihoodGradientStable) {
	check_likelihood_gradient_stable(method);
}


TEST_F(SparseGPCholeskyCTest, LikelihoodGradientLargeJitter) {
	check_likelihood_gradient_stable(method, 1.0e-2);
}


TEST_F(SparseGPCholeskyCTest, LikelihoodGradientStiffEnergy) {
	check_likelihood_gradient_stiff_energy(method);
}


#ifdef UNUSED_CODE
TEST_F(SparseGPCholeskyCTest, PrecomputedKnK) {
	check_precomputed_KnK(method);
}
#endif


TEST_F(SparseGPCholeskyCTest, IncrementalCMatCache) {
	check_incremental_C_mat(method);
}


TEST_F(SparseGPCholeskyCTest, CMatMaxDiagonal) {
	check_C_mat_max_diagonal(method);
}


TEST_F(SparseGPCholeskyCTest, DuplicateEnvironments) {
	check_duplicate_environments(sparse_gp->m_Kuu_jitter);
}


TEST_F(SparseGPCholeskyCTest, DuplicateEnvironmentsTinyJitter) {
	// Far below the default 2.5e-9, but above the few-ulp round-off between the copies' kernel entries
	check_duplicate_environments(1.0e-13);
}



// Without the C_mat cache ------------------------------------

class SparseGPCholeskyCUncachedTest : public SparseGPTest {
protected:
	QRUpdate_Cholesky_C_uncached method;
};


TEST_F(SparseGPCholeskyCUncachedTest, SigmaIsInverse) {
	check_sigma_is_inverse(method);
}


TEST_F(SparseGPCholeskyCUncachedTest, AlphaSolvesNormalEquations) {
	check_alpha_solves_normal_equations(method);
}


TEST_F(SparseGPCholeskyCUncachedTest, RInvFactorizesSigmaInv) {
	check_r_inv_factorizes_M(method);
}


TEST_F(SparseGPCholeskyCUncachedTest, KuuDiagonalBlocks) {
	check_Kuu_diagonal_blocks(method);
}
