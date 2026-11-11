#include <gtest/gtest.h>

#include "test_sparse_gp.h"



class SparseGPCholeskyTest : public SparseGPTest {
protected:
	QRUpdate_Cholesky method;
};


// Definitional checks ----------------------------------------

TEST_F(SparseGPCholeskyTest, SigmaIsInverse) {
	check_sigma_is_inverse(method);
}


TEST_F(SparseGPCholeskyTest, AlphaSolvesNormalEquations) {
	check_alpha_solves_normal_equations(method);
}


TEST_F(SparseGPCholeskyTest, RInvFactorizesSigmaInv) {
	check_r_inv_factorizes_M(method);
}


// Behavioural checks -----------------------------------------

TEST_F(SparseGPCholeskyTest, MatUpdateAndDimension) {
	check_mat_update_and_dimension(method);
}


TEST_F(SparseGPCholeskyTest, PositiveUncertainties) {
	check_positive_uncertainties(method);
}


TEST_F(SparseGPCholeskyTest, SortClustersByUncertainty) {
	check_sort_clusters_by_uncertainty(method);
}


TEST_F(SparseGPCholeskyTest, SetHyperparameters) {
	check_set_hyperparameters(method);
}


TEST_F(SparseGPCholeskyTest, LikelihoodGradientStable) {
	check_likelihood_gradient_stable(method);
}


TEST_F(SparseGPCholeskyTest, PrecomputedKnK) {
	check_precomputed_KnK(method);
}


// KnK cache checks -------------------------------------------

TEST_F(SparseGPCholeskyTest, IncrementalKnK) {
	check_incremental_KnK(method);
}


TEST_F(SparseGPCholeskyTest, CURKnKFromCache) {
	check_CUR_KnK_from_cache(method);
}
