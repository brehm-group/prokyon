#include <gtest/gtest.h>

#include "test_sparse_gp.h"



class SparseGPCholeskyMTest : public SparseGPTest {
protected:
	QRUpdate_Cholesky_M method;
};


// Definitional checks ----------------------------------------

TEST_F(SparseGPCholeskyMTest, SigmaIsInverse) {
	check_sigma_is_inverse(method);
}


TEST_F(SparseGPCholeskyMTest, AlphaSolvesNormalEquations) {
	check_alpha_solves_normal_equations(method);
}


TEST_F(SparseGPCholeskyMTest, RInvFactorizesSigmaInv) {
	check_r_inv_factorizes_M(method);
}


// Behavioural checks -----------------------------------------

TEST_F(SparseGPCholeskyMTest, MatUpdateAndDimension) {
	check_mat_update_and_dimension(method);
}


TEST_F(SparseGPCholeskyMTest, PositiveUncertainties) {
	check_positive_uncertainties(method);
}


TEST_F(SparseGPCholeskyMTest, SortClustersByUncertainty) {
	check_sort_clusters_by_uncertainty(method);
}


TEST_F(SparseGPCholeskyMTest, SetHyperparameters) {
	check_set_hyperparameters(method);
}


TEST_F(SparseGPCholeskyMTest, LikelihoodGradientStable) {
	check_likelihood_gradient_stable(method);
}


TEST_F(SparseGPCholeskyMTest, LikelihoodGradientLargeJitter) {
	check_likelihood_gradient_stable(method, 1.0e-2);
}


TEST_F(SparseGPCholeskyMTest, LikelihoodGradientStiffEnergy) {
	check_likelihood_gradient_stiff_energy(method);
}


#ifdef UNUSED_CODE
TEST_F(SparseGPCholeskyMTest, PrecomputedKnK) {
	check_precomputed_KnK(method);
}
#endif


// KnK cache checks -------------------------------------------

TEST_F(SparseGPCholeskyMTest, IncrementalKnK) {
	check_incremental_KnK(method);
}


TEST_F(SparseGPCholeskyMTest, CURKnKFromCache) {
	check_CUR_KnK_from_cache(method);
}
