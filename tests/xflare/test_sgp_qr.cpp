#include <gtest/gtest.h>

#include "test_sparse_gp.h"



class SparseGPHouseholderTest : public SparseGPTest {
protected:
	QRUpdate_Householder method;
};


// Definitional checks ----------------------------------------

TEST_F(SparseGPHouseholderTest, SigmaIsInverse) {
	check_sigma_is_inverse(method);
}


TEST_F(SparseGPHouseholderTest, AlphaSolvesNormalEquations) {
	check_alpha_solves_normal_equations(method);
}


TEST_F(SparseGPHouseholderTest, RInvFactorizesSigmaInv) {
	check_r_inv_factorizes_M(method);
}


// Behavioural checks -----------------------------------------

TEST_F(SparseGPHouseholderTest, MatUpdateAndDimension) {
	check_mat_update_and_dimension(method);
}


TEST_F(SparseGPHouseholderTest, PositiveUncertainties) {
	check_positive_uncertainties(method);
}


TEST_F(SparseGPHouseholderTest, SortClustersByUncertainty) {
	check_sort_clusters_by_uncertainty(method);
}


TEST_F(SparseGPHouseholderTest, SetHyperparameters) {
	check_set_hyperparameters(method);
}


TEST_F(SparseGPHouseholderTest, LikelihoodGradientStable) {
	check_likelihood_gradient_stable(method);
}


TEST_F(SparseGPHouseholderTest, LikelihoodGradientLargeJitter) {
	check_likelihood_gradient_stable(method, 1.0e-2);
}


TEST_F(SparseGPHouseholderTest, LikelihoodGradientStiffEnergy) {
	check_likelihood_gradient_stiff_energy(method);
}


#ifdef UNUSED_CODE
TEST_F(SparseGPHouseholderTest, PrecomputedKnK) {
	check_precomputed_KnK(method);
}
#endif
