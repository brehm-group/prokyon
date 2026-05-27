#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../flare/kernels/normalized_dot_product.h"



class NormDotProductTest : public KernelTest {
protected:
	double sigma;
	double power;

	NormalizedDotProduct kernel;

	void SetUp() override {
		KernelTest::SetUp();

		sigma = 2.0;
		power = 2.0;
		kernel = NormalizedDotProduct(sigma, power);
	}
};


TEST_F(NormDotProductTest, CovarianceMatSymmetry) {
	check_symmetry(kernel);
}


TEST_F(NormDotProductTest, EnvEnvMatSymmetry) {
	check_Kuu_symmetry(kernel);
}


TEST_F(NormDotProductTest, EnvEnvMatchStruc) {
	check_envs_envs_matches_struc(kernel);
}


TEST_F(NormDotProductTest, EnvStrucMatchStruc) {
	check_envs_struc_matches_struc(kernel);
}


TEST_F(NormDotProductTest, SelfKernelMatchDiagonal) {
	check_self_kernel_diagonal(kernel);
}


TEST_F(NormDotProductTest, EnergyForceGrad) {
	check_energy_force_fd(kernel);
}

#ifdef PK_FLARE_STRESS
TEST_F(NormDotProductTest, EnergyStressGrad) {
	check_energy_stress_fd(kernel);
}
#endif

TEST_F(NormDotProductTest, ForceForceGrad) {
	check_force_force_fd(kernel);
}

#ifdef PK_FLARE_STRESS
TEST_F(NormDotProductTest, ForceStressGrad) {
	check_force_stress_fd(kernel);
}


TEST_F(NormDotProductTest, StressStressGrad) {
	check_stress_stress_fd(kernel);
}
#endif

TEST_F(NormDotProductTest, EnvsEnvsGrad) {
	check_envs_envs_grad_fd(kernel);
}


TEST_F(NormDotProductTest, EnvsStrucGrad) {
	check_envs_struc_grad_fd(kernel);
}


TEST_F(NormDotProductTest, KuuGrad) {
	check_kuu_grad_fd(kernel);
}


TEST_F(NormDotProductTest, KufGrad) {
	check_kuf_grad_fd(kernel);
}
