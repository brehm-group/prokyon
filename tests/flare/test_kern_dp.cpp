#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../flare/kernels/dot_product.h"



class DotProductTest : public KernelTest {
protected:
	double sigma;
	double power;

	DotProduct kernel;

	void SetUp() override {
		KernelTest::SetUp();

		sigma = 2.0;
		power = 3.0;
		kernel = DotProduct(sigma, power);
	}
};


TEST_F(DotProductTest, CovarianceMatSymmetry) {
	check_symmetry(kernel);
}


TEST_F(DotProductTest, EnvEnvMatSymmetry) {
	check_Kuu_symmetry(kernel);
}


TEST_F(DotProductTest, EnvEnvMatchStruc) {
	check_envs_envs_matches_struc(kernel);
}


TEST_F(DotProductTest, EnvStrucMatchStruc) {
	check_envs_struc_matches_struc(kernel);
}


TEST_F(DotProductTest, SelfKernelMatchDiagonal) {
	check_self_kernel_diagonal(kernel);
}


TEST_F(DotProductTest, EnergyForceGrad) {
	check_energy_force_fd(kernel);
}

#ifdef PK_FLARE_STRESS
TEST_F(DotProductTest, EnergyStressGrad) {
	check_energy_stress_fd(kernel);
}
#endif

TEST_F(DotProductTest, ForceForceGrad) {
	check_force_force_fd(kernel);
}

#ifdef PK_FLARE_STRESS
TEST_F(DotProductTest, ForceStressGrad) {
	check_force_stress_fd(kernel);
}


TEST_F(DotProductTest, StressStressGrad) {
	check_stress_stress_fd(kernel);
}
#endif

TEST_F(DotProductTest, EnvsEnvsGrad) {
	check_envs_envs_grad_fd(kernel);
}


TEST_F(DotProductTest, EnvsStrucGrad) {
	check_envs_struc_grad_fd(kernel);
}


TEST_F(DotProductTest, KuuGrad) {
	check_kuu_grad_fd(kernel);
}


TEST_F(DotProductTest, KufGrad) {
	check_kuf_grad_fd(kernel);
}
