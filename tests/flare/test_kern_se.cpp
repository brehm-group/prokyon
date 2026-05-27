#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../flare/kernels/squared_exponential.h"



class SquaredExponentialTest : public KernelTest {
protected:
	double sigma;
	double length_scale;

	SquaredExponential kernel;

	void SetUp() override {
		KernelTest::SetUp();

		sigma = 2.0;
		length_scale = 2.5;
		kernel = SquaredExponential(sigma, length_scale);
	}
};


TEST_F(SquaredExponentialTest, CovarianceMatSymmetry) {
	check_symmetry(kernel);
}


TEST_F(SquaredExponentialTest, EnvEnvMatSymmetry) {
	check_Kuu_symmetry(kernel);
}


TEST_F(SquaredExponentialTest, EnvEnvMatchStruc) {
	check_envs_envs_matches_struc(kernel);
}


TEST_F(SquaredExponentialTest, EnvStrucMatchStruc) {
	check_envs_struc_matches_struc(kernel);
}


TEST_F(SquaredExponentialTest, SelfKernelMatchDiagonal) {
	check_self_kernel_diagonal(kernel);
}


TEST_F(SquaredExponentialTest, EnergyForceGrad) {
	check_energy_force_fd(kernel);
}

#ifdef PK_FLARE_STRESS
TEST_F(SquaredExponentialTest, EnergyStressGrad) {
	check_energy_stress_fd(kernel);
}
#endif

TEST_F(SquaredExponentialTest, ForceForceGrad) {
	check_force_force_fd(kernel);
}

#ifdef PK_FLARE_STRESS
TEST_F(SquaredExponentialTest, ForceStressGrad) {
	check_force_stress_fd(kernel);
}


TEST_F(SquaredExponentialTest, StressStressGrad) {
	check_stress_stress_fd(kernel);
}
#endif

TEST_F(SquaredExponentialTest, EnvsEnvsGrad) {
	check_envs_envs_grad_fd(kernel);
}


TEST_F(SquaredExponentialTest, EnvsStrucGrad) {
	check_envs_struc_grad_fd(kernel);
}

