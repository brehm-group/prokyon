#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../src/xflare/kernels/squared_exponential.h"



class SquaredExponentialTest : public KernelTest {
protected:
	double sigma;
	double length_scale;

	CXF_SquaredExponential* kernel = nullptr;

	void SetUp() override {
		KernelTest::SetUp();

		sigma = 2.0;
		length_scale = 2.5;
		kernel = new CXF_SquaredExponential(m_IN, sigma, length_scale);
	}

	void TearDown() override {
		delete kernel;
		KernelTest::TearDown();
	}
};


TEST_F(SquaredExponentialTest, KffMatrixSymmetry) {
	check_Kff_symmetry(*kernel);
}


TEST_F(SquaredExponentialTest, KuuMatrixSymmetry) {
	check_Kuu_symmetry(*kernel);
}


TEST_F(SquaredExponentialTest, KuuMatchKff) {
	check_Kuu_matches_Kff(*kernel);
}


TEST_F(SquaredExponentialTest, KufMatchKff) {
	check_Kuf_matches_Kff(*kernel);
}


TEST_F(SquaredExponentialTest, EmptySparseEnvs) {
	check_empty_sparse_envs(*kernel);
}


TEST_F(SquaredExponentialTest, SelfKernelMatchKff) {
	check_self_kernel_diagonal(*kernel);
}


TEST_F(SquaredExponentialTest, EnergyForceGrad) {
	check_energy_force_fd(*kernel);
}

#ifdef PK_XFLARE_STRESS
TEST_F(SquaredExponentialTest, EnergyStressGrad) {
	check_energy_stress_fd(*kernel);
}
#endif

TEST_F(SquaredExponentialTest, ForceForceGrad) {
	check_force_force_fd(*kernel);
}

#ifdef PK_XFLARE_STRESS
TEST_F(SquaredExponentialTest, ForceStressGrad) {
	check_force_stress_fd(*kernel);
}


TEST_F(SquaredExponentialTest, StressStressGrad) {
	check_stress_stress_fd(*kernel);
}
#endif

TEST_F(SquaredExponentialTest, EnvsEnvsGrad) {
	check_envs_envs_grad_fd(*kernel);
}


TEST_F(SquaredExponentialTest, EnvsStrucGrad) {
	check_envs_struc_grad_fd(*kernel);
}

