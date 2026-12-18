#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../src/xflare/kernels/dot_product.h"



class DotProductTest : public KernelTest {
protected:
	double sigma;
	double power;

	CXF_DotProduct* kernel = nullptr;

	void SetUp() override {
		KernelTest::SetUp();

		sigma = 2.0;
		power = 3.0;
		kernel = new CXF_DotProduct(m_IN, sigma, power);
	}

	void TearDown() override {
		delete kernel;
		KernelTest::TearDown();
	}
};


TEST_F(DotProductTest, KffMatrixSymmetry) {
	check_Kff_symmetry(*kernel);
}


TEST_F(DotProductTest, KuuMatrixSymmetry) {
	check_Kuu_symmetry(*kernel);
}


TEST_F(DotProductTest, KuuMatchKff) {
	check_Kuu_matches_Kff(*kernel);
}


TEST_F(DotProductTest, KufMatchKff) {
	check_Kuf_matches_Kff(*kernel);
}


TEST_F(DotProductTest, EmptySparseEnvs) {
	check_empty_sparse_envs(*kernel);
}


TEST_F(DotProductTest, SelfKernelMatchKff) {
	check_self_kernel_diagonal(*kernel);
}


TEST_F(DotProductTest, EnergyForceGrad) {
	check_energy_force_fd(*kernel);
}

#ifdef PK_XFLARE_STRESS
TEST_F(DotProductTest, EnergyStressGrad) {
	check_energy_stress_fd(*kernel);
}
#endif

TEST_F(DotProductTest, ForceForceGrad) {
	check_force_force_fd(*kernel);
}

#ifdef PK_XFLARE_STRESS
TEST_F(DotProductTest, ForceStressGrad) {
	check_force_stress_fd(*kernel);
}


TEST_F(DotProductTest, StressStressGrad) {
	check_stress_stress_fd(*kernel);
}
#endif

// The hyperparameter checks allow 4 ulps of the DP kernel values, which get large on dense structures
TEST_F(DotProductTest, EnvsEnvsGrad) {
	check_envs_envs_grad_fd(*kernel, 4.0);
}


TEST_F(DotProductTest, EnvsStrucGrad) {
	check_envs_struc_grad_fd(*kernel, 4.0);
}


TEST_F(DotProductTest, KuuGrad) {
	check_kuu_grad_fd(*kernel, 4.0);
}


TEST_F(DotProductTest, KufGrad) {
	check_kuf_grad_fd(*kernel, 4.0);
}
