#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../src/xflare/kernels/normalized_dot_product.h"



class NormDotProductTest : public KernelTest {
protected:
	double sigma;
	double power;

	CXF_NormalizedDotProduct* kernel = nullptr;

	void SetUp() override {
		KernelTest::SetUp();

		sigma = 2.0;
		power = 2.0;
		kernel = new CXF_NormalizedDotProduct(m_IN, sigma, power);
	}

	void TearDown() override {
		delete kernel;
		KernelTest::TearDown();
	}
};


TEST_F(NormDotProductTest, KffMatrixSymmetry) {
	check_Kff_symmetry(*kernel);
}


TEST_F(NormDotProductTest, KuuMatrixSymmetry) {
	check_Kuu_symmetry(*kernel);
}


TEST_F(NormDotProductTest, KuuMatchKff) {
	check_Kuu_matches_Kff(*kernel);
}


TEST_F(NormDotProductTest, KufMatchKff) {
	check_Kuf_matches_Kff(*kernel);
}


TEST_F(NormDotProductTest, EmptySparseEnvs) {
	check_empty_sparse_envs(*kernel);
}


TEST_F(NormDotProductTest, SelfKernelMatchKff) {
	check_self_kernel_diagonal(*kernel);
}


TEST_F(NormDotProductTest, EnergyForceGrad) {
	check_energy_force_fd(*kernel);
}

#ifdef PK_XFLARE_STRESS
TEST_F(NormDotProductTest, EnergyStressGrad) {
	check_energy_stress_fd(*kernel);
}
#endif

TEST_F(NormDotProductTest, ForceForceGrad) {
	check_force_force_fd(*kernel);
}

#ifdef PK_XFLARE_STRESS
TEST_F(NormDotProductTest, ForceStressGrad) {
	check_force_stress_fd(*kernel);
}


TEST_F(NormDotProductTest, StressStressGrad) {
	check_stress_stress_fd(*kernel);
}
#endif

TEST_F(NormDotProductTest, EnvsEnvsGrad) {
	check_envs_envs_grad_fd(*kernel);
}


TEST_F(NormDotProductTest, EnvsStrucGrad) {
	check_envs_struc_grad_fd(*kernel);
}


TEST_F(NormDotProductTest, KuuGrad) {
	check_kuu_grad_fd(*kernel);
}


TEST_F(NormDotProductTest, KufGrad) {
	check_kuf_grad_fd(*kernel);
}
