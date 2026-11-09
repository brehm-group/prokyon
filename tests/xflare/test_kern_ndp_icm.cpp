#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../src/xflare/kernels/norm_dot_icm.h"
#include "../../src/xflare/kernels/normalized_dot_product.h"



class NormDotProductICMTest : public KernelTest {
protected:
	double sigma;
	double power;

	CPKLAMatrixD icm_coeffs{m_IN};

	CXF_NormalizedDotProduct_ICM* kernel = nullptr;

	void SetUp() override {
		KernelTest::SetUp();

		sigma = 2.0;
		power = 2.0;

		// Get the number of atom types
		int n_types = envs.m_n_types;
		// Initialize the coregionalization matrix as an Identity matrix of size (n_types x n_types)
		icm_coeffs = CPKLAMatrixD::Identity(m_IN, n_types, n_types);

		// Nudge the off-diagonal elements to prevent divide-by-zero in the (now old) envs_envs_grad function!
		// for (int i = 0; i < n_types; i++)
		// 	for (int j = 0; j < n_types; j++)
		// 		if (i != j)
		// 			icm_coeffs(i, j) += 0.1;

		// Build the kernel
		kernel = new CXF_NormalizedDotProduct_ICM(m_IN, sigma, power, icm_coeffs);
	}

	void TearDown() override {
		delete kernel;
		KernelTest::TearDown();
	}


	// ------------------------------------------------------------------
	// NDP_ICM kernel with B = Identity should be identical to NDP kernel
	// ------------------------------------------------------------------
	void check_ndp_equivalence() {
		// 1. Initialize the base NDP kernel for comparison
		CXF_NormalizedDotProduct base_kernel(m_IN, sigma, power);

		std::vector<double> hyps_icm  = kernel->m_kernel_hyperparameters;
		std::vector<double> hyps_base = base_kernel.m_kernel_hyperparameters;

		// Test 1: envs_envs Equivalence
		CPKLAMatrixD K_uu_icm  = kernel->envs_envs(envs, envs, hyps_icm);
		CPKLAMatrixD K_uu_base = base_kernel.envs_envs(envs, envs, hyps_base);

		ASSERT_EQ(K_uu_icm.GetRows(), K_uu_base.GetRows());
		ASSERT_EQ(K_uu_icm.GetCols(), K_uu_base.GetCols());

		for (int i = 0; i < K_uu_icm.GetRows(); i++) {
			for (int j = 0; j < K_uu_icm.GetCols(); j++) {
				EXPECT_NEAR(K_uu_icm(i, j), K_uu_base(i, j), tolerance)
					<< "envs_envs mismatch at element (" << i << ", " << j << ")";
			}
		}

		// Test 2: envs_struc Equivalence
		CPKLAMatrixD K_uf_icm  = kernel->envs_struc(envs, *desc_2, hyps_icm);
		CPKLAMatrixD K_uf_base = base_kernel.envs_struc(envs, *desc_2, hyps_base);

		ASSERT_EQ(K_uf_icm.GetRows(), K_uf_base.GetRows());
		ASSERT_EQ(K_uf_icm.GetCols(), K_uf_base.GetCols());

		for (int i = 0; i < K_uf_icm.GetRows(); i++) {
			for (int j = 0; j < K_uf_icm.GetCols(); j++) {
				EXPECT_NEAR(K_uf_icm(i, j), K_uf_base(i, j), tolerance)
					<< "envs_struc mismatch at element (" << i << ", " << j << ")";
			}
		}

		// Test 3: struc_struc Equivalence
		CPKLAMatrixD K_ff_icm  = kernel->struc_struc(*desc_1, *desc_2, hyps_icm);
		CPKLAMatrixD K_ff_base = base_kernel.struc_struc(*desc_1, *desc_2, hyps_base);

		ASSERT_EQ(K_ff_icm.GetRows(), K_ff_base.GetRows());
		ASSERT_EQ(K_ff_icm.GetCols(), K_ff_base.GetCols());

		for (int i = 0; i < K_ff_icm.GetRows(); i++) {
			for (int j = 0; j < K_ff_icm.GetCols(); j++) {
				EXPECT_NEAR(K_ff_icm(i, j), K_ff_base(i, j), tolerance)
					<< "struc_struc mismatch at element (" << i << ", " << j << ")";
			}
		}

	}

};


TEST_F(NormDotProductICMTest, KffMatrixSymmetry) {
	check_Kff_symmetry(*kernel);
}


TEST_F(NormDotProductICMTest, KuuMatrixSymmetry) {
	check_Kuu_symmetry(*kernel);
}

TEST_F(NormDotProductICMTest, KuuMatchKff) {
	check_Kuu_matches_Kff(*kernel);
}


TEST_F(NormDotProductICMTest, KufMatchKff) {
	check_Kuf_matches_Kff(*kernel);
}


TEST_F(NormDotProductICMTest, EmptySparseEnvs) {
	check_empty_sparse_envs(*kernel);
}


TEST_F(NormDotProductICMTest, SelfKernelMatchKff) {
	check_self_kernel_diagonal(*kernel);
}


TEST_F(NormDotProductICMTest, EnergyForceGrad) {
	check_energy_force_fd(*kernel);
}

#ifdef PK_XFLARE_STRESS
TEST_F(NormDotProductICMTest, EnergyStressGrad) {
	check_energy_stress_fd(*kernel);
}
#endif

TEST_F(NormDotProductICMTest, ForceForceGrad) {
	check_force_force_fd(*kernel);
}

#ifdef PK_XFLARE_STRESS
TEST_F(NormDotProductICMTest, ForceStressGrad) {
	check_force_stress_fd(*kernel);
}


TEST_F(NormDotProductICMTest, StressStressGrad) {
	check_stress_stress_fd(*kernel);
}
#endif

TEST_F(NormDotProductICMTest, EnvsEnvsGrad) {
	check_envs_envs_grad_fd(*kernel);
}


TEST_F(NormDotProductICMTest, EnvsStrucGrad) {
	check_envs_struc_grad_fd(*kernel);
}


TEST_F(NormDotProductICMTest, IdentityICMEqualNDP) {
	check_ndp_equivalence();
}
