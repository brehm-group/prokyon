#include <gtest/gtest.h>

#include "test_kernels.h"
#include "../../src/xflare/kernels/normalized_dot_product.h"
#include "../../src/xflare/kernels/norm_dot_icm.h"
#include "../../src/xflare/kernels/squared_exponential.h"



/**
 * @brief Conservativeness of the kernel force block under a non-symmetric cutoff matrix.
 *
 * The kernels themselves never see the cutoffs -- they work off DescriptorValues -- but
 * the descriptor values, force derivatives and per-type neighbor bookkeeping they consume
 * all change once the cutoffs differ per species pair.
 *
 * Reuses KernelTest's checks verbatim; only the descriptor differs.
 */
class MultiCutoffKernelTest : public KernelTest {
protected:
	double sigma;
	double power;
	double length_scale;

	NormalizedDotProduct ndp_kernel;
	SquaredExponential se_kernel;
	NormalizedDotProduct_ICM icm_kernel;

	B2* make_descriptor( const std::vector<int> & descriptor_settings ) override {

		return new B2( radial_basis, cutoff_function, radial_hyps, cutoff_hyps,
			descriptor_settings, asymmetric_cutoffs() );
	}

	void SetUp() override {
		KernelTest::SetUp();

		sigma        = 2.0;
		power        = 2.0;
		length_scale = 2.5;

		ndp_kernel = NormalizedDotProduct(sigma, power);
		se_kernel  = SquaredExponential(sigma, length_scale);

		const int n_types = envs.n_types;
		CPKMatrixD icm_coeffs = CPKMatrixD::Identity(n_types, n_types);
		for (int i = 0; i < n_types; i++)
			for (int j = 0; j < n_types; j++)
				if (i != j)
					icm_coeffs(i, j) = 0.3;

		icm_kernel = NormalizedDotProduct_ICM(sigma, power, icm_coeffs);
	}

};


// ---------------------------------------------------------------------------
// The force block of the kernel has to stay the negative gradient of the
// energy block, which is what makes the predicted forces conservative.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffKernelTest, EnergyForceGradNDP) {
	check_energy_force_fd(ndp_kernel);
}


TEST_F(MultiCutoffKernelTest, EnergyForceGradICM) {
	check_energy_force_fd(icm_kernel);
}


TEST_F(MultiCutoffKernelTest, EnergyForceGradSE) {
	check_energy_force_fd(se_kernel);
}


// ---------------------------------------------------------------------------
// envs_struc is what predict_mean actually multiplies by alpha, so tie its
// columns back to struc_struc, whose force row the checks above pin down.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffKernelTest, KufMatchKffNDP) {
	check_Kuf_matches_Kff(ndp_kernel);
}


TEST_F(MultiCutoffKernelTest, KufMatchKffICM) {
	check_Kuf_matches_Kff(icm_kernel);
}


TEST_F(MultiCutoffKernelTest, KufMatchKffSE) {
	check_Kuf_matches_Kff(se_kernel);
}
