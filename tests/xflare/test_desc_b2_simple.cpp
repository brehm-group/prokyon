#include <gtest/gtest.h>

#include "test_descriptors.h"
#include "../../src/xflare/descriptors/b2_simple.h"



class B2SimpleTest : public DescriptorTest {
protected:
	std::vector<int> descriptor_settings;
	int N = 6;    // Number of radial functions
	int lmax = 3; // Maximum spherical harmonic degree

	CXF_B2_Simple* descriptor = nullptr;

	void SetUp() override {
		DescriptorTest::SetUp();

		descriptor_settings = {nos, N, lmax};
		descriptor = new CXF_B2_Simple(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	}

	void TearDown() override {
		delete descriptor;
	}
};


TEST_F(B2SimpleTest, Dimensionality) {

	int n_radial = nos * N;
	int expected_n_d = n_radial * (lmax + 1);

	check_dimensionality(*descriptor, expected_n_d);
}


TEST_F(B2SimpleTest, IsolatedAtom) {
	check_isolated_atom(*descriptor);
}


TEST_F(B2SimpleTest, TranslationalInvariance) {
	check_translational_invariance(*descriptor);
}


TEST_F(B2SimpleTest, RotationalInvariance) {
	check_rotational_invariance(*descriptor);
}


TEST_F(B2SimpleTest, PermutationInvariance) {
	check_permutational_invariance(*descriptor);
}


TEST_F(B2SimpleTest, DescriptorGradient) {
	check_gradient(*descriptor);
}


#ifdef PK_XFLARE_LOWMEM
TEST_F(B2SimpleTest, ForceDervs) {
	check_force_dervs(*descriptor);
}
#endif
