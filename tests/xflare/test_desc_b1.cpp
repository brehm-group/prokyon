#include <gtest/gtest.h>

#include "test_descriptors.h"
#include "../../src/xflare/descriptors/b1.h"



class B1Test : public DescriptorTest {
protected:
	std::vector<int> descriptor_settings;
	int N = 8;    // Number of radial functions

	CXF_B1* descriptor = nullptr;

	void SetUp() override {
		DescriptorTest::SetUp();

		descriptor_settings = {nos, N};
		descriptor = new CXF_B1(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	}

	void TearDown() override {
		delete descriptor;
	}
};


TEST_F(B1Test, Dimensionality) {
	int n_radial = nos * N;
	check_dimensionality(*descriptor, n_radial);
}


TEST_F(B1Test, IsolatedAtom) {
	check_isolated_atom(*descriptor);
}


TEST_F(B1Test, TranslationalInvariance) {
	check_translational_invariance(*descriptor);
}


TEST_F(B1Test, RotationalInvariance) {
	check_rotational_invariance(*descriptor);
}


TEST_F(B1Test, PermutationInvariance) {
	check_permutational_invariance(*descriptor);
}


TEST_F(B1Test, DescriptorGradient) {
	check_gradient(*descriptor);
}


#ifdef PK_XFLARE_LOWMEM
TEST_F(B1Test, ForceDervs) {
	check_force_dervs(*descriptor);
}
#endif
