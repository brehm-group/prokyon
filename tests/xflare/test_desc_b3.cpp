#include <gtest/gtest.h>

#include "test_descriptors.h"
#include "../../src/xflare/descriptors/b3.h"



class B3Test : public DescriptorTest {
protected:
	std::vector<int> descriptor_settings;
	int N = 2;    // Number of radial functions
	int lmax = 2; // Maximum spherical harmonic degree

	CXF_B3* descriptor = nullptr;

	void SetUp() override {
		DescriptorTest::SetUp();

		descriptor_settings = {nos, N, lmax};
		descriptor = new CXF_B3(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	}

	void TearDown() override {
		delete descriptor;
	}
};


TEST_F(B3Test, Dimensionality) {
	CXF_B3 b3(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);

	int n_radial = nos * N;
	int n_ls = 15; // Hardcoded in b3.cpp for lmax=2
	int expected_n_d = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * n_ls;

	check_dimensionality(*descriptor, expected_n_d);
}


TEST_F(B3Test, IsolatedAtom) {
	check_isolated_atom(*descriptor);
}


TEST_F(B3Test, TranslationalInvariance) {
	check_translational_invariance(*descriptor);
}


TEST_F(B3Test, RotationalInvariance) {
	check_rotational_invariance(*descriptor);
}


TEST_F(B3Test, PermutationInvariance) {
	check_permutational_invariance(*descriptor);
}


TEST_F(B3Test, DescriptorGradient) {
	check_gradient(*descriptor);
}
