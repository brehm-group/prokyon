#include <gtest/gtest.h>

#include "test_descriptors.h"
#include "../../src/xflare/descriptors/b2_norm.h"



class B2NormTest : public DescriptorTest {
protected:
	std::vector<int> descriptor_settings;
	int N = 6;    // Number of radial functions
	int lmax = 3; // Maximum spherical harmonic degree

	B2_Norm descriptor;

	void SetUp() override {
		DescriptorTest::SetUp();

		descriptor_settings = {nos, N, lmax};
		descriptor = B2_Norm(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	}
};


TEST_F(B2NormTest, Dimensionality) {

	int n_radial = nos * N;
	int expected_n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	check_dimensionality(descriptor, expected_n_d);
}


TEST_F(B2NormTest, IsolatedAtom) {
	check_isolated_atom(descriptor);
}


TEST_F(B2NormTest, TranslationalInvariance) {
	check_translational_invariance(descriptor);
}


TEST_F(B2NormTest, RotationalInvariance) {
	check_rotational_invariance(descriptor);
}


TEST_F(B2NormTest, PermutationInvariance) {
	check_permutational_invariance(descriptor);
}


TEST_F(B2NormTest, DescriptorGradient) {
	check_gradient(descriptor);
}


TEST_F(B2NormTest, Normalization) {

	// The unnormalized counterpart, same settings, to normalize against.
	B2 raw_descriptor(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);

	check_normalization(descriptor, raw_descriptor);
}
