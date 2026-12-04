#include <gtest/gtest.h>

#include "test_descriptors.h"
#include "../../src/xflare/descriptors/b3.h"
#include "../../src/xflare/descriptors/wigner3j.h"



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
	int n_ls = 11; // Even l1+l2+l3 for lmax=2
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


#ifdef PK_XFLARE_LOWMEM
TEST_F(B3Test, ForceDervs) {
	check_force_dervs(*descriptor);
}
#endif


// The reduced angular basis (odd l1+l2+l3 dropped, one triplet per (m, -m) pair)
// must give the full m-sum of every kept component, and the dropped ones must be zero.
TEST_F(B3Test, ReducedAngularBasis) {
#if defined(PK_XFLARE_LOWPREC_DESC_VALS) && (PK_XFLARE_LOWPREC_DESC_VALS == 32)
	const double desc_tol = 1e-7; // Single-precision descriptor values: rounding up to 6e-8
#else
	const double desc_tol = 1e-13;
#endif
	for (int lm : {2, 3}) {
		std::vector<int> settings = {nos, N, lm};
		CXF_B3 b3(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, settings);
		std::vector<CXF_Descriptor*> calcs = {&b3};
		CXF_Structure struc(m_IN, cell, species, positions, cutoff, calcs);
		CXF_DescriptorValues desc = b3.compute_struc(struc);

		const CPKLAVectorD w3j = compute_coeffs(m_IN, lm);
		const int n_radial = nos * N;
		const int lp1_2 = (lm + 1) * (lm + 1);
		const int lp1_4 = lp1_2 * lp1_2;

		for (int s = 0; s < desc.m_n_types; s++) {
			for (int a = 0; a < desc.m_n_clusters_by_type[s]; a++) {

				const int atom = desc.m_atom_indices[s][a];
				auto A = [&](int n, int h) {
#ifdef PK_OPT_RS
					return std::complex<double>(desc.m_complex_single_bond_vals(n * lp1_2 + h, atom));
#else
					return std::complex<double>(desc.m_complex_single_bond_vals(atom, n * lp1_2 + h));
#endif
				};

				// Full m-sum: even ones in the order of the descriptor columns, odd ones apart
				std::vector<double> ref, odd;
				for (int n1 = 0; n1 < n_radial; n1++)
					for (int n2 = n1; n2 < n_radial; n2++)
						for (int n3 = n2; n3 < n_radial; n3++)
							for (int l1 = 0; l1 <= lm; l1++)
								for (int l2 = 0; l2 <= lm; l2++)
									for (int l3 = 0; l3 <= lm; l3++) {
										if ((std::abs(l1 - l2) > l3) || (l3 > l1 + l2))
											continue;
										const int ind_3 = lp1_4 * l1 * l1 + lp1_2 * l2 * l2 * (2 * l1 + 1) + l3 * l3 * (2 * l2 + 1) * (2 * l1 + 1);
										std::complex<double> sum = 0.0;
										for (int m1 = 0; m1 < 2 * l1 + 1; m1++)
											for (int m2 = 0; m2 < 2 * l2 + 1; m2++)
												for (int m3 = 0; m3 < 2 * l3 + 1; m3++) {
													if (m1 + m2 + m3 != l1 + l2 + l3)
														continue;
													const int ind_5 = ind_3 + m1 * (2 * l3 + 1) * (2 * l2 + 1) + m2 * (2 * l3 + 1);
													sum += w3j(ind_5 + m3) * A(n1, l1 * l1 + m1) * A(n2, l2 * l2 + m2) * A(n3, l3 * l3 + m3);
												}
										if ((l1 + l2 + l3) % 2 != 0)
											odd.push_back(sum.real());
										else
											ref.push_back(sum.real());
									}

				ASSERT_EQ((int)ref.size(), desc.m_descriptors[s].GetCols());

				double max_abs = 0.0;
				for (double r : ref)
					max_abs = std::max(max_abs, std::abs(r));

				for (int c = 0; c < (int)ref.size(); c++)
					EXPECT_NEAR((double)desc.m_descriptors[s](a, c), ref[c], desc_tol * max_abs) << "lmax " << lm << ", species " << s << ", atom " << a << ", column " << c;

				for (int c = 0; c < (int)odd.size(); c++)
					EXPECT_NEAR(odd[c], 0.0, 1e-13 * max_abs) << "lmax " << lm << ", species " << s << ", atom " << a << ", odd component " << c;
			} // atom
		} // species
	}
}
