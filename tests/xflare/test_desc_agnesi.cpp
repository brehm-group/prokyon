#include <gtest/gtest.h>

#include <memory>

#include "test_descriptors.h"
#include "../../src/xflare/descriptors/b1.h"
#include "../../src/xflare/descriptors/b2.h"
#include "../../src/xflare/descriptors/b2_norm.h"
#include "../../src/xflare/descriptors/b2_simple.h"
#include "../../src/xflare/descriptors/b3.h"



/**
 * @brief Tests for the Agnesi-transformed Chebyshev radial basis in all B descriptors (init_agnesi),
 * and for the r0 rule of the model (agnesi_r0_matrix).
 */
class AgnesiTest : public DescriptorTest {
protected:
	int N = 4;    // Number of radial functions
	int lmax = 2; // Maximum spherical harmonic degree

	void SetUp() override {
		DescriptorTest::SetUp();

		GTEST_FLAG_SET(death_test_style, "threadsafe");
	}

	// Symmetric, but different for every pair, so that mixed-up indices show
	CPKLAMatrixD r0_matrix() const {
		CPKLAMatrixD r0 = CPKLAMatrixD::Zero(m_IN, nos, nos);
		for (int i = 0; i < nos; i++)
			for (int j = 0; j < nos; j++)
				r0(i, j) = 0.9 + 0.03 * (i + j) + 0.01 * i * j;
		return r0;
	}

	// A descriptor with the non-symmetric cutoff matrix (matrix path, y_rc and inv_span differ per pair)
	template <typename DescriptorType>
	std::unique_ptr<DescriptorType> make(const std::vector<int> & settings, bool agnesi) {
		auto desc = std::make_unique<DescriptorType>(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps,
			settings, asymmetric_cutoffs());
		if (agnesi)
			desc->init_agnesi(r0_matrix(), 2.0, 4.0);
		return desc;
	}

	CXF_DescriptorValues compute(CXF_Descriptor & desc) {
		std::vector<CXF_Descriptor*> calcs = {&desc};
		CXF_Structure struc(m_IN, cell, species, positions, cutoff, calcs);
		return desc.compute_struc(struc);
	}

	// Catches an init_agnesi() that does not take effect
	void check_differs_from_chebyshev(CXF_Descriptor & agnesi, CXF_Descriptor & chebyshev) {
		CXF_DescriptorValues vals_a = compute(agnesi);
		CXF_DescriptorValues vals_c = compute(chebyshev);

		ASSERT_EQ(vals_a.m_n_descriptors, vals_c.m_n_descriptors);

		double max_diff = 0.0, scale = 0.0;
		for (int s = 0; s < vals_c.m_n_types; s++)
			for (int a = 0; a < vals_c.m_n_clusters_by_type[s]; a++)
				for (int n = 0; n < vals_c.m_n_descriptors; n++) {
					const double c = (double)vals_c.m_descriptors[s](a, n);
					max_diff = std::max(max_diff, std::abs((double)vals_a.m_descriptors[s](a, n) - c));
					scale = std::max(scale, std::abs(c));
				}

		EXPECT_GT(scale, 0.0) << "All descriptors vanished, so the test proves nothing";
		EXPECT_GT(max_diff, 1.0e-3 * scale) << agnesi.m_descriptor_name << ": Agnesi values equal the Chebyshev ones";
	}
};


// ---------------------------------------------------------------------------
// Analytical force derivatives
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, GradientB1) {
	auto desc = make<CXF_B1>({nos, N, 0}, true);
	check_gradient(*desc);
}

TEST_F(AgnesiTest, GradientB2) {
	auto desc = make<CXF_B2>({nos, N, lmax}, true);
	check_gradient(*desc);
}

TEST_F(AgnesiTest, GradientB2Simple) {
	auto desc = make<CXF_B2_Simple>({nos, N, lmax}, true);
	check_gradient(*desc);
}

TEST_F(AgnesiTest, GradientB2Norm) {
	auto desc = make<CXF_B2_Norm>({nos, N, lmax}, true);
	check_gradient(*desc);
}

TEST_F(AgnesiTest, GradientB3) {
	auto desc = make<CXF_B3>({nos, 2, 2}, true);
	check_gradient(*desc);
}


#ifdef PK_XFLARE_LOWMEM
TEST_F(AgnesiTest, ForceDervsB1) {
	auto desc = make<CXF_B1>({nos, N, 0}, true);
	check_force_dervs(*desc);
}

TEST_F(AgnesiTest, ForceDervsB2) {
	auto desc = make<CXF_B2>({nos, N, lmax}, true);
	check_force_dervs(*desc);
}

TEST_F(AgnesiTest, ForceDervsB2Simple) {
	auto desc = make<CXF_B2_Simple>({nos, N, lmax}, true);
	check_force_dervs(*desc);
}

TEST_F(AgnesiTest, ForceDervsB2Norm) {
	auto desc = make<CXF_B2_Norm>({nos, N, lmax}, true);
	check_force_dervs(*desc);
}

TEST_F(AgnesiTest, ForceDervsB3) {
	auto desc = make<CXF_B3>({nos, 2, 2}, true);
	check_force_dervs(*desc);
}
#endif


// ---------------------------------------------------------------------------
// init_agnesi() changes the values of every descriptor
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, DiffersFromChebyshev) {
	check_differs_from_chebyshev(*make<CXF_B1>({nos, N, 0}, true), *make<CXF_B1>({nos, N, 0}, false));
	check_differs_from_chebyshev(*make<CXF_B2>({nos, N, lmax}, true), *make<CXF_B2>({nos, N, lmax}, false));
	check_differs_from_chebyshev(*make<CXF_B2_Simple>({nos, N, lmax}, true), *make<CXF_B2_Simple>({nos, N, lmax}, false));
	check_differs_from_chebyshev(*make<CXF_B2_Norm>({nos, N, lmax}, true), *make<CXF_B2_Norm>({nos, N, lmax}, false));
	check_differs_from_chebyshev(*make<CXF_B3>({nos, 2, 2}, true), *make<CXF_B3>({nos, 2, 2}, false));
}


TEST_F(AgnesiTest, NormalizationB2Norm) {
	auto norm = make<CXF_B2_Norm>({nos, N, lmax}, true);
	auto raw  = make<CXF_B2>({nos, N, lmax}, true);
	check_normalization(*norm, *raw);
}


// ---------------------------------------------------------------------------
// A constant cutoff matrix has to reproduce the single-cutoff path exactly
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, ConstantMatrixMatchesScalarB2) {

	const std::vector<int> settings = {nos, N, lmax};

	CXF_B2 desc_scalar(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, settings);
	CXF_B2 desc_matrix(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff));

	desc_scalar.init_agnesi(r0_matrix(), 2.0, 4.0);
	desc_matrix.init_agnesi(r0_matrix(), 2.0, 4.0);

	CXF_DescriptorValues vals_scalar = compute(desc_scalar);
	CXF_DescriptorValues vals_matrix = compute(desc_matrix);

	ASSERT_EQ(vals_scalar.m_n_descriptors, vals_matrix.m_n_descriptors);

	for (int s = 0; s < vals_scalar.m_n_types; s++) {
		ASSERT_EQ(vals_scalar.m_n_clusters_by_type[s], vals_matrix.m_n_clusters_by_type[s]);
		for (int a = 0; a < vals_scalar.m_n_clusters_by_type[s]; a++)
			for (int n = 0; n < vals_scalar.m_n_descriptors; n++)
				EXPECT_DOUBLE_EQ((double)vals_scalar.m_descriptors[s](a, n), (double)vals_matrix.m_descriptors[s](a, n))
					<< "Mismatch for species " << s << ", cluster " << a << ", feature " << n;
	}
}


// ---------------------------------------------------------------------------
// B3 and B1 build their single bonds separately (complex and real). With lmax = 0, every B3 component
// is the product of three B1 components, B3(n1, n2, n3) = c * B1(n1) * B1(n2) * B1(n3), with one c.
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, B3MatchesB1RadialPart) {

	const int n_rad = 3;
	const int n_radial = nos * n_rad;

	auto b1 = make<CXF_B1>({nos, n_rad, 0}, true);
	auto b3 = make<CXF_B3>({nos, n_rad, 0}, true);

	CXF_DescriptorValues vals1 = compute(*b1);
	CXF_DescriptorValues vals3 = compute(*b3);

	ASSERT_EQ(vals1.m_n_descriptors, n_radial);
	ASSERT_EQ(vals3.m_n_descriptors, n_radial * (n_radial + 1) * (n_radial + 2) / 6);

#if (defined(PK_XFLARE_LOWPREC_DESC_VALS) && (PK_XFLARE_LOWPREC_DESC_VALS < 64))
	const double rel_tol = 1e-5; // Values stored in reduced precision
#else
	const double rel_tol = 1e-10;
#endif

	// Both enumerate (n1 <= n2 <= n3) in the order of compute_B3
	auto for_each_triplet = [&](int s, int a, auto && f) {
		int k = 0;
		for (int n1 = 0; n1 < n_radial; n1++)
			for (int n2 = n1; n2 < n_radial; n2++)
				for (int n3 = n2; n3 < n_radial; n3++, k++)
					f((double)vals1.m_descriptors[s](a, n1) * (double)vals1.m_descriptors[s](a, n2)
						* (double)vals1.m_descriptors[s](a, n3), (double)vals3.m_descriptors[s](a, k));
	};

	// The constant c from the largest product
	double max_prod = 0.0, c = 0.0;
	for (int s = 0; s < vals1.m_n_types; s++) {
		ASSERT_EQ(vals1.m_n_clusters_by_type[s], vals3.m_n_clusters_by_type[s]);
		for (int a = 0; a < vals1.m_n_clusters_by_type[s]; a++) {
			ASSERT_EQ(vals1.m_atom_indices[s][a], vals3.m_atom_indices[s][a]);
			for_each_triplet(s, a, [&](double prod, double v3) {
				if (std::abs(prod) > max_prod) {
					max_prod = std::abs(prod);
					c = v3 / prod;
				}
			});
		}
	}

	ASSERT_GT(max_prod, 0.0) << "All descriptors vanished, so the test proves nothing";

	for (int s = 0; s < vals1.m_n_types; s++)
		for (int a = 0; a < vals1.m_n_clusters_by_type[s]; a++)
			for_each_triplet(s, a, [&](double prod, double v3) {
				EXPECT_NEAR(v3, c * prod, rel_tol * std::abs(c) * max_prod)
					<< "B3 does not match the B1 product for species " << s << ", cluster " << a << " (c = " << c << ")";
			});
}


// ---------------------------------------------------------------------------
// An r0 matrix that does not fit the species, or is not symmetric, is refused
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, RejectsBadR0Matrix) {

	CXF_B2 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, {nos, N, lmax}, asymmetric_cutoffs());

	CPKLAMatrixD r0 = r0_matrix();
	r0(0, 1) += 0.1;

	EXPECT_DEATH(desc.init_agnesi(r0, 2.0, 4.0), "");
	EXPECT_DEATH(desc.init_agnesi(CPKLAMatrixD::Constant(m_IN, nos - 1, nos - 1, 1.4), 2.0, 4.0), "");
}


// ---------------------------------------------------------------------------
// The r0 rule of the model: covalent radii (H-H, N-N, O-O set), at least 1.4, at most rc / 2.2 with
// the larger cutoff of the pair, so r0 stays symmetric
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, R0MatrixRule) {

	// H2O, species 0 = O, 1 = H
	const std::vector<int> h2o = {8, 1};

	CPKLAMatrixD r0 = agnesi_r0_matrix(m_IN, h2o, CPKLAMatrixD::Constant(m_IN, 2, 2, 4.0));
	EXPECT_DOUBLE_EQ(r0(0, 0), 4.0 / 2.2); // O-O 2.50, capped
	EXPECT_DOUBLE_EQ(r0(1, 1), 4.0 / 2.2); // H-H 1.85, capped
	EXPECT_DOUBLE_EQ(r0(0, 1), 1.4);       // O-H 0.97, raised
	EXPECT_DOUBLE_EQ(r0(1, 0), 1.4);

	// Below rc = 3.08, the cap wins over the lower bound
	r0 = agnesi_r0_matrix(m_IN, h2o, CPKLAMatrixD::Constant(m_IN, 2, 2, 2.8));
	for (int i = 0; i < 2; i++)
		for (int j = 0; j < 2; j++)
			EXPECT_DOUBLE_EQ(r0(i, j), 2.8 / 2.2) << "pair " << i << ", " << j;

	// cutoff_mode = neighbor, element (c, n) is the range of neighbor species n: O 4.0, H 3.5
	CPKLAMatrixD neighbor = CPKLAMatrixD::Constant(m_IN, 2, 2, 4.0);
	neighbor(0, 1) = 3.5;
	neighbor(1, 1) = 3.5;
	r0 = agnesi_r0_matrix(m_IN, h2o, neighbor);
	EXPECT_DOUBLE_EQ(r0(0, 0), 4.0 / 2.2);
	EXPECT_DOUBLE_EQ(r0(1, 1), 3.5 / 2.2);
	EXPECT_DOUBLE_EQ(r0(0, 1), 1.4);
	EXPECT_DOUBLE_EQ(r0(1, 0), 1.4);

	// C-Cl (0.76 + 1.02 = 1.78) with neighbor ranges C 3.0, Cl 3.5: capped by the larger cutoff in both directions
	CPKLAMatrixD c_cl = CPKLAMatrixD::Constant(m_IN, 2, 2, 3.0);
	c_cl(0, 1) = 3.5;
	c_cl(1, 1) = 3.5;
	r0 = agnesi_r0_matrix(m_IN, {6, 17}, c_cl);
	EXPECT_DOUBLE_EQ(r0(0, 1), 3.5 / 2.2);
	EXPECT_DOUBLE_EQ(r0(1, 0), 3.5 / 2.2);

	// H excluded as neighbor by a tiny range: r0 of O seeing H stays as without the exclusion
	CPKLAMatrixD excluded = CPKLAMatrixD::Constant(m_IN, 2, 2, 4.0);
	excluded(0, 1) = 0.1;
	excluded(1, 1) = 0.1;
	r0 = agnesi_r0_matrix(m_IN, h2o, excluded);
	EXPECT_DOUBLE_EQ(r0(0, 1), 1.4);
	EXPECT_DOUBLE_EQ(r0(1, 0), 1.4);

	// C-C (1.52) lies between the bounds
	r0 = agnesi_r0_matrix(m_IN, {6}, CPKLAMatrixD::Constant(m_IN, 1, 1, 5.0));
	EXPECT_DOUBLE_EQ(r0(0, 0), 0.76 + 0.76);
}
