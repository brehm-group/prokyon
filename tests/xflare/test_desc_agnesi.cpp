#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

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

	// Different for every pair and direction, so that mixed-up indices show
	CPKLAMatrixD r0_matrix() const {
		CPKLAMatrixD r0 = CPKLAMatrixD::Zero(m_IN, nos, nos);
		for (int i = 0; i < nos; i++)
			for (int j = 0; j < nos; j++)
				r0(i, j) = 0.9 + 0.02 * i + 0.04 * j + 0.01 * i * j;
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

	// As make(), with the given r0 matrix
	template <typename DescriptorType>
	std::unique_ptr<DescriptorType> make_r0(const std::vector<int> & settings, const CPKLAMatrixD & r0) {
		auto desc = make<DescriptorType>(settings, false);
		desc->init_agnesi(r0, 2.0, 4.0);
		return desc;
	}

	// changed differs from base only in r0( central, n ): only the atoms of species central may change
	void check_r0_direction(CXF_Descriptor & base, CXF_Descriptor & changed, int central) {
		CXF_DescriptorValues vals_b = compute(base);
		CXF_DescriptorValues vals_c = compute(changed);

		ASSERT_EQ(vals_b.m_n_descriptors, vals_c.m_n_descriptors);

	#if (defined(PK_XFLARE_LOWPREC_DESC_VALS) && (PK_XFLARE_LOWPREC_DESC_VALS < 64))
		const double same_tol = 1e-6; // Values stored in reduced precision
	#else
		const double same_tol = 1e-12;
	#endif

		for (int s = 0; s < vals_b.m_n_types; s++) {
			ASSERT_EQ(vals_b.m_n_clusters_by_type[s], vals_c.m_n_clusters_by_type[s]);
			double max_diff = 0.0, scale = 0.0;
			for (int a = 0; a < vals_b.m_n_clusters_by_type[s]; a++)
				for (int n = 0; n < vals_b.m_n_descriptors; n++) {
					const double b = (double)vals_b.m_descriptors[s](a, n);
					max_diff = std::max(max_diff, std::abs((double)vals_c.m_descriptors[s](a, n) - b));
					scale = std::max(scale, std::abs(b));
				}
			if (vals_b.m_n_clusters_by_type[s] == 0)
				continue;
			if (s == central)
				EXPECT_GT(max_diff, 1.0e-3 * scale) << base.m_descriptor_name << ": r0 has no effect on its central species " << s;
			else
				EXPECT_LE(max_diff, same_tol * scale) << base.m_descriptor_name << ": r0 of central species " << central
					<< " changes central species " << s;
		}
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
// r0 is indexed (central, neighbor): changing r0( C, H ) changes the C atoms, but neither the H
// nor the O atoms (catches a transposed r0, even if all descriptors transpose it alike)
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, R0OnlyAffectsItsDirection) {

	const int c = 6, h = 1; // The test structure holds C, H and O; C-H lies well inside the cutoff

	CPKLAMatrixD r0 = r0_matrix();
	r0(c, h) *= 1.5;

	check_r0_direction(*make<CXF_B1>({nos, N, 0}, true), *make_r0<CXF_B1>({nos, N, 0}, r0), c);
	check_r0_direction(*make<CXF_B2>({nos, N, lmax}, true), *make_r0<CXF_B2>({nos, N, lmax}, r0), c);
	check_r0_direction(*make<CXF_B2_Simple>({nos, N, lmax}, true), *make_r0<CXF_B2_Simple>({nos, N, lmax}, r0), c);
	check_r0_direction(*make<CXF_B2_Norm>({nos, N, lmax}, true), *make_r0<CXF_B2_Norm>({nos, N, lmax}, r0), c);
	check_r0_direction(*make<CXF_B3>({nos, 2, 2}, true), *make_r0<CXF_B3>({nos, 2, 2}, r0), c);
}


// ---------------------------------------------------------------------------
// An r0 matrix that does not fit the species is refused
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, RejectsBadR0Matrix) {

	CXF_B2 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, {nos, N, lmax}, asymmetric_cutoffs());

	EXPECT_DEATH(desc.init_agnesi(CPKLAMatrixD::Constant(m_IN, nos - 1, nos - 1, 1.4), 2.0, 4.0), "");
}


// ---------------------------------------------------------------------------
// The r0 rule of the model, per direction (central c, neighbor n): fitted from the closest expected
// distance of the pair and nbas_rad[ n ], at most half of cutoffs( c, n )
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, R0MatrixRule) {

	// The fits of the model for N = 4, 6, 8 and 10
	auto fit4  = [](double rmin) { return (rmin - 0.054) / 0.842; };
	auto fit6  = [](double rmin) { return (rmin - 0.031) / 0.673; };
	auto fit8  = [](double rmin) { return (rmin - 0.015) / 0.582; };
	auto fit10 = [](double rmin) { return (rmin - 0.012) / 0.519; };

	auto rule = [&](const std::vector<int> & ordinals, const CPKLAMatrixD & cutoffs, const std::vector<int> & nbas_rad) {
		const std::vector<std::string> labels(ordinals.size());
		return agnesi_r0_matrix(m_IN, labels, ordinals, cutoffs, nbas_rad, NULL, false);
	};

	// The closest expected distances are scaled down once, after the (here absent) preview adaptation
	const double down = 1.0 / 1.1;

	// H2O, species 0 = O, 1 = H, with the closest expected distances
	const std::vector<int> h2o = {8, 1};
	const CPKLAMatrixD uniform = CPKLAMatrixD::Constant(m_IN, 2, 2, 4.0);
	const double d_oh = (0.66 + 0.31) * down; // Covalent radii
	const double d_hh = 1.5 * down;

	// N = 14: O-H from the N = 10 fit (1.676), O-O and H-H (2.604) capped at rc / 2
	CPKLAMatrixD r0 = rule(h2o, uniform, {14, 14});
	EXPECT_DOUBLE_EQ(r0(0, 1), fit10(d_oh));
	EXPECT_DOUBLE_EQ(r0(1, 0), fit10(d_oh));
	EXPECT_DOUBLE_EQ(r0(0, 0), 2.0);
	EXPECT_DOUBLE_EQ(r0(1, 1), 2.0);

	// Each fit covers the counts up to the next one
	const std::vector<std::pair<int, double>> by_count = {
		{1, fit4(d_oh)}, {5, fit4(d_oh)}, {6, fit6(d_oh)}, {7, fit6(d_oh)},
		{8, fit8(d_oh)}, {9, fit8(d_oh)}, {10, fit10(d_oh)}, {36, fit10(d_oh)}
	};
	for (const auto & [n, expected] : by_count)
		EXPECT_DOUBLE_EQ(rule(h2o, uniform, {n, n})(0, 1), expected) << "nbas_rad " << n;

	// nbas_rad_mode = neighbor, O 14, H 6: each direction takes the count of its neighbor species
	r0 = rule(h2o, uniform, {14, 6});
	EXPECT_DOUBLE_EQ(r0(0, 1), fit6(d_oh));  // O seeing H
	EXPECT_DOUBLE_EQ(r0(1, 0), fit10(d_oh)); // H seeing O
	EXPECT_DOUBLE_EQ(r0(1, 1), fit6(d_hh));  // 1.980, below the cap
	EXPECT_DOUBLE_EQ(r0(0, 0), 2.0);

	// cutoff_mode = neighbor, element (c, n) is the range of neighbor species n: O 4.0, H 3.0.
	// Each direction is capped by its own cutoff.
	CPKLAMatrixD neighbor = uniform;
	neighbor(0, 1) = 3.0;
	neighbor(1, 1) = 3.0;
	r0 = rule(h2o, neighbor, {14, 14});
	EXPECT_DOUBLE_EQ(r0(0, 1), 1.5); // 1.676, capped
	EXPECT_DOUBLE_EQ(r0(1, 0), fit10(d_oh));
	EXPECT_DOUBLE_EQ(r0(1, 1), 1.5);
	EXPECT_DOUBLE_EQ(r0(0, 0), 2.0);

	// H switched off as neighbor (range 0.1) with a count of 1: O and H seeing H get a tiny r0,
	// H seeing O keeps its own
	CPKLAMatrixD h_off = uniform;
	h_off(0, 1) = 0.1;
	h_off(1, 1) = 0.1;
	r0 = rule(h2o, h_off, {14, 1});
	EXPECT_DOUBLE_EQ(r0(1, 0), fit10(d_oh));
	EXPECT_DOUBLE_EQ(r0(0, 1), 0.5 * 0.1);
	EXPECT_DOUBLE_EQ(r0(1, 1), 0.5 * 0.1);
	EXPECT_DOUBLE_EQ(r0(0, 0), 2.0);

	// C, N, O with rc = 10.0 (no cap): C-C, C-N, C-O and O-O set, covalent radii otherwise
	r0 = rule({6, 7, 8}, CPKLAMatrixD::Constant(m_IN, 3, 3, 10.0), {14, 14, 14});
	EXPECT_DOUBLE_EQ(r0(0, 0), fit10(1.2 * down));
	EXPECT_DOUBLE_EQ(r0(0, 1), fit10(1.15 * down));
	EXPECT_DOUBLE_EQ(r0(0, 2), fit10(1.25 * down));
	EXPECT_DOUBLE_EQ(r0(1, 1), fit10((0.71 + 0.71) * down));
	EXPECT_DOUBLE_EQ(r0(1, 2), fit10((0.71 + 0.66) * down));
	EXPECT_DOUBLE_EQ(r0(2, 2), fit10(1.5 * down));
}


// ---------------------------------------------------------------------------
// The closest distances of a preview snapshot replace shorter table values, at least 0.8 of the table,
// before the common downscaling; longer and absent (-1) distances are ignored
// ---------------------------------------------------------------------------
TEST_F(AgnesiTest, R0MatrixPreviewAdaptation) {

	auto fit10 = [](double rmin) { return (rmin - 0.012) / 0.519; };
	const double down = 1.0 / 1.1;

	// C, N, O with rc = 10.0 (no cap); table: C-C 1.2, C-N 1.15, C-O 1.25, N-N 1.42, N-O 1.37, O-O 1.5
	const std::vector<int> ordinals = {6, 7, 8};
	const std::vector<std::string> labels = {"C", "N", "O"};
	const CPKLAMatrixD cutoffs = CPKLAMatrixD::Constant(m_IN, 3, 3, 10.0);

	CPKSystem sys(m_IN);
	CPKModel_XFlare model(m_IN, sys);
	CPKSnapshot_XFlare *snap = model.CreateSnapshot();

	snap->m_faaClosestSpeciesDistance = {
		{ 1.10, 1.30, 0.50 },  // C-C shorter: used; C-N longer: ignored; C-O below 0.8 x 1.25: clamped to 1.0
		{ 1.30, -1.0, 1.20 },  // N-N absent: ignored; N-O shorter: used
		{ 0.50, 1.20, 2.40 }   // O-O longer: ignored
	};

	const CPKLAMatrixD r0 = agnesi_r0_matrix(m_IN, labels, ordinals, cutoffs, {14, 14, 14}, snap, false);

	EXPECT_DOUBLE_EQ(r0(0, 0), fit10(1.10 * down));
	EXPECT_DOUBLE_EQ(r0(0, 1), fit10(1.15 * down));
	EXPECT_DOUBLE_EQ(r0(1, 0), fit10(1.15 * down));
	EXPECT_DOUBLE_EQ(r0(0, 2), fit10(0.8 * 1.25 * down));
	EXPECT_DOUBLE_EQ(r0(2, 0), fit10(0.8 * 1.25 * down));
	EXPECT_DOUBLE_EQ(r0(1, 1), fit10((0.71 + 0.71) * down));
	EXPECT_DOUBLE_EQ(r0(1, 2), fit10(1.20 * down));
	EXPECT_DOUBLE_EQ(r0(2, 1), fit10(1.20 * down));
	EXPECT_DOUBLE_EQ(r0(2, 2), fit10(1.5 * down));

	delete snap;
}
