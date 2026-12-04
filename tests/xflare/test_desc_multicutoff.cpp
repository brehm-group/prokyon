#include <gtest/gtest.h>

#include "test_descriptors.h"
#include "../../src/xflare/descriptors/b2.h"
#include "../../src/xflare/descriptors/b3.h"



/**
 * @brief Tests for the per-type-pair cutoff matrix.
 *
 * Element (i, j) of the matrix is the cutoff for a central atom of species i and
 * a neighbor of species j. The matrix spans all nos species, of which only those
 * actually occurring in the test structure carry atoms; the rest stay empty.
 */
class MultiCutoffTest : public DescriptorTest {
protected:
	std::vector<int> descriptor_settings;
	int N = 4;    // Number of radial functions
	int lmax = 2; // Maximum spherical harmonic degree

	void SetUp() override {
		DescriptorTest::SetUp();

		descriptor_settings = {nos, N, lmax};

		GTEST_FLAG_SET(death_test_style, "threadsafe");
	}

	// Helper function to compare two sets of descriptor values element by element.
	// With rel_tol > 0, the norms and force dots only to rel_tol of their largest entry.
	void expect_same_values(const CXF_DescriptorValues& a, const CXF_DescriptorValues& b, double rel_tol = 0.0) {
		ASSERT_EQ(a.m_n_descriptors, b.m_n_descriptors);
		ASSERT_EQ(a.m_n_types, b.m_n_types);
		ASSERT_EQ(a.m_n_neighbor_total, b.m_n_neighbor_total);

		for (int s = 0; s < a.m_n_types; s++) {
			ASSERT_EQ(a.m_n_clusters_by_type[s], b.m_n_clusters_by_type[s]);

			double norm_scale = 0.0;
			for (int c = 0; c < b.m_n_clusters_by_type[s]; c++)
				norm_scale = std::max(norm_scale, std::abs(b.m_descriptor_norms[s](c)));

			for (int c = 0; c < a.m_n_clusters_by_type[s]; c++) {
				if (rel_tol > 0.0) {
					EXPECT_NEAR(a.m_descriptor_norms[s](c), b.m_descriptor_norms[s](c), rel_tol * norm_scale)
						<< "Norm mismatch for species " << s << ", cluster " << c;
				} else {
					EXPECT_DOUBLE_EQ(a.m_descriptor_norms[s](c), b.m_descriptor_norms[s](c))
						<< "Norm mismatch for species " << s << ", cluster " << c;
				}

				for (int n = 0; n < a.m_n_descriptors; n++)
					EXPECT_DOUBLE_EQ((double)a.m_descriptors[s](c, n), (double)b.m_descriptors[s](c, n))
						<< "Mismatch for species " << s << ", cluster " << c << ", feature " << n;
			}

			// Built from the force derivatives, so this covers the gradient path too.
			ASSERT_EQ(a.m_descriptor_force_dots[s].GetDim(), b.m_descriptor_force_dots[s].GetDim());
			double force_dot_scale = 0.0;
			for (int n = 0; n < b.m_descriptor_force_dots[s].GetDim(); n++)
				force_dot_scale = std::max(force_dot_scale, std::abs(b.m_descriptor_force_dots[s](n)));
			for (int n = 0; n < a.m_descriptor_force_dots[s].GetDim(); n++) {
				if (rel_tol > 0.0) {
					EXPECT_NEAR(a.m_descriptor_force_dots[s](n), b.m_descriptor_force_dots[s](n), rel_tol * force_dot_scale)
						<< "Force dot mismatch for species " << s << ", entry " << n;
				} else {
					EXPECT_DOUBLE_EQ(a.m_descriptor_force_dots[s](n), b.m_descriptor_force_dots[s](n))
						<< "Force dot mismatch for species " << s << ", entry " << n;
				}
			}
		}
	}

};


// ---------------------------------------------------------------------------
// A constant matrix has to reproduce the single-cutoff path exactly.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, ConstantMatrixMatchesScalarB2) {

	CXF_B2 desc_scalar(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	CXF_B2 desc_matrix(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff));

	std::vector<CXF_Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<CXF_Descriptor*> matrix_calcs = {&desc_matrix};

	CXF_Structure struc_scalar(m_IN, cell, species, positions, cutoff, scalar_calcs);
	CXF_Structure struc_matrix(m_IN, cell, species, positions, cutoff, matrix_calcs);

	CXF_DescriptorValues vals_scalar = desc_scalar.compute_struc(struc_scalar);
	CXF_DescriptorValues vals_matrix = desc_matrix.compute_struc(struc_matrix);

	expect_same_values(vals_scalar, vals_matrix);
}


TEST_F(MultiCutoffTest, ConstantMatrixMatchesScalarB3) {

	std::vector<int> b3_settings = {nos, 2, 2};

	CXF_B3 desc_scalar(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings);
	CXF_B3 desc_matrix(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff));

	std::vector<CXF_Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<CXF_Descriptor*> matrix_calcs = {&desc_matrix};

	CXF_Structure struc_scalar(m_IN, cell, species, positions, cutoff, scalar_calcs);
	CXF_Structure struc_matrix(m_IN, cell, species, positions, cutoff, matrix_calcs);

	CXF_DescriptorValues vals_scalar = desc_scalar.compute_struc(struc_scalar);
	CXF_DescriptorValues vals_matrix = desc_matrix.compute_struc(struc_matrix);

	#ifdef PK_NDP_FAST_BRANCH
		// The fast B3 code sums the norms and force dots in an order that changes between runs
		expect_same_values(vals_scalar, vals_matrix, fast_branch_tolerance);
	#else
		expect_same_values(vals_scalar, vals_matrix);
	#endif
}


// ---------------------------------------------------------------------------
// Excluding one neighbor species has to zero exactly the descriptor components
// that pair a radial channel of that species' block, and leave the rest alone.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, ExcludedNeighborSpeciesZeroesItsBlocks) {

	const std::vector<int> present = present_species();

	if (present.size() < 2)
		GTEST_SKIP() << "Excluding a species needs at least two of them in the structure";

	const int excluded = present[ 0 ];

	// StructureTest guarantees every interatomic distance exceeds 0.5 A, so no
	// atom of the excluded species can be a neighbor at this range. Zero is not
	// allowed, and would not be distinguishable from "no cutoff given" anyway.
	CPKLAMatrixD cutoffs = CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff);
	for (int i = 0; i < nos; i++)
		cutoffs(i, excluded) = 0.1;

	CXF_B2 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, cutoffs);

	std::vector<CXF_Descriptor*> calcs = {&desc};
	CXF_Structure struc(m_IN, cell, species, positions, cutoff, calcs);
	CXF_DescriptorValues desc_vals = desc.compute_struc(struc);

	const int n_radial = nos * N;
	int nonzero_elsewhere = 0;

	for (int s = 0; s < desc_vals.m_n_types; s++) {
		for (int c = 0; c < desc_vals.m_n_clusters_by_type[s]; c++) {

			// Walk the (n1, n2, l) enumeration that compute_b2 uses.
			int counter = 0;
			for (int n1 = 0; n1 < n_radial; n1++) {
				for (int n2 = n1; n2 < n_radial; n2++) {
					for (int l = 0; l < (lmax + 1); l++) {

						const bool touches_excluded = ((n1 / N) == excluded) || ((n2 / N) == excluded);

						if (touches_excluded)
							EXPECT_DOUBLE_EQ((double)desc_vals.m_descriptors[s](c, counter), 0.0)
								<< "Feature " << counter << " of species " << s << ", cluster " << c
								<< " pairs the excluded species but is non-zero";
						else if ((double)desc_vals.m_descriptors[s](c, counter) != 0.0)
							nonzero_elsewhere++;

						counter++;
					}
				}
			}
		}
	}

	// Guard against the check above passing just because everything is zero.
	EXPECT_GT(nonzero_elsewhere, 0) << "All descriptors vanished, so the test proves nothing";
}


// ---------------------------------------------------------------------------
// The analytical force derivatives have to stay exact for a matrix that is not
// symmetric, i.e. where atom A sees B at a range at which B does not see A.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, GradientWithAsymmetricCutoffsB2) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "A non-symmetric cutoff matrix needs at least two species";

	CXF_B2 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs());

	check_gradient(desc);
}


TEST_F(MultiCutoffTest, GradientWithAsymmetricCutoffsB3) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "A non-symmetric cutoff matrix needs at least two species";

	std::vector<int> b3_settings = {nos, 2, 2};

	CXF_B3 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, asymmetric_cutoffs());

	check_gradient(desc);
}


// ---------------------------------------------------------------------------
// A matrix that does not describe the configured species, or that carries a
// non-positive cutoff, has to be refused rather than silently misindexed.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, RejectsMissizedMatrix) {

	EXPECT_DEATH(
		CXF_B2(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
			CPKLAMatrixD::Constant(m_IN, nos - 1, nos - 1, cutoff)),
		"");
}


TEST_F(MultiCutoffTest, RejectsNonPositiveCutoff) {

	CPKLAMatrixD cutoffs = CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff);
	cutoffs(0, 0) = 0.0;

	EXPECT_DEATH(
		CXF_B2(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, cutoffs),
		"");
}


// ---------------------------------------------------------------------------
// A descriptor may not reach past the neighbor list it is handed.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, RejectsCutoffBeyondNeighborList) {

	CXF_B2 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff * 2.0));

	std::vector<CXF_Descriptor*> calcs = {&desc};

	EXPECT_DEATH(CXF_Structure(m_IN, cell, species, positions, cutoff, calcs), "");
}
