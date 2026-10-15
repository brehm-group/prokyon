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
	void expect_same_values(const DescriptorValues& a, const DescriptorValues& b) {
		ASSERT_EQ(a.n_descriptors, b.n_descriptors);
		ASSERT_EQ(a.n_types, b.n_types);
		ASSERT_EQ(a.n_neighbor_total, b.n_neighbor_total);

		for (int s = 0; s < a.n_types; s++) {
			ASSERT_EQ(a.n_clusters_by_type[s], b.n_clusters_by_type[s]);

			for (int c = 0; c < a.n_clusters_by_type[s]; c++) {
				EXPECT_DOUBLE_EQ(a.descriptor_norms[s](c), b.descriptor_norms[s](c))
					<< "Norm mismatch for species " << s << ", cluster " << c;

				for (int n = 0; n < a.n_descriptors; n++)
					EXPECT_DOUBLE_EQ(a.descriptors[s](c, n), b.descriptors[s](c, n))
						<< "Mismatch for species " << s << ", cluster " << c << ", feature " << n;
			}

			// Built from the force derivatives, so this covers the gradient path too.
			ASSERT_EQ(a.descriptor_force_dots[s].GetDim(), b.descriptor_force_dots[s].GetDim());
			for (int n = 0; n < a.descriptor_force_dots[s].GetDim(); n++)
				EXPECT_DOUBLE_EQ(a.descriptor_force_dots[s](n), b.descriptor_force_dots[s](n))
					<< "Force dot mismatch for species " << s << ", entry " << n;
		}
	}

};


// ---------------------------------------------------------------------------
// A constant matrix has to reproduce the single-cutoff path exactly.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, ConstantMatrixMatchesScalarB2) {

	B2 desc_scalar(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	B2 desc_matrix(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
		CPKMatrixD::Constant(nos, nos, cutoff));

	std::vector<Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<Descriptor*> matrix_calcs = {&desc_matrix};

	Structure struc_scalar(cell, species, positions, cutoff, scalar_calcs);
	Structure struc_matrix(cell, species, positions, cutoff, matrix_calcs);

	DescriptorValues vals_scalar = desc_scalar.compute_struc(struc_scalar);
	DescriptorValues vals_matrix = desc_matrix.compute_struc(struc_matrix);

	expect_same_values(vals_scalar, vals_matrix);
}


TEST_F(MultiCutoffTest, ConstantMatrixMatchesScalarB3) {

	std::vector<int> b3_settings = {nos, 2, 2};

	B3 desc_scalar(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings);
	B3 desc_matrix(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings,
		CPKMatrixD::Constant(nos, nos, cutoff));

	std::vector<Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<Descriptor*> matrix_calcs = {&desc_matrix};

	Structure struc_scalar(cell, species, positions, cutoff, scalar_calcs);
	Structure struc_matrix(cell, species, positions, cutoff, matrix_calcs);

	DescriptorValues vals_scalar = desc_scalar.compute_struc(struc_scalar);
	DescriptorValues vals_matrix = desc_matrix.compute_struc(struc_matrix);

	expect_same_values(vals_scalar, vals_matrix);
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
	CPKMatrixD cutoffs = CPKMatrixD::Constant(nos, nos, cutoff);
	for (int i = 0; i < nos; i++)
		cutoffs(i, excluded) = 0.1;

	B2 desc(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, cutoffs);

	std::vector<Descriptor*> calcs = {&desc};
	Structure struc(cell, species, positions, cutoff, calcs);
	DescriptorValues desc_vals = desc.compute_struc(struc);

	const int n_radial = nos * N;
	int nonzero_elsewhere = 0;

	for (int s = 0; s < desc_vals.n_types; s++) {
		for (int c = 0; c < desc_vals.n_clusters_by_type[s]; c++) {

			// Walk the (n1, n2, l) enumeration that compute_b2 uses.
			int counter = 0;
			for (int n1 = 0; n1 < n_radial; n1++) {
				for (int n2 = n1; n2 < n_radial; n2++) {
					for (int l = 0; l < (lmax + 1); l++) {

						const bool touches_excluded = ((n1 / N) == excluded) || ((n2 / N) == excluded);

						if (touches_excluded)
							EXPECT_DOUBLE_EQ(desc_vals.descriptors[s](c, counter), 0.0)
								<< "Feature " << counter << " of species " << s << ", cluster " << c
								<< " pairs the excluded species but is non-zero";
						else if (desc_vals.descriptors[s](c, counter) != 0.0)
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

	B2 desc(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs());

	check_gradient(desc);
}


TEST_F(MultiCutoffTest, GradientWithAsymmetricCutoffsB3) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "A non-symmetric cutoff matrix needs at least two species";

	std::vector<int> b3_settings = {nos, 2, 2};

	B3 desc(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, asymmetric_cutoffs());

	check_gradient(desc);
}


// ---------------------------------------------------------------------------
// A matrix that does not describe the configured species, or that carries a
// non-positive cutoff, has to be refused rather than silently misindexed.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, RejectsMissizedMatrix) {

	EXPECT_DEATH(
		B2(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
			CPKMatrixD::Constant(nos - 1, nos - 1, cutoff)),
		"");
}


TEST_F(MultiCutoffTest, RejectsNonPositiveCutoff) {

	CPKMatrixD cutoffs = CPKMatrixD::Constant(nos, nos, cutoff);
	cutoffs(0, 0) = 0.0;

	EXPECT_DEATH(
		B2(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, cutoffs),
		"");
}


// ---------------------------------------------------------------------------
// A descriptor may not reach past the neighbor list it is handed.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, RejectsCutoffBeyondNeighborList) {

	B2 desc(radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
		CPKMatrixD::Constant(nos, nos, cutoff * 2.0));

	std::vector<Descriptor*> calcs = {&desc};

	EXPECT_DEATH(Structure(cell, species, positions, cutoff, calcs), "");
}
