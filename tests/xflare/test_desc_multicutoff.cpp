#include <gtest/gtest.h>

#include <functional>
#include <map>
#include <numeric>

#include "test_descriptors.h"
#include "../../src/xflare/descriptors/b1.h"
#include "../../src/xflare/descriptors/b2.h"
#include "../../src/xflare/descriptors/b2_norm.h"
#include "../../src/xflare/descriptors/b2_simple.h"
#include "../../src/xflare/descriptors/b3.h"



/**
 * @brief Tests for the per-type-pair cutoff matrix and the per-neighbor-species radial basis sizes.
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

	// Radial basis sizes n_max, n_max - 1, ... (at least 1) for the species present, 1 for the others.
	std::vector<int> per_species_nbas_rad(int n_max) const {
		std::vector<int> nbas_rad(nos, 1);
		const std::vector<int> present = present_species();
		for (int k = 0; k < (int)present.size(); k++)
			nbas_rad[present[k]] = std::max(1, n_max - k);
		return nbas_rad;
	}

	// r0 for the Agnesi radial basis, different for every pair of species and direction
	CPKLAMatrixD agnesi_r0() const {
		CPKLAMatrixD r0 = CPKLAMatrixD::Zero(m_IN, nos, nos);
		for (int i = 0; i < nos; i++)
			for (int j = 0; j < nos; j++)
				r0(i, j) = 0.9 + 0.02 * i + 0.04 * j + 0.01 * i * j;
		return r0;
	}

	// Tuples n1 <= n2 <= ... of "order" radial channels, in the order the descriptors enumerate them.
	static std::vector<std::vector<int>> channel_tuples(int n_radial, int order) {
		std::vector<std::vector<int>> tuples;
		std::vector<int> t(order, 0);
		std::function<void(int, int)> fill = [&](int pos, int start) {
			if (pos == order) {
				tuples.push_back(t);
				return;
			}
			for (int n = start; n < n_radial; n++) {
				t[pos] = n;
				fill(pos + 1, n);
			}
		};
		fill(0, 0);
		return tuples;
	}

	// Every column of "sub" (radial basis sizes nbas_rad) has to equal the column of "full" (n_max for
	// every species) that pairs the same radial channels. "order" is the number of channels per column
	// (1: B1, B2_Simple; 2: B2; 3: B3) and n_l the number of columns per channel tuple.
	void expect_column_subset(const CXF_DescriptorValues& sub, const CXF_DescriptorValues& full,
			const std::vector<int>& nbas_rad, int n_max, int order, int n_l) {

		// Channel k of species s is channel s * n_max + k of "full"
		std::vector<int> to_full;
		for (int s = 0; s < nos; s++)
			for (int k = 0; k < nbas_rad[s]; k++)
				to_full.push_back(s * n_max + k);

		const std::vector<std::vector<int>> sub_tuples = channel_tuples((int)to_full.size(), order);
		const std::vector<std::vector<int>> full_tuples = channel_tuples(nos * n_max, order);

		std::map<std::vector<int>, int> full_index;
		for (int i = 0; i < (int)full_tuples.size(); i++)
			full_index[full_tuples[i]] = i;

		ASSERT_EQ(sub.m_n_descriptors, (int)sub_tuples.size() * n_l);
		ASSERT_EQ(full.m_n_descriptors, (int)full_tuples.size() * n_l);
		ASSERT_EQ(sub.m_n_types, full.m_n_types);

		int nonzero = 0;

		for (int s = 0; s < sub.m_n_types; s++) {

			ASSERT_EQ(sub.m_n_clusters_by_type[s], full.m_n_clusters_by_type[s]);

			for (int c = 0; c < sub.m_n_clusters_by_type[s]; c++) {
				for (int i = 0; i < (int)sub_tuples.size(); i++) {

					std::vector<int> mapped(order);
					for (int j = 0; j < order; j++)
						mapped[j] = to_full[sub_tuples[i][j]];

					const int i_full = full_index.at(mapped);

					for (int l = 0; l < n_l; l++) {
						const double a = (double)sub.m_descriptors[s](c, i * n_l + l);
						const double b = (double)full.m_descriptors[s](c, i_full * n_l + l);
						EXPECT_DOUBLE_EQ(a, b) << "Species " << s << ", cluster " << c << ", feature " << i * n_l + l
							<< " differs from feature " << i_full * n_l + l << " of the uniform descriptor";
						if (a != 0.0)
							nonzero++;
					}
				}
			}
		}

		// Guard against the check above passing just because everything is zero.
		EXPECT_GT(nonzero, 0) << "All descriptors vanished, so the test proves nothing";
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


// ---------------------------------------------------------------------------
// A uniform list of radial basis sizes has to reproduce the scalar path exactly.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, UniformNbasRadMatchesScalarB1) {

	std::vector<int> b1_settings = {nos, N, 0};

	CXF_B1 desc_scalar(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings);
	CXF_B1 desc_list(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff), std::vector<int>(nos, N));

	std::vector<CXF_Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<CXF_Descriptor*> list_calcs = {&desc_list};

	CXF_Structure struc_scalar(m_IN, cell, species, positions, cutoff, scalar_calcs);
	CXF_Structure struc_list(m_IN, cell, species, positions, cutoff, list_calcs);

	expect_same_values(desc_scalar.compute_struc(struc_scalar), desc_list.compute_struc(struc_list));
}


TEST_F(MultiCutoffTest, UniformNbasRadMatchesScalarB2) {

	CXF_B2 desc_scalar(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	CXF_B2 desc_list(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff), std::vector<int>(nos, N));

	std::vector<CXF_Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<CXF_Descriptor*> list_calcs = {&desc_list};

	CXF_Structure struc_scalar(m_IN, cell, species, positions, cutoff, scalar_calcs);
	CXF_Structure struc_list(m_IN, cell, species, positions, cutoff, list_calcs);

	expect_same_values(desc_scalar.compute_struc(struc_scalar), desc_list.compute_struc(struc_list));
}


TEST_F(MultiCutoffTest, UniformNbasRadMatchesScalarB2Simple) {

	CXF_B2_Simple desc_scalar(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	CXF_B2_Simple desc_list(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff), std::vector<int>(nos, N));

	std::vector<CXF_Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<CXF_Descriptor*> list_calcs = {&desc_list};

	CXF_Structure struc_scalar(m_IN, cell, species, positions, cutoff, scalar_calcs);
	CXF_Structure struc_list(m_IN, cell, species, positions, cutoff, list_calcs);

	expect_same_values(desc_scalar.compute_struc(struc_scalar), desc_list.compute_struc(struc_list));
}


TEST_F(MultiCutoffTest, UniformNbasRadMatchesScalarB2Norm) {

	CXF_B2_Norm desc_scalar(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings);
	CXF_B2_Norm desc_list(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff), std::vector<int>(nos, N));

	std::vector<CXF_Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<CXF_Descriptor*> list_calcs = {&desc_list};

	CXF_Structure struc_scalar(m_IN, cell, species, positions, cutoff, scalar_calcs);
	CXF_Structure struc_list(m_IN, cell, species, positions, cutoff, list_calcs);

	expect_same_values(desc_scalar.compute_struc(struc_scalar), desc_list.compute_struc(struc_list));
}


TEST_F(MultiCutoffTest, UniformNbasRadMatchesScalarB3) {

	std::vector<int> b3_settings = {nos, 2, 2};

	CXF_B3 desc_scalar(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings);
	CXF_B3 desc_list(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings,
		CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff), std::vector<int>(nos, 2));

	std::vector<CXF_Descriptor*> scalar_calcs = {&desc_scalar};
	std::vector<CXF_Descriptor*> list_calcs = {&desc_list};

	CXF_Structure struc_scalar(m_IN, cell, species, positions, cutoff, scalar_calcs);
	CXF_Structure struc_list(m_IN, cell, species, positions, cutoff, list_calcs);

	#ifdef PK_NDP_FAST_BRANCH
		// The fast B3 code sums the norms and force dots in an order that changes between runs
		expect_same_values(desc_scalar.compute_struc(struc_scalar), desc_list.compute_struc(struc_list), fast_branch_tolerance);
	#else
		expect_same_values(desc_scalar.compute_struc(struc_scalar), desc_list.compute_struc(struc_list));
	#endif
}


// ---------------------------------------------------------------------------
// The chebyshev basis does not depend on its size, so fewer radial functions for
// a species only drop the columns of its higher channels: every column has to
// equal the one of a uniform descriptor with the largest size.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, PerSpeciesNbasRadIsColumnSubsetB1) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	std::vector<int> b1_settings = {nos, N, 0};
	const std::vector<int> nbas_rad = per_species_nbas_rad(N);

	CXF_B1 desc_sub(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B1 desc_full(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings, asymmetric_cutoffs());

	std::vector<CXF_Descriptor*> sub_calcs = {&desc_sub};
	std::vector<CXF_Descriptor*> full_calcs = {&desc_full};

	CXF_Structure struc_sub(m_IN, cell, species, positions, cutoff, sub_calcs);
	CXF_Structure struc_full(m_IN, cell, species, positions, cutoff, full_calcs);

	expect_column_subset(desc_sub.compute_struc(struc_sub), desc_full.compute_struc(struc_full), nbas_rad, N, 1, 1);
}


TEST_F(MultiCutoffTest, PerSpeciesNbasRadIsColumnSubsetB2) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	const std::vector<int> nbas_rad = per_species_nbas_rad(N);

	CXF_B2 desc_sub(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B2 desc_full(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs());

	std::vector<CXF_Descriptor*> sub_calcs = {&desc_sub};
	std::vector<CXF_Descriptor*> full_calcs = {&desc_full};

	CXF_Structure struc_sub(m_IN, cell, species, positions, cutoff, sub_calcs);
	CXF_Structure struc_full(m_IN, cell, species, positions, cutoff, full_calcs);

	expect_column_subset(desc_sub.compute_struc(struc_sub), desc_full.compute_struc(struc_full), nbas_rad, N, 2, lmax + 1);
}


TEST_F(MultiCutoffTest, PerSpeciesNbasRadIsColumnSubsetB2Simple) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	const std::vector<int> nbas_rad = per_species_nbas_rad(N);

	CXF_B2_Simple desc_sub(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B2_Simple desc_full(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs());

	std::vector<CXF_Descriptor*> sub_calcs = {&desc_sub};
	std::vector<CXF_Descriptor*> full_calcs = {&desc_full};

	CXF_Structure struc_sub(m_IN, cell, species, positions, cutoff, sub_calcs);
	CXF_Structure struc_full(m_IN, cell, species, positions, cutoff, full_calcs);

	expect_column_subset(desc_sub.compute_struc(struc_sub), desc_full.compute_struc(struc_full), nbas_rad, N, 1, lmax + 1);
}


TEST_F(MultiCutoffTest, PerSpeciesNbasRadIsColumnSubsetB3) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	const int b3_n = 3;
	std::vector<int> b3_settings = {nos, b3_n, 2};
	const std::vector<int> nbas_rad = per_species_nbas_rad(b3_n);

	CXF_B3 desc_sub(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B3 desc_full(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, asymmetric_cutoffs());

	std::vector<CXF_Descriptor*> sub_calcs = {&desc_sub};
	std::vector<CXF_Descriptor*> full_calcs = {&desc_full};

	CXF_Structure struc_sub(m_IN, cell, species, positions, cutoff, sub_calcs);
	CXF_Structure struc_full(m_IN, cell, species, positions, cutoff, full_calcs);

	expect_column_subset(desc_sub.compute_struc(struc_sub), desc_full.compute_struc(struc_full), nbas_rad, b3_n, 3,
		(int)desc_sub.m_angular_basis.size());
}


// ---------------------------------------------------------------------------
// The normalized descriptor with per-species sizes has to be the unnormalized
// one with the same sizes, divided by its norm.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, PerSpeciesNbasRadNormalizationB2Norm) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	const std::vector<int> nbas_rad = per_species_nbas_rad(N);

	CXF_B2_Norm desc_norm(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B2 desc_raw(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), nbas_rad);

	check_normalization(desc_norm, desc_raw);
}


// ---------------------------------------------------------------------------
// The descriptor length follows from R, the total number of radial channels.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, PerSpeciesNbasRadDimensionality) {

	const std::vector<int> nbas_rad = per_species_nbas_rad(N);
	const int r = std::accumulate(nbas_rad.begin(), nbas_rad.end(), 0);
	const CPKLAMatrixD cutoffs = CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff);

	std::vector<int> b1_settings = {nos, N, 0};
	CXF_B1 desc_b1(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings, cutoffs, nbas_rad);
	check_dimensionality(desc_b1, r);

	CXF_B2 desc_b2(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, cutoffs, nbas_rad);
	check_dimensionality(desc_b2, (r * (r + 1) / 2) * (lmax + 1));

	CXF_B2_Simple desc_b2_simple(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, cutoffs, nbas_rad);
	check_dimensionality(desc_b2_simple, r * (lmax + 1));

	CXF_B2_Norm desc_b2_norm(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, cutoffs, nbas_rad);
	check_dimensionality(desc_b2_norm, (r * (r + 1) / 2) * (lmax + 1));

	std::vector<int> b3_settings = {nos, N, 2};
	CXF_B3 desc_b3(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, cutoffs, nbas_rad);
	check_dimensionality(desc_b3, (r * (r + 1) * (r + 2) / 6) * (int)desc_b3.m_angular_basis.size());
}


// ---------------------------------------------------------------------------
// The analytical force derivatives have to stay exact with per-species sizes,
// which also covers the species-block skip in the B2 force paths.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadB1) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	std::vector<int> b1_settings = {nos, N, 0};

	CXF_B1 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings, asymmetric_cutoffs(), per_species_nbas_rad(N));

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadB2) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	CXF_B2 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), per_species_nbas_rad(N));

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadB2Simple) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	CXF_B2_Simple desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), per_species_nbas_rad(N));

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadB2Norm) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	CXF_B2_Norm desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), per_species_nbas_rad(N));

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadB3) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	std::vector<int> b3_settings = {nos, 3, 2};

	CXF_B3 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, asymmetric_cutoffs(), per_species_nbas_rad(3));

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


// ---------------------------------------------------------------------------
// A list that does not give one size >= 1 per species has to be refused.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, RejectsMissizedNbasRad) {

	EXPECT_DEATH(
		CXF_B2(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
			CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff), std::vector<int>(nos - 1, N)),
		"");
}


TEST_F(MultiCutoffTest, RejectsZeroNbasRad) {

	std::vector<int> nbas_rad(nos, N);
	nbas_rad[ 0 ] = 0;

	EXPECT_DEATH(
		CXF_B2(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings,
			CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff), nbas_rad),
		"");
}


// ---------------------------------------------------------------------------
// The Agnesi transform depends on the species pair only, not on the radial basis
// size, so per-species sizes still only drop columns of the uniform descriptor.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, PerSpeciesNbasRadIsColumnSubsetAgnesiB1) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	std::vector<int> b1_settings = {nos, N, 0};
	const std::vector<int> nbas_rad = per_species_nbas_rad(N);

	CXF_B1 desc_sub(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B1 desc_full(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings, asymmetric_cutoffs());

	desc_sub.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);
	desc_full.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	std::vector<CXF_Descriptor*> sub_calcs = {&desc_sub};
	std::vector<CXF_Descriptor*> full_calcs = {&desc_full};

	CXF_Structure struc_sub(m_IN, cell, species, positions, cutoff, sub_calcs);
	CXF_Structure struc_full(m_IN, cell, species, positions, cutoff, full_calcs);

	expect_column_subset(desc_sub.compute_struc(struc_sub), desc_full.compute_struc(struc_full), nbas_rad, N, 1, 1);
}


TEST_F(MultiCutoffTest, PerSpeciesNbasRadIsColumnSubsetAgnesiB2) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	const std::vector<int> nbas_rad = per_species_nbas_rad(N);

	CXF_B2 desc_sub(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B2 desc_full(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs());

	desc_sub.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);
	desc_full.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	std::vector<CXF_Descriptor*> sub_calcs = {&desc_sub};
	std::vector<CXF_Descriptor*> full_calcs = {&desc_full};

	CXF_Structure struc_sub(m_IN, cell, species, positions, cutoff, sub_calcs);
	CXF_Structure struc_full(m_IN, cell, species, positions, cutoff, full_calcs);

	expect_column_subset(desc_sub.compute_struc(struc_sub), desc_full.compute_struc(struc_full), nbas_rad, N, 2, lmax + 1);
}


TEST_F(MultiCutoffTest, PerSpeciesNbasRadIsColumnSubsetAgnesiB2Simple) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	const std::vector<int> nbas_rad = per_species_nbas_rad(N);

	CXF_B2_Simple desc_sub(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B2_Simple desc_full(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs());

	desc_sub.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);
	desc_full.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	std::vector<CXF_Descriptor*> sub_calcs = {&desc_sub};
	std::vector<CXF_Descriptor*> full_calcs = {&desc_full};

	CXF_Structure struc_sub(m_IN, cell, species, positions, cutoff, sub_calcs);
	CXF_Structure struc_full(m_IN, cell, species, positions, cutoff, full_calcs);

	expect_column_subset(desc_sub.compute_struc(struc_sub), desc_full.compute_struc(struc_full), nbas_rad, N, 1, lmax + 1);
}


TEST_F(MultiCutoffTest, PerSpeciesNbasRadIsColumnSubsetAgnesiB3) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	const int b3_n = 3;
	std::vector<int> b3_settings = {nos, b3_n, 2};
	const std::vector<int> nbas_rad = per_species_nbas_rad(b3_n);

	CXF_B3 desc_sub(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B3 desc_full(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, asymmetric_cutoffs());

	desc_sub.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);
	desc_full.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	std::vector<CXF_Descriptor*> sub_calcs = {&desc_sub};
	std::vector<CXF_Descriptor*> full_calcs = {&desc_full};

	CXF_Structure struc_sub(m_IN, cell, species, positions, cutoff, sub_calcs);
	CXF_Structure struc_full(m_IN, cell, species, positions, cutoff, full_calcs);

	expect_column_subset(desc_sub.compute_struc(struc_sub), desc_full.compute_struc(struc_full), nbas_rad, b3_n, 3,
		(int)desc_sub.m_angular_basis.size());
}


TEST_F(MultiCutoffTest, PerSpeciesNbasRadNormalizationAgnesiB2Norm) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	const std::vector<int> nbas_rad = per_species_nbas_rad(N);

	CXF_B2_Norm desc_norm(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), nbas_rad);
	CXF_B2 desc_raw(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), nbas_rad);

	desc_norm.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);
	desc_raw.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	check_normalization(desc_norm, desc_raw);
}


// ---------------------------------------------------------------------------
// Force derivatives with per-species sizes and the Agnesi radial basis.
// ---------------------------------------------------------------------------
TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadAgnesiB1) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	std::vector<int> b1_settings = {nos, N, 0};

	CXF_B1 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b1_settings, asymmetric_cutoffs(), per_species_nbas_rad(N));
	desc.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadAgnesiB2) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	CXF_B2 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), per_species_nbas_rad(N));
	desc.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadAgnesiB2Simple) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	CXF_B2_Simple desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), per_species_nbas_rad(N));
	desc.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadAgnesiB2Norm) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	CXF_B2_Norm desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, asymmetric_cutoffs(), per_species_nbas_rad(N));
	desc.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}


TEST_F(MultiCutoffTest, GradientWithPerSpeciesNbasRadAgnesiB3) {

	if (present_species().size() < 2)
		GTEST_SKIP() << "Different radial basis sizes need at least two species";

	std::vector<int> b3_settings = {nos, 3, 2};

	CXF_B3 desc(m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, b3_settings, asymmetric_cutoffs(), per_species_nbas_rad(3));
	desc.init_agnesi(agnesi_r0(), CXF_AgnesiParams::default_p, CXF_AgnesiParams::default_q);

	check_gradient(desc);
	#ifdef PK_XFLARE_LOWMEM
		check_force_dervs(desc);
	#endif
}
