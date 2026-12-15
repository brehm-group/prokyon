#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "../test_instance.h"
#include "../../src/core/pk_math.h"
#include "../../src/xflare/structure.h"



// ------------------------------------------------------------
// Non-periodic structure
// ------------------------------------------------------------

TEST(StructureTest, NonPeriodicNeighbors) {
	// Setup 2 atoms: Atom 0 at (0, 0, 0), Atom 1 at (2, 0, 0)
	std::vector<int> species = { 1, 8 }; // e.g., H and O
	std::vector<CPKVector3> positions;
	positions.push_back(CPKVector3(0.0, 0.0, 0.0));
	positions.push_back(CPKVector3(2.0, 0.0, 0.0));

	// Initialize non-periodic structure with cutoff = 2.5
	// Note: empty descriptor vector passed since we only test Structure logic
	std::vector<CXF_Descriptor*> empty_descriptors;
	CXF_Structure struc(g_IN, species, positions, 2.5, empty_descriptors);

	// Basic checks
	EXPECT_EQ(struc.m_noa, 2);
	EXPECT_FALSE(struc.m_bPeriodic);

	// Check neighbor counts
	// Atom 0 should see Atom 1, and Atom 1 should see Atom 0
	EXPECT_EQ(struc.m_neighbor_count[0], 1);
	EXPECT_EQ(struc.m_neighbor_count[1], 1);
	EXPECT_EQ(struc.m_n_neighbors, 2); // Total neighbor pairs

	// Check relative positions (distance and vector) for Atom 0's neighbor
	// relative_positions stores: [distance, dx, dy, dz]
	EXPECT_DOUBLE_EQ(struc.m_relative_positions(0, 0), 2.0); // distance = 2.0
	EXPECT_DOUBLE_EQ(struc.m_relative_positions(0, 1), 2.0); // dx = x1 - x0 = 2.0
	EXPECT_DOUBLE_EQ(struc.m_relative_positions(0, 2), 0.0); // dy = y1 - y0 = 0.0
	EXPECT_DOUBLE_EQ(struc.m_relative_positions(0, 3), 0.0); // dz = z1 - z0 = 0.0

	// Verify stored species and index
	EXPECT_EQ(struc.m_neighbor_species[0], 8);
	EXPECT_EQ(struc.m_structure_indices[0], 1);
}


TEST(StructureTest, NonPeriodicCutoffFilter) {
	// Same as above, but with a cutoff too small to see the other atom
	std::vector<int> species = { 1, 8 };
	std::vector<CPKVector3> positions;
	positions.push_back(CPKVector3(0.0, 0.0, 0.0));
	positions.push_back(CPKVector3(2.0, 0.0, 0.0));

	std::vector<CXF_Descriptor*> empty_descriptors;
	CXF_Structure struc(g_IN, species, positions, 1.5, empty_descriptors); // Cutoff 1.5 < 2.0

	EXPECT_EQ(struc.m_neighbor_count[0], 0);
	EXPECT_EQ(struc.m_neighbor_count[1], 0);
	EXPECT_EQ(struc.m_n_neighbors, 0);
}


// ------------------------------------------------------------
// Periodic structure
// ------------------------------------------------------------

TEST(StructureTest, PeriodicWrapping) {
	// Cubic cell: 5 x 5 x 5
	CPKMatrix3 cell;
	cell(0,0) = 5.0; cell(0,1) = 0.0; cell(0,2) = 0.0;
	cell(1,0) = 0.0; cell(1,1) = 5.0; cell(1,2) = 0.0;
	cell(2,0) = 0.0; cell(2,1) = 0.0; cell(2,2) = 5.0;

	std::vector<int> species = { 1 };
	std::vector<CPKVector3> positions;

	// Place atom outside the box at (7, -2, 5.5)
	positions.push_back(CPKVector3(7.0, -2.0, 5.5));

	CXF_Structure struc(g_IN, cell, species, positions);

	// Basic checks
	EXPECT_TRUE(struc.m_bPeriodic);
	EXPECT_NEAR(struc.m_volume, 125.0, 1e-12);

	// It should be wrapped to (2.0, 3.0, 0.5)
	EXPECT_NEAR(struc.m_wrapped_positions[0][0], 2.0, 1e-12);
	EXPECT_NEAR(struc.m_wrapped_positions[0][1], 3.0, 1e-12);
	EXPECT_NEAR(struc.m_wrapped_positions[0][2], 0.5, 1e-12);
}


TEST(StructureTest, PeriodicSweepNeighbors) {
	// Cubic cell: 5 x 5 x 5
	CPKMatrix3 cell;
	cell(0,0) = 5.0; cell(0,1) = 0.0; cell(0,2) = 0.0;
	cell(1,0) = 0.0; cell(1,1) = 5.0; cell(1,2) = 0.0;
	cell(2,0) = 0.0; cell(2,1) = 0.0; cell(2,2) = 5.0;

	// Single atom at (0, 0, 0)
	std::vector<int> species = { 1 };
	std::vector<CPKVector3> positions;
	positions.push_back(CPKVector3(0.0, 0.0, 0.0));

	// If cutoff is 6.0, the atom should see its own periodic images in adjacent cells!
	// Specifically, at (+/- 5, 0, 0), (0, +/- 5, 0), (0, 0, +/- 5)
	std::vector<CXF_Descriptor*> empty_descriptors;
	CXF_Structure struc(g_IN, cell, species, positions, 6.0, empty_descriptors);

	// If cutoff is 6.0, the atom should see the 6 nearest neighbor periodic images
	EXPECT_EQ(struc.m_neighbor_count[0], 6);

	// Verify distance of the first found neighbor is 5.0
	EXPECT_DOUBLE_EQ(struc.m_relative_positions(0, 0), 5.0);
}


// Neighbor counts over images -nimg..nimg, with the same arithmetic as compute_neighbors()
static std::vector<int> BruteForceNeighborCounts(const CXF_Structure & struc, double cutoff, int nimg) {
	const int noa = (int)struc.m_wrapped_positions.size();
	const CPKMatrix3 & cell = struc.m_cell;
	std::vector<int> counts(noa, 0);

	for (int i = 0; i < noa; i++) {
		for (int j = 0; j < noa; j++) {
			const double dx = struc.m_wrapped_positions[j][0] - struc.m_wrapped_positions[i][0];
			const double dy = struc.m_wrapped_positions[j][1] - struc.m_wrapped_positions[i][1];
			const double dz = struc.m_wrapped_positions[j][2] - struc.m_wrapped_positions[i][2];
			for (int s1 = -nimg; s1 <= nimg; s1++) {
				for (int s2 = -nimg; s2 <= nimg; s2++) {
					for (int s3 = -nimg; s3 <= nimg; s3++) {
						const double imx = dx + s1 * cell(0, 0) + s2 * cell(0, 1) + s3 * cell(0, 2);
						const double imy = dy + s1 * cell(1, 0) + s2 * cell(1, 1) + s3 * cell(1, 2);
						const double imz = dz + s1 * cell(2, 0) + s2 * cell(2, 1) + s3 * cell(2, 2);
						const double distsq = imx*imx + imy*imy + imz*imz;
						if ((distsq < cutoff*cutoff) && (distsq != 0))
							counts[i]++;
					}
				}
			}
		}
	}

	return counts;
}


// Fractional coordinates from a fixed seed, the same on every platform
static std::vector<CPKVector3> RandomPositions(const CPKMatrix3 & cell, int n, unsigned int seed) {
	std::mt19937 rng(seed);
	std::vector<CPKVector3> positions;
	for (int i = 0; i < n; i++) {
		const double f0 = rng() / 4294967296.0;
		const double f1 = rng() / 4294967296.0;
		const double f2 = rng() / 4294967296.0;
		positions.push_back(cell * CPKVector3(f0, f1, f2));
	}
	return positions;
}


TEST(StructureTest, PeriodicTriclinicSweep) {
	// Triclinic cell a=(4,0,0), b=(2,4,0), c=(2,2,4). The smallest plane spacing is
	// 64/sqrt(336) = 3.4915 (b-c planes); the in-plane heights of the vector pairs give 3.5777.
	CPKMatrix3 cell;
	cell(0,0) = 4.0; cell(0,1) = 2.0; cell(0,2) = 2.0;
	cell(1,0) = 0.0; cell(1,1) = 4.0; cell(1,2) = 2.0;
	cell(2,0) = 0.0; cell(2,1) = 0.0; cell(2,2) = 4.0;

	const CPKVector3 a(4.0, 0.0, 0.0), b(2.0, 4.0, 0.0), c(2.0, 2.0, 4.0);
	CPKVector3 normal = CrossP(b, c);
	normal.Normalize();
	const double spacing = DotP(a, normal);

	// Pairs that are 1.01 and 2.01 plane spacings apart along the normal, starting at
	// fractional a = 0.995: after wrapping they need image 2 and 3 along a
	std::vector<CPKVector3> positions;
	const CPKVector3 p0 = cell * CPKVector3(0.995, 0.5, 0.5);
	const CPKVector3 p2 = cell * CPKVector3(0.995, 0.7, 0.7);
	positions.push_back(p0);
	positions.push_back(p0 + normal * (1.01 * spacing));
	positions.push_back(p2);
	positions.push_back(p2 + normal * (2.01 * spacing));

	const std::vector<CPKVector3> random_positions = RandomPositions(cell, 16, 1234);
	positions.insert(positions.end(), random_positions.begin(), random_positions.end());

	std::vector<int> species(positions.size(), 0);
	std::vector<CXF_Descriptor*> empty_descriptors;

	// 3.55 needs 2 images, 7.05 needs 3; the in-plane heights give one less
	for (const double cutoff : { 3.55, 7.05 }) {
		SCOPED_TRACE("cutoff = " + std::to_string(cutoff));

		CXF_Structure struc(g_IN, cell, species, positions, cutoff, empty_descriptors);
		const std::vector<int> ref = BruteForceNeighborCounts(struc, cutoff, 4);

		int ref_total = 0;
		for (int i = 0; i < (int)positions.size(); i++) {
			EXPECT_EQ(struc.m_neighbor_count[i], ref[i]) << "atom " << i;
			ref_total += ref[i];
		}
		EXPECT_EQ(struc.m_n_neighbors, ref_total);
	}
}


TEST(StructureTest, PeriodicEquivalentBasis) {
	// Monoclinic NASICON cell, and the same lattice with c' = c + b (triclinic)
	CPKMatrix3 cell1;
	cell1(0,0) = 13.01; cell1(0,1) =  0.00; cell1(0,2) =  0.00;
	cell1(1,0) =  0.00; cell1(1,1) = 18.11; cell1(1,2) =  0.00;
	cell1(2,0) = -8.69; cell1(2,1) =  0.00; cell1(2,2) = 18.44;

	CPKMatrix3 cell2 = cell1;
	cell2(1,2) = cell1(1,2) + cell1(1,1);

	const std::vector<CPKVector3> positions = RandomPositions(cell1, 20, 4321);
	std::vector<int> species(positions.size(), 0);
	std::vector<CXF_Descriptor*> empty_descriptors;

	// The smallest plane spacing of cell2 is 11.7 Angstrom: 12.5 needs 2 images there
	for (const double cutoff : { 6.0, 12.5 }) {
		SCOPED_TRACE("cutoff = " + std::to_string(cutoff));

		CXF_Structure struc1(g_IN, cell1, species, positions, cutoff, empty_descriptors);
		CXF_Structure struc2(g_IN, cell2, species, positions, cutoff, empty_descriptors);

		EXPECT_NEAR(struc1.m_volume, struc2.m_volume, 1e-9);
		EXPECT_EQ(struc1.m_n_neighbors, struc2.m_n_neighbors);

		for (int i = 0; i < (int)positions.size(); i++) {
			ASSERT_EQ(struc1.m_neighbor_count[i], struc2.m_neighbor_count[i]) << "atom " << i;

			// Same neighbor distances, in any order
			std::vector<double> d1, d2;
			for (int k = 0; k < struc1.m_neighbor_count[i]; k++) {
				d1.push_back(struc1.m_relative_positions(struc1.m_cumulative_neighbor_count[i] + k, 0));
				d2.push_back(struc2.m_relative_positions(struc2.m_cumulative_neighbor_count[i] + k, 0));
			}
			std::sort(d1.begin(), d1.end());
			std::sort(d2.begin(), d2.end());
			for (int k = 0; k < (int)d1.size(); k++)
				EXPECT_NEAR(d1[k], d2[k], 1e-9) << "atom " << i << ", neighbor " << k;
		}
	}
}
