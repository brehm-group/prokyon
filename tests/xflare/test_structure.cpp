#include <gtest/gtest.h>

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
