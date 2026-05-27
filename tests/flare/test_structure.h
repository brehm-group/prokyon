#ifndef TEST_STRUCTURE_H
#define TEST_STRUCTURE_H


#include <gtest/gtest.h>

#include "../../pk_math.h"



/**
 * @brief This class defines a test structure used by other test suits.
 *
 * @note Atoms 2 and 3 should have the same type that is different from
 * the 1st atom (for Permutation Invariance tests).
 * @note All atom distances should be >0.5 A (for Isolated Atoms tests).
 * @note The cutoff can be >(cell-size/2) or even >cell-size.
 */
class StructureTest : public ::testing::Test {
protected:
	std::vector<int> species;
	std::vector<CPKVector3> positions;
	CPKMatrix3 cell;

	int nos;
	double cutoff;

	void SetUp() override {

		// CH3OH
		species = {6, 1, 1, 1, 8, 1};

		// 4 x H2O
		// species = {8, 1, 1, 8, 1, 1, 8, 1, 1, 8, 1, 1};

		auto max_it = std::max_element(species.begin(), species.end());
		nos = (*max_it) + 1;

		// Define a cubic unit cell of 5.0 x 5.0 x 5.0
		cell(0, 0) = 5.0; cell(0, 1) = 0.0; cell(0, 2) = 0.0;
		cell(1, 0) = 0.0; cell(1, 1) = 5.0; cell(1, 2) = 0.0;
		cell(2, 0) = 0.0; cell(2, 1) = 0.0; cell(2, 2) = 5.0;

		// Define atom positions (CH3OH)
		positions.push_back(CPKVector3(1.5, 2.5, 2.5));
		positions.push_back(CPKVector3(2.7, 2.5, 2.5));
		positions.push_back(CPKVector3(1.5, 4.0, 2.5));
		positions.push_back(CPKVector3(1.5, 2.5, 3.6));
		positions.push_back(CPKVector3(5.4, 1.0, 2.5));
		positions.push_back(CPKVector3(6.0, 0.5, 1.5));

		// Atom positions (4 x H2O)
		// positions.push_back(CPKVector3( 2.092034, 3.308193, 1.477771 ));
		// positions.push_back(CPKVector3( 1.945145, 4.136920, 0.769740 ));
		// positions.push_back(CPKVector3( 1.340079, 3.731337, 2.160651 ));
		// positions.push_back(CPKVector3( 4.236741, 3.082391, 3.502556 ));
		// positions.push_back(CPKVector3( 3.251164, 3.323726, 3.060203 ));
		// positions.push_back(CPKVector3( 4.287453, 4.080002, 3.965404 ));
		// positions.push_back(CPKVector3( 1.432954, 2.623546, 4.622087 ));
		// positions.push_back(CPKVector3( 2.309800, 1.959292, 4.707194 ));
		// positions.push_back(CPKVector3( 0.836883, 1.808791, 4.184603 ));
		// positions.push_back(CPKVector3( 4.845966, 0.402835, 0.992946 ));
		// positions.push_back(CPKVector3( 5.028476, 0.726505, 2.029443 ));
		// positions.push_back(CPKVector3( 4.432453, 1.390832, 0.737676 ));

		cutoff = 2.5;
	}
};



#endif