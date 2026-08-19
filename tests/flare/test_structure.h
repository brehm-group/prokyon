#ifndef TEST_STRUCTURE_H
#define TEST_STRUCTURE_H


#include <gtest/gtest.h>

#include "../../pk_math.h"
#include "../../pk_linalg.h"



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

	CPKVectorD energy;
	CPKVectorD forces;
	CPKVectorD stress;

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

		cutoff = 2.5;

		// ---- CH3OH -----------------------------------------------
		// Atom positions
		positions.push_back(CPKVector3(1.5, 2.5, 2.5));
		positions.push_back(CPKVector3(2.7, 2.5, 2.5));
		positions.push_back(CPKVector3(1.5, 4.0, 2.5));
		positions.push_back(CPKVector3(1.5, 2.5, 3.6));
		positions.push_back(CPKVector3(5.4, 1.0, 2.5));
		positions.push_back(CPKVector3(6.0, 0.5, 1.5));

		// Total energy
		energy = CPKVectorD::Constant(1, -648.6);

		// Atomic forces
		forces = CPKVectorD(species.size() * 3);
		std::vector<double> f = {
			-2.531001, -1.780552, -1.484800,
			-2.001608, -3.389642, -1.081089,
			-0.601599, -0.175535, -0.378556,
			 6.096481,  1.430711, -5.734803,
			-2.904394,  2.129526,  4.483647,
			-2.904394,  2.129526,  4.483647
		};
		for (size_t i = 0; i < species.size() * 3; i++)
			forces(i) = f[i];

		// Stress tensor
		stress = CPKVectorD(6);
		std::vector<double> s = {
			-0.06319821, -0.03438321,  0.01854060,
			-0.10382885, -0.01797043, -0.03051468
		};
		for (size_t i = 0; i < 6; i++)
			stress(i) = s[i];
/*
		// ---- 4 x H2O ---------------------------------------------
		// Atom positions
		positions.push_back(CPKVector3( 2.092034, 3.308193, 1.477771 ));
		positions.push_back(CPKVector3( 1.945145, 4.136920, 0.769740 ));
		positions.push_back(CPKVector3( 1.340079, 3.731337, 2.160651 ));
		positions.push_back(CPKVector3( 4.236741, 3.082391, 3.502556 ));
		positions.push_back(CPKVector3( 3.251164, 3.323726, 3.060203 ));
		positions.push_back(CPKVector3( 4.287453, 4.080002, 3.965404 ));
		positions.push_back(CPKVector3( 1.432954, 2.623546, 4.622087 ));
		positions.push_back(CPKVector3( 2.309800, 1.959292, 4.707194 ));
		positions.push_back(CPKVector3( 0.836883, 1.808791, 4.184603 ));
		positions.push_back(CPKVector3( 4.845966, 0.402835, 0.992946 ));
		positions.push_back(CPKVector3( 5.028476, 0.726505, 2.029443 ));
		positions.push_back(CPKVector3( 4.432453, 1.390832, 0.737676 ));

		// Total energy
		energy = CPKVectorD::Constant(1, -1867.5);

		// Atomic forces
		forces = CPKVectorD(species.size() * 3);
		std::vector<double> f = {
			 0.850038, -3.390768,  2.519991,
			 2.665616, -2.150416, -2.132167,
			-4.014372,  5.527969,  0.071893,
			 3.265421, -1.419441,  0.733303,
			 0.370069, -4.142607, -1.287034,
			 0.384664, -8.263959, -4.059042,
			-3.034383,  3.111171,  0.055222,
			 1.824064,  3.588606,  1.230187,
			-0.985124,  5.337170,  3.187090,
			-0.545473, -1.506162, -4.002712,
			 1.649449, -3.599905,  0.587347,
			-0.007236, -0.011010, -0.013335
		};
		for (size_t i = 0; i < species.size() * 3; i++)
			forces(i) = f[i];

		// Stress tensor
		stress = CPKVectorD(6);
		std::vector<double> s = {
			-0.06177408,  0.04428150,  0.00709666,
			-0.11900714,  0.00320767, -0.02615204
		};
		for (size_t i = 0; i < 6; i++)
			stress(i) = s[i];
*/
	}
};



#endif