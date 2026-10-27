#ifndef TEST_STRUCTURE_H
#define TEST_STRUCTURE_H


#include <gtest/gtest.h>

#include "../test_instance.h"
#include "../../src/core/pk_math.h"
#include "../../src/core/pk_linalg.h"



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
	CPKInstance & m_IN = g_IN;
	CPKLinAlg & m_LA = g_IN.m_LA;

	std::vector<int> species;
	std::vector<CPKVector3> positions;
	CPKMatrix3 cell;

	CPKLAVectorD energy{m_IN};
	CPKLAVectorD forces{m_IN};
	CPKLAVectorD stress{m_IN};

	int nos;
	double cutoff;

	void SetUp() override {

		// CH3OH
		species = {6, 1, 1, 1, 8, 1};

		// LiN(F3CSO2)2 + 2 x CO(NH2)2
		// species = {6, 9, 9, 9, 16, 8, 8, 7, 16, 8, 8, 6, 9, 9, 9, 3, 8, 6, 7, 1, 1, 7, 1, 1, 8, 6, 7, 1, 1, 7, 1, 1};

		auto max_it = std::max_element(species.begin(), species.end());
		nos = (*max_it) + 1;

		// ---- CH3OH -----------------------------------------------
		// Define a cubic unit cell of 5.0 x 5.0 x 5.0
		cell(0, 0) = 5.0; cell(0, 1) = 0.0; cell(0, 2) = 0.0;
		cell(1, 0) = 0.0; cell(1, 1) = 5.0; cell(1, 2) = 0.0;
		cell(2, 0) = 0.0; cell(2, 1) = 0.0; cell(2, 2) = 5.0;

		cutoff = 2.8;

		// Atom positions
		positions.push_back(CPKVector3(1.5, 2.5, 2.5));
		positions.push_back(CPKVector3(2.7, 2.5, 2.5));
		positions.push_back(CPKVector3(1.5, 4.0, 2.5));
		positions.push_back(CPKVector3(1.5, 2.5, 3.6));
		positions.push_back(CPKVector3(5.4, 1.0, 2.5));
		positions.push_back(CPKVector3(6.0, 0.5, 1.5));

		// Total energy
		energy = CPKLAVectorD::Constant(m_IN, 1, -648.6);

		// Atomic forces
		forces = CPKLAVectorD(m_IN, species.size() * 3);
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
		stress = CPKLAVectorD(m_IN, 6);
		std::vector<double> s = {
			-0.06319821, -0.03438321,  0.01854060,
			-0.10382885, -0.01797043, -0.03051468
		};
		for (size_t i = 0; i < 6; i++)
			stress(i) = s[i];
/*
		// ---- LiN(F3CSO2)2 + 2 x CO(NH2)2 -------------------------
		// Define a cubic unit cell of 10.0 x 10.0 x 10.0
		cell(0, 0) = 10.0; cell(0, 1) =  0.0; cell(0, 2) =  0.0;
		cell(1, 0) =  0.0; cell(1, 1) = 10.0; cell(1, 2) =  0.0;
		cell(2, 0) =  0.0; cell(2, 1) =  0.0; cell(2, 2) = 10.0;

		cutoff = 4.0;

		// Atom positions
		positions.push_back(CPKVector3( 3.387230, 4.693780, 5.146790 ));
		positions.push_back(CPKVector3( 3.479540, 5.007780, 3.755810 ));
		positions.push_back(CPKVector3( 2.051780, 4.490700, 5.318610 ));
		positions.push_back(CPKVector3( 3.686170, 5.809320, 5.891160 ));
		positions.push_back(CPKVector3( 4.469330, 3.250840, 5.586200 ));
		positions.push_back(CPKVector3( 3.836610, 2.569510, 6.717670 ));
		positions.push_back(CPKVector3( 4.576580, 2.497780, 4.318570 ));
		positions.push_back(CPKVector3( 5.847760, 4.087150, 5.802700 ));
		positions.push_back(CPKVector3( 7.048870, 3.612900, 6.765830 ));
		positions.push_back(CPKVector3( 7.800070, 2.509980, 6.244650 ));
		positions.push_back(CPKVector3( 6.601880, 3.523100, 8.185310 ));
		positions.push_back(CPKVector3( 8.064840, 5.075540, 6.872140 ));
		positions.push_back(CPKVector3( 9.070740, 4.753230, 7.832970 ));
		positions.push_back(CPKVector3( 8.783850, 5.406250, 5.764520 ));
		positions.push_back(CPKVector3( 7.443820, 6.195270, 7.378330 ));
		positions.push_back(CPKVector3( 7.305840, 8.715580, 2.680170 ));
		positions.push_back(CPKVector3( 8.767770, 1.393920, 2.144070 ));
		positions.push_back(CPKVector3( 7.605980, 1.801610, 1.954480 ));
		positions.push_back(CPKVector3( 7.157280, 2.623450, 0.931290 ));
		positions.push_back(CPKVector3( 6.620080, 1.539760, 3.897530 ));
		positions.push_back(CPKVector3( 5.549510, 1.447610, 2.683490 ));
		positions.push_back(CPKVector3( 6.538470, 1.267380, 2.898290 ));
		positions.push_back(CPKVector3( 7.583680, 2.574420, 0.038220 ));
		positions.push_back(CPKVector3( 6.127610, 2.740290, 0.829190 ));
		positions.push_back(CPKVector3( 1.407550, 7.185360, 7.967530 ));
		positions.push_back(CPKVector3( 2.225610, 8.092290, 7.865080 ));
		positions.push_back(CPKVector3( 3.262250, 8.361740, 8.785460 ));
		positions.push_back(CPKVector3( 4.236140, 8.570390, 8.700420 ));
		positions.push_back(CPKVector3( 2.954320, 8.010090, 9.755530 ));
		positions.push_back(CPKVector3( 2.299910, 8.855980, 6.627780 ));
		positions.push_back(CPKVector3( 1.579720, 8.626380, 5.955640 ));
		positions.push_back(CPKVector3( 2.416030, 9.950310, 6.620120 ));

		// Total energy
		energy = CPKLAVectorD::Constant(m_IN, 1, -9223.24);

		// Atomic forces
		forces = CPKLAVectorD(m_IN, species.size() * 3);
		std::vector<double> f = {
			 0.544157, -0.357170,  2.289509,
			 1.340309, -0.565931,  0.180027,
			 0.015262, -1.237271, -1.079789,
			-3.960773, -1.240340,  2.319777,
			 0.836102,  0.924126, -1.039038,
			-0.579812,  0.659973,  1.505239,
			-1.808892,  2.373873, -1.221110,
			 1.089020, -1.151349, -0.540324,
			 0.621959,  0.075952, -0.305273,
			 0.919727, -0.092478, -1.870332,
			 3.537042,  2.118552,  1.624620,
			-1.787507,  0.224122, -1.394610,
			-1.223211, -0.123431,  0.457632,
			 0.331297, -1.428648, -1.058140,
			 0.512768, -0.031738, -0.918714,
			-0.068743, -0.310193,  0.307919,
			-0.247934, -1.050745,  0.922493,
			 0.887442,  0.153772, -0.851339,
			-1.950658,  0.765122, -0.632398,
			 0.657503,  0.367364, -0.193408,
			-1.614898, -1.009103,  1.920342,
			 1.223599, -0.062174,  0.286858,
			 0.745561, -0.167579, -0.821158,
			 0.486413,  0.911515,  0.680063,
			 1.006967,  0.485130, -2.478974,
			-2.971683, -1.107228,  2.685001,
			 0.034017,  0.295201, -0.849297,
			 1.038461,  0.552057, -2.241345,
			 0.498159,  2.232693,  1.206811,
			-0.112946, -0.379730,  0.367009,
			 0.054269, -2.910577,  0.585403,
			 0.039344, -0.037278, -0.016619
		};
		for (size_t i = 0; i < species.size() * 3; i++)
			forces(i) = f[i];

		// Stress tensor
		stress = CPKLAVectorD(m_IN, 6);
		std::vector<double> s = {
			-0.01837629, -0.00045216, -0.00136638,
			-0.01592033,  0.00311926, -0.02374864
		};
		for (size_t i = 0; i < 6; i++)
			stress(i) = s[i];
*/
	}
};



#endif