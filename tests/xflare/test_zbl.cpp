#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "../../src/core/pk_model_xflare.h"
#include "../../src/core/pk_system.h"
#include "../test_instance.h"



// ZBL engine in the covalent-radius mode used by the model (O, H with alpha = 1)

class ZBLTest : public ::testing::Test {
protected:
	ZBLTest() : ord( { 8, 1 } ), bl( g_IN, 2, 2 ) {
		for (int a=0;a<2;a++)
			for (int b=0;b<2;b++)
				bl( a, b ) = cordero_covalent_radius( ord[ a ] ) + cordero_covalent_radius( ord[ b ] );
	}

	// Energy of an O-H pair at distance r; *pf gets the force on H (at +r along x)
	double PairEnergy( double r, double *pf = NULL, bool *pwarn = NULL ) {
		const std::vector<int> types = { 0, 1 };
		CPKZBLPotential zbl( g_IN, types, ord, bl, 1.0e6, 5 );
		std::vector<CPKVector3> c( 2 ), f;
		CPKMatrix3 w;
		c[ 1 ] = CPKVector3( r, 0, 0 );
		const CPKZBLResult res = zbl.EvaluateNonPeriodic( c, f, w );
		if (pf != NULL)
			*pf = f[ 1 ][ 0 ];
		if (pwarn != NULL)
			*pwarn = res.hasWarning;
		return res.totalEnergy;
	}

	std::vector<int> ord;
	CPKLAMatrixD bl;
};


TEST_F(ZBLTest, CovalentModeForcesMatchFiniteDifferences) {
	const double h = 1.0e-6;
	for (double r : { 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.965 }) {
		double f;
		PairEnergy( r, &f );
		const double fd = -(PairEnergy( r + h ) - PairEnergy( r - h )) / (2.0 * h);
		EXPECT_GT(f, 0.0) << "r = " << r;
		EXPECT_NEAR(f, fd, 1.0e-5 * std::max( 1.0, fabs( fd ) )) << "r = " << r;
	}
	// Zero at and beyond the cutoff (0.97 Angstrom)
	EXPECT_EQ(PairEnergy( 0.97 ), 0.0);
	EXPECT_EQ(PairEnergy( 1.2 ), 0.0);
}


TEST_F(ZBLTest, CovalentModePeriodicFastMatchesReference) {
	std::mt19937 rng( 7 );
	std::uniform_real_distribution<double> u01( 0.0, 1.0 );
	for (int trial=0;trial<20;trial++) {
		// Includes cells shorter than two cutoffs and skewed cells
		const double L = 2.0 + 8.0 * u01( rng );
		CPKMatrix3 cell, inv;
		cell( 0, 0 ) = L;
		cell( 1, 1 ) = L * (0.8 + 0.4 * u01( rng ));
		cell( 2, 2 ) = L;
		cell( 0, 1 ) = 0.3 * L * (u01( rng ) - 0.5);
		cell( 0, 2 ) = 0.3 * L * (u01( rng ) - 0.5);
		cell( 1, 2 ) = 0.3 * L * (u01( rng ) - 0.5);
		inv = cell;
		inv.Invert();
		const int n = 3 + (int)(60 * u01( rng ));
		std::vector<CPKVector3> c( n );
		std::vector<int> t( n );
		for (int i=0;i<n;i++) {
			// Unwrapped by up to two cells along a
			c[ i ] = cell * CPKVector3( u01( rng ) + (int)(4 * u01( rng )) - 2, u01( rng ), u01( rng ) );
			t[ i ] = (u01( rng ) < 0.33) ? 0 : 1;
		}
		CPKZBLPotential zbl( g_IN, t, ord, bl, 1.0e6, 5 );
		std::vector<CPKVector3> ff, fr;
		CPKMatrix3 wf, wr;
		const CPKZBLResult a = zbl.EvaluatePeriodic( c, cell, inv, ff, wf );
		const CPKZBLResult b = zbl.EvaluatePeriodicReference( c, cell, inv, fr, wr );
		EXPECT_EQ(a.numEvaluatedPairs, b.numEvaluatedPairs) << "trial " << trial;
		EXPECT_NEAR(a.totalEnergy, b.totalEnergy, 1.0e-10 * std::max( 1.0, fabs( b.totalEnergy ) )) << "trial " << trial;
		for (int i=0;i<n;i++)
			EXPECT_LE((ff[ i ] - fr[ i ]).GetLength(), 1.0e-10 * std::max( 1.0, fr[ i ].GetLength() )) << "trial " << trial << ", atom " << i;
	}
}


// Below rMin (pair energy above 1e6 kJ/mol) the energy continues linearly, the force stays repulsive

TEST_F(ZBLTest, EnergyCapIsContinuous) {
	const std::vector<int> types = { 0, 1 };
	CPKZBLPotential zbl( g_IN, types, ord, bl, 1.0e6, 5 );
	const double rmin = zbl.GetPairMinDistance( 8, 1 );
	ASSERT_GT(rmin, 0.0);

	double fa, fb;
	bool wa, wb;
	const double ea = PairEnergy( rmin * (1.0 + 1.0e-9), &fa, &wa );
	const double eb = PairEnergy( rmin * (1.0 - 1.0e-9), &fb, &wb );
	EXPECT_FALSE(wa);
	EXPECT_TRUE(wb);
	EXPECT_NEAR(ea, 1.0e6, 1.0);
	EXPECT_NEAR(eb, ea, 1.0e-6 * ea);
	EXPECT_NEAR(fb, fa, 1.0e-6 * fa);

	// Linear below rMin: constant force, matching the energy slope
	double f1, f2;
	const double e1 = PairEnergy( 0.5 * rmin, &f1 );
	const double e2 = PairEnergy( 0.25 * rmin, &f2 );
	EXPECT_GT(f1, 0.0);
	EXPECT_NEAR(f1, fb, 1.0e-9 * fb);
	EXPECT_NEAR(f2, fb, 1.0e-9 * fb);
	EXPECT_GT(e1, ea);
	EXPECT_NEAR(-(e1 - e2) / (0.25 * rmin), f1, 1.0e-6 * f1);
}


// Z = 0 is the non-interacting dummy the model uses for species that are not elements

TEST_F(ZBLTest, DummySpeciesHasNoZBL) {
	const std::vector<int> ord_dummy = { 8, 0 };
	const std::vector<int> types = { 0, 1, 0 };
	CPKZBLPotential zbl( g_IN, types, ord_dummy, bl, 1.0e6, 5 );
	std::vector<CPKVector3> c( 3 ), f;
	CPKMatrix3 w;
	c[ 1 ] = CPKVector3( 0.5, 0, 0 ); // dummy next to O
	c[ 2 ] = CPKVector3( 0, 1.0, 0 ); // O-O inside 1.32 Angstrom
	const CPKZBLResult res = zbl.EvaluateNonPeriodic( c, f, w );
	EXPECT_EQ(res.numEvaluatedPairs, 1);
	EXPECT_EQ(f[ 1 ].GetLength(), 0.0);
	EXPECT_GT(f[ 2 ][ 1 ], 0.0);

	// The export grid keeps its distances for an inactive pair
	const std::vector<std::pair<double,double>> grid = zbl.ExportPotentialGrid( 0, 1, 0.1, 2.0, 5 );
	EXPECT_DOUBLE_EQ(grid[ 4 ].first, 2.0);
	EXPECT_EQ(grid[ 0 ].second, 0.0);
}


// The result names the pair deepest inside its cutoff (smallest r / rCut), for the close-pair warning

TEST_F(ZBLTest, DeepestPairInsideCutoff) {
	const std::vector<int> types = { 0, 1, 1 };
	CPKZBLPotential zbl( g_IN, types, ord, bl, 1.0e6, 5 );
	std::vector<CPKVector3> c( 3 ), f;
	CPKMatrix3 w;
	c[ 0 ] = CPKVector3( 5.0, 5.0, 5.0 );
	c[ 1 ] = CPKVector3( 5.85, 5.0, 5.0 ); // O-H 0.85, r / rCut 0.876
	c[ 2 ] = CPKVector3( 5.0, 5.6, 5.0 );  // O-H 0.60, r / rCut 0.619; H-H 1.04, outside 0.62

	CPKMatrix3 cell, inv;
	cell( 0, 0 ) = 10.0; cell( 1, 1 ) = 10.0; cell( 2, 2 ) = 10.0;
	inv = cell;
	inv.Invert();

	const CPKZBLResult res[ 4 ] = {
		zbl.EvaluateNonPeriodic( c, f, w ),
		zbl.EvaluateNonPeriodicReference( c, f, w ),
		zbl.EvaluatePeriodic( c, cell, inv, f, w ),
		zbl.EvaluatePeriodicReference( c, cell, inv, f, w )
	};

	for (int k=0;k<4;k++) {
		EXPECT_EQ(res[ k ].numEvaluatedPairs, 2) << "evaluator " << k;
		EXPECT_EQ(res[ k ].minRatioAtomI, 0) << "evaluator " << k;
		EXPECT_EQ(res[ k ].minRatioAtomJ, 2) << "evaluator " << k;
		EXPECT_NEAR(res[ k ].minRatioDist, 0.6, 1.0e-12) << "evaluator " << k;
		EXPECT_NEAR(res[ k ].minCutoffRatio, 0.6 / 0.97, 1.0e-12) << "evaluator " << k;
	}

	// No pair in range: no pair named
	c[ 1 ] = CPKVector3( 6.5, 5.0, 5.0 );
	c[ 2 ] = CPKVector3( 5.0, 6.5, 5.0 );
	const CPKZBLResult none = zbl.EvaluateNonPeriodic( c, f, w );
	EXPECT_EQ(none.numEvaluatedPairs, 0);
	EXPECT_EQ(none.minRatioAtomI, -1);
	EXPECT_DOUBLE_EQ(none.minCutoffRatio, 1.0);
}


// A bond length of 0 (zbl_bond_length_pair_X_Y = 0) switches the pair off, the other pairs stay

TEST_F(ZBLTest, ZeroBondLengthSwitchesPairOff) {
	bl( 0, 1 ) = 0.0;
	bl( 1, 0 ) = 0.0;
	const std::vector<int> types = { 0, 1, 0 };
	CPKZBLPotential zbl( g_IN, types, ord, bl, 1.0e6, 5 );
	EXPECT_DOUBLE_EQ(zbl.GetMaxCutoff(), bl( 0, 0 ));

	std::vector<CPKVector3> c( 3 ), f[ 4 ];
	CPKMatrix3 w;
	c[ 0 ] = CPKVector3( 5.0, 5.0, 5.0 );
	c[ 1 ] = CPKVector3( 5.5, 5.0, 5.0 ); // O-H 0.5, off
	c[ 2 ] = CPKVector3( 5.0, 6.0, 5.0 ); // O-O 1.0, inside 1.32

	CPKMatrix3 cell, inv;
	cell( 0, 0 ) = 10.0; cell( 1, 1 ) = 10.0; cell( 2, 2 ) = 10.0;
	inv = cell;
	inv.Invert();

	const CPKZBLResult res[ 4 ] = {
		zbl.EvaluateNonPeriodic( c, f[ 0 ], w ),
		zbl.EvaluateNonPeriodicReference( c, f[ 1 ], w ),
		zbl.EvaluatePeriodic( c, cell, inv, f[ 2 ], w ),
		zbl.EvaluatePeriodicReference( c, cell, inv, f[ 3 ], w )
	};

	for (int k=0;k<4;k++) {
		EXPECT_EQ(res[ k ].numEvaluatedPairs, 1) << "evaluator " << k;
		EXPECT_EQ(f[ k ][ 1 ].GetLength(), 0.0) << "evaluator " << k;
		EXPECT_GT(f[ k ][ 2 ][ 1 ], 0.0) << "evaluator " << k;
		EXPECT_NEAR(res[ k ].totalEnergy, res[ 0 ].totalEnergy, 1.0e-10 * res[ 0 ].totalEnergy) << "evaluator " << k;
	}
}
