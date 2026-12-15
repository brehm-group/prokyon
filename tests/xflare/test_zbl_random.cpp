#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../../src/core/pk_system.h"
#include "../test_instance.h"



/*************************************************************************************************
****                                                                                          ****
****    Here is a small test suite for the ZBL code in pk_system.cpp, testing both if the     ****
****    energy, forces and stresses agree between fast and reference code, and if the        ****
****    forces and stresses agree to finite differences of the energy.                        ****
****                                                                                          ****
****    Copied from pk_system.cpp, where the original stays under #if 0.                      ****
****                                                                                          ****
*************************************************************************************************/




namespace
{

	constexpr double TEST_PI = 3.14159265358979323846;




	CPKMatrix3 MultiplyMatrices( const CPKMatrix3 & a, const CPKMatrix3 & b ) {

		CPKMatrix3 out;
		for (int r = 0; r < 3; r++) {
			for (int c = 0; c < 3; c++) {
				double sum = 0.0;
				for (int k = 0; k < 3; k++)
					sum += a( r, k ) * b( k, c );
				out( r, c ) = sum;
			}
		}
		return out;
	}




	bool InvertMatrix3( const CPKMatrix3 & m, CPKMatrix3 & inv ) {

		const double c00 =  (m( 1, 1 ) * m( 2, 2 ) - m( 1, 2 ) * m( 2, 1) );
		const double c01 = -(m( 1, 0 ) * m( 2, 2 ) - m( 1, 2 ) * m( 2, 0) );
		const double c02 =  (m( 1, 0 ) * m( 2, 1 ) - m( 1, 1 ) * m( 2, 0) );

		const double c10 = -(m( 0, 1 ) * m( 2, 2 ) - m( 0, 2 ) * m( 2, 1 ));
		const double c11 =  (m( 0, 0 ) * m( 2, 2 ) - m( 0, 2 ) * m( 2, 0 ));
		const double c12 = -(m( 0, 0 ) * m( 2, 1 ) - m( 0, 1 ) * m( 2, 0 ));

		const double c20 =  (m( 0, 1 ) * m( 1, 2 ) - m( 0, 2 ) * m( 1, 1 ));
		const double c21 = -(m( 0, 0 ) * m( 1, 2 ) - m( 0, 2 ) * m( 1, 0 ));
		const double c22 =  (m( 0, 0 ) * m( 1, 1 ) - m( 0, 1 ) * m( 1, 0 ));

		const double det = m( 0, 0 ) * c00 + m( 0, 1 ) * c01 + m( 0, 2 ) * c02;

		if (std::fabs( det ) < 1.0e-12)
			return false;

		const double invDet = 1.0 / det;

		inv( 0, 0 ) = c00 * invDet; inv( 0, 1 ) = c10 * invDet; inv( 0, 2 ) = c20 * invDet;
		inv( 1, 0 ) = c01 * invDet; inv( 1, 1 ) = c11 * invDet; inv( 1, 2 ) = c21 * invDet;
		inv( 2, 0 ) = c02 * invDet; inv( 2, 1 ) = c12 * invDet; inv( 2, 2 ) = c22 * invDet;

		return true;
	}




	CPKMatrix3 BuildRandomRotation( std::mt19937 & rng ) {

		std::uniform_real_distribution<double> angleDist( 0.0, 2.0 * TEST_PI );

		const double rx = angleDist( rng );
		const double ry = angleDist( rng );
		const double rz = angleDist (rng );

		const double cx = std::cos( rx ), sx = std::sin( rx );
		const double cy = std::cos( ry ), sy = std::sin( ry );
		const double cz = std::cos( rz ), sz = std::sin( rz );

		CPKMatrix3 rotX, rotY, rotZ;

		rotX( 0, 0 ) = 1.0; rotX( 1, 1 ) = cx;  rotX( 1, 2 ) = -sx; rotX( 2, 1 ) = sx;  rotX( 2, 2 ) = cx;
		rotY( 0, 0 ) = cy;  rotY( 0, 2 ) = sy;  rotY( 1, 1 ) = 1.0; rotY( 2, 0 ) = -sy; rotY( 2, 2 ) = cy;
		rotZ( 0, 0 ) = cz;  rotZ( 0, 1 ) = -sz; rotZ( 1, 0 ) = sz;  rotZ( 1, 1 ) = cz;  rotZ( 2, 2 ) = 1.0;

		return MultiplyMatrices( rotZ, MultiplyMatrices( rotY, rotX ) );
	}




	// Generates a general rotated triclinic cell (columns = A, B, C) whose perpendicular
	// heights are all >= 2.5 Angstrom so periodic self-images never overlap.
	void GenerateRandomTriclinicCell(
		std::mt19937 & rng,
		double minLen,
		double maxLen,
		CPKMatrix3 & cell,
		CPKMatrix3 & invCell,
		double & volume )
	{

		std::uniform_real_distribution<double> lenDist( minLen, maxLen );
		std::uniform_real_distribution<double> degDist( 65.0, 115.0 );

		while (true) {

			const double a = lenDist( rng );
			const double b = lenDist( rng );
			const double c = lenDist( rng );

			const double alpha = degDist( rng ) * (TEST_PI / 180.0);
			const double beta  = degDist( rng ) * (TEST_PI / 180.0);
			const double gamma = degDist( rng ) * (TEST_PI / 180.0);

			const double cosA = std::cos( alpha );
			const double cosB = std::cos( beta );
			const double cosG = std::cos( gamma );
			const double sinG = std::sin( gamma );

			const double cx = c * cosB;
			const double cy = c * (cosA - cosB * cosG) / sinG;
			const double czSq = c * c - cx * cx - cy * cy;

			if (czSq <= 0.25 * c * c)
				continue;

			const double cz = std::sqrt( czSq );

			CPKMatrix3 upper;
			upper( 0, 0 ) = a;
			upper( 0, 1 ) = b * cosG;
			upper( 1, 1 ) = b * sinG;
			upper( 0, 2 ) = cx;
			upper( 1, 2 ) = cy;
			upper( 2, 2 ) = cz;

			const CPKMatrix3 rot = BuildRandomRotation( rng );

			cell = MultiplyMatrices( rot, upper );

			if (!InvertMatrix3( cell, invCell ))
				continue;

			bool heightsOk = true;

			for (int d = 0; d < 3; d++) {
				const double g0 = invCell( d, 0 );
				const double g1 = invCell( d, 1 );
				const double g2 = invCell( d, 2 );
				const double h = 1.0 / std::sqrt( g0 * g0 + g1 * g1 + g2 * g2 );
				if (h < 2.5)
					heightsOk = false;
			}

			if (heightsOk) {
				volume = a * b * sinG * cz;
				return;
			}
		}
	}




	bool IsClearPeriodic(
		const CPKVector3 & fracCand,
		const std::vector<CPKVector3> & placedFrac,
		const CPKMatrix3 & cell,
		double minDistSq )
	{

		const int nPlaced = (int)placedFrac.size();

		for (int j = 0; j < nPlaced; j++) {

			CPKVector3 df = fracCand - placedFrac[ j ];

			for (int d = 0; d < 3; d++)
				df[ d ] -= std::floor( df[ d ] + 0.5 );

			// Checking shifts in {-1, 0, 1}^3 guarantees exact minimum distance even for skewed cells
			for (int k0 = -1; k0 <= 1; k0++) {

				for (int k1 = -1; k1 <= 1; k1++) {

					for (int k2 = -1; k2 <= 1; k2++) {

						CPKVector3 shiftedDf = df;
						shiftedDf[ 0 ] += (double)k0;
						shiftedDf[ 1 ] += (double)k1;
						shiftedDf[ 2 ] += (double)k2;

						const CPKVector3 dr = cell * shiftedDf;

						if (dr.GetLengthSqr() < minDistSq)
							return false;
					}
				}
			}
		}

		return true;
	}




	bool IsClearNonPeriodic(
		const CPKVector3 & posCand,
		const std::vector<CPKVector3> & placedPos,
		double minDistSq )
	{

		const int nPlaced = (int)placedPos.size();
		for (int j = 0; j < nPlaced; j++) {
			const CPKVector3 dr = posCand - placedPos[ j ];
			if (dr.GetLengthSqr() < minDistSq)
				return false;
		}
		return true;
	}




	CPKZBLResult EvaluateEnergyFast(
		const CPKZBLPotential & zbl,
		bool isPeriodic,
		const std::vector<CPKVector3> & coords,
		const CPKMatrix3 & cell,
		const CPKMatrix3 & invCell,
		std::vector<CPKVector3> & scratchForces,
		CPKMatrix3 & scratchVirial )
	{

		if (isPeriodic)
			return zbl.EvaluatePeriodic( coords, cell, invCell, scratchForces, scratchVirial );

		return zbl.EvaluateNonPeriodic( coords, scratchForces, scratchVirial );
	}




	// Central finite-difference verification of forces on up to `maxFDAtoms` atoms
	// (prioritizing atoms with nonzero forces) and of all 6 unique virial components.
	bool CheckFiniteDifferences(
		const CPKZBLPotential & zbl,
		bool isPeriodic,
		const std::vector<CPKVector3> & coords,
		const CPKMatrix3 & cell,
		const CPKMatrix3 & invCell,
		const std::vector<CPKVector3> & forcesAnalytic,
		const CPKMatrix3 & virialAnalytic,
		double totalEnergy,
		int maxFDAtoms,
		std::mt19937 & rng,
		double & maxForceFDErr,
		double & maxVirialFDErr )
	{

		const double deltaR   = 5.0e-6; // [Angstrom]
		const double deltaEps = 5.0e-6; // dimensionless strain
		const double fdRelTol = 1.0e-5;
		const double energyNoiseFloor = 1.0e-7 * std::fabs( totalEnergy );

		const int numAtoms = (int)coords.size();
		maxForceFDErr  = 0.0;
		maxVirialFDErr = 0.0;

		bool forceFDOk  = true;
		bool virialFDOk = true;

		std::vector<CPKVector3> scratchForces;
		CPKMatrix3 scratchVirial;


		// 1. Force finite-difference check on a random subset of atoms
		if ((numAtoms > 0) && (maxFDAtoms > 0)) {

			std::vector<int> activeAtoms;
			std::vector<int> inactiveAtoms;
			activeAtoms.reserve( numAtoms );

			for (int i = 0; i < numAtoms; i++) {
				if (forcesAnalytic[ i ].GetLengthSqr() > 0.0)
					activeAtoms.push_back( i );
				else
					inactiveAtoms.push_back( i );
			}

			std::shuffle( activeAtoms.begin(),   activeAtoms.end(),   rng );
			std::shuffle( inactiveAtoms.begin(), inactiveAtoms.end(), rng );

			std::vector<int> selectedAtoms;
			const int nTest = std::min( numAtoms, maxFDAtoms );
			selectedAtoms.reserve( nTest );

			for (int i = 0; (i < (int)activeAtoms.size()) && ((int)selectedAtoms.size() < nTest); i++)
				selectedAtoms.push_back( activeAtoms[ i ] );

			for (int i = 0; (i < (int)inactiveAtoms.size()) && ((int)selectedAtoms.size() < nTest); i++)
				selectedAtoms.push_back( inactiveAtoms[ i ] );

			std::vector<CPKVector3> pertCoords = coords;

			for (int idx = 0; idx < (int)selectedAtoms.size(); idx++) {

				const int atomI = selectedAtoms[ idx ];

				for (int d = 0; d < 3; d++) {

					const double orig = pertCoords[ atomI ][ d ];

					pertCoords[ atomI ][ d ] = orig + deltaR;

					const CPKZBLResult resPlus = EvaluateEnergyFast(
						zbl, isPeriodic, pertCoords, cell, invCell, scratchForces, scratchVirial );

					pertCoords[ atomI ][ d ] = orig - deltaR;

					const CPKZBLResult resMinus = EvaluateEnergyFast(
						zbl, isPeriodic, pertCoords, cell, invCell, scratchForces, scratchVirial );

					pertCoords[ atomI ][ d ] = orig;

					const double fFD = -(resPlus.totalEnergy - resMinus.totalEnergy) / (2.0 * deltaR);
					const double fAn = forcesAnalytic[ atomI ][ d ];
					const double err = std::fabs( fFD - fAn );

					if (err > maxForceFDErr)
						maxForceFDErr = err;

					const double tol = fdRelTol * std::max( 1.0, std::fabs( fAn ) ) + energyNoiseFloor;

					if (resPlus.hasWarning || resMinus.hasWarning || (err > tol))
						forceFDOk = false;
				}
			}
		}


		// 2. Virial finite-difference check via affine strain H' = (I +/- dEps * E_ab) * H,
		//    r'_i = (I +/- dEps * E_ab) * r_i  =>  W_ab = -dE / d(eps_ab)
		std::vector<CPKVector3> strainCoords( numAtoms );

		for (int a = 0; a < 3; a++) {

			for (int b = a; b < 3; b++) {

				double energySign[ 2 ] = { 0.0, 0.0 };
				bool warnSign[ 2 ] = { false, false };

				for (int s = 0; s < 2; s++) {

					const double eps = (s == 0) ? deltaEps : -deltaEps;

					CPKMatrix3 deform;
					deform( 0, 0 ) = 1.0;
					deform( 1, 1 ) = 1.0;
					deform( 2, 2 ) = 1.0;
					deform( a, b ) += eps;

					for (int i = 0; i < numAtoms; i++)
						strainCoords[ i ] = deform * coords[ i ];

					CPKMatrix3 strainCell, strainInvCell;

					if (isPeriodic) {
						strainCell = MultiplyMatrices( deform, cell );
						if (!InvertMatrix3( strainCell, strainInvCell ))
							return false;
					}

					const CPKZBLResult resPert = EvaluateEnergyFast(
						zbl, isPeriodic, strainCoords, strainCell, strainInvCell, scratchForces, scratchVirial );

					energySign[ s ] = resPert.totalEnergy;
					warnSign[ s ] = resPert.hasWarning;
				}

				const double wFD = -(energySign[ 0 ] - energySign[ 1 ]) / (2.0 * deltaEps);
				const double wAn = virialAnalytic( a, b );
				const double err = std::fabs( wFD - wAn );

				if (err > maxVirialFDErr)
					maxVirialFDErr = err;

				const double tol = fdRelTol * std::max( 1.0, std::fabs( wAn ) ) + energyNoiseFloor;

				if (warnSign[ 0 ] || warnSign[ 1 ] || (err > tol))
					virialFDOk = false;
			}
		}

		return forceFDOk && virialFDOk;
	}
}




// Runs `numTrials` randomized verification tests comparing fast cell-list and double-loop
// reference ZBL evaluators, plus central finite-difference checks on forces (up to `maxFDAtoms`
// atoms per trial) and the virial tensor. Every check must pass within tolerance.
TEST(ZBLRandomTest, FastMatchesReferenceAndFiniteDifferences) {

	const int numTrials = 20;
	const unsigned int seed = 42;
	const int maxFDAtoms = 5;

	std::mt19937 rng( seed );

	std::uniform_int_distribution<int> modeDist( 0, 2 );      // 0: small periodic, 1: large periodic, 2: non-periodic
	std::uniform_int_distribution<int> nSpeciesDist( 1, 8 );
	std::uniform_int_distribution<int> zDist( 1, 92 );        // H through U
	std::uniform_int_distribution<int> wrapShiftDist( -3, 3 );
	std::uniform_real_distribution<double> unitDist( 0.0, 1.0 );

	// Minimum separation [Angstrom]: safely above rMin for all Z <= 92 at maxPairEnergy = 1e6 kJ/mol,
	// while dense enough to create many active pairs inside rCut (~3.3 - 4.7 Angstrom).
	const double minSeparation = 1.0;
	const double minDistSq = minSeparation * minSeparation;
	const double relTol = 1.0e-10;
	const int maxPlaceAttempts = 200;

	for (int trial = 0; trial < numTrials; trial++) {

		const int mode = modeDist( rng );
		const bool isPeriodic = (mode != 2);

		// Pick a random palette of atomic numbers for this trial
		const int numSpecies = nSpeciesDist( rng );
		std::vector<int> speciesPalette( numSpecies );

		for (int s = 0; s < numSpecies; s++)
			speciesPalette[ s ] = zDist( rng );

		std::uniform_int_distribution<int> speciesPickDist( 0, numSpecies - 1 );

		CPKMatrix3 cell, invCell;
		std::vector<CPKVector3> coords;
		std::vector<int> atomic_species;

		if (isPeriodic) {

			double volume = 0.0;
			int targetAtoms = 0;

			if (mode == 0) {

				// Small skewed cell (multi-image periodic boundary conditions)
				GenerateRandomTriclinicCell( rng, 3.5, 7.5, cell, invCell, volume );
				const int maxFit = std::max( 4, (int)(volume * 0.10) );
				std::uniform_int_distribution<int> countDist( 3, std::min( 50, maxFit ) );
				targetAtoms = countDist( rng );

			} else {

				// Medium/large skewed cell (multi-bin cell list + OpenMP when >= 256 atoms)
				GenerateRandomTriclinicCell( rng, 12.0, 26.0, cell, invCell, volume );
				const int maxFit = std::max( 20, (int)(volume * 0.06) );
				std::uniform_int_distribution<int> countDist( 60, std::min( 600, maxFit ) );
				targetAtoms = countDist( rng );
			}

			std::vector<CPKVector3> placedFrac;
			placedFrac.reserve( targetAtoms );
			coords.reserve( targetAtoms );
			atomic_species.reserve( targetAtoms );

			for (int i = 0; i < targetAtoms; i++) {

				bool placed = false;

				for (int attempt = 0; attempt < maxPlaceAttempts; attempt++) {

					CPKVector3 fCand;
					fCand[ 0 ] = unitDist( rng );
					fCand[ 1 ] = unitDist( rng );
					fCand[ 2 ] = unitDist( rng );

					if (IsClearPeriodic( fCand, placedFrac, cell, minDistSq )) {

						placedFrac.push_back( fCand );

						// Deliberately unwrap coordinates by random integer cell shifts
						CPKVector3 unwrappedFrac = fCand;
						unwrappedFrac[ 0 ] += (double)wrapShiftDist( rng );
						unwrappedFrac[ 1 ] += (double)wrapShiftDist( rng );
						unwrappedFrac[ 2 ] += (double)wrapShiftDist( rng );

						coords.push_back( cell * unwrappedFrac );
						atomic_species.push_back( speciesPickDist( rng ) );
						placed = true;

						break;
					}
				}

				if (!placed)
					break;
			}

		} else {

			// Non-periodic cluster
			std::uniform_int_distribution<int> countDist( 20, 600 );
			const int targetAtoms = countDist( rng );
			const double boxSide = std::pow( (double)targetAtoms / 0.05, 1.0 / 3.0 );

			std::uniform_real_distribution<double> posDist( -0.5 * boxSide, 0.5 * boxSide );
			coords.reserve( targetAtoms );
			atomic_species.reserve( targetAtoms );

			for (int i = 0; i < targetAtoms; i++) {

				bool placed = false;

				for (int attempt = 0; attempt < maxPlaceAttempts; attempt++) {

					CPKVector3 posCand;
					posCand[ 0 ] = posDist( rng );
					posCand[ 1 ] = posDist( rng );
					posCand[ 2 ] = posDist( rng );

					if (IsClearNonPeriodic( posCand, coords, minDistSq )) {
						coords.push_back( posCand );
						atomic_species.push_back( speciesPickDist( rng ) );
						placed = true;
						break;
					}
				}

				if (!placed)
					break;
			}
		}

		CPKZBLPotential zbl( g_IN, atomic_species, speciesPalette, 1.0, 1.0e6, 5 );

		std::vector<CPKVector3> forcesFast, forcesRef;
		CPKMatrix3 virialFast, virialRef;
		CPKZBLResult resFast, resRef;

		if (isPeriodic) {
			resFast = zbl.EvaluatePeriodic( coords, cell, invCell, forcesFast, virialFast );
			resRef  = zbl.EvaluatePeriodicReference( coords, cell, invCell, forcesRef, virialRef );
		} else {
			resFast = zbl.EvaluateNonPeriodic( coords, forcesFast, virialFast );
			resRef  = zbl.EvaluateNonPeriodicReference( coords, forcesRef, virialRef );
		}

		const int numAtoms = (int)coords.size();

		const char* modeName = (mode == 0) ? "Periodic(small)"
							 : (mode == 1) ? "Periodic(large)"
										   : "NonPeriodic";

		SCOPED_TRACE( ::testing::Message() << "Trial " << (trial + 1) << "/" << numTrials << " "
			<< modeName << ", N = " << numAtoms << ", pairs = " << resFast.numEvaluatedPairs );

		// Compare total energy and max pair energy
		const double energyDiff = std::fabs( resFast.totalEnergy - resRef.totalEnergy );
		const double energyTol  = relTol * std::max( 1.0, std::fabs( resRef.totalEnergy ) );

		const double maxPairDiff = std::fabs( resFast.maxPairEnergy - resRef.maxPairEnergy );
		const double maxPairTol  = relTol * std::max( 1.0, std::fabs( resRef.maxPairEnergy ) );

		// Compare forces and verify net force == 0 (Newton's 3rd law)
		double maxForceDiff = 0.0;
		double maxForceScale = 1.0;
		CPKVector3 netForceFast;

		for (int i = 0; i < numAtoms; i++) {

			netForceFast += forcesFast[ i ];

			for (int d = 0; d < 3; d++) {
				const double diff = std::fabs( forcesFast[ i ][ d ] - forcesRef[ i ][ d ]);
				if (diff > maxForceDiff)
					maxForceDiff = diff;
				const double mag = std::fabs( forcesRef[ i ][ d ]);
				if (mag > maxForceScale)
					maxForceScale = mag;
			}
		}

		const double forceTol = relTol * maxForceScale;
		const double netForceNorm = netForceFast.GetLength();
		const double netForceTol = relTol * std::max( 1.0, maxForceScale * std::sqrt( (double)numAtoms ) );

		// Compare virial tensor and check symmetry W(r, c) == W(c, r)
		double maxVirialDiff = 0.0;
		double maxVirialScale = 1.0;
		double maxVirialAsym = 0.0;

		for (int r = 0; r < 3; r++) {
			for (int c = 0; c < 3; c++) {
				const double diff = std::fabs( virialFast( r, c ) - virialRef( r, c ) );
				if (diff > maxVirialDiff)
					maxVirialDiff = diff;
				const double mag = std::fabs( virialRef( r, c ) );
				if (mag > maxVirialScale)
					maxVirialScale = mag;
			}
		}

		for (int r = 0; r < 3; r++) {
			for (int c = r + 1; c < 3; c++) {
				const double asym = std::fabs( virialFast( r, c ) - virialFast( c, r ) );
				if (asym > maxVirialAsym)
					maxVirialAsym = asym;
			}
		}

		const double virialTol = relTol * maxVirialScale;

		// Central finite-difference verification of forces and virial
		double maxForceFDErr  = 0.0;
		double maxVirialFDErr = 0.0;

		const bool fdPassed = CheckFiniteDifferences(
			zbl, isPeriodic, coords, cell, invCell,
			forcesFast, virialFast, resFast.totalEnergy,
			maxFDAtoms, rng, maxForceFDErr, maxVirialFDErr );

		EXPECT_FALSE(resFast.hasWarning);
		EXPECT_FALSE(resRef.hasWarning);
		EXPECT_EQ(resFast.numSkippedPairs, 0);
		EXPECT_EQ(resRef.numSkippedPairs, 0);
		EXPECT_EQ(resFast.numEvaluatedPairs, resRef.numEvaluatedPairs);
		EXPECT_LE(energyDiff, energyTol);
		EXPECT_LE(maxPairDiff, maxPairTol);
		EXPECT_LE(maxForceDiff, forceTol);
		EXPECT_LE(netForceNorm, netForceTol);
		EXPECT_LE(maxVirialDiff, virialTol);
		EXPECT_LE(maxVirialAsym, virialTol);
		EXPECT_TRUE(fdPassed) << "fdF = " << maxForceFDErr << ", fdW = " << maxVirialFDErr;
	}
}
