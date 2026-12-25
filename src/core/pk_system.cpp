/*########################################################################
######       ______               _                                 ######
######       | ___ \             | |                                ######
######       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ######
######       |  __/ | '__| / _ \ | |/ /| | | | / _ \ | '_ \         ######
######       | |    | |   | (_) ||   < | |_| || (_) || | | |        ######
######       |_|    |_|    \___/ |_|\_\ \__, | \___/ |_| |_|        ######
######                                   __/ |                      ######
######    On-the-fly Machine Learning   |___/                       ######
######        Force Field Library                                   ######
######                                                              ######
######    https://prokyon-lib.org/                                  ######
######                                                              ######
######    (c) Omid Shayestehpour, Hossam Elgabarty,                 ######
######        Robert Schade, Christian Dressler, Martin Brehm       ######
######        2024 - 2026                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software under MIT license                           ######
######                                                              ######
########################################################################*/


//>>>HEADER


// This file must always be the first include
#include "../pk_config.h"


const char *GetRevisionInfo_pk_system( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_system() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_system.h"

#include "pk_model_xflare.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>




static int FindElementOrd( const char *s ) {

	if (strcmp_nocase( s, "H"  ) == 0) return   1;
	if (strcmp_nocase( s, "He" ) == 0) return   2;
	if (strcmp_nocase( s, "Li" ) == 0) return   3;
	if (strcmp_nocase( s, "Be" ) == 0) return   4;
	if (strcmp_nocase( s, "B"  ) == 0) return   5;
	if (strcmp_nocase( s, "C"  ) == 0) return   6;
	if (strcmp_nocase( s, "N"  ) == 0) return   7;
	if (strcmp_nocase( s, "O"  ) == 0) return   8;
	if (strcmp_nocase( s, "F"  ) == 0) return   9;
	if (strcmp_nocase( s, "Ne" ) == 0) return  10;
	if (strcmp_nocase( s, "Na" ) == 0) return  11;
	if (strcmp_nocase( s, "Mg" ) == 0) return  12;
	if (strcmp_nocase( s, "Al" ) == 0) return  13;
	if (strcmp_nocase( s, "Si" ) == 0) return  14;
	if (strcmp_nocase( s, "P"  ) == 0) return  15;
	if (strcmp_nocase( s, "S"  ) == 0) return  16;
	if (strcmp_nocase( s, "Cl" ) == 0) return  17;
	if (strcmp_nocase( s, "Ar" ) == 0) return  18;
	if (strcmp_nocase( s, "K"  ) == 0) return  19;
	if (strcmp_nocase( s, "Ca" ) == 0) return  20;
	if (strcmp_nocase( s, "Sc" ) == 0) return  21;
	if (strcmp_nocase( s, "Ti" ) == 0) return  22;
	if (strcmp_nocase( s, "V"  ) == 0) return  23;
	if (strcmp_nocase( s, "Cr" ) == 0) return  24;
	if (strcmp_nocase( s, "Mn" ) == 0) return  25;
	if (strcmp_nocase( s, "Fe" ) == 0) return  26;
	if (strcmp_nocase( s, "Co" ) == 0) return  27;
	if (strcmp_nocase( s, "Ni" ) == 0) return  28;
	if (strcmp_nocase( s, "Cu" ) == 0) return  29;
	if (strcmp_nocase( s, "Zn" ) == 0) return  30;
	if (strcmp_nocase( s, "Ga" ) == 0) return  31;
	if (strcmp_nocase( s, "Ge" ) == 0) return  32;
	if (strcmp_nocase( s, "As" ) == 0) return  33;
	if (strcmp_nocase( s, "Se" ) == 0) return  34;
	if (strcmp_nocase( s, "Br" ) == 0) return  35;
	if (strcmp_nocase( s, "Kr" ) == 0) return  36;
	if (strcmp_nocase( s, "Rb" ) == 0) return  37;
	if (strcmp_nocase( s, "Sr" ) == 0) return  38;
	if (strcmp_nocase( s, "Y"  ) == 0) return  39;
	if (strcmp_nocase( s, "Zr" ) == 0) return  40;
	if (strcmp_nocase( s, "Nb" ) == 0) return  41;
	if (strcmp_nocase( s, "Mo" ) == 0) return  42;
	if (strcmp_nocase( s, "Tc" ) == 0) return  43;
	if (strcmp_nocase( s, "Ru" ) == 0) return  44;
	if (strcmp_nocase( s, "Rh" ) == 0) return  45;
	if (strcmp_nocase( s, "Pd" ) == 0) return  46;
	if (strcmp_nocase( s, "Ag" ) == 0) return  47;
	if (strcmp_nocase( s, "Cd" ) == 0) return  48;
	if (strcmp_nocase( s, "In" ) == 0) return  49;
	if (strcmp_nocase( s, "Sn" ) == 0) return  50;
	if (strcmp_nocase( s, "Sb" ) == 0) return  51;
	if (strcmp_nocase( s, "Te" ) == 0) return  52;
	if (strcmp_nocase( s, "I"  ) == 0) return  53;
	if (strcmp_nocase( s, "Xe" ) == 0) return  54;
	if (strcmp_nocase( s, "Cs" ) == 0) return  55;
	if (strcmp_nocase( s, "Ba" ) == 0) return  56;
	if (strcmp_nocase( s, "La" ) == 0) return  57;
	if (strcmp_nocase( s, "Ce" ) == 0) return  58;
	if (strcmp_nocase( s, "Pr" ) == 0) return  59;
	if (strcmp_nocase( s, "Nd" ) == 0) return  60;
	if (strcmp_nocase( s, "Pm" ) == 0) return  61;
	if (strcmp_nocase( s, "Sm" ) == 0) return  62;
	if (strcmp_nocase( s, "Eu" ) == 0) return  63;
	if (strcmp_nocase( s, "Gd" ) == 0) return  64;
	if (strcmp_nocase( s, "Tb" ) == 0) return  65;
	if (strcmp_nocase( s, "Dy" ) == 0) return  66;
	if (strcmp_nocase( s, "Ho" ) == 0) return  67;
	if (strcmp_nocase( s, "Er" ) == 0) return  68;
	if (strcmp_nocase( s, "Tm" ) == 0) return  69;
	if (strcmp_nocase( s, "Yb" ) == 0) return  70;
	if (strcmp_nocase( s, "Lu" ) == 0) return  71;
	if (strcmp_nocase( s, "Hf" ) == 0) return  72;
	if (strcmp_nocase( s, "Ta" ) == 0) return  73;
	if (strcmp_nocase( s, "W"  ) == 0) return  74;
	if (strcmp_nocase( s, "Re" ) == 0) return  75;
	if (strcmp_nocase( s, "Os" ) == 0) return  76;
	if (strcmp_nocase( s, "Ir" ) == 0) return  77;
	if (strcmp_nocase( s, "Pt" ) == 0) return  78;
	if (strcmp_nocase( s, "Au" ) == 0) return  79;
	if (strcmp_nocase( s, "Hg" ) == 0) return  80;
	if (strcmp_nocase( s, "Tl" ) == 0) return  81;
	if (strcmp_nocase( s, "Pb" ) == 0) return  82;
	if (strcmp_nocase( s, "Bi" ) == 0) return  83;
	if (strcmp_nocase( s, "Po" ) == 0) return  84;
	if (strcmp_nocase( s, "At" ) == 0) return  85;
	if (strcmp_nocase( s, "Rn" ) == 0) return  86;
	if (strcmp_nocase( s, "Fr" ) == 0) return  87;
	if (strcmp_nocase( s, "Ra" ) == 0) return  88;
	if (strcmp_nocase( s, "Ac" ) == 0) return  89;
	if (strcmp_nocase( s, "Th" ) == 0) return  90;
	if (strcmp_nocase( s, "Pa" ) == 0) return  91;
	if (strcmp_nocase( s, "U"  ) == 0) return  92;
	if (strcmp_nocase( s, "Np" ) == 0) return  93;
	if (strcmp_nocase( s, "Pu" ) == 0) return  94;
	if (strcmp_nocase( s, "Am" ) == 0) return  95;
	if (strcmp_nocase( s, "Cm" ) == 0) return  96;
	if (strcmp_nocase( s, "Bk" ) == 0) return  97;
	if (strcmp_nocase( s, "Cf" ) == 0) return  98;
	if (strcmp_nocase( s, "Es" ) == 0) return  99;
	if (strcmp_nocase( s, "Fm" ) == 0) return 100;
	if (strcmp_nocase( s, "Md" ) == 0) return 101;
	if (strcmp_nocase( s, "No" ) == 0) return 102;
	if (strcmp_nocase( s, "Lr" ) == 0) return 103;
	if (strcmp_nocase( s, "Rf" ) == 0) return 104;
	if (strcmp_nocase( s, "Db" ) == 0) return 105;
	if (strcmp_nocase( s, "Sg" ) == 0) return 106;
	if (strcmp_nocase( s, "Bh" ) == 0) return 107;
	if (strcmp_nocase( s, "Hs" ) == 0) return 108;
	if (strcmp_nocase( s, "Mt" ) == 0) return 109;
	if (strcmp_nocase( s, "Ds" ) == 0) return 110;
	if (strcmp_nocase( s, "Rg" ) == 0) return 111;
	if (strcmp_nocase( s, "Cn" ) == 0) return 112;
	if (strcmp_nocase( s, "Nh" ) == 0) return 113;
	if (strcmp_nocase( s, "Fl" ) == 0) return 114;
	if (strcmp_nocase( s, "Mc" ) == 0) return 115;
	if (strcmp_nocase( s, "Lv" ) == 0) return 116;
	if (strcmp_nocase( s, "Ts" ) == 0) return 117;
	if (strcmp_nocase( s, "Og" ) == 0) return 118;

	return -1;
}




CPKSystem::~CPKSystem() {

	if (m_pZBLEngine != NULL) {
		delete m_pZBLEngine;
		m_pZBLEngine = NULL;
	}
}




void CPKSystem::BuildAtomTypes() {

	int z, z2, ord;
	char buf[ 128 ], *p;

	m_saTypes.clear();
	m_iaTypeCount.clear();
	m_iaTypeOrd.clear();
	m_iaType.resize( m_iAtomCount );
	m_iaAtomOrd.resize( m_iAtomCount );
	m_bUnknownElements = false;

	for (z=0;z<(int)m_saLabels.size();z++) {

		strcpy( buf, m_saLabels[ z ].c_str() );

		p = strchr( buf, '_' );
		if (p != NULL)
			*p = 0;

		ord = FindElementOrd( (const char*)buf );

		m_iaAtomOrd[ z ] = ord;

		for (z2=0;z2<(int)m_saTypes.size();z2++) {
			if (strcmp_nocase( buf, m_saTypes[ z2 ].c_str() ) == 0) {
				m_iaType[ z ] = z2;
				m_iaTypeCount[ z2 ]++;
				goto _found;
			}
		}

		m_iaType[ z ] = (int)m_saTypes.size();
		m_saTypes.push_back( (const char*)buf );
		m_iaTypeCount.push_back( 1 );


		if (ord == -1)
			m_bUnknownElements = true;

		// -1 if the label is not an element symbol, reported only where the element is needed
		m_iaTypeOrd.push_back( ord );

_found:;
	}

	m_iNSpecies = (int)m_saTypes.size();
}




void CPKSystem::PrintTypeInfo() const {

	int z;

	m_IN.pkiprintf( "System contains %d types:\n\n", (int)m_saTypes.size() );
	for (z=0;z<(int)m_saTypes.size();z++)
		m_IN.pkiprintf( "    Type %2d:  %-8s  (%5d atoms)\n",
			z+1, m_saTypes[ z ].c_str(), m_iaTypeCount[ z ] );
	m_IN.pkiprintf( "\n" );
}




int CPKSystem::SetFrozenAtomList( std::vector<int> idx_frozen ) {

	int z;

	// Check all indices first, so that an invalid list leaves the old one unchanged
	for (z=0;z<(int)idx_frozen.size();z++) {
		if ((idx_frozen[ z ] < 0) || (idx_frozen[ z ] >= m_iAtomCount)) {
			m_IN.pkiprintf_err( "\nCPKSystem::SetFrozenAtomList(): Error: Atom index %d out of range.\n\n",
				idx_frozen[ z ] );
			return PK_ERR_INVALID_PARAMETER;
		}
	}

	for (z=0;z<m_iAtomCount;z++)
		bit_clear_inplace( m_iaAtomState[ z ], 0 );

	for (z=0;z<(int)idx_frozen.size();z++)
		bit_set_inplace( m_iaAtomState[ idx_frozen[ z ] ], 0 );

	return PK_SUCCESS;
}




int CPKSystem::SetIsolatedAtomEnergies( const std::vector<double> & ener ) {

	if (m_iAtomCount == 0) {
		m_IN.pkiprintf_err( "\nCPKSystem::SetIsolatedAtomEnergies(): Error: Atom count needs to be set before.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((int)ener.size() != m_iAtomCount) {
		m_IN.pkiprintf_err( "\nCPKSystem::SetIsolatedAtomEnergies(): Error: Vector dimension mismatch: %d != %d.\n\n",
			(int)ener.size(), m_iAtomCount );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (!ArrayCheckFinite( ener )) {
		m_IN.pkiprintf_err( "\nCPKSystem::SetIsolatedAtomEnergies(): Error: Some energies are non-numeric.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	m_faIsolatedAtomEnergy = ener;

	return PK_SUCCESS;
}




bool CPKSystem::CheckLabelsMatch( const std::vector<std::string> & labels ) const {

	int z;

	if ((int)labels.size() != m_iAtomCount)
		return false;

	for (z=0;z<m_iAtomCount;z++)
		if (strcmp_nocase( labels[ z ].c_str(), m_saLabels[ z ].c_str() ) != 0)
			return false;

	return true;
}




int CPKSystem::FindSpecies( std::string species ) const {

	for (int z=0;z<(int)m_saTypes.size();z++)
		if (strcmp_nocase( species.c_str(), m_saTypes[ z ].c_str() ) == 0)
			return z;

	return -1;
}




CPKSnapshot::CPKSnapshot( CPKSystem & sys ) : m_IN( sys.m_IN ), m_SYS( sys ), m_iID( -1 ), m_fReferenceEnergy( 0.0 ),
		m_fPredictedEnergy( 0.0 ), m_bCellOrtho( true ), m_iHostStepNumber( -1 ), m_bPositionsSet( false ),
		m_bCellSet( false ), m_bRefEnergySet( false ), m_bRefForcesSet( false ), m_bRefStressTensorSet( false ),
		m_bSnapshotLoaded( false ), m_bSnapshotPredicted( false ), m_bSnapshotKeptForTraining( false ),
		m_fZBLEnergy( 0.0 ), m_fHighestZBLEnergy( 0.0) {

	m_mCell.Unity();
	m_mCellInverse.Unity();
}




int CPKSnapshot::SetCellVectors( CPKVector3 a, CPKVector3 b, CPKVector3 c ) {

	if ((m_SYS.m_iPeriodic[ 0 ] == 0) || (m_SYS.m_iPeriodic[ 1 ] == 0) || (m_SYS.m_iPeriodic[ 2 ] == 0)) {
		m_IN.pkiprintf_err( "\nCPKSnapshot::SetCellVectors(): Error: System is not 3D periodic.\n\n" );
		return PK_ERR_NOT_SUPPORTED;
	}

	// The cell vectors form the *columns* of the cell matrix

	m_mCell( 0, 0 ) = a[ 0 ];
	m_mCell( 1, 0 ) = a[ 1 ];
	m_mCell( 2, 0 ) = a[ 2 ];

	m_mCell( 0, 1 ) = b[ 0 ];
	m_mCell( 1, 1 ) = b[ 1 ];
	m_mCell( 2, 1 ) = b[ 2 ];

	m_mCell( 0, 2 ) = c[ 0 ];
	m_mCell( 1, 2 ) = c[ 1 ];
	m_mCell( 2, 2 ) = c[ 2 ];

	// Same limit as in invert3x3(), which aborts
	const double det = m_mCell.Det();

	if (!CheckFinite( det ) || (fabs( det ) < 1.0e-12)) {
		m_IN.pkiprintf_err( "\nCPKSnapshot::SetCellVectors(): Error: The cell is singular or non-numeric (volume %g Angstrom^3).\n\n",
			fabs( det ) );
		return PK_ERR_INVALID_PARAMETER;
	}

	m_mCellInverse = m_mCell;
	m_mCellInverse.Invert();

	return PK_SUCCESS;
}




void CPKSnapshot::SetCellOrtho( double x, double y, double z ) {

	if ((m_SYS.m_iPeriodic[ 0 ] == 0) || (m_SYS.m_iPeriodic[ 1 ] == 0) || (m_SYS.m_iPeriodic[ 2 ] == 0)) {
		m_IN.pkiprintf_err( "\nCPKSnapshot::SetCellOrtho(): Error: System is not 3D periodic.\n\n" );
		PKABORT;
	}

	// The cell vectors form the *columns* of the cell matrix

	m_mCell( 0, 0 ) = x;
	m_mCell( 1, 0 ) = 0;
	m_mCell( 2, 0 ) = 0;

	m_mCell( 0, 1 ) = 0;
	m_mCell( 1, 1 ) = y;
	m_mCell( 2, 1 ) = 0;

	m_mCell( 0, 2 ) = 0;
	m_mCell( 1, 2 ) = 0;
	m_mCell( 2, 2 ) = z;

	m_mCellInverse = m_mCell;
	m_mCellInverse.Invert();
}




CPKVector3 CPKSnapshot::WrapVector( CPKVector3 v ) const {

	CPKVector3 coord = m_mCellInverse * v;

	if (m_SYS.m_iPeriodic[ 0 ]) {
		int n = PeriodicImage1D( coord[ 0 ], -0.5, 0.5 );
		if (n != 0)
			coord[ 0 ] -= n;
	}

	if (m_SYS.m_iPeriodic[ 1 ]) {
		int n = PeriodicImage1D( coord[ 1 ], -0.5, 0.5 );
		if (n != 0)
			coord[ 1 ] -= n;
	}

	if (m_SYS.m_iPeriodic[ 2 ]) {
		int n = PeriodicImage1D( coord[ 2 ], -0.5, 0.5 );
		if (n != 0)
			coord[ 2 ] -= n;
	}

	return m_mCell * coord;
}




CPKVector3 CPKSnapshot::WrapVector_Positive( CPKVector3 v ) const {

	CPKVector3 coord = m_mCellInverse * v;

	if (m_SYS.m_iPeriodic[ 0 ]) {
		int n = PeriodicImage1D( coord[ 0 ], 0.0, 1.0 );
		if (n != 0)
			coord[ 0 ] -= n;
	}

	if (m_SYS.m_iPeriodic[ 1 ]) {
		int n = PeriodicImage1D( coord[ 1 ], 0.0, 1.0 );
		if (n != 0)
			coord[ 1 ] -= n;
	}

	if (m_SYS.m_iPeriodic[ 2 ]) {
		int n = PeriodicImage1D( coord[ 2 ], 0.0, 1.0 );
		if (n != 0)
			coord[ 2 ] -= n;
	}

	return m_mCell * coord;
}




int CPKSnapshot::CalcForceDeviation( double & mae, double & rmse, double & max ) const {

	int z;
	double tf;

	mae = 0;
	rmse = 0;
	max = 0;

	for (z=0;z<m_SYS.GetAtomCount()*3;z++) {
		tf = m_vaPredictedForces[ z/3 ][ z%3 ] - m_vaReferenceForces[ z/3 ][ z%3 ];
		mae += fabs( tf );
		rmse += tf * tf;
		if (fabs( tf ) > max)
			max = fabs( tf );
	}

	mae /= (double)(m_SYS.GetAtomCount()*3);
	rmse = sqrt( rmse / (double)(m_SYS.GetAtomCount()*3) );

	return PK_SUCCESS;
}




int CPKSnapshot::CalcStressDeviation( double & rmse, double & delta_p ) const {

	int z;
	double tf;

	rmse = 0;
	delta_p = 0;

	for (z=0;z<9;z++) {
		tf = m_mPredictedStressTensor[ z ] - m_mReferenceStressTensor[ z ];
		rmse += tf * tf;
	}

	rmse = sqrt( rmse / 9.0 );

	for (z=0;z<3;z++)
		delta_p += (m_mPredictedStressTensor( z, z ) - m_mReferenceStressTensor( z, z )) / 3.0;

	return PK_SUCCESS;
}




int CPKSnapshot::CalcAtomForceDeviation( std::vector<double> & atomic ) const {

	int i, k;
	double tf;

	// Vector to store per-atom error values
	atomic.resize( m_SYS.GetAtomCount() );

	// Loop over each atom
	for (i=0;i<m_SYS.GetAtomCount();i++) {

		double sq_error_sum = 0;

		// Loop over components x, y, z
		for (k=0;k<3;k++) {
			tf = m_vaPredictedForces[ i ][ k ] - m_vaReferenceForces[ i ][ k ];
			sq_error_sum += tf * tf;
		}

		// Calculate RMSE over the 3 force components
		atomic[ i ] = sqrt( sq_error_sum / 3.0 );
	}

	return PK_SUCCESS;
}




bool CPKSnapshot::ComputeZBLForces( bool warn_close_pairs ) {

	if (m_SYS.m_pZBLEngine == NULL) {
		m_IN.pkiprintf_err( "\nCPKSnapshot::ComputeZBLForces(): Error: ZBL engine not initialized.\n\n" );
		return false;
	}

	PK_TIMER_START_2( XFLARE_ML_ComputeZBL );

	CPKZBLResult result;

	if (m_SYS.IsPeriodic())
		result = m_SYS.m_pZBLEngine->EvaluatePeriodic(
			m_vaPositions,
			m_mCell,
			m_mCellInverse,
			m_vaZBLForces,
			m_mZBLVirial
		);
	else
		result = m_SYS.m_pZBLEngine->EvaluateNonPeriodic(
			m_vaPositions,
			m_vaZBLForces,
			m_mZBLVirial
		);

/*	std::cout << "totalE=" << result.totalEnergy
			  << " maxE=" << result.maxPairEnergy
			  << " maxPair=(" << result.maxPairAtomI << "[Z=" << m_SYS.m_iaAtomOrd[result.maxPairAtomI] << "],"
			  << result.maxPairAtomJ << "[Z=" << m_SYS.m_iaAtomOrd[result.maxPairAtomJ] << "])"
			  << " maxDist=" << result.maxPairDist
			  << " evalPairs=" << result.numEvaluatedPairs
			  << " warn=" << result.hasWarning
			  << " skipped=" << result.numSkippedPairs
			  << " minSkipDist=" << result.minSkippedDist
			  << " rMin_OH=" << m_SYS.m_pZBLEngine->GetPairMinDistance(8, 1) << "\n";*/

	m_fZBLEnergy = result.totalEnergy;
	m_fHighestZBLEnergy = result.maxPairEnergy;

	// Warn if some pair distance drops below 80% of the ZBL cutoff
	constexpr double DIST_WARN_THRESH = 0.8;

	if (warn_close_pairs && (result.minRatioAtomI >= 0) && (result.minCutoffRatio < DIST_WARN_THRESH))
		m_IN.pkiprintf_warn( "Warning: Frame %d: atoms %d (%s) and %d (%s) are %.3f Angstrom apart, below %.1f times their ZBL cutoff %.3f.\n",
			m_iID+1,
			result.minRatioAtomI+1, m_SYS.m_saLabels[ result.minRatioAtomI ].c_str(),
			result.minRatioAtomJ+1, m_SYS.m_saLabels[ result.minRatioAtomJ ].c_str(),
			result.minRatioDist, DIST_WARN_THRESH, result.minRatioDist / result.minCutoffRatio );

	if (result.hasWarning)
		m_IN.pkiprintf_warn( "\nCPKSnapshot::ComputeZBLForces(): Warning: %d atom pair(s) closer than the ZBL energy cap, shortest %.6f Angstrom between atoms %d (%s) and %d (%s).\n\n",
			result.numSkippedPairs, result.minSkippedDist,
			result.minSkippedAtomI+1, m_SYS.m_saLabels[ result.minSkippedAtomI ].c_str(),
			result.minSkippedAtomJ+1, m_SYS.m_saLabels[ result.minSkippedAtomJ ].c_str() );

	PK_TIMER_STOP_2( XFLARE_ML_ComputeZBL );

	return true;
}




bool CPKSnapshot::ComputeClosestSpeciesDistance() {

	PK_TIMER_START_2( XFLARE_ML_ComputeClosestDist );

	if (m_SYS.IsPeriodic())
		m_faaClosestSpeciesDistance = computeClosestSpeciesDistancesPeriodic(
			m_vaPositions,
			m_SYS.m_iaType,
			m_SYS.m_iNSpecies,
			m_mCell,
			m_mCellInverse
		);
	else
		m_faaClosestSpeciesDistance = computeClosestSpeciesDistancesNonPeriodic(
			m_vaPositions,
			m_SYS.m_iaType,
			m_SYS.m_iNSpecies
		);

	PK_TIMER_STOP_2( XFLARE_ML_ComputeClosestDist );

	return true;
}






/***************************************************************************************
****                                                                                ****
****    Code to efficiently compute the Ziegler-Biersack-Littmark (ZBL)             ****
****    nuclear repulsion potential in both periodic and non-periodic               ****
****    boundary conditions, with a slow reference implementation for comparison    ****
****                                                                                ****
***************************************************************************************/





namespace {

	// Exact 2019 SI / CODATA 2018 Coulomb constant e^2 * N_A / (4 * pi * eps_0)
	// in [kJ mol^-1 Angstrom]
	constexpr double COULOMB_KJ_MOL_ANG = 1389.35457644;

	// LAMMPS 5-decimal universal ZBL parameters (sum of c_k == 1.00000 exactly)
	constexpr double ZBL_AU       = 0.46850; // [Angstrom]
	constexpr double ZBL_Z_EXP    = 0.23;
	constexpr double ZBL_C[ 4 ]   = { 0.18175, 0.50986, 0.28022, 0.02817 };
	constexpr double ZBL_D[ 4 ]   = { 3.19980, 0.94229, 0.40290, 0.20162 };

	// Hard distance floor [Angstrom] to guarantee no division by zero even if energy cap is off
	constexpr double HARD_MIN_DIST = 1.0e-10;
	constexpr int    BISECT_ITERS  = 80;
}





CPKZBLPotential::CPKZBLPotential( CPKInstance & inst, double energyThreshold, double maxPairEnergy, int polyOrder )
	: m_IN( inst ),
	  m_CutoffMode( CutoffByEnergy ),
	  m_EnergyThreshold( energyThreshold ),
	  m_mBondLenMatrix( inst ),
	  m_MaxPairEnergy( maxPairEnergy ),
	  m_PolyOrder( polyOrder ),
	  m_PolyC0( 0.0 ),
	  m_PolyC1( 0.0 ),
	  m_PolyC2( 0.0 ),
	  m_PolyDerivCoeff( 0.0 ),
	  m_NumSpecies( 0 ),
	  m_MaxRCut( 0.0 )
{

	if (m_EnergyThreshold <= 0.0)
		throw std::invalid_argument("CPKZBLPotential: energyThreshold must be positive.");

	if ((m_MaxPairEnergy > 0.0) && (m_MaxPairEnergy <= m_EnergyThreshold))
		throw std::invalid_argument("CPKZBLPotential: maxPairEnergy must exceed energyThreshold (or be <= 0 to disable).");

	if (m_PolyOrder < 1)
		throw std::invalid_argument("CPKZBLPotential: polyOrder must be at least 1.");

	InitPolyCoeffs();
}




CPKZBLPotential::CPKZBLPotential(
	CPKInstance & inst,
	const std::vector<int> & atom_species,
	const std::vector<int> & species_ord,
	double energyThreshold,
	double maxPairEnergy,
	int polyOrder)
	: CPKZBLPotential( inst, energyThreshold, maxPairEnergy, polyOrder )
{

	SetAtomSpecies( atom_species,species_ord );
}




CPKZBLPotential::CPKZBLPotential(
	CPKInstance & inst,
	const CPKLAMatrixD & bondlenmatrix,
	double maxPairEnergy,
	int polyOrder )
	: m_IN( inst ),
	  m_CutoffMode( CutoffByCovalentRadius ),
	  m_EnergyThreshold( 0.0 ),
	  m_mBondLenMatrix( bondlenmatrix ),
	  m_MaxPairEnergy( maxPairEnergy ),
	  m_PolyOrder( polyOrder ),
	  m_PolyC0( 0.0 ),
	  m_PolyC1( 0.0 ),
	  m_PolyC2( 0.0 ),
	  m_PolyDerivCoeff( 0.0 ),
	  m_NumSpecies( 0 ),
	  m_MaxRCut( 0.0 )
{

	if (m_PolyOrder < 1)
		throw std::invalid_argument("CPKZBLPotential: polyOrder must be at least 1.");

	InitPolyCoeffs();
}




CPKZBLPotential::CPKZBLPotential(
	CPKInstance & inst,
	const std::vector<int> & atom_species,
	const std::vector<int> & species_ord,
	const CPKLAMatrixD & bondlenmatrix,
	double maxPairEnergy,
	int polyOrder )
	: CPKZBLPotential( inst, bondlenmatrix, maxPairEnergy, polyOrder )
{

	SetAtomSpecies( atom_species, species_ord );
}




void CPKZBLPotential::InitPolyCoeffs() {

	const double p = (double)m_PolyOrder;
	m_PolyC0 = 0.5 * (p + 1.0) * (p + 2.0);
	m_PolyC1 = p * (p + 2.0);
	m_PolyC2 = 0.5 * p * (p + 1.0);
	m_PolyDerivCoeff = 0.5 * p * (p + 1.0) * (p + 2.0);
}




void CPKZBLPotential::SetEnergyCutoffMode( double energyThreshold ) {

	if (energyThreshold <= 0.0)
		throw std::invalid_argument("CPKZBLPotential::SetEnergyCutoffMode: energyThreshold must be positive.");

	if (m_MaxPairEnergy > 0.0 && m_MaxPairEnergy <= energyThreshold)
		throw std::invalid_argument("CPKZBLPotential::SetEnergyCutoffMode: maxPairEnergy must exceed energyThreshold.");

	m_CutoffMode = CutoffByEnergy;
	m_EnergyThreshold = energyThreshold;

	RebuildPairTable();
}




void CPKZBLPotential::SetBondLenMatrix( const CPKLAMatrixD & bondlenmatrix ) {

	m_CutoffMode = CutoffByCovalentRadius;
	m_mBondLenMatrix = bondlenmatrix;

	RebuildPairTable();
}





void CPKZBLPotential::SetAtomSpecies( const std::vector<int> & atom_species, const std::vector<int> & species_ord ) {

	for (int i=0;i<(int)species_ord.size();i++)
		if (species_ord[ i ] < 0)
			throw std::invalid_argument("CPKZBLPotential::SetAtomSpecies: atomic number must not be negative.");

	m_SpeciesToType.clear();
	m_PairTable.clear();
	m_MaxRCut = 0.0;

	m_NumSpecies = (int)species_ord.size();
	m_TypeToZ.assign( species_ord.begin(), species_ord.end() );
	m_AtomTypes.assign( atom_species.begin(), atom_species.end() );

	for (int i=0;i<m_NumSpecies;i++)
		m_SpeciesToType[ species_ord[ i ] ] = i;

	RebuildPairTable();
}




void CPKZBLPotential::RebuildPairTable() {

	m_PairTable.clear();
	m_MaxRCut = 0.0;

	if (m_NumSpecies <= 0)
		return;

	m_PairTable.resize( m_NumSpecies * m_NumSpecies );

	for (int tA = 0; tA < m_NumSpecies; tA++) {

		for (int tB = tA; tB < m_NumSpecies; tB++) {

			const SPairParams params = BuildPairParams( tA, tB, m_TypeToZ[ tA ], m_TypeToZ[ tB ] );

			m_PairTable[ tA * m_NumSpecies + tB ] = params;
			m_PairTable[ tB * m_NumSpecies + tA ] = params;

			if (params.active && (params.rCut > m_MaxRCut))
				m_MaxRCut = params.rCut;
		}
	}
}




CPKZBLPotential::SPairParams CPKZBLPotential::BuildPairParams( int spcA, int spcB, int zA, int zB ) const {

	SPairParams params;

	if ((zA == 0) || (zB == 0)) {
		params.active = false;
		return params;
	}

	params.active = true;
	params.kCoulomb = COULOMB_KJ_MOL_ANG * (double)zA * (double)zB;

	const double a = ZBL_AU / (std::pow( (double)zA, ZBL_Z_EXP ) + std::pow( (double)zB, ZBL_Z_EXP ));
	params.invA = 1.0 / a;

	if (m_CutoffMode == CutoffByEnergy) {

		params.rCut = SolveCutoffRadius( params.kCoulomb, params.invA );

	} else {

		params.rCut = m_mBondLenMatrix( spcA, spcB );

		// A bond length of 0 switches the pair off
		if (params.rCut <= 0.0) {
			params = SPairParams();
			return params;
		}

		if (params.rCut <= HARD_MIN_DIST)
			throw std::invalid_argument("CPKZBLPotential: scaled covalent cutoff radius is too small.");
	}

	params.rCutSq = params.rCut * params.rCut;
	params.invRCut = 1.0 / params.rCut;

	params.rMin = SolveMinDistance( params.kCoulomb, params.invA, params.rCut );
	params.rMinSq = params.rMin * params.rMin;

	double forceScalarMin = 0.0;
	EvaluatePairKernel( params, params.rMin, params.eMin, forceScalarMin );
	params.dVdrMin = -forceScalarMin * params.rMin;

	return params;
}




double CPKZBLPotential::IntPow( double base, int exp ) {

	double result = 1.0;
	double b = base;
	int e = exp;
	while (e > 0) {
		if ((e & 1) != 0)
			result *= b;
		b *= b;
		e >>= 1;
	}
	return result;
}




double CPKZBLPotential::EvaluateBareEnergy( double kCoulomb, double invA, double r ) {

	const double x = r * invA;
	double phi = 0.0;

	for (int k = 0; k < 4; k++)
		phi += ZBL_C[ k ] * std::exp( -ZBL_D[ k ] * x );

	return (kCoulomb / r) * phi;
}




double CPKZBLPotential::EvaluateSmoothEnergy( double kCoulomb, double invA, double rCut, double r ) const {

	if (r >= rCut)
		return 0.0;

	const double u = r / rCut;
	const double uPowP = IntPow( u, m_PolyOrder );
	const double fEnv = 1.0 - uPowP * (m_PolyC0 - u * (m_PolyC1 - u * m_PolyC2));

	return EvaluateBareEnergy( kCoulomb, invA, r ) * fEnv;
}




double CPKZBLPotential::SolveCutoffRadius( double kCoulomb, double invA ) const {

	double rLo = 1.0e-6;
	double rHi = 1.0;

	while ((EvaluateBareEnergy( kCoulomb, invA, rHi ) > m_EnergyThreshold) && (rHi < 1.0e4))
		rHi *= 2.0;

	while ((EvaluateBareEnergy( kCoulomb, invA, rLo ) < m_EnergyThreshold) && (rLo > HARD_MIN_DIST))
		rLo *= 0.5;

	for (int iter = 0; iter < BISECT_ITERS; iter++) {
		const double rMid = 0.5 * (rLo + rHi);
		if (EvaluateBareEnergy( kCoulomb, invA, rMid ) > m_EnergyThreshold)
			rLo = rMid;
		else
			rHi = rMid;
	}

	return 0.5 * (rLo + rHi);
}




double CPKZBLPotential::SolveMinDistance( double kCoulomb, double invA, double rCut ) const {

	if (m_MaxPairEnergy <= 0.0)
		return HARD_MIN_DIST;

	double rHi = rCut;
	double rLo = std::min( 1.0e-6, 0.5 * rCut );

	while ((EvaluateSmoothEnergy( kCoulomb, invA, rCut, rLo ) < m_MaxPairEnergy) && (rLo > HARD_MIN_DIST))
		rLo *= 0.5;

	if (EvaluateSmoothEnergy( kCoulomb, invA, rCut, rLo ) < m_MaxPairEnergy)
		return HARD_MIN_DIST;

	for (int iter = 0; iter < BISECT_ITERS; iter++) {
		const double rMid = 0.5 * (rLo + rHi);
		if (EvaluateSmoothEnergy( kCoulomb, invA, rCut, rMid ) > m_MaxPairEnergy)
			rLo = rMid;
		else
			rHi = rMid;
	}

	return std::max( 0.5 * (rLo + rHi), HARD_MIN_DIST );
}




void CPKZBLPotential::EvaluatePairKernel(
	const SPairParams & params,
	double r,
	double & pairEnergy,
	double & forceScalar) const
{

	// Energy cap: linear continuation of V(r) below rMin, so the repulsion does not vanish
	if (r < params.rMin) {
		if (r < HARD_MIN_DIST) { // Coincident atoms: no direction
			pairEnergy = 0.0;
			forceScalar = 0.0;
			return;
		}
		pairEnergy = params.eMin + (r - params.rMin) * params.dVdrMin;
		forceScalar = -params.dVdrMin / r;
		return;
	}

	const double invR = 1.0 / r;
	const double x = r * params.invA;

	double phi = 0.0;
	double dPhiDx = 0.0;

	for (int k = 0; k < 4; k++) {
		const double term = ZBL_C[ k ] * std::exp( -ZBL_D[ k ] * x );
		phi += term;
		dPhiDx -= ZBL_D[ k ] * term;
	}

	const double kOverR = params.kCoulomb * invR;
	const double vBare = kOverR * phi;
	const double dVBareDr = kOverR * (-phi * invR + dPhiDx * params.invA);

	const double u = r * params.invRCut;
	const double uPowPm1 = IntPow( u, m_PolyOrder - 1 );
	const double uPowP = uPowPm1 * u;
	const double oneMinusU = 1.0 - u;

	const double fEnv = 1.0 - uPowP * (m_PolyC0 - u * (m_PolyC1 - u * m_PolyC2));
	const double dFEnvDr = -m_PolyDerivCoeff * uPowPm1 * oneMinusU * oneMinusU * params.invRCut;

	pairEnergy = vBare * fEnv;
	const double dVDr = dVBareDr * fEnv + vBare * dFEnvDr;
	forceScalar = -dVDr * invR;
}




double CPKZBLPotential::GetPairCutoff( int zA, int zB ) const {

	std::map<int, int>::const_iterator itA = m_SpeciesToType.find( zA );
	std::map<int, int>::const_iterator itB = m_SpeciesToType.find( zB );

	if ((itA == m_SpeciesToType.end()) || (itB == m_SpeciesToType.end()))
		return 0.0;

	return m_PairTable[ itA->second * m_NumSpecies + itB->second ].rCut;
}




double CPKZBLPotential::GetPairMinDistance( int zA, int zB ) const {

	std::map<int, int>::const_iterator itA = m_SpeciesToType.find( zA );
	std::map<int, int>::const_iterator itB = m_SpeciesToType.find( zB );

	if ((itA == m_SpeciesToType.end()) || (itB == m_SpeciesToType.end()))
		return 0.0;

	return m_PairTable[ itA->second * m_NumSpecies + itB->second ].rMin;
}





namespace {

	constexpr int MAX_GRID_CELLS = 500000;




	inline bool IsPositiveOffset( int d0, int d1, int d2 ) {

		return (d0 > 0) || ((d0 == 0) && (d1 > 0)) || ((d0 == 0) && (d1 == 0) && (d2 > 0));
	}




	inline void FloorDivMod( int a, int n, int & q, int & r ) {

		q = a / n;
		r = a % n;
		if (r < 0) {
			r += n;
			q--;
		}
	}




	void ComputeCellHeights( const CPKMatrix3 & invCell, double heights[ 3 ] ) {

		for (int d = 0; d < 3; d++) {
			const double g0 = invCell( d, 0 );
			const double g1 = invCell( d, 1 );
			const double g2 = invCell( d, 2 );
			const double norm = std::sqrt( g0 * g0 + g1 * g1 + g2 * g2 );
			if (norm <= 0.0) {
				pkprintf_err( "\nComputeCellHeights(): Error: Singular inverse cell matrix.\n\n" );
				PKABORT;
			}
			heights[ d ] = 1.0 / norm;
		}
	}




	void WrapPeriodicCoords(
		const std::vector<CPKVector3> & coords,
		const CPKMatrix3 & cell,
		const CPKMatrix3 & invCell,
		std::vector<CPKVector3> & wrappedCoords,
		std::vector<CPKVector3> & fracCoords)
	{

		const int numAtoms = (int)coords.size();
		wrappedCoords.resize( numAtoms );
		fracCoords.resize( numAtoms );

		for (int i = 0; i < numAtoms; i++) {

			CPKVector3 frac = invCell * coords[ i ];
			for (int d = 0; d < 3; d++) {
				frac[ d ] -= std::floor( frac[ d ] );
				if ((frac[ d ] >= 1.0) || (frac[ d ] < 0.0))
					frac[ d ] = 0.0;
			}
			fracCoords[ i ] = frac;
			wrappedCoords[ i ] = cell * frac;
		}
	}




	inline void RecordSkippedPair( CPKZBLResult & res, int atomI, int atomJ, double dist ) {

		if (atomI > atomJ)
			std::swap( atomI, atomJ );

		res.numSkippedPairs++;

		if (!res.hasWarning || (dist < res.minSkippedDist)) {
			res.minSkippedDist = dist;
			res.minSkippedAtomI = atomI;
			res.minSkippedAtomJ = atomJ;
		}

		res.hasWarning = true;
	}




	inline void RecordEvaluatedPair(
		CPKZBLResult & res,
		int atomI,
		int atomJ,
		double dist,
		double pairEnergy,
		double rCut)
	{

		if (atomI > atomJ)
			std::swap( atomI, atomJ );

		res.totalEnergy += pairEnergy;
		res.numEvaluatedPairs++;

		if ((res.maxPairAtomI < 0) || (pairEnergy > res.maxPairEnergy)) {
			res.maxPairEnergy = pairEnergy;
			res.maxPairAtomI = atomI;
			res.maxPairAtomJ = atomJ;
			res.maxPairDist = dist;
		}

		// The pair deepest inside its cutoff, for the close-pair warning
		if ((res.minRatioAtomI < 0) || (dist < res.minCutoffRatio * rCut)) {
			res.minCutoffRatio = dist / rCut;
			res.minRatioAtomI = atomI;
			res.minRatioAtomJ = atomJ;
			res.minRatioDist = dist;
		}
	}




	inline void AccumulatePairContribution(
		int atomI,
		int atomJ,
		const CPKVector3 & dr,
		double forceScalar,
		std::vector<CPKVector3> & forces,
		CPKMatrix3 & virial )
	{

		const double fx = forceScalar * dr[ 0 ];
		const double fy = forceScalar * dr[ 1 ];
		const double fz = forceScalar * dr[ 2 ];

		// Self-image pairs (atomI == atomJ, shift != 0) have zero net force by symmetry,
		// but still contribute to total energy and virial.
		if (atomI != atomJ) {

			forces[ atomI ][ 0 ] += fx;
			forces[ atomI ][ 1 ] += fy;
			forces[ atomI ][ 2 ] += fz;

			forces[ atomJ ][ 0 ] -= fx;
			forces[ atomJ ][ 1 ] -= fy;
			forces[ atomJ ][ 2 ] -= fz;
		}

		// FLARE C++ / LAMMPS virial convention: W_ab = +sum r_ij,a * F_ij,b (positive for repulsion)
		virial( 0, 0 ) += dr[ 0 ] * fx;
		virial( 0, 1 ) += dr[ 0 ] * fy;
		virial( 0, 2 ) += dr[ 0 ] * fz;

		virial( 1, 0 ) += dr[ 1 ] * fx;
		virial( 1, 1 ) += dr[ 1 ] * fy;
		virial( 1, 2 ) += dr[ 1 ] * fz;

		virial( 2, 0 ) += dr[ 2 ] * fx;
		virial( 2, 1 ) += dr[ 2 ] * fy;
		virial( 2, 2 ) += dr[ 2 ] * fz;
	}




	inline void AddVirial( CPKMatrix3 & dst, const CPKMatrix3 & src ) {

		for (int r = 0; r < 3; r++)
			for (int c = 0; c < 3; c++)
				dst( r, c ) += src( r, c );
	}




	void MergeResult( CPKZBLResult & dst, const CPKZBLResult & src ) {

		dst.totalEnergy += src.totalEnergy;
		dst.numEvaluatedPairs += src.numEvaluatedPairs;

		if ((src.maxPairAtomI >= 0) &&
			((dst.maxPairAtomI < 0) || (src.maxPairEnergy > dst.maxPairEnergy))) {
			dst.maxPairEnergy = src.maxPairEnergy;
			dst.maxPairAtomI = src.maxPairAtomI;
			dst.maxPairAtomJ = src.maxPairAtomJ;
			dst.maxPairDist = src.maxPairDist;
		}

		if ((src.minRatioAtomI >= 0) &&
			((dst.minRatioAtomI < 0) || (src.minCutoffRatio < dst.minCutoffRatio))) {
			dst.minCutoffRatio = src.minCutoffRatio;
			dst.minRatioAtomI = src.minRatioAtomI;
			dst.minRatioAtomJ = src.minRatioAtomJ;
			dst.minRatioDist = src.minRatioDist;
		}

		if (src.hasWarning) {

			dst.numSkippedPairs += src.numSkippedPairs;

			if (!dst.hasWarning || (src.minSkippedDist < dst.minSkippedDist)) {
				dst.minSkippedDist = src.minSkippedDist;
				dst.minSkippedAtomI = src.minSkippedAtomI;
				dst.minSkippedAtomJ = src.minSkippedAtomJ;
			}

			dst.hasWarning = true;
		}
	}
}




CPKZBLResult CPKZBLPotential::EvaluatePeriodic(
	const std::vector<CPKVector3> & coords,
	const CPKMatrix3 & cell,
	const CPKMatrix3 & invCell,
	std::vector<CPKVector3> & forces,
	CPKMatrix3 & virial ) const
{

	const int numAtoms = (int)coords.size();

	if (numAtoms != (int)m_AtomTypes.size()) {
		m_IN.pkiprintf_err( "\nCPKZBLPotential::EvaluatePeriodic(): Error: Coordinate count does not match species count.\n\n" );
		PKABORT;
	}

	forces.assign( numAtoms, CPKVector3() );
	virial = CPKMatrix3();
	CPKZBLResult result;

	if ((numAtoms == 0) || (m_MaxRCut <= 0.0))
		return result;

	double heights[ 3 ];

	ComputeCellHeights( invCell, heights );

	int numBins[ 3 ];

	for (int d = 0; d < 3; d++)
		numBins[ d ] = std::max( 1, (int)std::floor( heights[ d ] / m_MaxRCut ) );

	while (((long long)numBins[ 0 ] * (long long)numBins[ 1 ] * (long long)numBins[ 2 ]) > (long long)MAX_GRID_CELLS) {
		int maxDim = 0;
		if (numBins[ 1 ] > numBins[ maxDim ])
			maxDim = 1;
		if (numBins[ 2 ] > numBins[ maxDim ])
			maxDim = 2;
		numBins[ maxDim ] = std::max( 1, numBins[ maxDim ] / 2 );
	}

	int searchRange[ 3 ];

	for (int d = 0; d < 3; d++) {
		if (heights[ d ] >= (double)numBins[ d ] * m_MaxRCut)
			searchRange[ d ] = 1;
		else
			searchRange[ d ] = (int)std::ceil( (double)numBins[ d ] * m_MaxRCut / heights[ d ] + 1.0e-12 );
	}

	std::vector<CPKVector3> wrappedCoords;
	std::vector<CPKVector3> fracCoords;

	WrapPeriodicCoords( coords, cell, invCell, wrappedCoords, fracCoords );

	const int numCells = numBins[ 0 ] * numBins[ 1 ] * numBins[ 2 ];
	std::vector<int> cellHead( numCells, -1 );
	std::vector<int> nextAtom( numAtoms, -1 );

	for (int i = 0; i < numAtoms; i++) {
		int c[ 3 ];
		for (int d = 0; d < 3; d++) {
			c[ d ] = (int)(fracCoords[ i ][ d ] * (double)numBins[ d ]);
			if (c[ d ] < 0)
				c[ d ] = 0;
			else if (c[ d ] >= numBins[ d ])
				c[ d ] = numBins[ d ] - 1;
		}
		const int cellIdx = (c[ 0 ] * numBins[ 1 ] + c[ 1 ]) * numBins[ 2 ] + c[ 2 ];
		nextAtom[ i ] = cellHead[ cellIdx ];
		cellHead[ cellIdx ] = i;
	}

	CPKVector3 vecA, vecB, vecC;

	for (int r = 0; r < 3; r++) {
		vecA[ r ] = cell( r, 0 );
		vecB[ r ] = cell( r, 1 );
		vecC[ r ] = cell( r, 2 );
	}

	PK_PRAGMA_OMP( "omp parallel if(numAtoms >= 256 && numCells >= 8)" )
	{
		std::vector<CPKVector3> localForces( numAtoms );
		CPKMatrix3 localVirial;
		CPKZBLResult localResult;

		PK_PRAGMA_OMP( "omp for schedule(dynamic, 16)" )
		for (int cellIdx = 0; cellIdx < numCells; cellIdx++) {

			if (cellHead[ cellIdx ] == -1)
				continue;

			// 1. Pairs within the same subcell (zero periodic shift)
			for (int i = cellHead[ cellIdx ]; i != -1; i = nextAtom[ i ]) {

				const int typeRow = m_AtomTypes[ i ] * m_NumSpecies;
				const CPKVector3 & posI = wrappedCoords[ i ];

				for (int j = nextAtom[ i ]; j != -1; j = nextAtom[ j ]) {

					const SPairParams & params = m_PairTable[ typeRow + m_AtomTypes[ j ] ];

					if (!params.active)
						continue;

					const CPKVector3 dr = posI - wrappedCoords[ j ];
					const double rSq = dr.GetLengthSqr();

					if (rSq >= params.rCutSq)
						continue;

					const double r = std::sqrt( rSq );

					if (rSq < params.rMinSq)
						RecordSkippedPair( localResult, i, j, r );

					double pairEnergy = 0.0;
					double forceScalar = 0.0;
					EvaluatePairKernel( params, r, pairEnergy, forceScalar );
					RecordEvaluatedPair( localResult, i, j, r, pairEnergy, params.rCut );
					AccumulatePairContribution( i, j, dr, forceScalar, localForces, localVirial );
				}
			}


			// 2. Pairs across positive subcell offsets (exact half-shell for any cell size/skew)
			const int c2 = cellIdx % numBins[ 2 ];
			const int tmp = cellIdx / numBins[ 2 ];
			const int c1 = tmp % numBins[ 1 ];
			const int c0 = tmp / numBins[ 1 ];

			for (int d0 = -searchRange[ 0 ]; d0 <= searchRange[ 0 ]; d0++) {

				int k0 = 0, n0 = 0;
				FloorDivMod( c0 + d0, numBins[ 0 ], k0, n0 );

				for (int d1 = -searchRange[ 1 ]; d1 <= searchRange[ 1 ]; d1++) {

					int k1 = 0, n1 = 0;
					FloorDivMod( c1 + d1, numBins[ 1 ], k1, n1 );

					for (int d2 = -searchRange[ 2 ]; d2 <= searchRange[ 2 ]; d2++) {

						if (!IsPositiveOffset( d0, d1, d2 ))
							continue;

						int k2 = 0, n2 = 0;
						FloorDivMod( c2 + d2, numBins[ 2 ], k2, n2 );

						const int neighborIdx = (n0 * numBins[ 1 ] + n1) * numBins[ 2 ] + n2;

						if (cellHead[ neighborIdx ] == -1)
							continue;

						CPKVector3 shiftVec;

						if ((k0 != 0) || (k1 != 0) || (k2 != 0))
							for (int r = 0; r < 3; r++)
								shiftVec[ r ] = (double)k0 * vecA[ r ] + (double)k1 * vecB[ r ] + (double)k2 * vecC[ r ];

						for (int i = cellHead[ cellIdx ]; i != -1; i = nextAtom[ i ]) {

							const int typeRow = m_AtomTypes[ i ] * m_NumSpecies;
							const CPKVector3 shiftedPosI = wrappedCoords[ i ] - shiftVec;

							for (int j = cellHead[ neighborIdx ]; j != -1; j = nextAtom[ j ]) {

								const SPairParams & params = m_PairTable[ typeRow + m_AtomTypes[ j ] ];

								if (!params.active)
									continue;

								const CPKVector3 dr = shiftedPosI - wrappedCoords[ j ];
								const double rSq = dr.GetLengthSqr();

								if (rSq >= params.rCutSq)
									continue;

								const double r = std::sqrt( rSq );

								if (rSq < params.rMinSq)
									RecordSkippedPair( localResult, i, j, r );

								double pairEnergy = 0.0;
								double forceScalar = 0.0;
								EvaluatePairKernel( params, r, pairEnergy, forceScalar );
								RecordEvaluatedPair( localResult, i, j, r, pairEnergy, params.rCut );
								AccumulatePairContribution( i, j, dr, forceScalar, localForces, localVirial );
							}
						}
					}
				}
			}
		}

		PK_PRAGMA_OMP( "omp critical" )
		{
			for (int i = 0; i < numAtoms; i++)
				forces[ i ] += localForces[ i ];
			AddVirial( virial, localVirial );
			MergeResult( result, localResult );
		}
	}

	return result;
}




CPKZBLResult CPKZBLPotential::EvaluatePeriodicReference(
	const std::vector<CPKVector3> & coords,
	const CPKMatrix3 & cell,
	const CPKMatrix3 & invCell,
	std::vector<CPKVector3> & forces,
	CPKMatrix3 & virial ) const
{

	const int numAtoms = (int)coords.size();

	if (numAtoms != (int)m_AtomTypes.size()) {
		m_IN.pkiprintf_err( "\nCPKZBLPotential::EvaluatePeriodicReference(): Error: Coordinate count does not match species count.\n\n" );
		PKABORT;
	}

	forces.assign( numAtoms, CPKVector3() );
	virial = CPKMatrix3();
	CPKZBLResult result;

	if ((numAtoms == 0) || (m_MaxRCut <= 0.0))
		return result;

	double heights[ 3 ];
	ComputeCellHeights( invCell, heights );

	int maxShift[ 3 ];
	for (int d = 0; d < 3; d++) {
		if (heights[ d ] >= m_MaxRCut)
			maxShift[ d ] = 1;
		else
			maxShift[ d ] = (int)std::ceil( m_MaxRCut / heights[ d ] + 1.0e-12 );
	}

	std::vector<CPKVector3> wrappedCoords;
	std::vector<CPKVector3> fracCoords;

	WrapPeriodicCoords( coords, cell, invCell, wrappedCoords, fracCoords );

	CPKVector3 vecA, vecB, vecC;
	for (int r = 0; r < 3; r++) {
		vecA[ r ] = cell( r, 0 );
		vecB[ r ] = cell( r, 1 );
		vecC[ r ] = cell( r, 2 );
	}

	for (int i = 0; i < numAtoms; i++) {

		const int typeRow = m_AtomTypes[ i ] * m_NumSpecies;
		const CPKVector3 & posI = wrappedCoords[ i ];

		for (int j = i; j < numAtoms; j++) {

			const SPairParams & params = m_PairTable[ typeRow + m_AtomTypes[ j ] ];

			if (!params.active)
				continue;

			const CPKVector3 baseDr = posI - wrappedCoords[ j ];

			for (int k0 = -maxShift[ 0 ]; k0 <= maxShift[ 0 ]; k0++) {

				for (int k1 = -maxShift[ 1 ]; k1 <= maxShift[ 1 ]; k1++) {

					for (int k2 = -maxShift[ 2 ]; k2 <= maxShift[ 2 ]; k2++) {

						if ((i == j) && !IsPositiveOffset( k0, k1, k2 ))
							continue;

						CPKVector3 dr = baseDr;
						if ((k0 != 0) || (k1 != 0) || (k2 != 0))
							for (int r = 0; r < 3; r++)
								dr[ r ] -= (double)k0 * vecA[ r ] + (double)k1 * vecB[ r ] + (double)k2 * vecC[ r ];

						const double rSq = dr.GetLengthSqr();

						if (rSq >= params.rCutSq)
							continue;

						const double r = std::sqrt( rSq );

						if (rSq < params.rMinSq)
							RecordSkippedPair( result, i, j, r );

						double pairEnergy = 0.0;
						double forceScalar = 0.0;
						EvaluatePairKernel( params, r, pairEnergy, forceScalar );
						RecordEvaluatedPair( result, i, j, r, pairEnergy, params.rCut );
						AccumulatePairContribution( i, j, dr, forceScalar, forces, virial );
					}
				}
			}
		}
	}

	return result;
}




CPKZBLResult CPKZBLPotential::EvaluateNonPeriodic(
	const std::vector<CPKVector3> & coords,
	std::vector<CPKVector3> & forces,
	CPKMatrix3 & virial ) const
{

	const int numAtoms = (int)coords.size();

	if (numAtoms != (int)m_AtomTypes.size()) {
		m_IN.pkiprintf_err( "\nCPKZBLPotential::EvaluateNonPeriodic(): Error: Coordinate count does not match species count.\n\n" );
		PKABORT;
	}

	forces.assign( numAtoms, CPKVector3() );
	virial = CPKMatrix3();
	CPKZBLResult result;

	if ((numAtoms < 2) || (m_MaxRCut <= 0.0))
		return result;

	CPKVector3 minPos = coords[ 0 ];
	CPKVector3 maxPos = coords[ 0 ];

	for (int i = 1; i < numAtoms; i++) {
		for (int d = 0; d < 3; d++) {
			if (coords[ i ][ d ] < minPos[ d ])
				minPos[ d ] = coords[ i ][ d ];
			if (coords[ i ][ d ] > maxPos[ d ])
				maxPos[ d ] = coords[ i ][ d ];
		}
	}

	double binSize = m_MaxRCut;
	int numBins[ 3 ] = { 1, 1, 1 };

	while (true) {

		double totalCells = 1.0;

		for (int d = 0; d < 3; d++)
			totalCells *= (std::floor( (maxPos[ d ] - minPos[ d ]) / binSize) + 1.0 );

		if (totalCells <= (double)MAX_GRID_CELLS) {
			for (int d = 0; d < 3; d++)
				numBins[ d ] = std::max( 1, (int)(std::floor( (maxPos[ d ] - minPos[ d ]) / binSize) + 1.0 ) );
			break;
		}
		binSize *= 1.25;
	}

	const int numCells = numBins[ 0 ] * numBins[ 1 ] * numBins[ 2 ];
	const double invBinSize = 1.0 / binSize;

	std::vector<int> cellHead( numCells, -1 );
	std::vector<int> nextAtom( numAtoms, -1 );

	for (int i = 0; i < numAtoms; i++) {
		int c[ 3 ];
		for (int d = 0; d < 3; d++) {
			c[ d ] = (int)((coords[ i ][ d ] - minPos[ d ]) * invBinSize);
			if (c[ d ] < 0)
				c[ d ] = 0;
			else if (c[ d ] >= numBins[ d ])
				c[ d ] = numBins[ d ] - 1;
		}
		const int cellIdx = (c[ 0 ] * numBins[ 1 ] + c[ 1 ]) * numBins[ 2 ] + c[ 2 ];
		nextAtom[ i ] = cellHead[ cellIdx ];
		cellHead[ cellIdx ] = i;
	}

	PK_PRAGMA_OMP( "omp parallel if(numAtoms >= 256 && numCells >= 8)" )
	{
		std::vector<CPKVector3> localForces( numAtoms );
		CPKMatrix3 localVirial;
		CPKZBLResult localResult;

		PK_PRAGMA_OMP( "omp for schedule(dynamic, 16)" )
		for (int cellIdx = 0; cellIdx < numCells; cellIdx++) {

			if (cellHead[ cellIdx ] == -1)
				continue;


			// 1. Pairs within the same cell
			for (int i = cellHead[ cellIdx ]; i != -1; i = nextAtom[ i ]) {

				const int typeRow = m_AtomTypes[ i ] * m_NumSpecies;
				const CPKVector3 & posI = coords[ i ];

				for (int j = nextAtom[ i ]; j != -1; j = nextAtom[ j ]) {

					const SPairParams & params = m_PairTable[ typeRow + m_AtomTypes[ j ] ];

					if (!params.active)
						continue;

					const CPKVector3 dr = posI - coords[ j ];
					const double rSq = dr.GetLengthSqr();

					if (rSq >= params.rCutSq)
						continue;

					const double r = std::sqrt( rSq );

					if (rSq < params.rMinSq)
						RecordSkippedPair( localResult, i, j, r );

					double pairEnergy = 0.0;
					double forceScalar = 0.0;
					EvaluatePairKernel( params, r, pairEnergy, forceScalar );
					RecordEvaluatedPair( localResult, i, j, r, pairEnergy, params.rCut );
					AccumulatePairContribution( i, j, dr, forceScalar, localForces, localVirial );
				}
			}


			// 2. Pairs with the 13 positive neighboring cells
			const int c2 = cellIdx % numBins[ 2 ];
			const int tmp = cellIdx / numBins[ 2 ];
			const int c1 = tmp % numBins[ 1 ];
			const int c0 = tmp / numBins[ 1 ];

			for (int d0 = -1; d0 <= 1; d0++) {

				const int n0 = c0 + d0;

				if ((n0 < 0) || (n0 >= numBins[ 0 ]))
					continue;

				for (int d1 = -1; d1 <= 1; d1++) {

					const int n1 = c1 + d1;

					if ((n1 < 0) || (n1 >= numBins[ 1 ]))
						continue;

					for (int d2 = -1; d2 <= 1; d2++) {

						if (!IsPositiveOffset( d0, d1, d2 ))
							continue;

						const int n2 = c2 + d2;

						if ((n2 < 0) || (n2 >= numBins[ 2 ]))
							continue;

						const int neighborIdx = (n0 * numBins[ 1 ] + n1) * numBins[ 2 ] + n2;

						if (cellHead[ neighborIdx ] == -1)
							continue;

						for (int i = cellHead[ cellIdx ]; i != -1; i = nextAtom[ i ]) {

							const int typeRow = m_AtomTypes[ i ] * m_NumSpecies;
							const CPKVector3 & posI = coords[ i ];

							for (int j = cellHead[ neighborIdx ]; j != -1; j = nextAtom[ j ]) {

								const SPairParams & params = m_PairTable[ typeRow + m_AtomTypes[ j ] ];

								if (!params.active)
									continue;

								const CPKVector3 dr = posI - coords[ j ];
								const double rSq = dr.GetLengthSqr();

								if (rSq >= params.rCutSq)
									continue;

								const double r = std::sqrt( rSq );

								if (rSq < params.rMinSq)
									RecordSkippedPair( localResult, i, j, r );

								double pairEnergy = 0.0;
								double forceScalar = 0.0;
								EvaluatePairKernel( params, r, pairEnergy, forceScalar );
								RecordEvaluatedPair( localResult, i, j, r, pairEnergy, params.rCut );
								AccumulatePairContribution( i, j, dr, forceScalar, localForces, localVirial );
							}
						}
					}
				}
			}
		}


		PK_PRAGMA_OMP( "omp critical" )
		{
			for (int i = 0; i < numAtoms; i++)
				forces[ i ] += localForces[ i ];
			AddVirial( virial, localVirial );
			MergeResult( result, localResult );
		}
	}

	return result;
}




CPKZBLResult CPKZBLPotential::EvaluateNonPeriodicReference(
	const std::vector<CPKVector3> & coords,
	std::vector<CPKVector3> & forces,
	CPKMatrix3 & virial ) const
{

	const int numAtoms = (int)coords.size();

	if (numAtoms != (int)m_AtomTypes.size()) {
		m_IN.pkiprintf_err( "\nCPKZBLPotential::EvaluateNonPeriodicReference(): Error: Coordinate count does not match species count.\n\n" );
		PKABORT;
	}

	forces.assign( numAtoms, CPKVector3() );
	virial = CPKMatrix3();
	CPKZBLResult result;

	if ((numAtoms < 2) || (m_MaxRCut <= 0.0))
		return result;

	for (int i = 0; i < numAtoms; i++) {

		const int typeRow = m_AtomTypes[ i ] * m_NumSpecies;
		const CPKVector3 & posI = coords[ i ];

		for (int j = i + 1; j < numAtoms; j++) {

			const SPairParams & params = m_PairTable[ typeRow + m_AtomTypes[ j ] ];

			if (!params.active)
				continue;

			const CPKVector3 dr = posI - coords[ j ];
			const double rSq = dr.GetLengthSqr();

			if (rSq >= params.rCutSq)
				continue;

			const double r = std::sqrt( rSq );

			if (rSq < params.rMinSq)
				RecordSkippedPair( result, i, j, r );

			double pairEnergy = 0.0;
			double forceScalar = 0.0;
			EvaluatePairKernel( params, r, pairEnergy, forceScalar );
			RecordEvaluatedPair( result, i, j, r, pairEnergy, params.rCut );
			AccumulatePairContribution( i, j, dr, forceScalar, forces, virial );
		}
	}

	return result;
}




std::vector<std::pair<double,double>> CPKZBLPotential::ExportPotentialGrid(
	int spc1, int spc2, double rmin, double rmax, int npoints ) const
{

	const SPairParams & params = m_PairTable[ spc1 + spc2 * m_NumSpecies ];

	std::vector<std::pair<double,double>> result( npoints );

	for (int i=0;i<npoints;i++) {

		const double r = rmin + (rmax-rmin) * ((double)i/(npoints-1));

		result[ i ].first = r;

		if (!params.active || (r*r >= params.rCutSq)) {
			result[ i ].second = 0.0;
			continue;
		}

		double energy, dummyforce;

		EvaluatePairKernel( params, r, energy, dummyforce );

		result[ i ].second = energy;
	}

	return result;
}




// Copied to tests/xflare/test_zbl_random.cpp
#if 0

/*************************************************************************************************
****                                                                                          ****
****    Here is a small test suite for the code above, testing both if the energy, forces     ****
****    and stresses agree between fast and reference code, and if the forces and stresses    ****
****    agree to finite differences of the energy.                                            ****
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
// atoms per trial) and the virial tensor. Returns true if all trials pass within tolerance.
bool RunZBLRandomTest(
	CPKInstance & inst,
	int numTrials /* = 20*/,
	unsigned int seed /* = 42*/,
	int maxFDAtoms /* = 5*/,
	bool verbose /*= true*/ )
{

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

	bool allPassed = true;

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

		CPKZBLPotential zbl( inst, atomic_species, speciesPalette, 1.0, 1.0e6, 5 );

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

		const bool trialPassed =
			(!resFast.hasWarning) &&
			(!resRef.hasWarning) &&
			(resFast.numSkippedPairs == 0) &&
			(resRef.numSkippedPairs == 0) &&
			(resFast.numEvaluatedPairs == resRef.numEvaluatedPairs) &&
			(energyDiff <= energyTol) &&
			(maxPairDiff <= maxPairTol) &&
			(maxForceDiff <= forceTol) &&
			(netForceNorm <= netForceTol) &&
			(maxVirialDiff <= virialTol) &&
			(maxVirialAsym <= virialTol) &&
			fdPassed;

		if (!trialPassed)
			allPassed = false;

		if (verbose || !trialPassed) {

			const char* modeName = (mode == 0) ? "Periodic(small)"
								 : (mode == 1) ? "Periodic(large)"
											   : "NonPeriodic    ";

			std::cout << "[Trial " << std::setw(2) << (trial + 1) << "/" << numTrials << "] "
					  << modeName
					  << " | N=" << std::setw(3) << numAtoms
					  << " | pairs=" << std::setw(5) << resFast.numEvaluatedPairs
					  << " | dE=" << std::scientific << std::setprecision(2) << energyDiff
					  << " | dF=" << maxForceDiff
					  << " | dW=" << maxVirialDiff
					  << " | fdF=" << maxForceFDErr
					  << " | fdW=" << maxVirialFDErr
					  << " | " << (trialPassed ? "PASS" : "FAIL")
					  << std::defaultfloat << "\n";

			if (!trialPassed) {
				std::cout << "  FAIL details: fastPairs=" << resFast.numEvaluatedPairs
						  << " refPairs=" << resRef.numEvaluatedPairs
						  << " fastWarn=" << resFast.hasWarning
						  << " refWarn=" << resRef.hasWarning
						  << " netF=" << netForceNorm
						  << " virialAsym=" << maxVirialAsym
						  << " fdPassed=" << fdPassed << "\n";
			}
		}
	}

	if (verbose)
		std::cout << "ZBL Random Test Summary: " << (allPassed ? "ALL PASSED" : "FAILED") << "\n";

	return allPassed;
}

#endif






/***************************************************************************************
****                                                                                ****
****    Short self-contained code to find the closest distance for each             ****
****    pair of species in a snapshot, both in the periodic and non-periodic        ****
****    case. Can be e.g. used to tune the ZBL or Agnesi matrix elements.           ****
****                                                                                ****
***************************************************************************************/




namespace detail {



struct AtomPoint {
	double x[ 3 ];
	int atom_id;
};



struct AxisCompare {

	AxisCompare( int a ) : axis( a ) {
	}

	bool operator () ( const AtomPoint & a, const AtomPoint & b ) const {
		return a.x[ axis ] < b.x[ axis ];
	}

	int axis;
};




static inline double colDot( const double H[ 3 ][ 3 ], int c1, int c2 ) {

	return H[ 0 ][ c1 ] * H[ 0 ][ c2 ] + H[ 1 ][ c1 ] * H[ 1 ][ c2 ] + H[ 2 ][ c1 ] * H[ 2 ][ c2 ];
}




// 3D lattice reduction (pairwise + triple reduction) on columns of H.
// Preserves the physical lattice (unimodular integer transforms) and makes
// basis vectors nearly orthogonal so KD-tree pruning and MIC stay fast.
static bool reduceLattice( double H[ 3 ][ 3 ] ) {

	bool any_changed = false;
	const double eps_factor = 1.0 - 1.0e-12;

	for (int iter = 0; iter < 100; iter++) {

		bool iter_changed = false;

		// Pairwise size reduction
		for (int i = 0; i < 3; i++) {
			for (int j = 0; j < 3; j++) {

				if (i == j)
					continue;

				double nj2 = colDot( H, j, j );

				if (nj2 <= 0.0)
					continue;

				double q = std::floor( colDot( H, i, j ) / nj2 + 0.5 );

				if (q != 0.0) {

					double cand[ 3 ];

					cand[ 0 ] = H[ 0 ][ i ] - q * H[ 0 ][ j ];
					cand[ 1 ] = H[ 1 ][ i ] - q * H[ 1 ][ j ];
					cand[ 2 ] = H[ 2 ][ i ] - q * H[ 2 ][ j ];

					double cand2 = cand[ 0 ] * cand[ 0 ] + cand[ 1 ] * cand[ 1 ] + cand[ 2 ] * cand[ 2 ];
					double ni2 = colDot( H, i, i );

					if (cand2 < ni2 * eps_factor) {
						H[ 0 ][ i ] = cand[ 0 ];
						H[ 1 ][ i ] = cand[ 1 ];
						H[ 2 ][ i ] = cand[ 2 ];
						iter_changed = true;
						any_changed = true;
					}
				}
			}
		}

		// Triple combinations: v0 +/- v1 +/- v2 replacing the longest basis vector
		const double signs[ 2 ] = { -1.0, 1.0 };

		for (int a = 0; a < 2; a++) {
			for (int b = 0; b < 2; b++) {

				double s1 = signs[ a ];
				double s2 = signs[ b ];
				double cand[ 3 ];
				cand[ 0 ] = H[ 0 ][ 0 ] + s1 * H[ 0 ][ 1 ] + s2 * H[ 0 ][ 2 ];
				cand[ 1 ] = H[ 1 ][ 0 ] + s1 * H[ 1 ][ 1 ] + s2 * H[ 1 ][ 2 ];
				cand[ 2 ] = H[ 2 ][ 0 ] + s1 * H[ 2 ][ 1 ] + s2 * H[ 2 ][ 2 ];

				double cand2 = cand[ 0 ] * cand[ 0 ] + cand[ 1 ] * cand[ 1 ] + cand[ 2 ] * cand[ 2 ];

				int max_col = 0;
				double max_n2 = colDot( H, 0, 0 );

				for (int c = 1; c < 3; c++) {
					double n2 = colDot( H, c, c );
					if (n2 > max_n2) {
						max_n2 = n2;
						max_col = c;
					}
				}

				if (cand2 < max_n2 * eps_factor) {
					H[ 0 ][ max_col ] = cand[ 0 ];
					H[ 1 ][ max_col ] = cand[ 1 ];
					H[ 2 ][ max_col ] = cand[ 2 ];
					iter_changed = true;
					any_changed = true;
				}
			}
		}

		if (!iter_changed)
			break;
	}

	return any_changed;
}




inline void invert3x3( const double A[ 3 ][ 3 ], double inv[ 3 ][ 3 ] ) {

	double c00 = A[ 1 ][ 1 ] * A[ 2 ][ 2 ] - A[ 1 ][ 2 ] * A[ 2 ][ 1 ];
	double c01 = A[ 1 ][ 2 ] * A[ 2 ][ 0 ] - A[ 1 ][ 0 ] * A[ 2 ][ 2 ];
	double c02 = A[ 1 ][ 0 ] * A[ 2 ][ 1 ] - A[ 1 ][ 1 ] * A[ 2 ][ 0 ];
	double det = A[ 0 ][ 0 ] * c00 + A[ 0 ][ 1 ] * c01 + A[ 0 ][ 2 ] * c02;

	if (std::fabs( det ) < 1.0e-12) {
		pkprintf_err( "\ninvert3x3(): Error: Cell matrix is singular or nearly singular.\n\n" );
		PKABORT;
	}

	double inv_det = 1.0 / det;
	inv[ 0 ][ 0 ] = c00 * inv_det;
	inv[ 1 ][ 0 ] = c01 * inv_det;
	inv[ 2 ][ 0 ] = c02 * inv_det;

	inv[ 0 ][ 1 ] = (A[ 0 ][ 2 ] * A[ 2 ][ 1 ] - A[ 0 ][ 1 ] * A[ 2 ][ 2 ]) * inv_det;
	inv[ 1 ][ 1 ] = (A[ 0 ][ 0 ] * A[ 2 ][ 2 ] - A[ 0 ][ 2 ] * A[ 2 ][ 0 ]) * inv_det;
	inv[ 2 ][ 1 ] = (A[ 0 ][ 1 ] * A[ 2 ][ 0 ] - A[ 0 ][ 0 ] * A[ 2 ][ 1 ]) * inv_det;

	inv[ 0 ][ 2 ] = (A[ 0 ][ 1 ] * A[ 1 ][ 2 ] - A[ 0 ][ 2 ] * A[ 1 ][ 1 ]) * inv_det;
	inv[ 1 ][ 2 ] = (A[ 0 ][ 2 ] * A[ 1 ][ 0 ] - A[ 0 ][ 0 ] * A[ 1 ][ 2 ]) * inv_det;
	inv[ 2 ][ 2 ] = (A[ 0 ][ 0 ] * A[ 1 ][ 1 ] - A[ 0 ][ 1 ] * A[ 1 ][ 0 ]) * inv_det;
}




struct EuclideanMetric {

	double axisScale( int ) const {
		return 1.0;
	}


	double boxMinDistSq( const double q[ 3 ], const double bmin[ 3 ], const double bmax[ 3 ] ) const {

		double dist2 = 0.0;
		for (int k = 0; k < 3; k++) {
			double d = 0.0;
			if (q[ k ] < bmin[ k ])
				d = bmin[ k ] - q[ k ];
			else if (q[ k ] > bmax[ k ])
				d = q[ k ] - bmax[ k ];
			dist2 += d * d;
		}
		return dist2;
	}


	double pointDistSq( const double q[ 3 ], const double p[ 3 ], double ) const {
		double dx = p[ 0 ] - q[ 0 ];
		double dy = p[ 1 ] - q[ 1 ];
		double dz = p[ 2 ] - q[ 2 ];
		return dx * dx + dy * dy + dz * dz;
	}
};




struct PeriodicMetric {

	double H[ 3 ][ 3 ];
	double invH[ 3 ][ 3 ];
	double w[ 3 ];        // Perpendicular face spacings: 1 / ||row_k(invH)||
	double half_min_w_sq; // (0.5 * min(w))^2 for O(1) MIC fast path
	bool is_orthorhombic;


	PeriodicMetric( const CPKMatrix3 & cell, const CPKMatrix3 & inv_cell ) {

		for (int r = 0; r < 3; r++)
			for (int c = 0; c < 3; c++)
				H[ r ][ c ] = cell( r, c );

		if (reduceLattice( H ))
			invert3x3( H, invH );
		else
			for (int r = 0; r < 3; r++)
				for (int c = 0; c < 3; c++)
					invH[ r ][ c ] = inv_cell( r, c );

		double min_w = std::numeric_limits<double>::infinity();

		for (int k = 0; k < 3; k++) {
			double row_norm = std::sqrt(
				invH[ k ][ 0 ] * invH[ k ][ 0 ] +
				invH[ k ][ 1 ] * invH[ k ][ 1 ] +
				invH[ k ][ 2 ] * invH[ k ][ 2 ]);
			if (row_norm <= 0.0) {
				pkprintf_err( "\nPeriodicMetric::PeriodicMetric(): Error: Invalid inverse cell matrix.\n\n" );
				PKABORT;
			}
			w[ k ] = 1.0 / row_norm;
			if (w[ k ] < min_w)
				min_w = w[ k ];
		}

		double safe_half_w = 0.5 * min_w * (1.0 - 1.0e-9);
		half_min_w_sq = safe_half_w * safe_half_w;

		double n0 = std::sqrt( colDot( H, 0, 0 ) );
		double n1 = std::sqrt( colDot( H, 1, 1 ) );
		double n2 = std::sqrt( colDot( H, 2, 2 ) );
		is_orthorhombic =
			(std::fabs( colDot( H, 0, 1 ) ) <= 1e-12 * n0 * n1) &&
			(std::fabs( colDot( H, 0, 2 ) ) <= 1e-12 * n0 * n2) &&
			(std::fabs( colDot( H, 1, 2 ) ) <= 1e-12 * n1 * n2);
	}


	void toWrappedFractional( const CPKVector3 & r, double s[ 3 ] ) const {

		for (int k = 0; k < 3; k++) {
			double val = invH[ k ][ 0 ] * r[ 0 ] + invH[ k ][ 1 ] * r[ 1 ] + invH[ k ][ 2 ] * r[ 2 ];
			val -= std::floor( val );
			if (val >= 1.0)
				val = 0.0;
			s[ k ] = val;
		}
	}


	double axisScale( int k ) const {
		return w[ k ];
	}


	double boxMinDistSq( const double q[ 3 ], const double bmin[ 3 ], const double bmax[ 3 ] ) const {

		double d2[ 3 ];
		for (int k = 0; k < 3; k++) {
			double d = 0.0;
			if (q[ k ] < bmin[ k ]) {
				double d_direct = bmin[ k ] - q[ k ];
				double d_wrap = q[ k ] + (1.0 - bmax[ k ]);
				d = (d_direct < d_wrap) ? d_direct : d_wrap;
			} else if (q[ k ] > bmax[ k ]) {
				double d_direct = q[ k ] - bmax[ k ];
				double d_wrap = (1.0 - q[ k ]) + bmin[ k ];
				d = (d_direct < d_wrap) ? d_direct : d_wrap;
			}
			double wd = w[ k ] * d;
			d2[ k ] = wd * wd;
		}
		if (is_orthorhombic)
			return d2[ 0 ] + d2[ 1 ] + d2[ 2 ];
		double m = (d2[ 0 ] > d2[ 1 ]) ? d2[ 0 ] : d2[ 1 ];
		return (m > d2[ 2 ]) ? m : d2[ 2 ];
	}


	// Exact Minimum Image Convention distance squared (only guarantees exactness
	// for distances < best_dist2; otherwise returns a valid upper bound >= best_dist2).
	double pointDistSq( const double q[ 3 ], const double p[ 3 ], double best_dist2 ) const {

		double ds[ 3 ];
		for (int k = 0; k < 3; k++) {
			double d = p[ k ] - q[ k ];
			ds[ k ] = d - std::floor( d + 0.5 );
		}

		double dr0 = H[ 0 ][ 0 ] * ds[ 0 ] + H[ 0 ][ 1 ] * ds[ 1 ] + H[ 0 ][ 2 ] * ds[ 2 ];
		double dr1 = H[ 1 ][ 0 ] * ds[ 0 ] + H[ 1 ][ 1 ] * ds[ 1 ] + H[ 1 ][ 2 ] * ds[ 2 ];
		double dr2 = H[ 2 ][ 0 ] * ds[ 0 ] + H[ 2 ][ 1 ] * ds[ 1 ] + H[ 2 ][ 2 ] * ds[ 2 ];
		double min_d2 = dr0 * dr0 + dr1 * dr1 + dr2 * dr2;

		double bound2 = (min_d2 < best_dist2) ? min_d2 : best_dist2;

		if (is_orthorhombic || (bound2 < half_min_w_sq))
			return min_d2;

		double r_bound = std::sqrt( bound2 );
		int max_n[ 3 ];

		for (int k = 0; k < 3; k++)
			max_n[ k ] = (int)std::floor( r_bound / w[ k ] + 0.5 + 1.0e-9 );

		for (int n0 = -max_n[ 0 ]; n0 <= max_n[ 0 ]; n0++) {
			double s0 = ds[ 0 ] + n0;
			for (int n1 = -max_n[ 1 ]; n1 <= max_n[ 1 ]; n1++) {
				double s1 = ds[ 1 ] + n1;
				for (int n2 = -max_n[ 2 ]; n2 <= max_n[ 2 ]; n2++) {
					if ((n0 == 0) && (n1 == 0) && (n2 == 0))
						continue;
					double s2 = ds[ 2 ] + n2;
					double rx = H[ 0 ][ 0 ] * s0 + H[ 0 ][ 1 ] * s1 + H[ 0 ][ 2 ] * s2;
					double ry = H[ 1 ][ 0 ] * s0 + H[ 1 ][ 1 ] * s1 + H[ 1 ][ 2 ] * s2;
					double rz = H[ 2 ][ 0 ] * s0 + H[ 2 ][ 1 ] * s1 + H[ 2 ][ 2 ] * s2;
					double d2 = rx * rx + ry * ry + rz * rz;
					if (d2 < min_d2)
						min_d2 = d2;
				}
			}
		}

		return min_d2;
	}
};




template <typename Metric>
class SpeciesKDTree {
public:

	std::vector<AtomPoint> points;

	void build( std::vector<AtomPoint> & input_points, const Metric & metric ) {

		points.swap( input_points );
		nodes.clear();
		if (points.empty())
			return;
		nodes.reserve( 2 * (points.size() / LEAF_SIZE + 1) );
		buildNode( 0, (int)points.size(), metric );
	}


	void search( const AtomPoint & query, const Metric & metric, double & best_dist2 ) const {

		if (nodes.empty())
			return;

		searchNode( 0, query, metric, best_dist2 );
	}


private:

	static const int LEAF_SIZE = 16;

	struct Node {
		double bmin[ 3 ];
		double bmax[ 3 ];
		int left;
		int right;
		int start;
		int count;
	};


	std::vector<Node> nodes;


	int buildNode( int start, int count, const Metric & metric ) {

		int node_idx = (int)nodes.size();
		nodes.push_back( Node() );

		double bmin[ 3 ] = { points[ start ].x[ 0 ], points[ start ].x[ 1 ], points[ start ].x[ 2 ] };
		double bmax[ 3 ] = { points[ start ].x[ 0 ], points[ start ].x[ 1 ], points[ start ].x[ 2 ] };
		for (int i = start + 1; i < start + count; i++) {
			for (int k = 0; k < 3; k++) {
				double v = points[ i ].x[ k ];
				if (v < bmin[ k ])
					bmin[ k ] = v;
				if (v > bmax[ k ])
					bmax[ k ] = v;
			}
		}

		for (int k = 0; k < 3; k++) {
			nodes[ node_idx ].bmin[ k ] = bmin[ k ];
			nodes[ node_idx ].bmax[ k ] = bmax[ k ];
		}
		nodes[ node_idx ].start = start;
		nodes[ node_idx ].count = count;

		if (count <= LEAF_SIZE) {
			nodes[ node_idx ].left = -1;
			nodes[ node_idx ].right = -1;
			return node_idx;
		}

		int split_axis = 0;
		double max_span = -1.0;
		for (int k = 0; k < 3; k++) {
			double span = (bmax[ k ] - bmin[ k ]) * metric.axisScale( k );
			if (span > max_span) {
				max_span = span;
				split_axis = k;
			}
		}

		int half = count / 2;
		std::nth_element(
			points.begin() + start,
			points.begin() + start + half,
			points.begin() + start + count,
			AxisCompare( split_axis ) );

		int left_idx = buildNode( start, half, metric );
		int right_idx = buildNode( start + half, count - half, metric );
		nodes[ node_idx ].left = left_idx;
		nodes[ node_idx ].right = right_idx;
		return node_idx;
	}


	void searchNode( int node_idx, const AtomPoint & query, const Metric & metric, double & best_dist2 ) const {

		const Node & node = nodes[ node_idx ];

		if (node.left == -1) {
			int end = node.start + node.count;
			for (int i = node.start; i < end; i++) {
				if (points[ i ].atom_id == query.atom_id)
					continue;
				double d2 = metric.pointDistSq( query.x, points[ i ].x, best_dist2 );
				if (d2 < best_dist2)
					best_dist2 = d2;
			}
			return;
		}

		const Node & left_node  = nodes[ node.left ];
		const Node & right_node = nodes[ node.right ];
		double d_left  = metric.boxMinDistSq( query.x, left_node.bmin,  left_node.bmax );
		double d_right = metric.boxMinDistSq( query.x, right_node.bmin, right_node.bmax );

		if (d_left < d_right) {
			if (d_left < best_dist2)
				searchNode( node.left, query, metric, best_dist2 );
			if (d_right < best_dist2)
				searchNode( node.right, query, metric, best_dist2 );
		} else {
			if (d_right < best_dist2)
				searchNode( node.right, query, metric, best_dist2 );
			if (d_left < best_dist2)
				searchNode( node.left, query, metric, best_dist2 );
		}
	}
};




template <typename Metric>
std::vector<std::vector<double>> solveAllSpeciesPairs(
	std::vector<std::vector<AtomPoint>> & grouped_points,
	int n_species,
	const Metric & metric ) {


	std::vector<SpeciesKDTree<Metric>> trees( n_species );

	for (int s = 0; s < n_species; s++)
		trees[ s ].build( grouped_points[ s ], metric );

	std::vector<std::vector<double>> result( n_species, std::vector<double>( n_species, -1.0 ) );

	for (int s1 = 0; s1 < n_species; s1++) {
		for (int s2 = s1; s2 < n_species; s2++) {

			int n1 = (int)trees[ s1 ].points.size();
			int n2 = (int)trees[ s2 ].points.size();

			if (s1 == s2) {
				if (n1 < 2)
					continue;
			} else {
				if ((n1 == 0) || (n2 == 0))
					continue;
			}

			// Always query the smaller species against the larger species' tree
			const std::vector<AtomPoint> & query_pts  = (n1 <= n2) ? trees[ s1 ].points : trees[ s2 ].points;
			const SpeciesKDTree<Metric> & target_tree = (n1 <= n2) ? trees[ s2 ] : trees[ s1 ];
			const int n_queries = (int)query_pts.size();

			double global_best2 = std::numeric_limits<double>::infinity();

			PK_PRAGMA_OMP( "omp parallel if(n_queries >= 64)" )
			{
				double local_best2 = std::numeric_limits<double>::infinity();

				PK_PRAGMA_OMP( "omp for schedule(dynamic, 32)" )
				for (int i = 0; i < n_queries; i++)
					target_tree.search( query_pts[ i ], metric, local_best2 );

				PK_PRAGMA_OMP( "omp critical" )
				{
					if (local_best2 < global_best2)
						global_best2 = local_best2;
				}
			}

			double min_dist = std::sqrt( global_best2 );
			result[ s1 ][ s2 ] = min_dist;
			result[ s2 ][ s1 ] = min_dist;
		}
	}

	return result;
}




inline void validateInputs(
	const std::vector<CPKVector3> & coords,
	const std::vector<int> & species,
	int n_species ) {

	if (coords.size() != species.size()) {
		pkprintf_err( "\nvalidateInputs(): Error: Coords and species must have the same length.\n\n" );
		PKABORT;
	}

	if (n_species < 0) {
		pkprintf_err( "\nvalidateInputs(): Error: n_species must be non-negative.\n\n" );
		PKABORT;
	}

	int n_atoms = (int)species.size();

	for (int i = 0; i < n_atoms; i++) {
		if ((species[ i ] < 0) || (species[ i ] >= n_species)) {
			pkprintf_err( "\nvalidateInputs(): Error: Species index out of range [0, n_species - 1].\n\n" );
			PKABORT;
		}
	}
}

} // namespace detail




// Non-periodic case: returns n_species x n_species symmetric distance matrix.
// Entries with no distinct atom pair (empty species or single-atom self-pair) are -1.0.
std::vector<std::vector<double>> computeClosestSpeciesDistancesNonPeriodic(
	const std::vector<CPKVector3> & coords,
	const std::vector<int> & species,
	int n_species ) {

	detail::validateInputs( coords, species, n_species );

	if (n_species == 0)
		return std::vector<std::vector<double>>();

	std::vector<std::vector<detail::AtomPoint>> grouped( n_species );

	int n_atoms = (int)coords.size();

	for (int i = 0; i < n_atoms; i++) {
		detail::AtomPoint pt;
		pt.x[ 0 ] = coords[ i ][ 0 ];
		pt.x[ 1 ] = coords[ i ][ 1 ];
		pt.x[ 2 ] = coords[ i ][ 2 ];
		pt.atom_id = i;
		grouped[ species[ i ] ].push_back( pt );
	}

	detail::EuclideanMetric metric;

	return detail::solveAllSpeciesPairs( grouped, n_species, metric );
}




// 3D periodic case (general triclinic cell; columns of 'cell' are A, B, C).
// Input coordinates are Cartesian and may be unwrapped outside the primary cell.
// Entries with no distinct atom pair (empty species or single-atom self-pair) are -1.0.
std::vector<std::vector<double>> computeClosestSpeciesDistancesPeriodic(
	const std::vector<CPKVector3> & coords,
	const std::vector<int> & species,
	int n_species,
	const CPKMatrix3 & cell,
	const CPKMatrix3 & inv_cell ) {

	detail::validateInputs( coords, species, n_species );

	if (n_species == 0)
		return std::vector<std::vector<double>>();

	detail::PeriodicMetric metric( cell, inv_cell );

	std::vector<std::vector<detail::AtomPoint>> grouped( n_species );
	int n_atoms = (int)coords.size();

	for (int i = 0; i < n_atoms; i++) {
		detail::AtomPoint pt;
		metric.toWrappedFractional( coords[ i ], pt.x );
		pt.atom_id = i;
		grouped[ species[ i ] ].push_back( pt );
	}

	return detail::solveAllSpeciesPairs( grouped, n_species, metric );
}







#if 0


/**
 * @brief Finds indices of atoms with force errors exceeding a threshold, and sort
 * them in descending order.
 *
 * @param indices   Vector to be populated with the filtered and sorted atom indices.
 * @param threshold The minimum force error required for an atom to be included.
 */
int CPKSnapshot::GetHighErrorAtomIndices( std::vector<int> & indices, double threshold ) const {

	// This function is no longer used in the new Prokyon code structure.
	// Determining high-error environments has moved into the selector.

	int i;
	std::vector<double> atomic;

	indices.clear();

	CalcAtomForceDeviation( atomic );

	for (i=0;i<m_SYS.GetAtomCount();i++)
		if (atomic[ i ] > threshold)
			indices.push_back( i );

	// Sort the collected indices based on the error values in descending order
	std::sort( indices.begin(), indices.end(), [ &atomic ]( int a, int b ) {
		return atomic[ a ] > atomic[ b ];
	});

	return PK_SUCCESS;
}


#endif




