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
######    (c) Hossam Elgabarty, Omid Shayestehpour,                 ######
######        Robert Schade, Martin Brehm                           ######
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

#include <algorithm>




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




void CPKSystem::BuildAtomTypes() {

	int z, z2, ord;
	char buf[ 128 ], *p;

	m_saTypes.clear();
	m_iaTypeCount.clear();
	m_iaType.resize( m_iAtomCount );

	for (z=0;z<(int)m_saLabels.size();z++) {

		strcpy( buf, m_saLabels[ z ].c_str() );

		p = strchr( buf, '_' );
		if (p != NULL)
			*p = 0;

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

		ord = FindElementOrd( (const char*)buf );

		if (ord < 0)
			m_IN.pkiprintf_err( PK_COL_PINK, "\nWarning: Did not find ordinal number of element \"%s\".\n\n", (const char*)buf );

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

	for (z=0;z<m_iAtomCount;z++)
		bit_clear_inplace( m_iaAtomState[ z ], 0 );

	for (z=0;z<(int)idx_frozen.size();z++) {
		if ((idx_frozen[ z ] < 0) || (idx_frozen[ z ] >= m_iAtomCount)) {
			m_IN.pkiprintf_err( "\nCPKSystem::SetFrozenAtomList(): Error: Atom index %d out of range.\n\n",
				idx_frozen[ z ] );
			return PK_ERR_INVALID_PARAMETER;
		}
		bit_set_inplace( m_iaAtomState[ idx_frozen[ z ] ], 0 );
	}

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




CPKSnapshot::CPKSnapshot( CPKSystem & sys ) : m_IN( sys.m_IN ), m_SYS( sys ), m_iID( -1 ), m_fReferenceEnergy( 0.0 ),
		m_fPredictedEnergy( 0.0 ), m_bCellOrtho( true ), m_iHostStepNumber( -1 ), m_bPositionsSet( false ),
		m_bCellSet( false ), m_bRefEnergySet( false ), m_bRefForcesSet( false ), m_bRefStressTensorSet( false ),
		m_bSnapshotLoaded( false ), m_bSnapshotPredicted( false ), m_bSnapshotKeptForTraining( false ) {

	m_mCell.Unity();
	m_mCellInverse.Unity();
}




void CPKSnapshot::SetCellVectors( CPKVector3 a, CPKVector3 b, CPKVector3 c ) {

	if ((m_SYS.m_iPeriodic[ 0 ] == 0) || (m_SYS.m_iPeriodic[ 1 ] == 0) || (m_SYS.m_iPeriodic[ 2 ] == 0)) {
		m_IN.pkiprintf_err( "\nCPKSnapshot::SetCellVectors(): Error: System is not 3D periodic.\n\n" );
		PKABORT;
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

	m_mCellInverse = m_mCell;
	m_mCellInverse.Invert();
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




