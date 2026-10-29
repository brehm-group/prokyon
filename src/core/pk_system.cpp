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




void CPKSystem::BuildAtomTypes() {

	int z, z2;
	char buf[ 128 ], *p;

	m_saTypes.clear();
	m_iaTypeCount.clear();
	m_iaType.resize( m_iAtomCount );

	for (z=0;z<(int)m_saLabels.size();z++) {

		strcpy( buf, m_saLabels[ z ].c_str() );

		//if (element) {
			p = strchr( buf, '_' );
			if (p != NULL)
				*p = 0;
		//}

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

_found:;
	}

	m_iNSpecies = (int)m_saTypes.size();
}




void CPKSystem::PrintTypeInfo() const {

	int z;

	m_IN.pkiprintf( "System contains %d types:\n", (int)m_saTypes.size() );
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
		/*m_fReferenceEnergy_Original( 0.0 ),*/ m_fPredictedEnergy( 0.0 ), m_bCellOrtho( true ), m_bPositionsSet( false ),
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
		//if (z < 9)
		//	m_IN.pkiprintf( "@ %d: %12.5f - %12.5f = %12.5f\n",
		//		z+1, m_vaPredictedForces[ z/3 ][ z%3 ], m_vaReferenceForces[ z/3 ][ z%3 ], tf );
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




