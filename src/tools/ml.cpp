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
#include <iostream>


#ifdef PK_BUILD_OLD_PKTOOL



const char *GetRevisionInfo_ml( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_ml() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "ml.h"
#include "../core/pk_timing.h"
#include "../core/pk_tools.h"

#include "../xflare/descriptors/b1.h"
#include "../xflare/descriptors/b2.h"
#include "../xflare/descriptors/b2_simple.h"
#include "../xflare/descriptors/b2_norm.h"
#include "../xflare/descriptors/b3.h"
#include "../xflare/descriptors/two_body.h"
#include "../xflare/descriptors/three_body.h"
#include "../xflare/descriptors/three_body_wide.h"
#include "../xflare/descriptors/four_body.h"
#include "../xflare/kernels/normalized_dot_product.h"
#include "../xflare/kernels/norm_dot_icm.h"
#include "../xflare/kernels/squared_exponential.h"
#include "../xflare/sparse_gp.h"

#include <random>
#include <algorithm>
#include <assert.h>
#include <time.h>






bool CSnapshot::ReadXYZ( FILE *f, bool force, bool restart ) {

	PK_TIMER_START_1( XFLARE_ML_ReadXYZ );

	char buf[1024], *p, *q;
	int n, z, z2, nc;
	bool needlabels;


	if (f == NULL) {
		pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: File handle is NULL.\n\n" );
		PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
		return false;
	}

	fgets( buf, 1023, f );

	if (feof(f)) {
		PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
		return false;
	}

	n = atoi( buf );

	fgets( buf, 1023, f );

	if (!force || restart)
		m_sComment = (const char*)buf;

	if (!restart && (m_pSystem->m_iNOA == 0)) {
		m_pSystem->m_iNOA = n;
		m_pSystem->m_saLabels.resize( n );
		needlabels = true;
	} else {
		if (m_pSystem->m_iNOA != n) {
			pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected atom count %d != %d.\n\n", n, m_pSystem->m_iNOA );
			PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
			return false;
		}
		needlabels = false;
	}

	m_vaPositions.resize( n );
	m_vaDFTForces.resize( n );

	if (restart)
		m_iaEnvsAdded.resize( n );

	nc = 0;

	for (z=0;z<n;z++) {
		fgets( buf, 1023, f );
		if (feof( f )) {
			pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected end of file at coordinate line %d/%d.\n\n", z+1, n );
			PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
			return false;
		}
		p = buf;
		for (z2=0;z2<8;z2++) {
			while ((*p == ' ') || (*p == '\t'))
				p++;
			q = p;
			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
				q++;
			if ((*q == 0) || (q == p)) {
				if (z != 0) {
					if (nc != z2) {
						pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected number of columns (%d != %d) in line %d.\n\n", z2, nc, z+1 );
						PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
						return false;
					}
				} else {
					nc = z2;
					// A restart file has to carry the 8th column, which holds the m_iaEnvsAdded bitmask.
					if (restart) {
						if (nc != 8) {
							pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: A restart file needs 8 columns, but %d were found.\n\n", nc );
							PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
							return false;
						}
					} else if ((nc != 4) && (nc != 7)) {
						pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected number of columns %d.\n\n", nc );
						PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
						return false;
					}
				}
				break;
			}
			*q = 0;
			switch(z2) {
				case 0:
					if (needlabels)
						m_pSystem->m_saLabels[z] = (const char*)p;
					else if (strcmp( p, m_pSystem->m_saLabels[z].c_str() ) != 0) {
						pkprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected label at position %d/%d: \"%s\" != \"%s\".\n\n",
							z+1, n, p, m_pSystem->m_saLabels[z].c_str() );
						PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
						return false;
					}
					break;
				case 1:
					if (force)
						m_vaDFTForces[z][0] = atof( p );
					else
						m_vaPositions[z][0] = atof( p );
					break;
				case 2:
					if (force)
						m_vaDFTForces[z][1] = atof( p );
					else
						m_vaPositions[z][1] = atof( p );
					break;
				case 3:
					if (force)
						m_vaDFTForces[z][2] = atof( p );
					else
						m_vaPositions[z][2] = atof( p );
					break;
				case 4:
					m_vaDFTForces[z][0] = atof( p );
					break;
				case 5:
					m_vaDFTForces[z][1] = atof( p );
					break;
				case 6:
					m_vaDFTForces[z][2] = atof( p );
					break;
				case 7:
					if (restart)
						m_iaEnvsAdded[z] = atoi( p );
					break;
			}
			p = q+1;
		}
	}

	PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );

	return true;
}



void CSnapshot::CalcForceDeviation( double & mae, double & rmse, double & max ) {

	int z;
	double tf;

	mae = 0;
	rmse = 0;
	max = 0;

	for (z=0;z<m_pSystem->m_iNOA*3;z++) {
		tf = m_vaMLForces[ z/3 ][ z%3 ] - m_vaDFTForces[ z/3 ][ z%3 ];
		//if (z < 9)
		//	pkprintf( "@ %d: %12.5f - %12.5f = %12.5f\n",
		//		z+1, m_vaMLForces[ z/3 ][ z%3 ], m_vaDFTForces[ z/3 ][ z%3 ], tf );
		mae += fabs( tf );
		rmse += tf * tf;
		if (fabs( tf ) > max)
			max = fabs( tf );
	}

	mae /= (double)(m_pSystem->m_iNOA*3);
	rmse = sqrt( rmse / (double)(m_pSystem->m_iNOA*3) );
}



void CSnapshot::CalcAtomForceDeviation( std::vector<double> & atomic ) {

	int i, k;
	double tf;

	// Vector to store per-atom error values
	atomic.resize(m_pSystem->m_iNOA);

	// Loop over each atom
	for (i=0;i<m_pSystem->m_iNOA;i++) {

		double sq_error_sum = 0;

		// Loop over components x, y, z
		for (k=0;k<3;k++) {
			tf = m_vaMLForces[ i ][ k ] - m_vaDFTForces[ i ][ k ];
			sq_error_sum += tf * tf;
		}

		// Calculate RMSE over the 3 force components
		atomic[ i ] = sqrt( sq_error_sum / 3.0 );
	}
}



/**
 * @brief Finds indices of atoms with force errors exceeding a threshold, and sort
 * them in descending order.
 *
 * @param indices   Vector to be populated with the filtered and sorted atom indices.
 * @param threshold The minimum force error required for an atom to be included.
 */
void CSnapshot::GetHighErrorAtomIndices( std::vector<int> & indices, double threshold ) {

	int i;
	std::vector<double> atomic;

	indices.clear();

	CalcAtomForceDeviation( atomic );

	for (i=0;i<m_pSystem->m_iNOA;i++) {
		if (atomic[ i ] > threshold) {
			indices.push_back( i );
		}
	}

	// Sort the collected indices based on the error values in descending order
	std::sort( indices.begin(), indices.end(), [&atomic](int a, int b) {
		return atomic[a] > atomic[b];
	});
}



void CSnapshot::WritePDB( const char *s ) {

	// Based on the file format description found on
	// ftp://ftp.wwpdb.org/pub/pdb/doc/format_descriptions/Format_v33_A4.pdf

	int z;
	time_t now;
	struct tm *tm_now;
	const char *month;
	char elStr[5];
	FILE *f;


	//f = fopen( s, "a+b" );
	f = OpenFileWrite( s );

	if (f == NULL) {
		pkprintf_err( "\nCSnapshot::WritePDB(): Error: Could not open \"%s\" for writing.\n\n", s );
		PKABORT;
	}

	now = time(NULL);
	tm_now = localtime(&now);

	switch(tm_now->tm_mon) {
		case  0: month = "JAN"; break;
		case  1: month = "FEB"; break;
		case  2: month = "MAR"; break;
		case  3: month = "APR"; break;
		case  4: month = "MAY"; break;
		case  5: month = "JUN"; break;
		case  6: month = "JUL"; break;
		case  7: month = "AUG"; break;
		case  8: month = "SEP"; break;
		case  9: month = "OCT"; break;
		case 10: month = "NOV"; break;
		case 11: month = "DEC"; break;
		default: month = "???";
	}

	fprintf(
		f,
		"HEADER    %-40s%02d-%3s-%02d   1ORC\n",
		"Prokyon ML Trajectory Frame",
		tm_now->tm_mday,
		month,
		(tm_now->tm_year+1900)%100
	);

	fprintf( f, "TITLE     (no comment)\n" );

	fprintf( f, "COMPND    UNNAMED\n" );

	fprintf( f, "AUTHOR    GENERATED BY Prokyon\n" );

	for (z=0;z<m_pSystem->m_iNOA;z++) {

		sprintf( elStr, "%2s", m_pSystem->m_saLabels[z].c_str() );

		double tf;

		if (m_faLoc.size() != 0)
			tf = m_faLoc[z] * 50.0; // To fill the "%6.2f" format...
		else
			tf = 0;

		fprintf(
			f,
			"HETATM%5d %3s  LIG  %4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s  \n",
			z+1,
			m_pSystem->m_saLabels[z].c_str(),
			1,
			m_vaPositions[z][0],
			m_vaPositions[z][1],
			m_vaPositions[z][2],
			0.0,
			tf,
			elStr
		);
	}

	fprintf( f, "END\n" );

	fclose( f );
}




void CSnapshot::FreeData() {

	if (m_pStructure != NULL) {
		delete (CXF_Structure*)m_pStructure;
		m_pStructure = NULL;
	}
}



CSnapshot::~CSnapshot() {

	FreeData();
}



bool SkipXYZ( FILE *f ) {

	char buf[1024];
	int n, z;

	
	if (f == NULL) {
		pkprintf_err( "\nCSnapshot::SkipXYZ(): Error: File handle is NULL.\n\n" );
		return false;
	}

	fgets( buf, 1023, f );

	if (feof(f))
		return false;

	n = atoi( buf );

	fgets( buf, 1023, f );

	for (z=0;z<n;z++) {
		fgets( buf, 1023, f );
		if (feof( f )) {
			pkprintf_err( "\nCSnapshot::SkipXYZ(): Error: Unexpected end of file at coordinate line %d/%d.\n\n", z+1, n );
			return false;
		}
	}

	return true;
}



void CSystem::BuildTypes( bool element ) {

	int z, z2;
	char buf[128], *p;

	m_saTypes.clear();
	m_iaTypeCount.clear();
	m_iaType.resize( m_iNOA );

	for (z=0;z<(int)m_saLabels.size();z++) {

		strcpy( buf, m_saLabels[z].c_str() );

		if (element) {
			p = strchr( buf, '_' );
			if (p != NULL)
				*p = 0;
		}

		for (z2=0;z2<(int)m_saTypes.size();z2++) {
			if (strcmp( buf, m_saTypes[z2].c_str() ) == 0) {
				m_iaType[z] = z2;
				m_iaTypeCount[z2]++;
				goto _found;
			}
		}

		m_iaType[z] = (int)m_saTypes.size();
		m_saTypes.push_back( (const char*)buf );
		m_iaTypeCount.push_back( 1 );

_found:;
	}

	m_iNSpecies = (int)m_saTypes.size();
}



void CSystem::PrintTypeInfo() const {

	int z;

	pkprintf( "System contains %d types:\n", (int)m_saTypes.size() );
	for (z=0;z<(int)m_saTypes.size();z++)
		pkprintf( "    Type %2d:  %-8s  (%5d atoms)\n", z+1, m_saTypes[z].c_str(), m_iaTypeCount[z] );
	pkprintf( "\n" );
}



void CSystem::ReadTrajectory( const char *pos, const char *frc, const bool energies, const int start, const int steps, const int stride ) {

	PK_TIMER_START_1( XFLARE_ML_ReadTrajectory );

	UNUSED(start);

	FILE *fp=NULL, *ff=NULL;
	char buf[256], *p, *q;
	CSnapshot *snap;
	std::string comment;
	int n, z, z2;
	double tf, tf2;


	pkprintf( PK_COL_WHITE, "\n>>> Reading Trajectory >>>\n\n" );

	pkprintf( "ReadTrajectory(): Reading trajectory file \"%s\"...\n", pos );

	fp = fopen( pos, "rb" );

	if (fp == NULL) {
		pkprintf_err( "ReadTrajectory(): Error: Could not open position trajectory \"%s\" for reading.\n\n", pos );
		PK_TIMER_STOP_1( XFLARE_ML_ReadTrajectory );
		return;
	}

	if (frc != NULL) {

		ff = fopen( frc, "rb" );

		if (ff == NULL) {
			pkprintf_err( "ReadTrajectory(): Error: Could not open force trajectory \"%s\" for reading.\n\n", frc );
			PK_TIMER_STOP_1( XFLARE_ML_ReadTrajectory );
			return;
		}
	}

	n = 0;

	while (!feof(fp)) {
	
		snap = new CSnapshot( m_IN, this );

		if (!snap->ReadXYZ( fp )) {
			delete snap;
			break;
		}

		if (frc != NULL) {
			if (!snap->ReadXYZ( ff, true )) {
				pkprintf_err( "ReadTrajectory(): Error: Could not read from force trajectory.\n\n" );
				PK_TIMER_STOP_1( XFLARE_ML_ReadTrajectory );
				return;
			}
		}

		for (z=0;z<(int)snap->m_vaDFTForces.size();z++)
			snap->m_vaDFTForces[z] *= m_fForceUnit;

		if (energies) {
			strcpy( buf, snap->m_sComment.c_str() );
			p = strstr( buf, "E =" );
			if (p != NULL) {
				p += 3;
				while ((*p == ' ') || (*p == '\t'))
					p++;
				q = p;
				while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
					q++;
				*q = 0;
				if (IsValidFloat( p )) {
					snap->m_fDFTEnergy_Original = atof( p );
					if (m_fDFTEnergyOffset == 0) {
						m_fDFTEnergyOffset = snap->m_fDFTEnergy_Original * ENER_HARTREE2KJMOL + 70.0*m_iNOA;
						//pkprintf( "@ Set DFT energy offset to %f\n", m_fDFTEnergyOffset );
						snap->m_fDFTEnergy = -70.0*m_iNOA;
					} else
						snap->m_fDFTEnergy = (snap->m_fDFTEnergy_Original * ENER_HARTREE2KJMOL) - m_fDFTEnergyOffset;
					snap->m_bHaveEnergy = true;
				} else
					pkprintf_err( PK_COL_PINK, "\nWarning: Energy \"%s\" is not a valid float.\n\n", p );
			} else
				pkprintf_err( PK_COL_PINK, "\nWarning: Energy not found in comment line.\n\n" );
		}

		m_oaSnapshots.push_back( snap );

		n++;

		if (stride > 1) {
			for (z=0;z<stride-1;z++) {
				if (!SkipXYZ( fp )) {
					// Only report error if it's NOT end-of-file
					if (!feof(fp)) {
						pkprintf_err( "ReadTrajectory(): Error: Could not skip in position trajectory.\n\n" );
						PK_TIMER_STOP_1( XFLARE_ML_ReadTrajectory );
						return;
					}
					// If it's just EOF, break silently
					break;
				}
				if (frc != NULL) {
					if (!SkipXYZ( ff )) {
						// Only report error if it's NOT end-of-file
						if (!feof(fp)) {
							pkprintf_err( "ReadTrajectory(): Error: Could not skip in force trajectory.\n\n" );
							PK_TIMER_STOP_1( XFLARE_ML_ReadTrajectory );
							return;
						}
						// If it's just EOF, break silently
						break;
					}
				}
				n++;
			}
		}

		if ((steps > 0) && (n >= steps))
			break;
	}

	fclose( fp );
	if (frc != NULL)
		fclose( ff );

	pkprintf( "ReadTrajectory(): Done. Read %lu snapshots.\n", (unsigned long)m_oaSnapshots.size() );

	tf = 0;
	tf2 = 0;
	for (z=0;z<(int)m_oaSnapshots.size();z++) {
		for (z2=0;z2<m_iNOA;z2++) {
			if (m_oaSnapshots[z]->m_vaDFTForces[z2].GetLength() > tf)
				tf = m_oaSnapshots[z]->m_vaDFTForces[z2].GetLength();
			tf2 += m_oaSnapshots[z]->m_vaDFTForces[z2].GetLengthSqr();
		}
	}

	pkprintf( "\nRMS force is %.5f kJ mol^-1 Angstrom^-1, maximum is %.5f\n",
		sqrt( tf2 / ((double)m_oaSnapshots.size()*m_iNOA) ),
		tf
	);

	pkprintf( "\nBuilding types...\n" );

	BuildTypes( true );

	PrintTypeInfo();

	pkprintf( PK_COL_WHITE, "<<< Reading Trajectory Done <<<\n\n" );

	PK_TIMER_STOP_1( XFLARE_ML_ReadTrajectory );
}



void CSystem::ShuffleFrames( unsigned long seed ) {

	if (seed != 0) {
		std::mt19937 generator( seed );
		std::shuffle( m_oaSnapshots.begin(), m_oaSnapshots.end(), generator );
	} else {
		std::mt19937 generator( 123 );
		std::shuffle( m_oaSnapshots.begin(), m_oaSnapshots.end(), generator );
	}
}



int CSnapshot::GetDescriptorCount( int kernel ) {

	return ((CXF_Structure*)m_pStructure)->m_descriptors[ kernel ].m_n_descriptors;
}



void CSystem::SetCell_Cubic( double f ) {

	m_bPeriodic = true;

	m_mCell( 0, 0 ) = f;
	m_mCell( 0, 1 ) = 0.0;
	m_mCell( 0, 2 ) = 0.0;

	m_mCell( 1, 0 ) = 0.0;
	m_mCell( 1, 1 ) = f;
	m_mCell( 1, 2 ) = 0.0;

	m_mCell( 2, 0 ) = 0.0;
	m_mCell( 2, 1 ) = 0.0;
	m_mCell( 2, 2 ) = f;

	m_mCellInverse = m_mCell;
	m_mCellInverse.Invert();
}



CSystem::~CSystem() {

	for (int i=0;i<(int)m_oaSnapshots.size();i++)
		delete m_oaSnapshots[ i ];
}






CPKVector3 CSystem::WrapVector( CPKVector3 v ) const {

	if (m_bPeriodic) {

		int n;
		CPKVector3 coord = m_mCellInverse * v;

		n = PeriodicImage1D( coord[ 0 ], -0.5, 0.5 );
		if (n != 0)
			coord[ 0 ] -= n;

		n = PeriodicImage1D( coord[ 1 ], -0.5, 0.5 );
		if (n != 0)
			coord[ 1 ] -= n;

		n = PeriodicImage1D( coord[ 2 ], -0.5, 0.5 );
		if (n != 0)
			coord[ 2 ] -= n;

		return m_mCell * coord;

	} else
		return v;
}



bool CMLModel::BuildCutoffMatrix(
		int mode, const std::vector<double> & values, CPKLAMatrixD & cutoffs, std::string & err
	) const {

	char buf[ 256 ];

	const int n_types = m_pSystem->m_iNSpecies;
	const int n_given = (int)values.size();

	int n_needed; // how many values this mode expects
	const char *mode_name;

	switch( mode ) {
		case XFLARE_CUTOFF_MODE_UNIFORM:
			n_needed = 1;
			mode_name = "uniform";
			break;
		case XFLARE_CUTOFF_MODE_PER_PAIR:
			n_needed = n_types * ( n_types + 1 ) / 2;
			mode_name = "per-pair";
			break;
		case XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE:
			n_needed = n_types;
			mode_name = "per-central-type";
			break;
		case XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE:
			n_needed = n_types;
			mode_name = "per-neighbor-type";
			break;
		default:
			snprintf( buf, sizeof(buf), "Unknown cutoff mode %d.", mode );
			err = buf;
			return false;
	}

	if (n_given != n_needed) {
		snprintf( buf, sizeof(buf), "Cutoff mode \"%s\" needs %d value(s) for %d species, but %d were given.",
			mode_name, n_needed, n_types, n_given );
		err = buf;
		return false;
	}

	for (int z = 0; z < n_given; z++) {
		if (!std::isfinite( values[ z ] ) || (values[ z ] <= 0)) {
			snprintf( buf, sizeof(buf), "Cutoff value %d is %f; every cutoff must be finite and positive.",
				z + 1, values[ z ] );
			err = buf;
			return false;
		}
	}

	cutoffs = CPKLAMatrixD::Zero( m_IN, n_types, n_types );

	switch( mode ) {

		case XFLARE_CUTOFF_MODE_UNIFORM:
			cutoffs = CPKLAMatrixD::Constant( m_IN, n_types, n_types, values[ 0 ] );
			break;

		// Row-major upper triangle including the diagonal:
		// ( 0,0 ), ( 0,1 ), ... ( 0,n-1 ), ( 1,1 ), ... ( n-1,n-1 ).
		case XFLARE_CUTOFF_MODE_PER_PAIR: {
			int counter = 0;
			for (int a = 0; a < n_types; a++) {
				for (int b = a; b < n_types; b++) {
					cutoffs( a, b ) = values[ counter ];
					cutoffs( b, a ) = values[ counter ];
					counter++;
				}
			}
			break;
		}

		// Depends on the central species only, i.e. every column is identical.
		case XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE:
			for (int a = 0; a < n_types; a++)
				for (int b = 0; b < n_types; b++)
					cutoffs( a, b ) = values[ a ];
			break;

		// Depends on the neighbor species only, i.e. every row is identical.
		case XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE:
			for (int a = 0; a < n_types; a++)
				for (int b = 0; b < n_types; b++)
					cutoffs( a, b ) = values[ b ];
			break;
	}

	return true;
}



void CMLModel::PrintCutoffMatrix( const CPKLAMatrixD & cutoffs ) const {

	const int n_types = m_pSystem->m_iNSpecies;

	pkprintf( "Cutoff matrix (rows: central atom type, columns: neighbor atom type), in Angstrom:\n" );

	pkprintf( "        %-4s", "" );
	for (int b = 0; b < n_types; b++)
		pkprintf( "%8s", m_pSystem->m_saTypes[ b ].c_str() );
	pkprintf( "\n" );

	for (int a = 0; a < n_types; a++) {
		pkprintf( "        %-4s", m_pSystem->m_saTypes[ a ].c_str() );
		for (int b = 0; b < n_types; b++)
			pkprintf( "%8.3f", cutoffs( a, b ) );
		pkprintf( "\n" );
	}

	pkprintf( "\n\n" );
}



void CMLModel::AddDescriptor_B1( double cutoff, int n_rad ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( 0 ); // l_max, this zero is *required*

	m_oaDescriptors.push_back( new CXF_B1(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );
}



void CMLModel::AddDescriptor_B1( const CPKLAMatrixD & cutoffs, int n_rad ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	// The neighbor list has to reach the largest pair cutoff, and radial_hyps[1]
	// is only the fallback endpoint of the radial basis (each pair overrides it
	// with its own cutoff), so the maximum is the honest value for both.
	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( 0 ); // l_max, this zero is *required*

	m_oaDescriptors.push_back( new CXF_B1(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );
}



void CMLModel::AddDescriptor_B2( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B2(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );
}



void CMLModel::AddDescriptor_B2( const CPKLAMatrixD & cutoffs, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B2(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );
}



void CMLModel::AddDescriptor_B2_Simple( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B2_Simple(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );
}



void CMLModel::AddDescriptor_B2_Simple( const CPKLAMatrixD & cutoffs, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B2_Simple(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );
}



void CMLModel::AddDescriptor_B2_Norm( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B2_Norm(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );
}



void CMLModel::AddDescriptor_B2_Norm( const CPKLAMatrixD & cutoffs, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B2_Norm(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );
}



void CMLModel::AddDescriptor_B3( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B3(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );
}



void CMLModel::AddDescriptor_B3( const CPKLAMatrixD & cutoffs, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B3(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );
}



void CMLModel::AddDescriptor_TwoBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_oaDescriptors.push_back( new CXF_TwoBody(
		m_IN,
		cutoff,
		m_pSystem->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );
}



void CMLModel::AddDescriptor_ThreeBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_oaDescriptors.push_back( new CXF_ThreeBody(
		m_IN,
		cutoff,
		m_pSystem->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );
}



void CMLModel::AddDescriptor_ThreeBody_Wide( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_oaDescriptors.push_back( new CXF_ThreeBodyWide(
		m_IN,
		cutoff,
		m_pSystem->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );
}



void CMLModel::AddDescriptor_FourBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_oaDescriptors.push_back( new CXF_FourBody(
		m_IN,
		cutoff,
		m_pSystem->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );
}



void CMLModel::AddDescriptor_B2_Custom( double cutoff, int n_rad, int l_max, std::string custom_cut, std::vector<double> custom_cut_hyps, std::string custom_rad, std::vector<double> custom_rad_hyps ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	if (custom_cut.length() != 0) {
		cutoff_hyps = custom_cut_hyps;
	} else {
		custom_cut = "quadratic";
	}

	if (custom_rad.length() != 0) {
		if (custom_rad_hyps.size() != 0)
			radial_hyps = custom_rad_hyps;
		else {
			radial_hyps.push_back( 0 );
			radial_hyps.push_back( cutoff );
		}
	} else {
		custom_rad = "chebyshev";
		radial_hyps.push_back( 0 );
		radial_hyps.push_back( cutoff );
	}

	descriptor_settings.push_back( m_pSystem->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_oaDescriptors.push_back( new CXF_B2(
		m_IN,
		custom_rad, // Radial basis set
		custom_cut, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );
}



void CMLModel::Initialize() {

	int z;

	if (m_oaDescriptors.size() != m_oaKernelList.size()) {
		pkprintf_err( "\nCMLModel::Initialize(): Error: Number of descriptors (" PK_PF_ST ") does not match number of kernels (" PK_PF_ST ").\n\n",
			m_oaDescriptors.size(), m_oaKernelList.size() );
		PKABORT;
	}

	for (z=0;z<(int)m_oaKernelList.size();z++) {
		switch( m_oaKernelList[z].first ) {
			case XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT:
				m_oaKernels.push_back( new CXF_NormalizedDotProduct( m_IN, m_oaKernelList[z].second[0], m_oaKernelList[z].second[1] ) );
				break;

			case XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM: {

				const int n_types = m_pSystem->m_iNSpecies;
				const int n_off   = n_types * ( n_types - 1 ) / 2;
				const int n_given = (int)m_oaKernelList[z].second.size() - 2;

				if ((n_given != 0) && (n_given != n_off)) {
					pkprintf_err( "\nCMLModel::Initialize(): Error: The ICM kernel needs %d off-diagonal coefficient(s) for %d species, but %d were given.\n\n",
						n_off, n_types, n_given );
					PKABORT;
				}

				// Symmetric, unit diagonal; the identity when no coefficients were supplied.
				CPKLAMatrixD icm_coeffs = CPKLAMatrixD::Identity( m_IN, n_types, n_types );

				int counter = 0;
				for (int a = 0; a < n_types; a++) {
					for (int b = a + 1; b < n_types; b++) {
						if (n_given != 0) {
							icm_coeffs( a, b ) = m_oaKernelList[z].second[ 2 + counter ];
							icm_coeffs( b, a ) = m_oaKernelList[z].second[ 2 + counter ];
						}
						counter++;
					}
				}

				m_oaKernels.push_back( new CXF_NormalizedDotProduct_ICM( m_IN, m_oaKernelList[z].second[0], m_oaKernelList[z].second[1], icm_coeffs ) );
				break;
			}

			case XFLARE_KERNEL_SQUARED_EXPONENTIAL:
				m_oaKernels.push_back( new CXF_SquaredExponential( m_IN, m_oaKernelList[z].second[0], m_oaKernelList[z].second[1] ) );
				break;

			default:
				pkprintf_err( "\nCMLModel::Initialize(): Error: Unknown kernel type: %d.\n\n",
					m_oaKernelList[z].first );
				PKABORT;
		}
	}

	m_pSGPModel = new CXF_SparseGP(
		m_IN,
		m_oaKernels,
		//m_fNoiseEnergy * m_fUnitFactor,
		//m_fNoiseForce * m_fUnitFactor,
		//m_fNoiseStress * m_fUnitFactor
		m_fNoiseEnergy,
		m_fNoiseForce,
		m_fNoiseStress
	);

	m_pSGPModel->m_CUR_seq_scores = m_bCURSeqScores;
	m_pSGPModel->m_CUR_method = m_iCURMethod;
	m_pSGPModel->m_CUR_buffer_threshold.assign( m_pSGPModel->m_n_kernels, m_iCURBuffer );
	m_pSGPModel->m_avg_env_per_type = m_iAvgEnvPerType;
	m_pSGPModel->m_min_env_per_type = m_iMinEnvPerType;
	m_pSGPModel->m_counts_per_type = m_pSystem->m_iaTypeCount;

	//m_pSGPModel->m_fEnergyUnitFactor = /* 0.5 * */ m_fUnitFactor * 100.0; // Work with eV internally

	m_bArchiveStarted = false; // structures.xyz is started on the first write
	m_bRestartStarted = false; // prokyon.restart is started on the first write
}



CMLModel::~CMLModel() {

	int i;

	for (i=0;i<(int)m_oaKernels.size();i++)
		delete m_oaKernels[ i ];

	if (m_pSGPModel != NULL)
		delete m_pSGPModel;

	// Snapshots are deleted in the CSystem destructor!
	//for (i=0;i<(int)m_oaTrainingStructures.size();i++)
	//	delete m_oaTrainingStructures[i];

	for (i=0;i<(int)m_oaDescriptors.size();i++)
		delete m_oaDescriptors[ i ];
}


void CMLModel::WriteStructureToRestart( const CSnapshot *snap, const bool new_restart ) {

	// #ifdef PK_OPT_RS
	// 	return;
	// #endif

	PK_TIMER_START_1( XFLARE_ML_WriteRestartData );

	FILE *a;
	int z;

	// On the first write of a _fresh_ run, back up any existing prokyon.restart and
	// start a clean one. So this does not append to a file from a previous run.
	// A restart pre-sets the flag, so a continued run keeps appending to the existing file
	if (new_restart || !m_bRestartStarted) {

		// This function opens a new file (including error checking if not permitted),
		// and renames existing files to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.

		a = OpenFileWrite( "prokyon.restart" );

	/*	if ((a = fopen( "prokyon.restart", "rb" )) != NULL) {
			FILE *backup = fopen( "prokyon-bkup-1.restart", "wb" );
			char ch;
			while ((ch = fgetc(a)) != EOF)
				fputc( ch, backup );
			fclose( a );
			fclose( backup );
		}
		a = fopen( "prokyon.restart", "wb" );
		if (a == NULL) {
			pkprintf_err( "Unable to create restart file!\n" );
			PKABORT;
		}*/

	} else {

		a = fopen( "prokyon.restart", "a+b" );
		if (a == NULL) {
			m_IN.pkiprintf_err( "Unable to write to restart file!\n" );
			PKABORT;
		}
	}

	m_bRestartStarted = true;



	fprintf( a, "%d\n", m_pSystem->m_iNOA );
	fprintf( a, "Lattice=\"%f %f %f %f %f %f %f %f %f\"",
			 m_pSystem->m_mCell[0], m_pSystem->m_mCell[1], m_pSystem->m_mCell[2],
			 m_pSystem->m_mCell[3], m_pSystem->m_mCell[4], m_pSystem->m_mCell[5],
			 m_pSystem->m_mCell[6], m_pSystem->m_mCell[7], m_pSystem->m_mCell[8]
	);
	if (m_pSystem->m_bPeriodic)
		fprintf( a, " pbc=\"T T T\"" );
	else
		fprintf( a, " pbc=\"F F F\"" );
	fprintf( a, " Properties=species:S:1:pos:R:3:forces:R:3:pk_type:I:1" );
	if (snap->m_iID != -1)
		fprintf( a, " frame_index=%d", snap->m_iID+1 );
	if (snap->m_bHaveEnergy)
		fprintf( a, " energy=%.12f", snap->m_fDFTEnergy_Original );
	fprintf( a, "\n" );

	for (z=0;z<m_pSystem->m_iNOA;z++)
		fprintf( a, "%2s  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %d\n",
				 m_pSystem->m_saLabels[ z ].c_str(),
				 snap->m_vaPositions[ z ][ 0 ], snap->m_vaPositions[ z ][ 1 ], snap->m_vaPositions[ z ][ 2 ],
				 snap->m_vaDFTForces[ z ][ 0 ], snap->m_vaDFTForces[ z ][ 1 ], snap->m_vaDFTForces[ z ][ 2 ],
				 snap->m_iaEnvsAdded[ z ]
		);

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_WriteRestartData );
}



/**
 * @brief Append one reference frame to the `structures.xyz` archive.
 *
 * Unlike `prokyon.restart` (which is kept consistent with the active model and
 * loses frames pruned by CUR), this archive keeps every training structure ever
 * added, for future use. It is plain XYZ with no `m_iaEnvsAdded` bitmask column.
 * Called at add-time, before any later pruning can drop the frame.
 */
void CMLModel::WriteStructureToArchive( const CSnapshot *snap ) {

	PK_TIMER_START_1( XFLARE_ML_WriteRestartData );

	FILE *a;
	int z;

	// On the first write of a _fresh_ run, back up any existing structures.xyz and
	// start a clean one. So this does not append to a file from a previous run.
	// A restart pre-sets the flag, so a continued run keeps appending to the existing file
	if (!m_bArchiveStarted) {

		// This function opens a new file (including error checking if not permitted),
		// and renames existing files to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.

		a = OpenFileWrite( "structures.xyz" );

	/*	if ((a = fopen( "structures.xyz", "rb" )) != NULL) {
			FILE *backup = fopen( "structures-bkup-1.xyz", "wb" );
			char ch;
			while ((ch = fgetc(a)) != EOF)
				fputc( ch, backup );
			fclose( a );
			fclose( backup );
		}
		a = fopen( "structures.xyz", "wb" );
		if (a == NULL) {
			pkprintf_err( "Unable to create structures archive file!\n" );
			PKABORT;
		}*/

		m_bArchiveStarted = true;

	} else {

		a = fopen( "structures.xyz", "a+b" );
		if (a == NULL) {
			pkprintf_err( "Unable to write to structures archive file!\n" );
			PKABORT;
		}
	}

	fprintf( a, "%d\n", m_pSystem->m_iNOA );
	fprintf( a, "Lattice=\"%f %f %f %f %f %f %f %f %f\"",
			 m_pSystem->m_mCell[0], m_pSystem->m_mCell[1], m_pSystem->m_mCell[2],
			 m_pSystem->m_mCell[3], m_pSystem->m_mCell[4], m_pSystem->m_mCell[5],
			 m_pSystem->m_mCell[6], m_pSystem->m_mCell[7], m_pSystem->m_mCell[8]
	);
	if (m_pSystem->m_bPeriodic)
		fprintf( a, " pbc=\"T T T\"" );
	else
		fprintf( a, " pbc=\"F F F\"" );
	fprintf( a, " Properties=species:S:1:pos:R:3:forces:R:3" );
	if (snap->m_iID != -1)
		fprintf( a, " frame_index=%d", snap->m_iID+1 );
	if (snap->m_bHaveEnergy)
		fprintf( a, " energy=%.12f", snap->m_fDFTEnergy_Original );
	fprintf( a, "\n" );

	for (z=0;z<m_pSystem->m_iNOA;z++)
		fprintf( a, "%2s  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f\n",
				 m_pSystem->m_saLabels[ z ].c_str(),
				 snap->m_vaPositions[ z ][ 0 ], snap->m_vaPositions[ z ][ 1 ], snap->m_vaPositions[ z ][ 2 ],
				 snap->m_vaDFTForces[ z ][ 0 ], snap->m_vaDFTForces[ z ][ 1 ], snap->m_vaDFTForces[ z ][ 2 ]
		);

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_WriteRestartData );
}



void CMLModel::WriteNewRestart() {

	//std::cout << "Writing new restart!" << std::endl;
	for (std::size_t istr = 0; istr < m_oaTrainingStructures.size(); istr++) {
		if (istr == 0)
			WriteStructureToRestart( m_oaTrainingStructures[ istr ], true );
		else
			WriteStructureToRestart( m_oaTrainingStructures[ istr ], false );
	}

	m_pSGPModel->m_new_restart = false;
}



void CMLModel::ExportClusters( const CSnapshot *snap, const char *s, const bool new_restart ) {

	PK_TIMER_START_1( XFLARE_ML_ExportClusters );

	FILE *a;
	int z, z0, ti, ti2;
	const CXF_Structure *str;


	// Export clusters to Pseudo-XYZ file

	str = (CXF_Structure*)snap->m_pStructure;

	assert( str != NULL );

	if (new_restart) {

		// This function opens a new file (including error checking if not permitted),
		// and renames existing files to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.

		a = OpenFileWrite( s );

/*		if ((a = fopen( s, "rb" )) != NULL) {
			FILE *backup = fopen( "clusters-bkup-1.restart", "wb" );
			char ch;
			while ((ch = fgetc(a)) != EOF)
				fputc( ch, backup );
			fclose( a );
			fclose( backup );
		}
		a = fopen( s, "wb" );
		if (a == NULL) {
			pkprintf_err( "Unable to create restart file!\n" );
			fclose( a );
			PKABORT;
		}*/

	} else {

		a = fopen( s, "a+b" );
		if (a == NULL) {
			pkprintf_err( "Unable to write to restart file!\n" );
			fclose( a );
			PKABORT;
		}
	}

	for (z0=0;z0<(int)str->m_iaaaClusters.size();z0++) {

		ti = 0;
		for (z=0;z<(int)str->m_iaaaClusters[ z0 ].size();z++)
			if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] > 1)
				ti++;

		ti2 = 0;
		for (z=0;z<(int)str->m_iaaaClusters[ z0 ].size();z++) {

			if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] < 2)
				continue;

			fprintf( a, "%d\n", (int)str->m_iaaaClusters[ z0 ][ z ].size() );

			fprintf( a, "# Frame %d, Kernel %d / " PK_PF_ST ", Cluster %d / %d, Central atom %s, ID %d, Forces in CP2k units\n",
				snap->m_iID+1,
				z0+1, str->m_iaaaClusters.size(),
				ti2+1, ti,
				m_pSystem->m_saLabels[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ].c_str(),
				str->m_iaaaClusters[ z0 ][ z ][ 0 ]+1
			);

			for (int z2=0;z2<(int)str->m_iaaaClusters[ z0 ][ z ].size();z2++) {
				const CPKVector3 tv = m_pSystem->WrapVector(
					snap->m_vaPositions[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ] -
					snap->m_vaPositions[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] );
				fprintf( a, "%2s  %13.9f  %13.9f  %13.9f  %12.9f  %12.9f  %12.9f\n",
					m_pSystem->m_saLabels[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ].c_str(),
					tv[ 0 ], tv[ 1 ], tv[ 2 ],
					snap->m_vaDFTForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 0 ] / m_pSystem->m_fForceUnit,
					snap->m_vaDFTForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 1 ] / m_pSystem->m_fForceUnit,
					snap->m_vaDFTForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 2 ] / m_pSystem->m_fForceUnit
				);
			}

			ti2++;
		}
	}

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_ExportClusters );
}



void CMLModel::AddTrainingStructure( CSnapshot *snap, const int nenvs, const std::vector<double> & threshold, const int n_high_err, const double err_threshold ) {

	PK_TIMER_START_1( XFLARE_ML_AddTrainingStructure );

	CXF_Structure *str;
	int z;


	if (snap->m_pStructure == NULL) {

		if (m_pSystem->m_bPeriodic)
			str = new CXF_Structure(
				m_IN,
				m_pSystem->m_mCell,
				m_pSystem->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_oaDescriptors
			);
		else
			str = new CXF_Structure(
				m_IN,
				m_pSystem->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_oaDescriptors
			);

		snap->m_pStructure = (void*)str;

	} else
		str = (CXF_Structure*)snap->m_pStructure;

	str->m_forces.Resize( 3*m_pSystem->m_iNOA );
	for (z=0;z<3*m_pSystem->m_iNOA;z++)
		str->m_forces( z ) = snap->m_vaDFTForces[ z/3 ][ z%3 ] * m_fUnitFactor;

	if (m_bEnergy && snap->m_bHaveEnergy) {
		str->m_energy.Resize( 1 );
		str->m_energy( 0 ) = snap->m_fDFTEnergy * m_fUnitFactor;
	} else
		str->m_energy.Clear();

	m_oaTrainingStructures.push_back( snap );

	// Store every reference frame as added, before any later CUR can drop it from the active model/restart
	WriteStructureToArchive( snap );

	m_pSGPModel->add_training_structure( *str );

	// Build the per-kernel uncertainty thresholds. A single value is replicated across
	// all kernels, otherwise a per-kernel vector populated from descriptor-specific inputs
	std::vector<double> thresholds;
	if (threshold.size() == 1)
		thresholds.assign( m_pSGPModel->m_n_kernels, threshold[ 0 ] );
	else
		thresholds = threshold;

	// Highest threshold over all kernels
	double max_threshold = 0.0;
	for (std::size_t i = 0; i < thresholds.size(); i++)
		if (thresholds[ i ] > max_threshold)
			max_threshold = thresholds[ i ];

	// Add uncertain envs
	if ((nenvs != 0) || (max_threshold >= 1.0e-12)) {

		std::vector<int> n_added( m_pSGPModel->m_n_kernels, nenvs );

		// Also add N highest-error envs
		if (n_high_err > 0) {

			std::vector<int> atoms;
			snap->GetHighErrorAtomIndices( atoms, err_threshold );

			if ((int)atoms.size() > n_high_err)
				atoms.resize( n_high_err );

			// The same atoms for every kernel
			const std::vector<std::vector<int> > high_err_atoms( m_pSGPModel->m_n_kernels, atoms );

			m_pSGPModel->add_mix_environments( *str, n_added, thresholds, high_err_atoms, m_bCUR );

		} else
			m_pSGPModel->add_uncertain_environments( *str, n_added, thresholds, m_bCUR );

	} else
		// Add only high-error envs using err_threshold (triggered by a `thresh_env` < 1.0e-12)
		if (n_high_err > 0) {

			std::vector<int> atoms;
			snap->GetHighErrorAtomIndices( atoms, err_threshold );

			// The same atoms for every kernel
			const std::vector<std::vector<int> > high_err_atoms( m_pSGPModel->m_n_kernels, atoms );

			m_pSGPModel->add_specific_environments( *str, high_err_atoms, m_bCUR );

		} else // Add all envs
			m_pSGPModel->add_all_environments( *str, m_bCUR );

	snap->m_iaEnvsAdded.assign( m_pSGPModel->m_iaEnvsAdded.begin(), m_pSGPModel->m_iaEnvsAdded.end() );

	// Mark all atoms which are part of some cluster

	if (str->m_iaaaClusters.size() > 0) {
		for (z=0; z<(int)str->m_iaaaClusters[0].size(); z++) {
			if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ 0 ] ] < 2) 
				continue;
			for (int z2=0;z2<(int)str->m_iaaaClusters[ 0 ][ z ].size();z2++) { // cluster atoms
				//pkprintf( " %d", z2 );
				if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ z2 ] ] == 0)
					snap->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ z2 ] ] = 1;
			}
		}
	}

	#ifdef PK_STORE_CLUSTERS
		// Export clusters to Pseudo-XYZ file
		if ((str->m_iaaaClusters.size() > 0) && (m_pSGPModel->m_new_restart == false))
			ExportClusters( snap, "clusters.xyz" );
	#endif

	// WARNING if not PK_STORE_CLUSTERS then the first bit of m_iaEnvsAdded is potentially left in a dirty state

	if (m_pSGPModel->m_new_restart == true) {

		// Mirror any frames removed by cur_Kuu/remove_reference_strucs:
		// erase the same training structures here (descending, pre-removal indices)
		// so m_oaTrainingStructures stays parallel to the SparseGP arrays before the
		// recompute loop below and WriteNewRestart
		for (int r = (int)m_pSGPModel->m_removed_frames.size() - 1; r >= 0; r--)
			m_oaTrainingStructures.erase( m_oaTrainingStructures.begin() + m_pSGPModel->m_removed_frames[ r ] );

		m_pSGPModel->m_removed_frames.clear();

		// recompute m_iaEnvsAdded for all training structures
		for (int ikernel = 0; ikernel < (int)m_pSGPModel->m_sparse_indices.size(); ikernel++) {

			// last structure already taken care of while cleaning after CUR
			for (int istr =0; istr < (int)m_pSGPModel->m_sparse_indices[ikernel].size()-1; istr++) { 

				// clear the bit
				for (int ienv=0; ienv < m_pSystem->m_iNOA ; ienv++)
					m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ] = bit_set_to( m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ], ikernel+1, 0 );

				if (m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].size() == 0)
					continue;

				for (int ienv=0; ienv < m_pSystem->m_iNOA; ienv++) {

					for (int index=0; index < (int)m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].size(); index++ ) {
						if (ienv == m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].at( index )) {
							m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ] = bit_set_to( m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ], ikernel+1, 1 );
							break;
						}
					}
				}
			}
		}

		// recompute first bit in m_iaEnvsAdded
		for (int istr=0; istr < (int)m_pSGPModel->m_sparse_indices[ 0 ].size()-1; istr++) {
			if ((m_pSGPModel->m_sparse_indices[ 0 ][ istr ].size() > 0) && (str->m_iaaaClusters.size() > 0)) {
				for (int ienv=0; ienv<(int)str->m_iaaaClusters[ 0 ].size(); ienv++) {
					if (m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ ienv ][ 0 ] ] < 2) {
						//std::cout << "structure " << istr << " skipping " << ienv << std::endl;
						continue;
					}
					for (int z2=0;z2<(int)str->m_iaaaClusters[ 0 ][ ienv ].size();z2++)
						if (m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ ienv ][ z2 ] ] == 0)
							m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ ienv ][ z2 ] ] = 1;
				}
			}

			#ifdef PK_STORE_CLUSTERS
				// Export clusters to Pseudo-XYZ file
				if (str->m_iaaaClusters.size() > 0) {
					if (istr == 0)
						ExportClusters( m_oaTrainingStructures[ istr ], "clusters.xyz", true );
					else
						ExportClusters( m_oaTrainingStructures[ istr ], "clusters.xyz", false );
				}
			#endif
		}

		// write last frame clusters
		#ifdef PK_STORE_CLUSTERS
			if (str->m_iaaaClusters.size() > 0 )
				ExportClusters( m_oaTrainingStructures.back(), "clusters.xyz", false );
		#endif

		WriteNewRestart();

	} else
		WriteStructureToRestart( snap );

	PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
}



void CMLModel::PrepareStructure( CSnapshot *snap ) {

	CXF_Structure *str;

	if (snap->m_pStructure == NULL) {

		if (m_pSystem->m_bPeriodic)
			str = new CXF_Structure(
				m_IN,
				m_pSystem->m_mCell,
				m_pSystem->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_oaDescriptors
			);
		else
			str = new CXF_Structure(
				m_IN,
				m_pSystem->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_oaDescriptors
			);

		snap->m_pStructure = (void*)str;
	}
}



void CMLModel::PredictStructure( CSnapshot *snap, bool mean, bool local, bool sor, bool dtc ) {

	PK_TIMER_START_1( XFLARE_ML_Predict );

	int z, z2;
	CXF_Structure *str;


	if (snap->m_pStructure == NULL) {

		if (m_pSystem->m_bPeriodic)
			str = new CXF_Structure(
				m_IN,
				m_pSystem->m_mCell,
				m_pSystem->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_oaDescriptors
			);
		else
			str = new CXF_Structure(
				m_IN,
				m_pSystem->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_oaDescriptors
			);

		snap->m_pStructure = (void*)str;

	} else
		str = (CXF_Structure*)snap->m_pStructure;

	m_pSGPModel->predict_multiple( *str, mean, local, sor );

	if (mean) {

		snap->m_vaMLForces.resize( m_pSystem->m_iNOA );

		if (m_bEnergy)
			snap->m_fMLEnergy = str->m_mean_efs( 0 ) / m_fUnitFactor;

		for (z=0;z<m_pSystem->m_iNOA;z++) {
			snap->m_vaMLForces[ z ][ 0 ] = str->m_mean_efs( z*3+1 ) / m_fUnitFactor;
			snap->m_vaMLForces[ z ][ 1 ] = str->m_mean_efs( z*3+2 ) / m_fUnitFactor;
			snap->m_vaMLForces[ z ][ 2 ] = str->m_mean_efs( z*3+3 ) / m_fUnitFactor;
		}
	}


	if (local) {

		const int n_kernel = (int)str->m_local_uncertainties.size();

		snap->m_faLoc.resize( m_pSystem->m_iNOA );
		snap->m_faaLoc.resize( n_kernel );
		for (z=0;z<n_kernel;z++)
			snap->m_faaLoc[ z ].resize( m_pSystem->m_iNOA );

		for (z=0;z<m_pSystem->m_iNOA;z++) {
			snap->m_faLoc[ z ] = 0;
			for (z2=0;z2<n_kernel;z2++)
				snap->m_faaLoc[ z2 ][ z ] = 0;
		}

		// The local uncertainties are indexed by cluster (grouped by type), not by atom:
		// cluster cumulative_type_count[ s ] + i belongs to atom atom_indices[ s ][ i ]
		for (z2=0;z2<n_kernel;z2++) {

			const CXF_DescriptorValues & desc = str->m_descriptors[ z2 ];

			if (desc.m_n_clusters != str->m_local_uncertainties[ z2 ].GetDim()) {
				m_IN.pkiprintf_err( PK_COL_PINK, "\nWarning: Cluster count mismatch for kernel %d (%d vs %d), skipping its local uncertainties.\n\n",
					z2 + 1, desc.m_n_clusters, str->m_local_uncertainties[ z2 ].GetDim() );
				continue;
			}

			for (int s = 0; s < desc.m_n_types; s++) {
				for (int i = 0; i < (int)desc.m_atom_indices[ s ].size(); i++) {

					const int a = desc.m_atom_indices[ s ][ i ];
					const double val = str->m_local_uncertainties[ z2 ]( desc.m_cumulative_type_count[ s ] + i );

					if (val > snap->m_faLoc[ a ])
						snap->m_faLoc[ a ] = val;
					if (val > snap->m_faaLoc[ z2 ][ a ])
						snap->m_faaLoc[ z2 ][ a ] = val;
				}
			}
		}
	}


	if (sor) { // SOR = "Subset of Regressors"

		snap->m_faSOR.resize( m_pSystem->m_iNOA );

		// Std as per-component RMS, the convention of CalcAtomForceDeviation()
		for (z=0;z<m_pSystem->m_iNOA;z++)
			snap->m_faSOR[ z ] = sqrt( ( str->m_variance_efs( z*3+1 ) + str->m_variance_efs( z*3+2 ) + str->m_variance_efs( z*3+3 ) ) / 3.0 ) / m_fUnitFactor;
	}


	if (dtc) { // DTC = "Deterministic Training Conditional"

		snap->m_faDTC.resize( m_pSystem->m_iNOA );

		m_pSGPModel->predict_DTC( *str );

		// Std as per-component RMS
		for (z=0;z<m_pSystem->m_iNOA;z++)
			snap->m_faDTC[ z ] = sqrt( ( str->m_variance_efs( z*3+1 ) + str->m_variance_efs( z*3+2 ) + str->m_variance_efs( z*3+3 ) ) / 3.0 ) / m_fUnitFactor;
	}

	PK_TIMER_STOP_1( XFLARE_ML_Predict );
}



void CMLModel::UpdateModel() {

	PK_TIMER_START_1( XFLARE_ML_UpdateModel );

	if (m_bNewQR)
		m_pSGPModel->update_matrices_Cholesky( false /* silent */ );
	else
		m_pSGPModel->update_matrices_QR( false /* silent */ );

	PK_TIMER_STOP_1( XFLARE_ML_UpdateModel );
}



int CMLModel::GetNumEnvironments() const {

//	int z, z2, nenv;
//
//	nenv = 0;
//
//	for (z=0;z<(int)m_pSGPModel->sparse_indices.size();z++)
//		for (z2=0;z2<(int)m_pSGPModel->sparse_indices[ z ].size();z2++)
//			nenv += (int)m_pSGPModel->sparse_indices[ z ][ z2 ].size();
//
//	return nenv;

	return m_pSGPModel->m_n_sparse;
}



void CMLModel::GetNumEnvironmentsBySpecies( std::vector<int> & res, int kernel ) const {

	int z /*, z2, z3, idx*/;

	res.resize( m_pSystem->m_iNSpecies );
	for (z=0;z<m_pSystem->m_iNSpecies;z++)
		res[ z ] = 0;

	for (z=0;z<m_pSystem->m_iNSpecies;z++) {
		if (kernel == -1) {
			res[ z ] = m_pSGPModel->m_sparse_descriptors[ 0 ].m_n_clusters_by_type[ z ];
			//for (z=0;z<(int)m_pSGPModel->sparse_indices.size();z++) {
			//	for (z2=0;z2<(int)m_pSGPModel->sparse_indices[ z ].size();z2++) {
			//		for (z3=0;z3<(int)m_pSGPModel->sparse_indices[ z ][ z2 ].size();z3++) {
			//			idx = m_pSGPModel->sparse_indices[ z ][ z2 ][ z3 ];
			//			res[ m_pSystem->m_iaType[ idx ] ]++;
			//		}
			//		res[ z ] = m_pSGPModel->sparse_descriptors[0].n_clusters_by_type[z];
			//	}
			//}
		} else {
			res[ z ] = m_pSGPModel->m_sparse_descriptors[ kernel ].m_n_clusters_by_type[ z ];
			//for (z2=0;z2<(int)m_pSGPModel->sparse_indices[ kernel ].size();z2++) {
			//	for (z3=0;z3<(int)m_pSGPModel->sparse_indices[ kernel ][ z2 ].size();z3++) {
			//		idx = m_pSGPModel->sparse_indices[ kernel ][ z2 ][ z3 ];
			//		res[ m_pSystem->m_iaType[ idx ] ]++;
			//	}
			//	//pkprintf( "NC0 %d %d\n", z2, res[z2] );
			//	//pkprintf( "NC1 %d %d\n", z2, m_pSGPModel->sparse_descriptors[kernel].n_clusters_by_type[z2] );
			//}
		}
	}
}



//void CMLModel::ReadRestartFile( const char *fname ) {
//
//	PK_TIMER_START_1( XFLARE_ML_ReadRestartFile );
//
//	FILE *a;
//	char buf[1024], *p, *q;
//	CSnapshot *snap;
//	std::vector<CSnapshot*> snaparr;
//	double t0, t1, t2;
//	int z, z2;
//	bool copy_restart_data;
//
//
//	t0 = PKGetTime();
//
//	pkprintf( PK_COL_WHITE, "\n>>>>>> Restart >>>>>>\n\n" );
//
//	if (strcmp_nocase( fname, "prokyon.restart" ) == 0) {
//		pkprintf( "Input and output restart file name is identical, will append this file...\n\n" );
//		copy_restart_data = false;
//	} else {
//		pkprintf( "Copying restart data to new restart file...\n\n" );
//		copy_restart_data = true;
//	}
//
//	a = fopen( fname, "rb" );
//
//	if (a == NULL) {
//		pkprintf_err( "\nCMLModel::ReadRestartFile(): Error: Could not open \"%s\" for reading.\n\n", fname );
//		PKABORT;
//	}
//
//	/*************************************************************************/
//
//	pkprintf( "(a) Reading...\n" );
//
//	t1 = PKGetTime();
//
//	while (true) {
//
//		snap = new CSnapshot( m_pSystem );
//
//		if (!snap->ReadXYZ( a, false, true ))
//			break;
//
//		snaparr.push_back( snap );
//
//		strcpy( buf, snap->m_sComment.c_str() );
//		p = strstr( buf, "energy=" );
//		if (p != NULL) {
//			p += 7;
//			while ((*p == ' ') || (*p == '\t'))
//				p++;
//			q = p;
//			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
//				q++;
//			*q = 0;
//			if (IsValidFloat( p )) {
//				snap->m_fDFTEnergy_Original = atof( p );
//				if (m_pSystem->m_fDFTEnergyOffset == 0) {
//					m_pSystem->m_fDFTEnergyOffset = snap->m_fDFTEnergy_Original * ENER_HARTREE2KJMOL + 70.0*m_pSystem->m_iNOA;
//					pkprintf( "    Set DFT energy offset to %f\n", m_pSystem->m_fDFTEnergyOffset );
//					snap->m_fDFTEnergy = -70.0*m_pSystem->m_iNOA;
//				} else
//					snap->m_fDFTEnergy = (snap->m_fDFTEnergy_Original * ENER_HARTREE2KJMOL) - m_pSystem->m_fDFTEnergyOffset;
//				snap->m_bHaveEnergy = true;
//			} else
//				pkprintf_err( PK_COL_PINK, "\nWarning: Energy \"%s\" is not a valid float.\n\n", p );
//		} else
//			pkprintf_err( PK_COL_PINK, "\nWarning: Energy not found in comment line.\n\n" );
//
//		strcpy( buf, snap->m_sComment.c_str() );
//		p = strstr( buf, "Frame =" );
//		if (p != NULL) {
//			p += 7;
//			while ((*p == ' ') || (*p == '\t'))
//				p++;
//			q = p;
//			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
//				q++;
//			*q = 0;
//			if (IsValidInteger( p ))
//				snap->m_iID = atoi( p ) - 1;
//			else
//				pkprintf_err( PK_COL_PINK, "\nWarning: Frame number \"%s\" is not a valid integer.\n\n", p );
//		} else
//			snap->m_iID = -1;
//
//		if (copy_restart_data)
//			WriteStructureToRestart( snap );
//	}
//
//	pkprintf( "    Read " PK_PF_ST " snapshots, took %.3f seconds.\n\n", snaparr.size(), PKGetTime()-t1 );
//
//	fclose( a );
//
//	/*************************************************************************/
//
//	pkprintf( "(b) Adding environments...\n" );
//
//	t1 = PKGetTime();
//
//	pkprintf( "      Frame   struct  add_t_s  add_env       #envs\n" );
//	pkprintf( "     -----------------------------------------------\n" );
//
//	for (z=0;z<(int)snaparr.size();z++) {
//
///*		bool last;
//
//		if (z+1 == (int)snaparr.size())
//			last = true;
//		else
//			last = false;*/
//
//		pkprintf( "      %5d", z+1 );
//
//		snap = snaparr[ z ];
//
//		Structure *str;
//
//		t2 = PKGetTime();
//
//		if (m_pSystem->m_bPeriodic)
//			str = new Structure(
//				m_pSystem->m_mCell,
//				m_pSystem->m_iaType,
//				snap->m_vaPositions,
//				m_fMaxCutoff,
//				m_oaDescriptors
//			);
//		else
//			str = new Structure(
//				m_pSystem->m_iaType,
//				snap->m_vaPositions,
//				m_fMaxCutoff,
//				m_oaDescriptors
//			);
//
//		pkprintf( "  %7.3f", PKGetTime()-t2 );
//
//		snap->m_pStructure = (void*)str;
//
//		str->forces.Resize( 3*m_pSystem->m_iNOA );
//		for (z2=0;z2<3*m_pSystem->m_iNOA;z2++)
//			str->forces( z2 ) = snap->m_vaDFTForces[ z2/3 ][ z2%3 ] * m_fUnitFactor;
//
//		if (snap->m_bHaveEnergy) {
//			str->energy.Resize( 1 );
//			str->energy( 0 ) = snap->m_fDFTEnergy * m_fUnitFactor;
//		}
//
//		m_oaTrainingStructures.push_back( snap );
//
//		t2 = PKGetTime();
//
//		m_pSGPModel->add_training_structure( *str /*, {-1}, 1.0, 1.0, 1.0*/ );
//
//		pkprintf( "  %7.3f", PKGetTime()-t2 );
//
//		std::vector<int> iaenvs;
//
//		iaenvs.clear();
//		for (z2=0;z2<m_pSystem->m_iNOA;z2++)
//			if (snap->m_iaEnvsAdded[ z2 ] > 1)
//				iaenvs.push_back( z2 );
//
//		t2 = PKGetTime();
//
//		m_pSGPModel->add_specific_environments( *str, iaenvs, m_bCUR );
//
//		pkprintf( "  %7.3f   " PK_PFN_ST(4) "/%4d", PKGetTime()-t2, iaenvs.size(), m_pSystem->m_iNOA );
//
//		pkprintf( "\n" );
//	}
//
//	std::vector<int> iaenvs;
//
//	GetNumEnvironmentsBySpecies( iaenvs );
//
//	pkprintf( "    Restarted the following environments:  " );
//	for (z2=0;z2<m_pSystem->m_iNSpecies;z2++) {
//		if (z2 != 0)
//			pkprintf( ",  " );
//		pkprintf( "%s %d", m_pSystem->m_saTypes[ z2 ].c_str(), iaenvs[ z2 ] );
//	}
//	pkprintf( "\n" );
//
//	pkprintf( "    Took %.3f seconds.\n\n", PKGetTime()-t1 );
//
//	/*************************************************************************/
//
//	pkprintf( "(c) Re-building model...\n" );
//
//	t1 = PKGetTime();
//
//	if (m_bNewQR)
//		m_pSGPModel->update_matrices_QR_Cholesky();
//	else
//		m_pSGPModel->update_matrices_QR();
//
//	pkprintf( "    Took %.3f seconds.\n\n", PKGetTime()-t1 );
//
//	/*************************************************************************/
//
//	pkprintf( "The total restart took %.3f seconds.\n", PKGetTime()-t0 );
//
//	pkprintf( PK_COL_WHITE, "\n<<<<<< Restart <<<<<<\n\n\n" );
//
//	PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );
//}



void CMLModel::ReadRestartFile( const char *fname ) {

	PK_TIMER_START_1( XFLARE_ML_ReadRestartFile );

	// No CUR from restart file
	const bool CUR_requested = m_bCUR;
	if (CUR_requested)
		m_bCUR = false;

	// Reloaded frames are already stored in the existing "structures.xyz"/"prokyon.restart" from
	// a prior run, flag the archive/restart file as started so subsequent writes append to it
	m_bArchiveStarted = true;
	m_bRestartStarted = true;

	FILE *a;
	char buf[1024], *p, *q;
	CSnapshot *snap;
	std::vector<CSnapshot*> snaparr;
	double t0, t1, t2;
	int z, z2;
	bool copy_restart_data;


	t0 = PKGetTime();

	pkprintf( PK_COL_WHITE, "\n>>>>>> Restart >>>>>>\n\n" );

	if (strcmp_nocase( fname, "prokyon.restart" ) == 0) {
		pkprintf( "Input and output restart file name is identical, will append this file...\n\n" );
		copy_restart_data = false;
	} else {
		pkprintf( "Copying restart data to new restart file...\n\n" );
		copy_restart_data = true;
	}

	a = fopen( fname, "rb" );

	if (a == NULL) {
		pkprintf_err( "\nCMLModel::ReadRestartFile(): Error: Could not open \"%s\" for reading.\n\n", fname );
		PKABORT;
	}

	/*************************************************************************/

	pkprintf( "(a) Reading...\n" );

	t1 = PKGetTime();

	while (true) {

		snap = new CSnapshot( m_IN, m_pSystem );

		if (!snap->ReadXYZ( a, false, true )) {
			delete snap; // not stored in snaparr, free before leaving the loop
			break;
		}

		snaparr.push_back( snap );

		strcpy( buf, snap->m_sComment.c_str() );
		p = strstr( buf, "energy=" );
		if (p != NULL) {
			p += 7;
			while ((*p == ' ') || (*p == '\t'))
				p++;
			q = p;
			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
				q++;
			*q = 0;
			if (IsValidFloat( p )) {
				snap->m_fDFTEnergy_Original = atof( p );
				if (m_pSystem->m_fDFTEnergyOffset == 0) {
					m_pSystem->m_fDFTEnergyOffset = snap->m_fDFTEnergy_Original * ENER_HARTREE2KJMOL + 70.0*m_pSystem->m_iNOA;
					pkprintf( "    Set DFT energy offset to %f\n", m_pSystem->m_fDFTEnergyOffset );
					snap->m_fDFTEnergy = -70.0*m_pSystem->m_iNOA;
				} else
					snap->m_fDFTEnergy = (snap->m_fDFTEnergy_Original * ENER_HARTREE2KJMOL) - m_pSystem->m_fDFTEnergyOffset;
				snap->m_bHaveEnergy = true;
			} else
				pkprintf_err( PK_COL_PINK, "\nWarning: Energy \"%s\" is not a valid float.\n\n", p );
		} else
			pkprintf_err( PK_COL_PINK, "\nWarning: Energy not found in comment line.\n\n" );

		strcpy( buf, snap->m_sComment.c_str() );
		p = strstr( buf, "frame_index=" );
		if (p != NULL) {
			p += 12;
			while ((*p == ' ') || (*p == '\t'))
				p++;
			q = p;
			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
				q++;
			*q = 0;
			if (IsValidInteger( p ))
				snap->m_iID = atoi( p ) - 1;
			else
				pkprintf_err( PK_COL_PINK, "\nWarning: Frame number \"%s\" is not a valid integer.\n\n", p );
		} else
			snap->m_iID = -1;

		// How should the first copied frame handle an existing 'prokyon.restart' when restarting from a differently-named file?
		// For the first copied frame, start a fresh 'prokyon.restart' (backs up any existing one) instead of appending to a
		// stale file left by a previous run.
		if (copy_restart_data)
			WriteStructureToRestart( snap, snaparr.size() == 1 );
	}

	pkprintf( "    Read " PK_PF_ST " frames in %.3f seconds.\n\n", snaparr.size(), PKGetTime()-t1 );

	fclose( a );

	// No frames parsed: sparse_descriptors was never initialized, so the Kuu/Kuf
	// rebuild below would index empty vectors. Abort with a clear message instead.
	if (snaparr.empty()) {
		pkprintf_err( "\nCMLModel::ReadRestartFile(): Error: No frames could be read from \"%s\".\n\n", fname );
		PKABORT;
	}

	/*************************************************************************/

	pkprintf( "(b) Adding environments...\n\n" );

	t1 = PKGetTime();

	pkprintf( "     Frame    comp_desc   add_envs  add_struc     #envs\n" );
	pkprintf( "    ---------------------------------------------------\n" );

	for (z=0;z<(int)snaparr.size();z++) {

		/*
		bool last;

		if (z+1 == (int)snaparr.size())
			last = true;
		else
			last = false;
		*/

		pkprintf( "     %5d", z+1 );

		snap = snaparr[ z ];

		CXF_Structure *str;

		t2 = PKGetTime(); // comp_desc: start (Structure build: descriptors + neighbor lists)

		if (m_pSystem->m_bPeriodic)
			str = new CXF_Structure(
				m_IN,
				m_pSystem->m_mCell,
				m_pSystem->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_oaDescriptors
			);
		else
			str = new CXF_Structure(
				m_IN,
				m_pSystem->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_oaDescriptors
			);

		pkprintf( "      %7.3f", PKGetTime()-t2 ); // comp_desc: stop

		snap->m_pStructure = (void*)str;

		str->m_forces.Resize( 3*m_pSystem->m_iNOA );
		for (z2=0;z2<3*m_pSystem->m_iNOA;z2++)
			str->m_forces( z2 ) = snap->m_vaDFTForces[ z2/3 ][ z2%3 ] * m_fUnitFactor;

		// Mirror the AddTrainingStructure: only attach an energy label when energy training is enabled for this run
		if (m_bEnergy && snap->m_bHaveEnergy) {
			str->m_energy.Resize( 1 );
			str->m_energy( 0 ) = snap->m_fDFTEnergy * m_fUnitFactor;
		} else
			str->m_energy.Clear();

		m_oaTrainingStructures.push_back( snap );

		t2 = PKGetTime(); // add_env: start (gather + store sparse environments)

		std::vector<std::vector<int> > iaenvs( m_pSGPModel->m_n_kernels );

		//iaenvs.clear();
		for (z2=0;z2<m_pSystem->m_iNOA;z2++)
			for (int ikernel=0; ikernel < m_pSGPModel->m_n_kernels; ikernel++)
				if (bit_check( snap->m_iaEnvsAdded[ z2 ], ikernel+1 ))
					iaenvs[ ikernel ].push_back( z2 );

		//========================================================================

		const bool no_kernel_update = true;

		// Add sparse envs

		//TODO call function only if sparse_set.size != 0
		m_pSGPModel->initialize_sparse_descriptors( *str );

		// Gather clusters with central atom in the given list.
		std::vector<std::vector<std::vector<int> > > indices_1;

		for (int ikernel = 0; ikernel < m_pSGPModel->m_n_kernels; ikernel++) {

			const int n_types = str->m_descriptors[ ikernel ].m_n_types;
			std::vector<std::vector<int> > indices_2;
			for (int j = 0; j < n_types; j++) {
				const int n_clusters = str->m_descriptors[ ikernel ].m_n_clusters_by_type[ j ];
				//std::cout << "type " << j << " n_clusters " << n_clusters << std::endl;
				std::vector<int> indices_3;
				for (int k = 0; k < n_clusters; k++) {
					const int atom_index_1 = str->m_descriptors[ ikernel ].m_atom_indices[ j ][ k ];
					for (int l = 0; l < (int)iaenvs[ ikernel ].size(); l++) {
						const int atom_index_2 = iaenvs[ ikernel ][ l ];
						if (atom_index_1 == atom_index_2) {
							indices_3.push_back( k );
							break; // A repeated atom must not add the same cluster twice
						}
					}
				}
				indices_2.push_back( indices_3 );
			}
			indices_1.push_back( indices_2 );
		}

		//	// Create cluster descriptors.
		//	std::vector<ClusterDescriptor> cluster_descriptors;
		//	for (int i = 0; i < m_pSGPModel->n_kernels; i++)
		//		cluster_descriptors.push_back( ClusterDescriptor( str->descriptors[ i ], indices_1[ i ] ) );

		// Store sparse environments.
		for (int i = 0; i < m_pSGPModel->m_n_kernels; i++) {

			m_pSGPModel->m_sparse_descriptors[ i ].add_clusters_by_type( str->m_descriptors[ i ], indices_1[ i ] );

			// Recover the atom indices from `indices_1`, in the same per-type order
			// in which the clusters were just appended to sparse_descriptors.
			std::vector<int> added_indices;
			for (int j = 0; j < str->m_descriptors[ i ].m_n_types; j++) {
				for (int k = 0; k < (int)indices_1[ i ][ j ].size(); k++) {
					const int rel_index = indices_1[ i ][ j ][ k ];
					added_indices.push_back( str->m_descriptors[ i ].m_atom_indices[ j ][ rel_index ] );
				}
			}

			m_pSGPModel->m_sparse_indices[ i ].push_back( added_indices );
		}

		pkprintf( "    %7.3f", PKGetTime()-t2 ); // add_env: stop

		t2 = PKGetTime(); // add_struc: start (add_training_structure)

		// Add training data without kernel update
		m_pSGPModel->add_training_structure( *str, {-1}, 1.0, 1.0, 1.0, no_kernel_update );

		//pkprintf( "  %7.3f   " PK_PFN_ST(4) "/%4d", PKGetTime()-t2, iaenvs[0].size(), m_pSystem->m_iNOA );
		pkprintf( "    %7.3f     (", PKGetTime()-t2 ); // add_struc: stop
		for (int ikernel=0; ikernel < m_pSGPModel->m_n_kernels; ikernel++) {
			if (ikernel != 0)
				pkprintf( "," );
			pkprintf( PK_PFN_ST(4), iaenvs[ ikernel ].size() );
		}
		pkprintf( ") / %4d\n", m_pSystem->m_iNOA );
	}

	// Restore m_iaEnvsAdded from the last frame
	m_pSGPModel->m_iaEnvsAdded.assign( snaparr.back()->m_iaEnvsAdded.begin(), snaparr.back()->m_iaEnvsAdded.end() );

	// Restore the stable frame ids from the "frame_index" comment tags, so
	// the indices of frames dropped by CUR remain consistent across restarts.
	bool have_all_ids = true;
	for (z=0;z<(int)snaparr.size();z++)
		if (snaparr[ z ]->m_iID < 0) {
			have_all_ids = false;
			break;
		}

	if (have_all_ids) {
		int max_id = -1;
		for (z=0;z<(int)snaparr.size();z++) {
			m_pSGPModel->m_ref_frame_ids[ z ] = snaparr[ z ]->m_iID;
			if (snaparr[ z ]->m_iID > max_id)
				max_id = snaparr[ z ]->m_iID;
		}
		m_pSGPModel->m_frame_id_counter = max_id + 1; // Frames added later continue after the restored ones
	} else
		pkprintf( PK_COL_PINK, "\n    Warning: Not all frames carry a \"frame_index\" tag, the restored frames are re-numbered from 0.\n" );

	// Restart Kuu
	for (int i = 0; i < m_pSGPModel->m_n_kernels; i++) {
		m_pSGPModel->m_Kuu_kernels[ i ] =
			m_pSGPModel->m_kernels[ i ]->envs_envs( m_pSGPModel->m_sparse_descriptors[ i ],
			                                        m_pSGPModel->m_sparse_descriptors[ i ],
			                                        m_pSGPModel->m_kernels[ i ]->m_kernel_hyperparameters );
		// Required: stack_Kuu()/stack_Kuf() below size Kuu and Kuf from n_sparse,
		// (is 0 on entry: fresh model from Initialize(), untouched by the no_kernel_update adds above).
		m_pSGPModel->m_n_sparse += m_pSGPModel->m_sparse_descriptors[ i ].m_n_clusters;
	}

	m_pSGPModel->stack_Kuu();


	// Restart Kuf
	for (int i_str=0; i_str < (int)m_pSGPModel->m_training_structures.size(); i_str++) {

		const CXF_Structure *str = m_pSGPModel->m_training_structures[ i_str ];
		const int n_atoms = str->m_noa;
		const int n_energy = str->m_energy.GetDim();
		// Only the atoms that actually carry force labels, exactly as update_Kuf() does it
		const std::vector<int> & atom_indices = m_pSGPModel->m_training_atom_indices[ i_str ];
		const int n_force = (int)atom_indices.size() * 3;
		const int n_stress = str->m_stresses.GetDim();
		// Use SparseGP's own label bookkeeping: label_count[ i_str ] is the true
		// starting column of this structure and n_labels the true total width.
		const int n_prev_labels = m_pSGPModel->m_label_count[ i_str ];

		for (int i = 0; i < m_pSGPModel->m_n_kernels; i++) {

			const int n_sparse = m_pSGPModel->m_sparse_descriptors[ i ].m_n_clusters;

			if (i_str == 0)
				m_pSGPModel->m_Kuf_kernels[ i ].Resize( n_sparse, m_pSGPModel->m_n_labels );

			//TODO implement fast envs_struc?
			CPKLAMatrixD envs_struc_kernels =
				m_pSGPModel->m_kernels[ i ]->envs_struc( m_pSGPModel->m_sparse_descriptors[ i ],
				                                         str->m_descriptors[ i ],
				                                         m_pSGPModel->m_kernels[ i ]->m_kernel_hyperparameters );

			m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_energy, 0, 0, 0, n_prev_labels );
			m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_stress, 0, 1 + n_atoms * 3, 0, n_prev_labels + n_energy + n_force );

			for (int ta = 0; ta < (int)atom_indices.size(); ta++)
				// if n_energy=0 we can not use n_energy but 1
				m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, 3, 0, 1 + atom_indices[ ta ] * 3, 0, n_prev_labels + n_energy + ta * 3 );
		}
		//m_pSGPModel->stack_Kuf();
	}
	m_pSGPModel->stack_Kuf();
	//pkprintf( "Kuu %d %d\n", m_pSGPModel->Kuu.GetRows(), m_pSGPModel->Kuu.GetCols() );
	//pkprintf( "Kuf %d %d\n", m_pSGPModel->Kuf.GetRows(), m_pSGPModel->Kuf.GetCols() );

	pkprintf( "\n" );
	pkprintf( "    The total number of restarted environments:\n" );

	for (int ikernel=0; ikernel < m_pSGPModel->m_n_kernels; ikernel++) {
		std::vector<int> iaenvs_kernel;// = iaenvs[ikernel];

		GetNumEnvironmentsBySpecies( iaenvs_kernel, ikernel );
		pkprintf( "      Kernel %d:  ", ikernel );
		for (z2=0;z2<m_pSystem->m_iNSpecies;z2++) {
			if (z2 != 0)
				pkprintf ( " , " );
			pkprintf( "%s %4d", m_pSystem->m_saTypes[ z2 ].c_str(), iaenvs_kernel[ z2 ] );
		}
		pkprintf( "\n" );
	}

	pkprintf( "\n" );
	pkprintf( "    Execution time: %.3f seconds.\n\n", PKGetTime()-t1 );

	/*************************************************************************/

	pkprintf( "(c) Re-building model...\n" );

	t1 = PKGetTime();

	if (m_bNewQR)
		m_pSGPModel->update_matrices_Cholesky();
	else
		m_pSGPModel->update_matrices_QR();

	pkprintf( "    Execution time: %.3f seconds.\n\n", PKGetTime()-t1 );

	/*************************************************************************/

	pkprintf( "The total restart time: %.3f seconds.\n", PKGetTime()-t0 );

	pkprintf( PK_COL_WHITE, "\n<<<<<< Restart <<<<<<\n\n\n" );

	if (CUR_requested)
		m_bCUR = true;

	PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );
}



void CMLModel::SetHyperparameters( const std::vector<double> & hyps ) {

	m_pSGPModel->set_hyperparameters( hyps );

	if (m_bNewQR)
		m_pSGPModel->update_matrices_Cholesky( true /* silent */ );
	else
		m_pSGPModel->update_matrices_QR( true /* silent */ );
}



void CMLModel::Scan_Hyperparameters( CSnapshot *snap ) {

	int z, z2;


	pkprintf( PK_COL_WHITE, "\n>>>>>> Hyperparameter Scan >>>>>>\n\n" );

	//m_pSGPModel->m_fEnergyUnitFactor = 0.5 * m_fUnitFactor * 100.0; // Work with eV internally
	//m_pSGPModel->m_fEnergyUnitFactor = m_fUnitFactor * 100.0; // Work with eV internally

	pkprintf( "Current values:\n" );
	for (z=0;z<(int)m_pSGPModel->m_hyperparameters.size();z++)
		pkprintf( "%3d:  %f\n", z+1, m_pSGPModel->m_hyperparameters[ z ] );

	m_pSGPModel->compute_likelihood_stable();

	pkprintf( "\nLog likelihood: %f\n", m_pSGPModel->m_log_marginal_likelihood );

	m_pSGPModel->compute_likelihood_gradient_stable( false );

	pkprintf( "Log likelihood: %f\n", m_pSGPModel->m_log_marginal_likelihood );

	pkprintf( "\n" );

	pkprintf( "Gradient:\n" );
	for (z=0;z<(int)m_pSGPModel->m_hyperparameters.size();z++)
		pkprintf( "%3d:  %f\n", z+1, m_pSGPModel->m_likelihood_gradient( z ) );

	std::vector<double> local_hyps = m_pSGPModel->m_hyperparameters;


	/*************************************************************/

	//local_hyps[ 0 ] = 2.7;
	//local_hyps[ 1 ] = 220.0;
	//local_hyps[ 2 ] = 0.17;

	pkprintf( "-------------------------------------------------------------------------\n" );

	const int steps = 50;
	const double fn_min = 0.1;
	const double fn_max = 10.0;
	double factor = pow( fn_max / fn_min, 1.0 / (steps-1) );
	double fn = fn_min;
	double mae = 0.0, rmse = 0.0, max = 0.0;

	m_pSGPModel->precompute_KnK();

	for (z=0;z<steps;z++) {

		//local_hyps[ 2 ] = fn * m_fUnitFactor;
		//local_hyps[ 2 ] = fn;
		local_hyps[ 0 ] = fn;

		SetHyperparameters( local_hyps );

		//pkprintf( "\nNew values:\n" );
		//for (z=0;z<(int)m_pSGPModel->hyperparameters.size();z++)
		//	pkprintf( "%3d:  %f\n", z+1, m_pSGPModel->hyperparameters[ z ] );

		//pkprintf( "A\n" );

		if (snap != NULL) {

			m_pSGPModel->predict_multiple( *(CXF_Structure*)snap->m_pStructure, true, false, false );

			snap->m_vaMLForces.resize( m_pSystem->m_iNOA );

			for (z2=0;z2<m_pSystem->m_iNOA;z2++) {
				snap->m_vaMLForces[ z2 ][ 0 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+1 ) / m_fUnitFactor;
				snap->m_vaMLForces[ z2 ][ 1 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+2 ) / m_fUnitFactor;
				snap->m_vaMLForces[ z2 ][ 2 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+3 ) / m_fUnitFactor;
			}

			//pkprintf( "B\n" );

			snap->CalcForceDeviation( mae, rmse, max );
		}

		//pkprintf( "C\n" );

		//m_pSGPModel->compute_likelihood_stable();
		m_pSGPModel->compute_likelihood_gradient_stable( true );

	/*	pkprintf( "\nLog likelihood: %f\n", m_pSGPModel->log_marginal_likelihood );

		pkprintf( "\n" );

		pkprintf( "Gradient:\n" );
		for (z=0;z<(int)m_pSGPModel->hyperparameters.size();z++)
			pkprintf( "%3d:  %f\n", z+1, m_pSGPModel->likelihood_gradient( z ) );*/

		pkprintf( "%10.6f  %20.6f  %20.6f", fn, m_pSGPModel->m_log_marginal_likelihood, m_pSGPModel->m_likelihood_gradient( 0 ) );

		if (snap != NULL)
			pkprintf( "  %9.3f  %9.3f  %9.3f", mae, rmse, max );

		pkprintf( "\n" );

		fn *= factor;
	}

	pkprintf( PK_COL_WHITE, "\n<<<<<< Hyperparameter Scan <<<<<<\n\n\n" );
}







#endif




