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


const char *GetRevisionInfo_pk_calibrate( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_calibrate() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_calibrate.h"

#include <algorithm>




void CPKCalibrateEngine::Initialize( int nslots, int model ) {

	m_oaSlots.resize( nslots );

	for (int z=0;z<nslots;z++) {

		if (model == PK_CALIBRATE_MODEL_LINREG)
			m_oaSlots[ z ] = new CPKCalibrateSlot_Linear();
		else {
			PKABORT;
		}
	}
}




void CPKCalibrateSlot_Linear::PerformFit() {

	// Simple linear fit y = Offset + Slope * x
	// with coefficient of determination R^2

	int z;
	double mean_x=0.0, mean_y=0.0, num=0.0, denom=0.0, sqt=0.0, sqe=0.0;

	for (z=0;z<(int)m_ffaData.size();z++) {
		mean_x += m_ffaData[ z ].first;
		mean_y += m_ffaData[ z ].second;
	}

	mean_x /= m_ffaData.size();
	mean_y /= m_ffaData.size();

	for (z=0;z<(int)m_ffaData.size();z++) {
		const double dx = m_ffaData[ z ].first - mean_x;
		const double dy = m_ffaData[ z ].second - mean_y;
		num += dx * dy;
		denom += dx * dx;
	}

	m_fParmSlope = num / denom;
	m_fParmOffset = mean_y - m_fParmSlope * mean_x;

	for (z=0;z<(int)m_ffaData.size();z++) {
		const double est_y = m_fParmOffset + m_fParmSlope * m_ffaData[ z ].first;
		sqe += pow( est_y - mean_y, 2 );
		sqt += pow( m_ffaData[ z ].second - mean_y, 2 );
	}

	m_fR2 = sqe / sqt;
}




void CPKCalibrateSlot_Linear::Plot( const char *fname ) {

	FILE *a;
	int z;

	// Sort just for plotting (not needed otherwise)
	std::sort( m_ffaData.begin(), m_ffaData.end() );

	// Intentionally overwrite existing file to avoid file clutter
	a = fopen( fname, "wb" );

	if (a == NULL) {
		PKABORT;
	}

	for (z=0;z<(int)m_ffaData.size();z++)
		fprintf( a, "%f;   %f;   %f\n",m_ffaData[ z ].first, m_ffaData[ z ].second, EvaluateForward( m_ffaData[ z ].first ) );

	fclose( a );
}





