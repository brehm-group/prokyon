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



#ifdef PK_MODEL_XFLARE



const char *GetRevisionInfo_pk_model_xflare_selector( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_model_xflare_selector() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_model_xflare_selector.h"
#include "pk_database.h"

#include <algorithm>
#include <cmath>





void CPKXFlareLocalCalibration::ScaleFactorsPerAtom( std::vector<double> & c, int first ) const {

	int z, z2;

	c.clear();

	// After the recent changes, the Calibration of a selector already knows the values of the
	// current frame to predict here. So there will be one more entry, and the selector passes first = 1.
	// The trigger's Calibration does not know the current frame, so the trigger passes first = 0.
	if (m_oaFrameBuffer.GetEntries() <= first)
		return;

	const int natoms = (int)m_oaFrameBuffer.Get( first ).m_faLocalUncertainty.size();

	c.assign( natoms, 0.0 );

	for (z=0;z<natoms;z++) {
		double sum_err_sq = 0.0;
		double sum_local = 0.0;
		// This loop starts at "first"; with first = 1, we do not consider the current frame,
		// and start with the previous frame.
		for (z2=first;z2<m_oaFrameBuffer.GetEntries();z2++) {
			const CPKXFlareSelectorFrame & ref_frame = m_oaFrameBuffer.Get( z2 );
			sum_err_sq += SQR( ref_frame.m_faRealError[ z ] );
			sum_local += ref_frame.m_faLocalUncertainty[ z ];
		}
		if (sum_local > 1.0e-12)
			c[ z ] = sum_err_sq / sum_local;
	}
}




void CPKXFlareLocalCalibration::ScaleFactorsPerSpecies( const CPKModel_XFlare & model, std::vector<double> & c,
		const std::vector<double> & loc, const std::vector<double> & realerr ) {

	int z;

	//const int ntypes = (types.size() != 0) ? *std::max_element( types.begin(), types.end() ) + 1 : 0;
	const int ntypes = model.GetSystem()->m_iNSpecies;

	const std::vector<int> & types = model.GetSystem()->m_iaType;

	std::vector<double> sum_err_sq( ntypes, 0.0 );
	std::vector<double> sum_local( ntypes, 0.0 );

	for (z=0;z<(int)loc.size();z++) {
		sum_err_sq[ types[ z ] ] += SQR( realerr[ z ] );
		sum_local[ types[ z ] ] += loc[ z ];
	}

	c.assign( loc.size(), 0.0 );

	for (z=0;z<(int)loc.size();z++)
		if (sum_local[ types[ z ] ] > 1.0e-12)
			c[ z ] = sum_err_sq[ types[ z ] ] / sum_local[ types[ z ] ];
}




void CPKXFlareTrigger_RMScaledLocal::ProcessReferenceFrame(
		const std::vector<double> *pfrcerr,
		const std::vector<std::vector<double> > *paalocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) {

	UNUSED(psor);
	UNUSED(pdtc);

	int z;

	if (paalocal == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_RMScaledLocal::ProcessReferenceFrame(): Error: paalocal == NULL.\n\n" );
		PKABORT;
	}

	if ((int)paalocal->size() != m_Model.KernelCount()) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_RMScaledLocal::ProcessReferenceFrame(): Error: paalocal->size() == " PK_PF_ST " != %d.\n\n",
			paalocal->size(), m_Model.KernelCount() );
		PKABORT;
	}

	for (z=0;z<m_Model.KernelCount();z++) {
		if ((int)(*paalocal)[ z ].size() != m_Model.AtomCount()) {
			m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_RMScaledLocal::ProcessReferenceFrame(): Error: (*paalocal)[ %d ].size() == " PK_PF_ST " != %d.\n\n",
				z, (*paalocal)[ z ].size(), m_Model.AtomCount() );
			PKABORT;
		}
	}

	if (pfrcerr == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_RMScaledLocal::ProcessReferenceFrame(): Error: pfrcerr == NULL.\n\n" );
		PKABORT;
	}

	if ((int)pfrcerr->size() != m_Model.AtomCount()) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_RMScaledLocal::ProcessReferenceFrame(): Error: pfrcerr->size() == " PK_PF_ST " != %d.\n\n",
			pfrcerr->size(), m_Model.AtomCount() );
		PKABORT;
	}

	if (m_oaCalibrations.size() == 0)
		for (z=0;z<m_Model.KernelCount();z++)
			m_oaCalibrations.push_back( new CPKXFlareLocalCalibration( m_Model, m_iNHistory ) );

	for (z=0;z<m_Model.KernelCount();z++)
		m_oaCalibrations[ z ]->Push( (*paalocal)[ z ], *pfrcerr );

	m_fAccRMSL = 0.0;

	m_iNRef++;
}




bool CPKXFlareTrigger_RMScaledLocal::DecideReferenceCalculation(
		const std::vector<std::vector<double> > *paalocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) {

	UNUSED(psor);
	UNUSED(pdtc);

	int z, z2;

	if (m_oaCalibrations.size() == 0)
		return true; // No training yet --> Always request reference calculation

	if (paalocal == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_RMScaledLocal::DecideReferenceCalculation(): Error: paalocal == NULL.\n\n" );
		PKABORT;
	}

	if ((int)paalocal->size() != m_Model.KernelCount()) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_RMScaledLocal::DecideReferenceCalculation(): Error: paalocal->size() == " PK_PF_ST " != %d.\n\n",
			paalocal->size(), m_Model.KernelCount() );
		PKABORT;
	}

	for (z=0;z<m_Model.KernelCount();z++) {
		if ((int)(*paalocal)[ z ].size() != m_Model.AtomCount()) {
			m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_RMScaledLocal::DecideReferenceCalculation(): Error: (*paalocal)[ %d ].size() == " PK_PF_ST " != %d.\n\n",
				z, (*paalocal)[ z ].size(), m_Model.AtomCount() );
			PKABORT;
		}
	}

	std::vector<std::vector<double> > c( m_Model.KernelCount() );

	// The current frame is not in the calibrations, so every entry is a past reference frame
	for (z=0;z<m_Model.KernelCount();z++)
		m_oaCalibrations[ z ]->ScaleFactorsPerAtom( c[ z ], 0 );

	double msl = 0.0;

	for (z=0;z<m_Model.AtomCount();z++) {

		double s_a = 0.0;

		// A kernel with c = 0 has seen no local uncertainty for this atom, so it does not count
		int n = 0;

		for (z2=0;z2<m_Model.KernelCount();z2++) {
			if (c[ z2 ][ z ] > 0.0) {
				s_a += c[ z2 ][ z ] * (*paalocal)[ z2 ][ z ];
				n++;
			}
		}

		if (n != 0)
			msl += s_a / n;
	}

	const double rmsl = sqrt( msl / m_Model.AtomCount() );

	m_fLastRMSL = rmsl;

	m_fAccRMSL += pow( rmsl / m_fThreshold, m_fExponent );

	// Reset in ProcessReferenceFrame(), so the request is repeated until a reference step is done
	return (m_fAccRMSL >= m_fInterval);
}




void CPKXFlareTrigger_RMScaledLocal::WriteState( FILE *a ) const {

	// The sum of the ML steps since the last reference step
	fprintf( a, "<Trigger>\n" );
	fprintf( a, "acc_rmsl = %.16e\n", m_fAccRMSL );
	fprintf( a, "</Trigger>\n" );
}




void CPKXFlareTrigger_RMScaledLocal::RestoreState( CPKDatabaseSection *pt ) {

	double tf;

	if ((pt != NULL) && pt->GetReal_Silent( tf, "acc_rmsl" ))
		m_fAccRMSL = tf;
	else
		m_Model.m_IN.pkiprintf_warn( "\nWarning: Sum of the rms_local trigger not restored, starting from zero.\n\n" );
}




void CPKXFlareSelector::SelectEnvironmentsToAdd(
		std::vector<int> & iaenvs,
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) {

	std::vector<double> score;
	std::vector<int> high_err_atoms;

	// Add some high-error atom environments to this kernel?
	if (m_iHighErrorEnvs > 0) {

		if ((pfrcerr == NULL) || ((int)pfrcerr->size() != m_Model.AtomCount())) {
			m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector::SelectEnvironmentsToAdd(): Error: No force error for the current frame.\n\n" );
			PKABORT;
		}

		SelectHighErrorAtoms( high_err_atoms, *pfrcerr, m_fHighErrorEnvThresh, m_iHighErrorEnvs );
	}

	ComputeScores( score, pfrcerr, plocal, psor, pdtc );

	if ((int)score.size() != m_Model.AtomCount()) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector::SelectEnvironmentsToAdd(): Error: score.size() == " PK_PF_ST " != %d.\n\n",
			score.size(), m_Model.AtomCount() );
		PKABORT;
	}

	SelectByScore( iaenvs, score, m_fThreshold, m_iMaxNEnvs, high_err_atoms );
}




void CPKXFlareSelector::SelectByScore(
		std::vector<int> & iaenvs,
		const std::vector<double> & score,
		double thresh,
		int max_nenvs,
		const std::vector<int> & high_err_atoms
	) {

	int z, n;

	iaenvs = high_err_atoms;

	if ((thresh <= 0.0) && (max_nenvs == 0))
		return;

	// A zero score is what an atom without neighbors gets; its env would put a zero row into Kuu
	std::vector<int> candidates;

	for (z=0;z<(int)score.size();z++)
		if ((score[ z ] > 0.0) && (score[ z ] >= thresh))
			candidates.push_back( z );

	std::stable_sort( candidates.begin(), candidates.end(), [ &score ]( int a, int b ) {
			return score[ a ] > score[ b ];
		} );

	std::vector<bool> taken( score.size(), false );

	for (z=0;z<(int)high_err_atoms.size();z++)
		taken[ high_err_atoms[ z ] ] = true;

	n = 0;

	for (z=0;z<(int)candidates.size();z++) {
		if ((max_nenvs != 0) && (n >= max_nenvs))
			break;
		if (taken[ candidates[ z ] ])
			continue;
		iaenvs.push_back( candidates[ z ] );
		n++;
	}
}




void CPKXFlareSelector::SelectHighErrorAtoms(
		std::vector<int> & atoms,
		const std::vector<double> & err,
		double thresh,
		int nmax
	) {

	int z;

	atoms.clear();

	if (nmax <= 0)
		return;

	// If no error threshold is given, just add all here
	for (z=0;z<(int)err.size();z++)
		if ((err[ z ] > thresh) || (thresh <= 0.0))
			atoms.push_back( z );

	// Sort the collected indices based on the error values in descending order
	std::sort( atoms.begin(), atoms.end(), [ &err ]( int a, int b ) {
			return err[ a ] > err[ b ];
		} );

	// Cut the list down to the upper number limit
	if ((int)atoms.size() > nmax)
		atoms.resize( nmax );
}




void CPKXFlareSelector_ScaledLocal::ProcessReferenceFrame(
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) {

	UNUSED(psor);
	UNUSED(pdtc);

	if (plocal == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_ScaledLocal::ProcessReferenceFrame(): Error: plocal == NULL.\n\n" );
		PKABORT;
	}

	if ((int)plocal->size() != m_Model.AtomCount()) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_ScaledLocal::ProcessReferenceFrame(): Error: plocal->size() == " PK_PF_ST " != %d.\n\n",
			plocal->size(), m_Model.AtomCount() );
		PKABORT;
	}

	if (pfrcerr == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_ScaledLocal::ProcessReferenceFrame(): Error: pfrcerr == NULL.\n\n" );
		PKABORT;
	}

	if ((int)pfrcerr->size() != m_Model.AtomCount()) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_ScaledLocal::ProcessReferenceFrame(): Error: pfrcerr->size() == " PK_PF_ST " != %d.\n\n",
			pfrcerr->size(), m_Model.AtomCount() );
		PKABORT;
	}

	m_Calibration.Push( *plocal, *pfrcerr );

	m_iNRef++;
}




void CPKXFlareSelector_ScaledLocal::ComputeScores(
		std::vector<double> & score,
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) {

	UNUSED(psor);
	UNUSED(pdtc);

	int z;

	if (plocal == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_ScaledLocal::ComputeScores(): Error: plocal == NULL.\n\n" );
		PKABORT;
	}

	if ((int)plocal->size() != m_Model.AtomCount()) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_ScaledLocal::ComputeScores(): Error: plocal->size() == " PK_PF_ST " != %d.\n\n",
			plocal->size(), m_Model.AtomCount() );
		PKABORT;
	}

	std::vector<double> c;

	// After the recent changes, the Calibration already knows the values of the
	// current frame to predict here. So there will be one more entry.

	if (m_Calibration.GetEntries() > 1) {

		// A history is already present
		m_Calibration.ScaleFactorsPerAtom( c, 1 );

	} else {

		// No history yet: the per-species fit needs the force error of the current frame
		if ((pfrcerr == NULL) || ((int)pfrcerr->size() != m_Model.AtomCount())) {
			m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_ScaledLocal::ComputeScores(): Error: No force error for the current frame.\n\n" );
			PKABORT;
		}

		CPKXFlareLocalCalibration::ScaleFactorsPerSpecies( m_Model, c, *plocal, *pfrcerr );
	}

	score.resize( m_Model.AtomCount() );

	for (z=0;z<m_Model.AtomCount();z++)
		score[ z ] = (c[ z ] * (*plocal)[ z ] > 0.0) ? sqrt( c[ z ] * (*plocal)[ z ] ) : 0.0;
}





#endif


