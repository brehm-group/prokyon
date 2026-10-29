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

#include <algorithm>
#include <cmath>





void CPKXFlareLocalCalibration::ScaleFactorsPerAtom( std::vector<double> & c ) const {

	int z, z2;

	c.clear();

	// After the recent changes, the Calibration already knows the values of the
	// current frame to predict here. So there will be one more entry.
	if (m_oaFrameBuffer.GetEntries() < /*0*/1)
		return;

	const int natoms = (int)m_oaFrameBuffer.Get( /*0*/1 ).m_faLocalUncertainty.size();

	c.assign( natoms, 0.0 );

	for (z=0;z<natoms;z++) {
		double sum_err_sq = 0.0;
		double sum_local = 0.0;
		// This loop starts at 1, which means that we do not consider the current frame,
		// and start with the previous frame.
		// After the recent changes, the Calibration already knows the values of the
		// current frame to predict here.
		for (z2=/*0*/1;z2<m_oaFrameBuffer.GetEntries();z2++) {
			const CPKXFlareSelectorFrame & ref_frame = m_oaFrameBuffer.Get( z2 );
			sum_err_sq += SQR( ref_frame.m_faRealError[ z ] );
			sum_local += ref_frame.m_faLocalUncertainty[ z ];
		}
		if (sum_local > 1.0e-12)
			c[ z ] = sum_err_sq / sum_local;
	}
}




void CPKXFlareLocalCalibration::ScaleFactorsPerSpecies( std::vector<double> & c, const std::vector<double> & loc,
		const std::vector<double> & realerr, const std::vector<int> & types ) {

	int z;

	const int ntypes = (types.size() != 0) ? *std::max_element( types.begin(), types.end() ) + 1 : 0;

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
		m_oaCalibrations.assign( m_Model.KernelCount(), CPKXFlareLocalCalibration( m_iNHistory ) );

	for (z=0;z<m_Model.KernelCount();z++)
		m_oaCalibrations[ z ].Push( (*paalocal)[ z ], *pfrcerr );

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

	for (z=0;z<m_Model.KernelCount();z++)
		m_oaCalibrations[ z ].ScaleFactorsPerAtom( c[ z ] );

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

	m_fAccRMSL += pow( rmsl / m_fThreshold, m_fExponent );

	// Reset in ProcessReferenceFrame(), so the request is repeated until a reference step is done
	return (m_fAccRMSL >= m_fInterval);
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

	// Add some high-error environments to this kernel?
	if ((m_iHighErrorEnvs > 0) || (m_fHighErrorEnvThresh > 0)) {

		// If no error threshold is given, just add all here
		for (int z=0;z<m_Model.AtomCount();z++)
			if ((m_faCurrentRealError[ z ] > m_fHighErrorEnvThresh) || (m_fHighErrorEnvThresh <= 0.0))
				high_err_atoms.push_back( z );

		// Sort the collected indices based on the error values in descending order
		std::sort( high_err_atoms.begin(), high_err_atoms.end(), [ this ]( int a, int b ) {
				return m_faCurrentRealError[ a ] > m_faCurrentRealError[ b ];
			} );

		// Cut the list down if a upper number limit is given
		if (m_iHighErrorEnvs > 0)
			if ((int)high_err_atoms.size() > m_iHighErrorEnvs)
				high_err_atoms.resize( m_iHighErrorEnvs );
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

	std::stable_sort( candidates.begin(), candidates.end(), [ &score ]( int a, int b ) { return score[ a ] > score[ b ]; } );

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

	// The data of the current reference frame, needed e.g. for finding high-error envs
	m_faCurrentRealError.assign( pfrcerr->begin(), pfrcerr->end() );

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

	if (m_Calibration.GetEntries() != /*0*/1) {

		m_Calibration.ScaleFactorsPerAtom( c );

	} else {

		// The per-species fit needs the force error of the current frame
		if ((pfrcerr == NULL) || ((int)pfrcerr->size() != m_Model.AtomCount())) {
			m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_ScaledLocal::ComputeScores(): Error: No force error for the current frame.\n\n" );
			PKABORT;
		}

		CPKXFlareLocalCalibration::ScaleFactorsPerSpecies( c, *plocal, *pfrcerr, m_Model.GetSystem()->m_iaType );
	}

	score.resize( m_Model.AtomCount() );

	for (z=0;z<m_Model.AtomCount();z++)
		score[ z ] = (c[ z ] * (*plocal)[ z ] > 0.0) ? sqrt( c[ z ] * (*plocal)[ z ] ) : 0.0;
}





#endif


