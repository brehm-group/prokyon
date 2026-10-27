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





void CPKXFlareSelector_Mode2::ProcessReferenceFrame(
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) {

	UNUSED(psor);
	UNUSED(pdtc);

	if (plocal == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_Mode2::ProcessReferenceFrame(): Error: plocal == NULL.\n\n" );
		PKABORT;
	}

	if ((int)plocal->size() != m_Model.GetSystem()->m_iAtomCount) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_Mode2::ProcessReferenceFrame(): Error: plocal->size() == " PK_PF_ST " != %d.\n\n",
			plocal->size(), m_Model.GetSystem()->m_iAtomCount );
		PKABORT;
	}

	if (pfrcerr == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_Mode2::ProcessReferenceFrame(): Error: pfrcerr == NULL.\n\n" );
		PKABORT;
	}

	if ((int)pfrcerr->size() != m_Model.GetSystem()->m_iAtomCount) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_Mode2::ProcessReferenceFrame(): Error: pfrcerr->size() == " PK_PF_ST " != %d.\n\n",
			pfrcerr->size(), m_Model.GetSystem()->m_iAtomCount );
		PKABORT;
	}

	//for (int z=0;z<10;z++)
	//	pkprintf( "ÖÖ %f\n", (*pfrcerr)[ z ] );

	m_oaFrameBuffer.Push( CPKXFlareSelectorFrame_Mode2( *plocal, *pfrcerr ) );
}




bool CPKXFlareSelector_Mode2::DecideReferenceCalculation(
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) {

	UNUSED(psor);
	UNUSED(pdtc);

	if (plocal == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_Mode2::DecideReferenceCalculation(): Error: plocal == NULL.\n\n" );
		PKABORT;
	}

	if (m_oaFrameBuffer.GetEntries() == 0)
		return true; // No training yet --> Always request reference calculation

	int z, z2;

	double msl = 0.0;

	for (z=0;z<m_Model.GetSystem()->m_iAtomCount;z++) {
		double sum_err_sq = 0.0;
		double sum_local = 0.0;
		for (z2=0;z2<m_oaFrameBuffer.GetEntries();z2++) {
			const CPKXFlareSelectorFrame_Mode2 & ref_frame = m_oaFrameBuffer.Get( z2 );
			//pkprintf( "|| %f %f\n", ref_frame.m_faRealError[ z ], ref_frame.m_faLocalUncertainty[ z ] );
			sum_err_sq += pow( ref_frame.m_faRealError[ z ], 2 );
			sum_local += ref_frame.m_faLocalUncertainty[ z ];
		}
		if (fabs( sum_local ) < 1.0e-8) // Denominator is very small...
			m_Model.m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKXFlareSelector_Mode2::DecideReferenceCalculation(): Warning: fabs( sum_local ) < 1.0e-8.\n\n" );
		const double c_a = sum_err_sq / sum_local;
		//pkprintf( "$$ msl += %f / %f\n", c_a, (*plocal)[ z ] );
		msl += c_a * (*plocal)[ z ];
	}

	const double rmsl = sqrt( msl / m_Model.GetSystem()->m_iAtomCount );

	//pkprintf( "@ %f + %f >= %f\n", m_fAccRMSL, pow( rmsl / m_fThreshold_RefCalc, m_iExponent ), m_fN_RefCalc );

	m_fAccRMSL += pow( rmsl / m_fThreshold_RefCalc, m_iExponent );

	if (m_fAccRMSL >= m_fN_RefCalc) {
		m_fAccRMSL = 0.0;
		return true;
	}

	return false;
}




void CPKXFlareSelector_Mode2::SelectEnvironmentsToAdd(
		std::vector<int> & iaenvs,
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) {

	UNUSED(pfrcerr);
	UNUSED(plocal);
	UNUSED(psor);
	UNUSED(pdtc);

	int z, z2;

	iaenvs.clear();

	if (m_oaFrameBuffer.GetEntries() == 0) {
		// No training yet --> Add all environments
		iaenvs.resize( m_Model.GetSystem()->m_iAtomCount );
		for (z=0;z<m_Model.GetSystem()->m_iAtomCount;z++)
			iaenvs[ z ] = z;
		return;
	}

	if (plocal == NULL) {
		m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_Mode2::SelectEnvironmentsToAdd(): Error: plocal == NULL.\n\n" );
		PKABORT;
	}

	for (z=0;z<m_Model.GetSystem()->m_iAtomCount;z++) {
		double sum_err_sq = 0.0;
		double sum_local = 0.0;
		for (z2=0;z2<m_oaFrameBuffer.GetEntries();z2++) {
			const CPKXFlareSelectorFrame_Mode2 & ref_frame = m_oaFrameBuffer.Get( z2 );
			sum_err_sq += pow( ref_frame.m_faRealError[ z ], 2 );
			sum_local += ref_frame.m_faLocalUncertainty[ z ];
		}
		if (fabs( sum_local ) < 1.0e-8) // Denominator is very small...
			m_Model.m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKXFlareSelector_Mode2::SelectEnvironmentsToAdd(): Warning: fabs( sum_local ) < 1.0e-8.\n\n" );
		const double c_a = sum_err_sq / sum_local;
		const double score_a = sqrt( c_a * (*plocal)[ z ] );
		if (score_a >= m_fThreshold_AddEnv)
			iaenvs.push_back( z );
	}
}





#endif



