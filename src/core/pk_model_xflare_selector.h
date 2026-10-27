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


#ifndef INC__PK_MODEL_XFLARE_SELECTOR_H
#define INC__PK_MODEL_XFLARE_SELECTOR_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_model_xflare.h"
#include "pk_tools.h"

#include <vector>





// This is the purely virtual parent class for all Selectors

class CPKXFlareSelector {
public:

	explicit CPKXFlareSelector( CPKModel_XFlare & model ) : m_Model( model ), m_iNRef( 0 ) {
	}


	virtual ~CPKXFlareSelector() {
	}


	virtual void ProcessReferenceFrame(
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) = 0;


	virtual bool DecideReferenceCalculation(
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) = 0;


	virtual void SelectEnvironmentsToAdd(
		std::vector<int> & iaenvs,
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) = 0;


protected:

	CPKModel_XFlare & m_Model;

	int m_iNRef;
};





// This is the "old" approach which we used in the PKTool until now

class CPKXFlareSelector_Mode1 : public CPKXFlareSelector {
public:

	CPKXFlareSelector_Mode1( CPKModel_XFlare & model, double thr_pred, double thr_env ) :
			CPKXFlareSelector( model ), m_fThresh_Predict( thr_pred ), m_fThresh_Env( thr_env ) {
	}


	~CPKXFlareSelector_Mode1() {
	}


	void ProcessReferenceFrame(
			const std::vector<double> *pfrcerr,
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override {

		UNUSED(pfrcerr);
		UNUSED(plocal);
		UNUSED(psor);
		UNUSED(pdtc);

		m_iNRef++;

		// Do nothing, no training
	}


	bool DecideReferenceCalculation(
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override {

		UNUSED(psor);
		UNUSED(pdtc);
		
		// First 2 steps are always reference steps...
		// Note that the first step does not deliver training data, therefore the condition "1"
		if (m_iNRef < 1)
			return true;

		for (int z=0;z<(int)plocal->size();z++)
			if ((*plocal)[ z ] > m_fThresh_Predict)
				return true;

		return false;
	}


	void SelectEnvironmentsToAdd(
			std::vector<int> & iaenvs,
			const std::vector<double> *pfrcerr,
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override {

		UNUSED(pfrcerr);
		UNUSED(psor);
		UNUSED(pdtc);

		iaenvs.clear();

		if (m_iNRef == 0) {
			// No training yet: Add all environments
			iaenvs.resize( m_Model.GetSystem()->m_iAtomCount );
			for (int z=0;z<m_Model.GetSystem()->m_iAtomCount;z++)
				iaenvs[ z ] = z;
			return;
		}

		if (plocal == NULL) {
			m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_Mode1::SelectEnvironmentsToAdd(): Error: plocal == NULL.\n\n" );
			PKABORT;
		}

		for (int z=0;z<(int)plocal->size();z++)
			if ((*plocal)[ z ] > m_fThresh_Env)
				iaenvs.push_back( z );
	}


private:

	double m_fThresh_Predict;
	double m_fThresh_Env;
};





class CPKXFlareSelectorFrame_Mode2 {
public:

	CPKXFlareSelectorFrame_Mode2( const std::vector<double> & loc, const std::vector<double> & realerr ) :
		m_faLocalUncertainty( loc ), m_faRealError( realerr ) {
	}


	std::vector<double> m_faLocalUncertainty;
	std::vector<double> m_faRealError;
};





// This is the "new" approach as suggested by Omid

class CPKXFlareSelector_Mode2 : public CPKXFlareSelector {
public:

	CPKXFlareSelector_Mode2(
			CPKModel_XFlare & model,
			int nhistory,
			double thresh_refcalc,
			double n_refcalc,
			int expo,
			double thresh_addenv
		) : CPKXFlareSelector( model ), m_fThreshold_RefCalc( thresh_refcalc ), m_fN_RefCalc( n_refcalc ),
			m_fAccRMSL( 0.0 ), m_iExponent( expo ), m_fThreshold_AddEnv( thresh_addenv ) {

		m_oaFrameBuffer.SetDepth( nhistory );
	}


	~CPKXFlareSelector_Mode2() {
	}


	void ProcessReferenceFrame(
			const std::vector<double> *pfrcerr,
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override;


	bool DecideReferenceCalculation(
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override;


	void SelectEnvironmentsToAdd(
			std::vector<int> & iaenvs,
			const std::vector<double> *pfrcerr,
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override;


private:

	double m_fThreshold_RefCalc;
	double m_fN_RefCalc;
	double m_fAccRMSL; // The accumulated RMSL over the steps
	int m_iExponent; // The exponent "p" in Omid's derivation
	double m_fThreshold_AddEnv;

	CPKRingBuffer<CPKXFlareSelectorFrame_Mode2> m_oaFrameBuffer;
};





#endif


