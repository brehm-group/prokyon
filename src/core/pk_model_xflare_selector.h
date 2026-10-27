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

		for (int z=0;z<(int)plocal->size();z++)
			if ((*plocal)[ z ] > m_fThresh_Env)
				iaenvs.push_back( z );
	}


private:

	double m_fThresh_Predict;
	double m_fThresh_Env;
};





// This is the "new" approach as suggested by Omid

class CPKXFlareSelector_Mode2 : public CPKXFlareSelector {
public:

	CPKXFlareSelector_Mode2( CPKModel_XFlare & model ) :
			CPKXFlareSelector( model ) {
	}


	~CPKXFlareSelector_Mode2() {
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

		// Do nothing, no training
	}


	bool DecideReferenceCalculation(
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override {

		UNUSED(plocal);
		UNUSED(psor);
		UNUSED(pdtc);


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
		UNUSED(plocal);
		UNUSED(psor);
		UNUSED(pdtc);

		iaenvs.clear();
	}


private:

};





#endif


