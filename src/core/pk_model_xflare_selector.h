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
######        2024 - 2027                                           ######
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



// The arguments pfrcerr, plocal, psor, pdtc of the methods below are per-atom vectors of the current frame:
// the real force error (per-component RMS), the local uncertainty, and the SOR and DTC uncertainties.
// NULL means "not available". The trigger gets paalocal, the local uncertainty of every kernel
// (one vector per kernel); an environment selector gets plocal, the local uncertainty of its own kernel.




class CPKXFlareSelectorFrame {
public:

	CPKXFlareSelectorFrame( const std::vector<double> & loc, const std::vector<double> & realerr ) :
		m_faLocalUncertainty( loc ), m_faRealError( realerr ) {
	}


	std::vector<double> m_faLocalUncertainty;
	std::vector<double> m_faRealError;
};





// Per-atom factors c_a = sum( err_a^2 ) / sum( local_a ) over the last reference frames,
// which scale the local uncertainty to a squared force error.

class CPKXFlareLocalCalibration {
public:

	CPKXFlareLocalCalibration( CPKModel_XFlare & model, int nhistory ) : m_Model( model ) {
		m_oaFrameBuffer.SetDepth( nhistory );
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKXFlareLocalCalibration( const CPKXFlareLocalCalibration & ) = delete;
	CPKXFlareLocalCalibration & operator = ( const CPKXFlareLocalCalibration & ) = delete;


	void Push( const std::vector<double> & loc, const std::vector<double> & realerr ) {
		m_oaFrameBuffer.Push( CPKXFlareSelectorFrame( loc, realerr ) );
	}


	int GetEntries() const {
		return m_oaFrameBuffer.GetEntries();
	}


	// Over the entries from "first" on (0 = the newest); c_a = 0 where the summed local uncertainty
	// vanishes (e.g. an atom without neighbors)
	void ScaleFactorsPerAtom( std::vector<double> & c, int first ) const;


	// One factor per species, fitted on a single frame; used while there are no past reference frames
	static void ScaleFactorsPerSpecies( const CPKModel_XFlare & model, std::vector<double> & c,
		const std::vector<double> & loc, const std::vector<double> & realerr );


private:

	CPKModel_XFlare & m_Model;

	CPKRingBuffer<CPKXFlareSelectorFrame> m_oaFrameBuffer;
};





// This is the parent class for all reference calculation triggers (one per model)

class CPKXFlareTrigger {
public:

	explicit CPKXFlareTrigger( CPKModel_XFlare & model ) : m_Model( model ), m_iNRef( 0 ) {
	}


	virtual ~CPKXFlareTrigger() {
	}


	// Called after every reference step with a prediction, also after those the trigger did not request
	virtual void ProcessReferenceFrame(
		const std::vector<double> *pfrcerr,
		const std::vector<std::vector<double> > *paalocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) = 0;


	virtual bool DecideReferenceCalculation(
		const std::vector<std::vector<double> > *paalocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) = 0;


	// The force RMSE estimated in the last decision in kJ mol^-1 Angstrom^-1, -1 for a trigger without an estimate
	virtual double GetEstimatedRMSE() const {
		return -1.0;
	}


	// The run state that the history replay of a restart does not rebuild, as a <Trigger> section of the state file
	virtual void WriteState( FILE *a ) const {
		UNUSED(a);
	}


	// Called after the history replay; pt is NULL without a <Trigger> section
	virtual void RestoreState( CPKDatabaseSection *pt ) {
		UNUSED(pt);
	}


protected:

	CPKModel_XFlare & m_Model;

	int m_iNRef;
};





// Reference calculation when the largest local uncertainty over all atoms and kernels exceeds the threshold ("max_local")

class CPKXFlareTrigger_MaxLocal : public CPKXFlareTrigger {
public:

	CPKXFlareTrigger_MaxLocal( CPKModel_XFlare & model, double thresh ) :
			CPKXFlareTrigger( model ), m_fThreshold( thresh ) {
	}


	~CPKXFlareTrigger_MaxLocal() {
	}


	void ProcessReferenceFrame(
			const std::vector<double> *pfrcerr,
			const std::vector<std::vector<double> > *paalocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override {

		UNUSED(pfrcerr);
		UNUSED(paalocal);
		UNUSED(psor);
		UNUSED(pdtc);

		m_iNRef++;
	}


	bool DecideReferenceCalculation(
			const std::vector<std::vector<double> > *paalocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override {

		UNUSED(psor);
		UNUSED(pdtc);

		if (paalocal == NULL) {
			m_Model.m_IN.pkiprintf_err( "\nCPKXFlareTrigger_MaxLocal::DecideReferenceCalculation(): Error: paalocal == NULL.\n\n" );
			PKABORT;
		}

		for (int z=0;z<(int)paalocal->size();z++)
			for (int z2=0;z2<(int)(*paalocal)[ z ].size();z2++)
				if ((*paalocal)[ z ][ z2 ] > m_fThreshold)
					return true;

		return false;
	}


private:

	double m_fThreshold;
};





// Sums ( rmsl / thresh )^p over the steps since the last reference step, with rmsl = sqrt( mean_a( s_a ) ),
// and requests a reference calculation when the sum reaches "interval" ("rms_local").
// s_a is the mean of the kernels' estimates c_k,a * local_k,a of err_a^2, with c_k,a fitted per kernel.

class CPKXFlareTrigger_RMScaledLocal : public CPKXFlareTrigger {
public:

	CPKXFlareTrigger_RMScaledLocal(
			CPKModel_XFlare & model,
			int nhistory,
			double thresh,
			double interval,
			double expo
		) : CPKXFlareTrigger( model ), m_iNHistory( nhistory ), m_fThreshold( thresh ), m_fInterval( interval ),
			m_fExponent( expo ), m_fAccRMSL( 0.0 ), m_fLastRMSL( -1.0 ) {
	}


	~CPKXFlareTrigger_RMScaledLocal() {
		for (int z=0;z<(int)m_oaCalibrations.size();z++)
			delete m_oaCalibrations[ z ];
		m_oaCalibrations.clear();
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKXFlareTrigger_RMScaledLocal( const CPKXFlareTrigger_RMScaledLocal & ) = delete;
	CPKXFlareTrigger_RMScaledLocal & operator = ( const CPKXFlareTrigger_RMScaledLocal & ) = delete;


	void ProcessReferenceFrame(
			const std::vector<double> *pfrcerr,
			const std::vector<std::vector<double> > *paalocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override;


	bool DecideReferenceCalculation(
			const std::vector<std::vector<double> > *paalocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override;


	double GetEstimatedRMSE() const override {
		return m_fLastRMSL;
	}


	void WriteState( FILE *a ) const override;


	void RestoreState( CPKDatabaseSection *pt ) override;


private:

	// One per kernel, created at the first reference step (the kernels are not known yet when the trigger is created)
	std::vector<CPKXFlareLocalCalibration*> m_oaCalibrations;

	int m_iNHistory;

	double m_fThreshold;
	double m_fInterval;
	double m_fExponent; // The exponent "p" in Omid's derivation
	double m_fAccRMSL;  // The accumulated ( rmsl / thresh )^p since the last reference step
	double m_fLastRMSL; // The rmsl of the last decision, only for the output
};





// This is the purely virtual parent class for all environment selectors (one per kernel)

class CPKXFlareSelector {
public:

	CPKXFlareSelector( CPKModel_XFlare & model, double thresh, int max_nenvs, double high_error_thresh, int high_error_nmax ) :
			m_Model( model ), m_iNRef( 0 ), m_fThreshold( thresh ), m_iMaxNEnvs( max_nenvs ),
			m_iHighErrorEnvs( high_error_nmax ), m_fHighErrorEnvThresh( high_error_thresh ) {
	}


	virtual ~CPKXFlareSelector() {
	}


	// Called after every reference step with a prediction
	virtual void ProcessReferenceFrame(
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) = 0;


	// Per-atom score of the current reference frame
	virtual void ComputeScores(
		std::vector<double> & score,
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	) = 0;


	// The per-atom scale factors c_a of the scores, empty if the selector does not scale
	virtual void ScaleFactorsPerAtom( std::vector<double> & c ) const {
		c.clear();
	}


	// ComputeScores(), then SelectByScore() with this kernel's env_thresh and env_add_max
	void SelectEnvironmentsToAdd(
		std::vector<int> & iaenvs,
		const std::vector<double> *pfrcerr,
		const std::vector<double> *plocal,
		const std::vector<double> *psor,
		const std::vector<double> *pdtc
	);


	// The high-error atoms, then the atoms with score > 0 and score >= thresh by decreasing score,
	// at most max_nenvs of them (0 = no limit). Uncertain atoms already in the high-error list do
	// not count towards max_nenvs. thresh = 0 and max_nenvs = 0 select only the high-error atoms.
	static void SelectByScore(
		std::vector<int> & iaenvs,
		const std::vector<double> & score,
		double thresh,
		int max_nenvs,
		const std::vector<int> & high_err_atoms
	);


	// The atoms with err > thresh (all atoms if thresh <= 0) by decreasing error, at most nmax of them
	// (none if nmax = 0)
	static void SelectHighErrorAtoms(
		std::vector<int> & atoms,
		const std::vector<double> & err,
		double thresh,
		int nmax
	);


protected:

	CPKModel_XFlare & m_Model;

	int m_iNRef;

	double m_fThreshold;
	int m_iMaxNEnvs;

	int m_iHighErrorEnvs; // How many high-error atom environments to add at max
	double m_fHighErrorEnvThresh; // Threshold for high-error atom environments
};





// The raw local uncertainty ("raw_local")

class CPKXFlareSelector_RawLocal : public CPKXFlareSelector {
public:

	CPKXFlareSelector_RawLocal( CPKModel_XFlare & model, double thresh, int max_nenvs, double high_error_thresh, int high_error_nmax ) :
			CPKXFlareSelector( model, thresh, max_nenvs, high_error_thresh, high_error_nmax ) {
	}


	~CPKXFlareSelector_RawLocal() {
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
	}


	void ComputeScores(
			std::vector<double> & score,
			const std::vector<double> *pfrcerr,
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override {

		UNUSED(pfrcerr);
		UNUSED(psor);
		UNUSED(pdtc);

		if (plocal == NULL) {
			m_Model.m_IN.pkiprintf_err( "\nCPKXFlareSelector_RawLocal::ComputeScores(): Error: plocal == NULL.\n\n" );
			PKABORT;
		}

		score = *plocal;
	}
};





// sqrt( c_a * local_a ) in kJ mol^-1 Angstrom^-1, with c_a fitted over the last reference frames ("scaled_local").
// Without past reference frames, c is fitted per species on the current frame.

class CPKXFlareSelector_ScaledLocal : public CPKXFlareSelector {
public:

	CPKXFlareSelector_ScaledLocal( CPKModel_XFlare & model, int nhistory, double thresh, int max_nenvs, double high_error_thresh, int high_error_nmax ) :
			CPKXFlareSelector( model, thresh, max_nenvs, high_error_thresh, high_error_nmax ), m_Calibration( model, nhistory + 1 ) {
	}


	~CPKXFlareSelector_ScaledLocal() {
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKXFlareSelector_ScaledLocal( const CPKXFlareSelector_ScaledLocal & ) = delete;
	CPKXFlareSelector_ScaledLocal & operator = ( const CPKXFlareSelector_ScaledLocal & ) = delete;


	void ProcessReferenceFrame(
			const std::vector<double> *pfrcerr,
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override;


	void ComputeScores(
			std::vector<double> & score,
			const std::vector<double> *pfrcerr,
			const std::vector<double> *plocal,
			const std::vector<double> *psor,
			const std::vector<double> *pdtc
		) override;


	// The c_a of ComputeScores() over the past reference frames, empty before the first one
	// (ComputeScores() then fits c per species on the current frame)
	void ScaleFactorsPerAtom( std::vector<double> & c ) const override {
		m_Calibration.ScaleFactorsPerAtom( c, 1 );
	}


private:

	// The current frame plus nhistory past reference frames; the current frame does not enter c_a
	CPKXFlareLocalCalibration m_Calibration;
};





#endif


