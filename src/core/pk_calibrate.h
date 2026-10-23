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


#ifndef INC__PK_CALIBRATE_H
#define INC__PK_CALIBRATE_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"


#include <vector>




#define PK_CALIBRATE_MODEL_UNKNOWN   0
#define PK_CALIBRATE_MODEL_LINREG    1




class CPKCalibrateSlot_Linear;




class CPKCalibrateSlot {
public:

	CPKCalibrateSlot() {
	}


	virtual ~CPKCalibrateSlot() {
	}


	virtual void AddTrainingPoint( double uncertainty, double error ) = 0;


	virtual void Reset() = 0;


	virtual void PerformFit() = 0;


	virtual void Plot( const char *fname ) = 0;


	virtual double EvaluateForward( double uncertainty ) = 0;


	virtual double EvaluateBackward( double error ) = 0;

};




class CPKCalibrateEngine {
public:

	CPKCalibrateEngine() {
	}


	~CPKCalibrateEngine() {
	}


	void Initialize( int nslots, int model );


	void AddTrainingPoint( int slot, double uncertainty, double error ) {
		m_oaSlots[ slot ]->AddTrainingPoint( uncertainty, error );
	}


	void PerformFit() {
		for (int z=0;z<(int)m_oaSlots.size();z++)
			m_oaSlots[ z ]->PerformFit();
	}


	void Plot( int slot, const char *fname ) {
		m_oaSlots[ slot ]->Plot( fname );
	}


	double EvaluateForward( int slot, double uncertainty ) {
		return m_oaSlots[ slot ]->EvaluateForward( uncertainty );
	}


private:
	std::vector<CPKCalibrateSlot*> m_oaSlots;
};




class CPKCalibrateSlot_Linear : public CPKCalibrateSlot {

public:

	CPKCalibrateSlot_Linear() : CPKCalibrateSlot(), m_fParmOffset( 0.0 ), m_fParmSlope( 0.0 ), m_fR2( 0.0 ) {
	}


	~CPKCalibrateSlot_Linear() {
	}


	void AddTrainingPoint( double uncertainty, double error ) {
		m_ffaData.push_back( std::pair<double,double>( uncertainty, error ) );
	}


	void Reset() {
		m_ffaData.clear();
		m_fParmOffset = 0.0;
		m_fParmSlope = 0.0;
		m_fR2 = 0.0;
	}


	void PerformFit();


	void Plot( const char *fname );


	double EvaluateForward( double uncertainty ) {
		return m_fParmOffset + m_fParmSlope * uncertainty;
	}


	double EvaluateBackward( double error ) {
		UNUSED(error);
		PKABORT;
	}


private:

	std::vector<std::pair<double,double> > m_ffaData;

	double m_fParmOffset;
	double m_fParmSlope;
	double m_fR2;
};




#endif


