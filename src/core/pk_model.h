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


#ifndef INC__PK_MODEL_H
#define INC__PK_MODEL_H

// This file must always be the first include
#include "../pk_config.h"


#include "pk_instance.h"

#include <vector>



class CPKSystem;
class CPKDatabaseSection;



#define PK_PARAMETER_TYPE_UNKNOWN     0
#define PK_PARAMETER_TYPE_VOID        1
#define PK_PARAMETER_TYPE_INT         2
#define PK_PARAMETER_TYPE_REAL        3
#define PK_PARAMETER_TYPE_STRING      4
#define PK_PARAMETER_TYPE_BOOL        5
#define PK_PARAMETER_TYPE_FLAG        6
#define PK_PARAMETER_TYPE_INTARRAY    7
#define PK_PARAMETER_TYPE_REALARRAY   8




class CPKModelParameterValue {
public:

	CPKModelParameterValue() : m_iType( PK_PARAMETER_TYPE_UNKNOWN ) {
		m_oValue.m_pValuePointer = NULL;
	}


	~CPKModelParameterValue() {
		if (((m_iType == PK_PARAMETER_TYPE_STRING) || (m_iType == PK_PARAMETER_TYPE_FLAG)) &&
			(m_oValue.m_pValuePointer != NULL)) {
			delete (std::string*)m_oValue.m_pValuePointer;
			m_oValue.m_pValuePointer = NULL;
		}
	}


	int m_iType;
    union {
		void *m_pValuePointer;
        int m_iValueInteger;
        double m_fValueReal;
    } m_oValue;
};




class CPKModelParameter {
public:

	CPKModelParameter() {
	}


	~CPKModelParameter() {
		for (int z=0;z<(int)m_oaValues.size();z++)
			delete m_oaValues[ z ];
		m_oaValues.clear();
	}


	std::string m_sParameterName;
	std::vector<CPKModelParameterValue*> m_oaValues;
};





class CPKModel {
public:

	friend class CPKInstance;



	CPKModel( CPKInstance & inst, CPKSystem & sys );


	virtual ~CPKModel() {
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKModel( const CPKModel & ) = delete;
	CPKModel & operator = ( const CPKModel & ) = delete;


	int GetAtomCount() const;


	CPKSystem* GetSystem() {
		return m_IN.GetSystem();
	}


	const CPKSystem* GetSystem() const {
		return m_IN.GetSystem();
	}


	CPKDatabaseSection* GetDBModelSection() {
		return m_pDBModelSection;
	}


	int SetModelParameter( const char *s );


	int SetModelParameter_Inline( const char *s );


	int SetModelParameter_Int( const char *s, int val );


	int SetModelParameter_Real( const char *s, double val );


	int SetModelParameter_String( const char *s, const char *val );


	int SetModelParameter_Bool( const char *s, bool val );


	int SetModelParameter_Flag( const char *s, const char *val );


	int SetModelParameter_IntArray( const char *s, const std::vector<int> & val );


	int SetModelParameter_RealArray( const char *s, const std::vector<double> & val );


	int SetModelParameter_Block_Begin( const char *s );


	int SetModelParameter_Block_Int( int val );


	int SetModelParameter_Block_Real( double val );


	int SetModelParameter_Block_String( const char *val );


	int SetModelParameter_Block_Bool( bool val );


	int SetModelParameter_Block_Flag( const char *val );


	int SetModelParameter_Block_IntArray( const std::vector<int> & val );


	int SetModelParameter_Block_RealArray( const std::vector<double> & val );


	int SetModelParameter_Block_End();


	int InitializeModel_Before();


	int InitializeModel_After();


	int ReleaseModel_Before();


	int ReleaseModel_After();


	//////////////////////////////////////////////////


	virtual int SetModelParameter_Process() = 0;


	virtual int InitializeModel() = 0;


	virtual int ReleaseModel() = 0;


	virtual int SetPredictEnergy( bool b ) = 0;


	virtual int SetPredictStressTensor( bool b ) = 0;


	virtual int SetEnergyOffset( double e0 ) = 0;


	virtual bool IsEnergyOffsetSet() = 0;


	virtual int ParseModelInputSection( CPKDatabaseSection *ps ) = 0;


	virtual int QueryModelStatus_Int( const char *s, int idx, int *presult ) = 0;


	virtual int QueryModelStatus_Real( const char *s, int idx, double *presult ) = 0;


	virtual int QueryModelStatus_String( const char *s, int idx, std::string *presult ) = 0;


	virtual CPKSnapshot* CreateSnapshot() = 0;


	virtual int LoadSnapshot( CPKSnapshot *s ) = 0;


	virtual int ReceiveCanPredict( int & i ) = 0;


	virtual int Predict() = 0;


	virtual int TrainOnSnapshot() = 0;


protected:

	CPKInstance & m_IN;
	CPKSystem & m_SYS;

	std::string m_sModelName;

	CPKModelParameter *m_pTempParameter;

	bool m_bParameterBlockOpen;

	bool m_bModelInitialized;

	CPKSnapshot *m_pCurrentSnapshot;

	CPKDatabaseSection *m_pDBModelSection;

	bool m_bPredictEnergy;
	bool m_bPredictStress;

};




#endif


