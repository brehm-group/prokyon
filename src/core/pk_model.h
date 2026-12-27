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
#define PK_PARAMETER_TYPE_INTEGER     2
#define PK_PARAMETER_TYPE_REAL        3
#define PK_PARAMETER_TYPE_STRING      4
#define PK_PARAMETER_TYPE_BOOLEAN     5
#define PK_PARAMETER_TYPE_FLAG        6
#define PK_PARAMETER_TYPE_INTARRAY    7
#define PK_PARAMETER_TYPE_REALARRAY   8





inline const char* PKModelParameterTypeString( int type ) {
	switch( type ) {
		case PK_PARAMETER_TYPE_VOID:       return "Void";
		case PK_PARAMETER_TYPE_INTEGER:    return "Integer";
		case PK_PARAMETER_TYPE_REAL:       return "Real";
		case PK_PARAMETER_TYPE_STRING:     return "String";
		case PK_PARAMETER_TYPE_BOOLEAN:    return "Boolean";
		case PK_PARAMETER_TYPE_FLAG:       return "Flag";
		case PK_PARAMETER_TYPE_INTARRAY:   return "Integer Array";
		case PK_PARAMETER_TYPE_REALARRAY:  return "Real Array";
		case PK_PARAMETER_TYPE_UNKNOWN:    return "Unknown";
		default:                           return "???";
	}
}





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
		if ((m_iType == PK_PARAMETER_TYPE_INTARRAY) && (m_oValue.m_pValuePointer != NULL)) {
			delete (std::vector<int>*)m_oValue.m_pValuePointer;
			m_oValue.m_pValuePointer = NULL;
		}
		if ((m_iType == PK_PARAMETER_TYPE_REALARRAY) && (m_oValue.m_pValuePointer != NULL)) {
			delete (std::vector<double>*)m_oValue.m_pValuePointer;
			m_oValue.m_pValuePointer = NULL;
		}
	}


	PK_INT_TYPE & Integer() {
		if (m_iType != PK_PARAMETER_TYPE_INTEGER) {
			pkprintf_err( "\nCPKModelParameterValue::Integer(): Error: Type is %s instead of Integer.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return m_oValue.m_iValueInteger;
	}


	PK_INT_TYPE ConstInteger() const {
		if (m_iType != PK_PARAMETER_TYPE_INTEGER) {
			pkprintf_err( "\nCPKModelParameterValue::ConstInteger(): Error: Type is %s instead of Integer.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return m_oValue.m_iValueInteger;
	}


	double & Real() {
		if (m_iType != PK_PARAMETER_TYPE_REAL) {
			pkprintf_err( "\nCPKModelParameterValue::Real(): Error: Type is %s instead of Real.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return m_oValue.m_fValueReal;
	}


	double ConstReal() const {
		if (m_iType == PK_PARAMETER_TYPE_REAL)
			return m_oValue.m_fValueReal;
		else if (m_iType == PK_PARAMETER_TYPE_INTEGER)
			return (double)m_oValue.m_iValueInteger;
		else {
			pkprintf_err( "\nCPKModelParameterValue::ConstReal(): Error: Type is %s instead of Real.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
	}


	std::string & String() {
		if (m_iType != PK_PARAMETER_TYPE_STRING) {
			pkprintf_err( "\nCPKModelParameterValue::String(): Error: Type is %s instead of String.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return *(std::string*)m_oValue.m_pValuePointer;
	}


	const std::string & ConstString() const {
		if (m_iType != PK_PARAMETER_TYPE_STRING) {
			pkprintf_err( "\nCPKModelParameterValue::ConstString(): Error: Type is %s instead of String.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return *(std::string*)m_oValue.m_pValuePointer;
	}


	std::string & Flag() {
		if (m_iType != PK_PARAMETER_TYPE_FLAG) {
			pkprintf_err( "\nCPKModelParameterValue::Flag(): Error: Type is %s instead of Flag.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return *(std::string*)m_oValue.m_pValuePointer;
	}


	const std::string & ConstFlag() const {
		if (m_iType != PK_PARAMETER_TYPE_FLAG) {
			pkprintf_err( "\nCPKModelParameterValue::ConstFlag(): Error: Type is %s instead of Flag.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return *(std::string*)m_oValue.m_pValuePointer;
	}


	bool ConstBoolean() const {
		if (m_iType != PK_PARAMETER_TYPE_BOOLEAN) {
			pkprintf_err( "\nCPKModelParameterValue::ConstBoolean(): Error: Type is %s instead of Boolean.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return (m_oValue.m_iValueInteger != 0);
	}


	std::vector<int> ConstIntArray() const {
		if (m_iType != PK_PARAMETER_TYPE_INTARRAY) {
			pkprintf_err( "\nCPKModelParameterValue::ConstIntArray(): Error: Type is %s instead of Integer Array.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return *(std::vector<int>*)m_oValue.m_pValuePointer;
	}


	std::vector<double> ConstRealArray() const {
		if (m_iType != PK_PARAMETER_TYPE_REALARRAY) {
			pkprintf_err( "\nCPKModelParameterValue::ConstRealArray(): Error: Type is %s instead of Real Array.\n\n",
				PKModelParameterTypeString( m_iType ) );
			PKABORT;
		}
		return *(std::vector<double>*)m_oValue.m_pValuePointer;
	}


	/*********************************************************/


	int m_iType;
    union {
		void *m_pValuePointer;
        PK_INT_TYPE m_iValueInteger;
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


	/*********************************************************/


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


	virtual int SetModelInputSection( CPKDatabaseSection *ps ) = 0;


	virtual int QueryModelStatus_Int( const char *s, int idx, int & result ) = 0;


	virtual int QueryModelStatus_Real( const char *s, int idx, double & result ) = 0;


	virtual int QueryModelStatus_String( const char *s, int idx, std::string & result ) = 0;


	virtual int QueryModelStatus_IntArray( const char *s, int idx, std::vector<int> & ia ) = 0;


	virtual int QueryModelStatus_StringArray( const char *s, int idx, std::vector<std::string> & sa ) = 0;


	virtual CPKSnapshot* CreateSnapshot() = 0;


	virtual int LoadSnapshot( CPKSnapshot *s ) = 0;


	virtual int ReceiveCanPredict( int & i ) = 0;


	virtual int Predict() = 0;


	virtual int TrainOnSnapshot() = 0;


	// Called before the instance frees the current snapshot
	virtual void FinishSnapshot() = 0;


	/***********************************************************************************************/


protected:

	CPKInstance & m_IN;
	CPKSystem & m_SYS;

	std::string m_sModelName;

	CPKModelParameter *m_pTempParameter;

	bool m_bParameterBlockOpen;

	bool m_bModelInitialized;

	CPKSnapshot *m_pCurrentSnapshot;
	CPKSnapshot *m_pPreviewSnapshot;

	CPKDatabaseSection *m_pDBModelSection;

	bool m_bPredictEnergy;
	bool m_bPredictStress;

};




#endif


