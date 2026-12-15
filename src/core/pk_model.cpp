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


const char *GetRevisionInfo_pk_model( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_model() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_model.h"

#include "pk_tools.h"
#include "pk_system.h"




CPKModel::CPKModel( CPKInstance & inst, CPKSystem & sys ) : m_IN( inst ), m_SYS( sys ), m_pTempParameter( NULL ),
		m_bParameterBlockOpen (false ), m_bModelInitialized( false ), m_pCurrentSnapshot( NULL ),
		m_pPreviewSnapshot( NULL ), m_pDBModelSection( NULL ), m_bPredictEnergy( true ), m_bPredictStress( false ) {
}




int CPKModel::InitializeModel_Before() {

	if (m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKModel::InitializeModel_Before(): Error: Model already initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	return PK_SUCCESS;
}




int CPKModel::InitializeModel_After() {

	m_bModelInitialized = true;

	return PK_SUCCESS;
}




int CPKModel::ReleaseModel_Before() {

	return PK_SUCCESS;
}




int CPKModel::ReleaseModel_After() {

	m_bModelInitialized = false;

	return PK_SUCCESS;
}




int CPKModel::GetAtomCount() const {

	return m_IN.GetSystem()->GetAtomCount();
}




int CPKModel::SetModelParameter( const char *s ) {

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter(): Error: A parameter block is still open, it needs to be ended first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	return ret;
}




int CPKModel::SetModelParameter_Inline( const char *s ) {

	UNUSED(s);

	m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Inline(): Error: Not yet implemented.\n\n" );
	return PK_ERR_NOT_IMPLEMENTED;
}




int CPKModel::SetModelParameter_Int( const char *s, int val ) {

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Int(): Error: A parameter block is still open, it needs to be ended first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_INTEGER;
	mpv->m_oValue.m_iValueInteger = val;

	m_pTempParameter->m_oaValues.push_back( mpv );

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	return ret;
}




int CPKModel::SetModelParameter_Real( const char *s, double val ) {

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Real(): Error: A parameter block is still open, it needs to be ended first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_REAL;
	mpv->m_oValue.m_fValueReal = val;

	m_pTempParameter->m_oaValues.push_back( mpv );

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	return ret;
}




int CPKModel::SetModelParameter_String( const char *s, const char *val ) {

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_String(): Error: A parameter block is still open, it needs to be ended first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_STRING;
	std::string *pstr = new std::string();
	*pstr = val;
	mpv->m_oValue.m_pValuePointer = (void*)pstr;

	m_pTempParameter->m_oaValues.push_back( mpv );

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	return ret;
}




int CPKModel::SetModelParameter_Bool( const char *s, bool val ) {

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Bool(): Error: A parameter block is still open, it needs to be ended first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_BOOLEAN;
	mpv->m_oValue.m_iValueInteger = val ? 1 : 0;

	m_pTempParameter->m_oaValues.push_back( mpv );

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	return ret;
}




int CPKModel::SetModelParameter_Flag( const char *s, const char *val ) {

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Flag(): Error: A parameter block is still open, it needs to be ended first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_FLAG;
	std::string *pstr = new std::string();
	*pstr = val;
	mpv->m_oValue.m_pValuePointer = (void*)pstr;

	m_pTempParameter->m_oaValues.push_back( mpv );

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	return ret;
}




int CPKModel::SetModelParameter_IntArray( const char *s, const std::vector<int> & val ) {

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_IntArray(): Error: A parameter block is still open, it needs to be ended first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_INTARRAY;
	std::vector<int> *pia = new std::vector<int>();
	pia->assign( val.begin(), val.end() );
	mpv->m_oValue.m_pValuePointer = (void*)pia;

	m_pTempParameter->m_oaValues.push_back( mpv );

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	return ret;
}




int CPKModel::SetModelParameter_RealArray( const char *s, const std::vector<double> & val ) {

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_RealArray(): Error: A parameter block is still open, it needs to be ended first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_REALARRAY;
	std::vector<double> *pfa = new std::vector<double>();
	pfa->assign( val.begin(), val.end() );
	mpv->m_oValue.m_pValuePointer = (void*)pfa;

	m_pTempParameter->m_oaValues.push_back( mpv );

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	return ret;
}




int CPKModel::SetModelParameter_Block_Begin( const char *s ) {

	if (m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Begin(): Error: Parameter block already open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter != NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Begin(): Error: m_pTempParameter != NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pTempParameter = new CPKModelParameter();
	m_pTempParameter->m_sParameterName = s;

	m_bParameterBlockOpen = true;

	return PK_SUCCESS;
}




int CPKModel::SetModelParameter_Block_Int( int val ) {

	if (!m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Int(): Error: No parameter block is open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Int(): Error: m_pTempParameter == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_INTEGER;
	mpv->m_oValue.m_iValueInteger = val;

	m_pTempParameter->m_oaValues.push_back( mpv );

	return PK_SUCCESS;
}




int CPKModel::SetModelParameter_Block_Real( double val ) {

	if (!m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Real(): Error: No parameter block is open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Real(): Error: m_pTempParameter == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_REAL;
	mpv->m_oValue.m_fValueReal = val;

	m_pTempParameter->m_oaValues.push_back( mpv );

	return PK_SUCCESS;
}




int CPKModel::SetModelParameter_Block_String( const char *val ) {

	if (!m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_String(): Error: No parameter block is open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_String(): Error: m_pTempParameter == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_STRING;
	std::string *pstr = new std::string();
	*pstr = val;
	mpv->m_oValue.m_pValuePointer = (void*)pstr;

	m_pTempParameter->m_oaValues.push_back( mpv );

	return PK_SUCCESS;
}




int CPKModel::SetModelParameter_Block_Bool( bool val ) {

	if (!m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Bool(): Error: No parameter block is open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Bool(): Error: m_pTempParameter == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_BOOLEAN;
	mpv->m_oValue.m_iValueInteger = val ? 1 : 0;

	m_pTempParameter->m_oaValues.push_back( mpv );

	return PK_SUCCESS;
}




int CPKModel::SetModelParameter_Block_Flag( const char *val ) {

	if (!m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Flag(): Error: No parameter block is open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_Flag(): Error: m_pTempParameter == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_FLAG;
	std::string *pstr = new std::string();
	*pstr = val;
	mpv->m_oValue.m_pValuePointer = (void*)pstr;

	m_pTempParameter->m_oaValues.push_back( mpv );

	return PK_SUCCESS;
}




int CPKModel::SetModelParameter_Block_IntArray( const std::vector<int> & val ) {

	if (!m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_IntArray(): Error: No parameter block is open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_IntArray(): Error: m_pTempParameter == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_INTARRAY;
	std::vector<int> *pia = new std::vector<int>();
	pia->assign( val.begin(), val.end() );
	mpv->m_oValue.m_pValuePointer = (void*)pia;

	m_pTempParameter->m_oaValues.push_back( mpv );

	return PK_SUCCESS;
}




int CPKModel::SetModelParameter_Block_RealArray( const std::vector<double> & val ) {

	if (!m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_RealArray(): Error: No parameter block is open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_RealArray(): Error: m_pTempParameter == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	CPKModelParameterValue *mpv = new CPKModelParameterValue();
	mpv->m_iType = PK_PARAMETER_TYPE_REALARRAY;
	std::vector<double> *pfa = new std::vector<double>();
	pfa->assign( val.begin(), val.end() );
	mpv->m_oValue.m_pValuePointer = (void*)pfa;

	m_pTempParameter->m_oaValues.push_back( mpv );

	return PK_SUCCESS;
}




int CPKModel::SetModelParameter_Block_End() {

	if (!m_bParameterBlockOpen) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_End(): Error: No parameter block is open.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pTempParameter == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel::SetModelParameter_Block_End(): Error: m_pTempParameter == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	int ret = SetModelParameter_Process();

	delete m_pTempParameter;
	m_pTempParameter = NULL;

	m_bParameterBlockOpen = false;

	return ret;
}













