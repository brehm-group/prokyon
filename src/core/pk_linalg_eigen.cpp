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


const char *GetRevisionInfo_pk_linalg_eigen( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_linalg_eigen() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}


#include "pk_linalg_eigen.h"
#include "pk_timing.h"
#include "pk_memlog.h"
#include "pk_instance.h"


#ifdef _MSC_VER	

	#pragma warning(disable:4127) // Warning "Bedingter Ausdruck ist konstant"

#endif


#include "../../contrib/Eigen/Dense"

#include <algorithm>
#include <numeric> // Iota
#include <iostream>


class CPKMatrixD_Eigen;





CPKVectorD_Eigen::CPKVectorD_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_VEC_OTHER ) 
	#endif
{
	m_pVector = new Eigen::VectorXd();
}




CPKVectorD_Eigen::CPKVectorD_Eigen( const CPKVectorD_Eigen & vec ) : m_IN( vec.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( vec.m_iMemLogID ) 
	#endif
{
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)vec.m_pVector)->rows()*sizeof(double) );
	m_pVector = new Eigen::VectorXd( *(Eigen::VectorXd*)vec.m_pVector );
}




#ifdef PK_MEMLOG
	CPKVectorD_Eigen::CPKVectorD_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst ), m_iMemLogID( id.m_iID ) {
		m_pVector = new Eigen::VectorXd();
	}
#endif




CPKVectorD_Eigen::CPKVectorD_Eigen( CPKInstance & inst, int n ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_VEC_OTHER ) 
	#endif
{
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)n*sizeof(double) );
	m_pVector = new Eigen::VectorXd( n );
}




#ifdef PK_MEMLOG
	CPKVectorD_Eigen::CPKVectorD_Eigen( CPKInstance & inst, int n, CPKMemLogID id ) : m_IN( inst ), m_iMemLogID( id.m_iID ) {
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)n*sizeof(double) );
		m_pVector = new Eigen::VectorXd( n );
	}
#endif




CPKVectorD_Eigen::~CPKVectorD_Eigen() {
	if (m_pVector != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
		delete (Eigen::VectorXd*)m_pVector;
		m_pVector = NULL;
	}
}




CPKVectorD_Eigen & CPKVectorD_Eigen::operator = ( const CPKVectorD_Eigen & vec ) {
	if (m_pVector == NULL) {
		m_IN.pkiprintf_err( "\nCPKVectorD_Eigen::operator =: Error: m_pVector == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	*(Eigen::VectorXd*)m_pVector = *(Eigen::VectorXd*)vec.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	return *this;
}




CPKVectorD_Eigen::CPKVectorD_Eigen( CPKVectorD_Eigen && vec ) noexcept : m_IN( vec.m_IN ) {
	m_pVector = vec.m_pVector;
	vec.m_pVector = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = vec.m_iMemLogID;
		vec.m_iMemLogID = PK_MEMLOG_VEC_OTHER;
	#endif
}




CPKVectorD_Eigen & CPKVectorD_Eigen::operator = ( CPKVectorD_Eigen && vec ) noexcept {
	if (this != &vec) {
		if (m_pVector != NULL) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
			delete (Eigen::VectorXd*)m_pVector;
		}
		PK_MEMLOG_FREE_VAR( vec.m_iMemLogID, ((Eigen::VectorXd*)vec.m_pVector)->rows()*sizeof(double) );
		m_pVector = vec.m_pVector;
		vec.m_pVector = nullptr;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	}
	return *this;
}




void CPKVectorD_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		m_iMemLogID = id;
	#else
		UNUSED(id);
	#endif
}




void CPKVectorD_Eigen::Resize( int n ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	//*(Eigen::VectorXd*)m_pVector = Eigen::VectorXd( n );
	((Eigen::VectorXd*)m_pVector)->resize( n );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
}




void CPKVectorD_Eigen::Clear() {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	((Eigen::VectorXd*)m_pVector)->resize( 0 );
}




double & CPKVectorD_Eigen::operator () ( int n ) {
	return (*(Eigen::VectorXd*)m_pVector)( n );
}




double CPKVectorD_Eigen::operator () ( int n ) const {
	return (*(Eigen::VectorXd*)m_pVector)( n );
}




void CPKVectorD_Eigen::ConservativeResize( int n ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	((Eigen::VectorXd*)m_pVector)->conservativeResize( n );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
}




int CPKVectorD_Eigen::GetDim() const {
	return (int)((Eigen::VectorXd*)m_pVector)->rows();
}




CPKVectorD_Eigen CPKVectorD_Eigen::GetSegment( int i, int n ) const {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = ((Eigen::VectorXd*)m_pVector)->segment( i, n );
	PK_MEMLOG_ALLOCATE_VAR( tmp.m_iMemLogID, ((Eigen::VectorXd*)tmp.m_pVector)->rows()*sizeof(double) );
	return tmp;
}




void CPKVectorD_Eigen::AssignSegment( const CPKVectorD_Eigen & v, int n, int isrc, int idst ) {
	((Eigen::VectorXd*)m_pVector)->segment( idst, n ) =
		((Eigen::VectorXd*)v.m_pVector)->segment( isrc, n );
}




void CPKVectorD_Eigen::Print( int maxentries, const char *fname, const char *title, double factor ) const {
	FILE *f;
	int n1, n2, i;
	if (fname != NULL) {
		f = fopen( fname, "a+b" );
		if (f == NULL) {
			m_IN.pkiprintf_err( "\nCPKVectorD_Eigen::Print(): Error: Could not open \"%s\" for writing.\n\n", fname );
			PKABORT;
		}
		if (title != NULL)
			fprintf( f, "\n##########  %s (Vector %d)", title, GetDim() );
		else
			fprintf( f, "\n##########  Vector %d", GetDim() );
		if (factor != 1.0)
			fprintf( f, "  [Factor %f]", factor );
		fprintf( f, "  ##########\n" );
	} else
		f = stdout;
	if ((maxentries < 1) || (GetDim() < maxentries)) {
		n1 = GetDim();
		n2 = 0;
	} else {
		n1 = maxentries/2;
		n2 = maxentries/2;
	}
	for (i=0;i<n1;i++)
		fprintf( f, "  %13E", (*this)( i ) * factor );
	if (n2 != 0) {
		fprintf( f, "  ..." );
		for (i=0;i<n2;i++)
			fprintf( f, "  %13E", (*this)( i+GetDim()-n2 ) * factor );
	}
	fprintf( f, "\n" );
	if (f != stdout)
		fclose( f );
}




CPKVectorD_Eigen CPKVectorD_Eigen::Zero( CPKInstance & inst, int n ) {
	CPKVectorD_Eigen tmp( inst );
	*(Eigen::VectorXd*)tmp.m_pVector = Eigen::VectorXd::Zero( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKVectorD_Eigen::Unset( CPKInstance & inst, int n ) {
	CPKVectorD_Eigen tmp( inst );
	*(Eigen::VectorXd*)tmp.m_pVector = Eigen::VectorXd( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKVectorD_Eigen::Ones( CPKInstance & inst, int n ) {
	CPKVectorD_Eigen tmp( inst );
	*(Eigen::VectorXd*)tmp.m_pVector = Eigen::VectorXd::Ones( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKVectorD_Eigen::Constant( CPKInstance & inst, int n, double f ) {
	CPKVectorD_Eigen tmp( inst );
	*(Eigen::VectorXd*)tmp.m_pVector = Eigen::VectorXd::Constant( n, f );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*sizeof(double) );
	return tmp;
}











CPKVectorC_Eigen::CPKVectorC_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_VEC_OTHER ) 
	#endif
{
	m_pVector = new Eigen::VectorXcd();
}




CPKVectorC_Eigen::CPKVectorC_Eigen( const CPKVectorC_Eigen & vec ) : m_IN( vec.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( vec.m_iMemLogID ) 
	#endif
{
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)vec.m_pVector)->rows()*2*sizeof(double) );
	m_pVector = new Eigen::VectorXcd( *(Eigen::VectorXcd*)vec.m_pVector );
}




#ifdef PK_MEMLOG
	CPKVectorC_Eigen::CPKVectorC_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst ), m_iMemLogID( id.m_iID ) {
		m_pVector = new Eigen::VectorXcd();
	}
#endif




CPKVectorC_Eigen::CPKVectorC_Eigen( CPKInstance & inst, int n ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_VEC_OTHER ) 
	#endif
{
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)n*2*sizeof(double) );
	m_pVector = new Eigen::VectorXcd( n );
}




#ifdef PK_MEMLOG
	CPKVectorC_Eigen::CPKVectorC_Eigen( CPKInstance & inst, int n, CPKMemLogID id ) : m_IN( inst ), m_iMemLogID( id.m_iID ) {
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)n*2*sizeof(double) );
		m_pVector = new Eigen::VectorXcd( n );
	}
#endif




CPKVectorC_Eigen::~CPKVectorC_Eigen() {
	if (m_pVector != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
		delete (Eigen::VectorXcd*)m_pVector;
		m_pVector = NULL;
	}
}




CPKVectorC_Eigen & CPKVectorC_Eigen::operator = ( const CPKVectorC_Eigen & vec ) {
	if (m_pVector == NULL) {
		m_IN.pkiprintf_err( "\nCPKVectorC_Eigen::operator =: Error: m_pVector == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
	*(Eigen::VectorXcd*)m_pVector = *(Eigen::VectorXcd*)vec.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
	return *this;
}




CPKVectorC_Eigen::CPKVectorC_Eigen( CPKVectorC_Eigen && vec ) noexcept : m_IN( vec.m_IN ) {
	m_pVector = vec.m_pVector;
	vec.m_pVector = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = vec.m_iMemLogID;
		vec.m_iMemLogID = PK_MEMLOG_VEC_OTHER;
	#endif
}




CPKVectorC_Eigen & CPKVectorC_Eigen::operator = ( CPKVectorC_Eigen && vec ) noexcept {
	if (this != &vec) {
		if (m_pVector != NULL) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
			delete (Eigen::VectorXcd*)m_pVector;
		}
		PK_MEMLOG_FREE_VAR( vec.m_iMemLogID, ((Eigen::VectorXcd*)vec.m_pVector)->rows()*2*sizeof(double) );
		m_pVector = vec.m_pVector;
		vec.m_pVector = nullptr;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
	}
	return *this;
}




void CPKVectorC_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		m_iMemLogID = id;
	#else
		UNUSED(id);
	#endif
}




void CPKVectorC_Eigen::Resize( int n ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
	*(Eigen::VectorXcd*)m_pVector = Eigen::VectorXcd( n );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
}




std::complex<double> & CPKVectorC_Eigen::operator () ( int n ) {
	return (*(Eigen::VectorXcd*)m_pVector)( n );
}




std::complex<double> CPKVectorC_Eigen::operator () ( int n ) const {
	return (*(Eigen::VectorXcd*)m_pVector)( n );
}




int CPKVectorC_Eigen::GetDim() const {
	return (int)((Eigen::VectorXcd*)m_pVector)->rows();
}




CPKVectorC_Eigen CPKVectorC_Eigen::Zero( CPKInstance & inst, int n ) {
	CPKVectorC_Eigen tmp( inst );
	*(Eigen::VectorXcd*)tmp.m_pVector = Eigen::VectorXcd::Zero( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*2*sizeof(double) );
	return tmp;
}




CPKVectorC_Eigen CPKVectorC_Eigen::Unset( CPKInstance & inst, int n ) {
	CPKVectorC_Eigen tmp( inst );
	*(Eigen::VectorXcd*)tmp.m_pVector = Eigen::VectorXcd( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*2*sizeof(double) );
	return tmp;
}













CPKMatrixD_Eigen::CPKMatrixD_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	m_pMatrix = new Eigen::MatrixXd();
}




CPKMatrixD_Eigen::CPKMatrixD_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pMatrix = new Eigen::MatrixXd();
}




CPKMatrixD_Eigen::CPKMatrixD_Eigen( const CPKMatrixD_Eigen & mat ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( mat.m_iMemLogID )
	#endif
{
	m_pMatrix = new Eigen::MatrixXd( *(Eigen::MatrixXd*)mat.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
}




#ifdef PK_MEMLOG
	CPKMatrixD_Eigen::CPKMatrixD_Eigen( const CPKMatrixD_Eigen & mat, CPKMemLogID id ) : m_IN( mat.m_IN )
		, m_iMemLogID( id.m_iID ) {
		m_pMatrix = new Eigen::MatrixXd( *(Eigen::MatrixXd*)mat.m_pMatrix );
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	}
#endif




CPKMatrixD_Eigen::CPKMatrixD_Eigen( CPKInstance & inst, int r, int c ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	m_pMatrix = new Eigen::MatrixXd( r, c );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(double) );
}




#ifdef PK_MEMLOG
	CPKMatrixD_Eigen::CPKMatrixD_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id ) : m_IN( inst ), m_iMemLogID( id.m_iID ) {
		m_pMatrix = new Eigen::MatrixXd( r, c );
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(double) );
	}
#endif




CPKMatrixD_Eigen::CPKMatrixD_Eigen( CPKMatrixD_Eigen && mat ) noexcept : m_IN( mat.m_IN ) {
	m_pMatrix = mat.m_pMatrix;
	mat.m_pMatrix = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = mat.m_iMemLogID;
		mat.m_iMemLogID = PK_MEMLOG_MAT_OTHER;
	#endif
}




CPKMatrixD_Eigen::~CPKMatrixD_Eigen() {
	if (m_pMatrix != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
		delete (Eigen::MatrixXd*)m_pMatrix;
		m_pMatrix = NULL;
	}
}




CPKMatrixD_Eigen & CPKMatrixD_Eigen::operator = ( const CPKMatrixD_Eigen & mat ) {
	if (m_pMatrix == NULL) {
		m_IN.pkiprintf_err( "\nCPKMatrixD_Eigen::operator =: Error: m_pMatrix == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)m_pMatrix = *(Eigen::MatrixXd*)mat.m_pMatrix;
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	return *this;
}




CPKMatrixD_Eigen & CPKMatrixD_Eigen::operator = ( CPKMatrixD_Eigen && mat ) noexcept {
	if (this != &mat) {
		if (m_pMatrix != NULL) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
			delete (Eigen::MatrixXd*)m_pMatrix;
		}
		PK_MEMLOG_FREE_VAR( mat.m_iMemLogID, ((Eigen::MatrixXd*)mat.m_pMatrix)->rows() * ((Eigen::MatrixXd*)mat.m_pMatrix)->cols()*sizeof(double) );
		m_pMatrix = mat.m_pMatrix;
		mat.m_pMatrix = nullptr;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	}
	return *this;
}




void CPKMatrixD_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		m_iMemLogID = id;
	#else
		UNUSED(id);
	#endif
}




void CPKMatrixD_Eigen::Resize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)m_pMatrix = Eigen::MatrixXd( r, c );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
}




double & CPKMatrixD_Eigen::operator () ( int r, int c ) {
	return (*(Eigen::MatrixXd*)m_pMatrix)( r, c );
}




double CPKMatrixD_Eigen::operator () ( int r, int c ) const {
	return (*(Eigen::MatrixXd*)m_pMatrix)( r, c );
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::GetBlock( int r, int c, int nr, int nc ) const {
	PK_TIMER_START_4( LINALG_AssignBlock );
	CPKMatrixD_Eigen tmp( m_IN, nr, nc );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = ((Eigen::MatrixXd*)m_pMatrix)->block( r, c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
	return tmp;
}




void CPKMatrixD_Eigen::AssignBlock( const CPKMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXd*)m_pMatrix)->block( dst_r, dst_c, nr, nc ) =
		((Eigen::MatrixXd*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




void CPKMatrixD_Eigen::AddBlock( const CPKMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	PK_TIMER_START_4( LINALG_AddBlock );
	((Eigen::MatrixXd*)m_pMatrix)->block( dst_r, dst_c, nr, nc ) +=
		((Eigen::MatrixXd*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AddBlock );
}




void CPKMatrixD_Eigen::AssignBlock_T( const CPKMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXd*)m_pMatrix)->block( dst_r, dst_c, nc, nr ) =
		((Eigen::MatrixXd*)src.m_pMatrix)->block( src_r, src_c, nr, nc ).transpose();
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




void CPKMatrixD_Eigen::AssignBlock_Scale( const CPKMatrixD_Eigen & src, double scale, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXd*)m_pMatrix)->block( dst_r, dst_c, nr, nc ) =
		scale * ((Eigen::MatrixXd*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




void CPKMatrixD_Eigen::AssignRow( const CPKMatrixD_Eigen & src, int src_r, int dst_r ) {
	((Eigen::MatrixXd*)m_pMatrix)->row( dst_r ) = ((Eigen::MatrixXd*)src.m_pMatrix)->row( src_r );
}




void CPKMatrixD_Eigen::AssignRow_Scale( const CPKMatrixD_Eigen & src, double scale, int src_r, int dst_r ) {
	((Eigen::MatrixXd*)m_pMatrix)->row( dst_r ) = scale * ((Eigen::MatrixXd*)src.m_pMatrix)->row( src_r );
}




void CPKMatrixD_Eigen::AssignColumn( const CPKVectorD_Eigen & src, int dst_c ) {
	((Eigen::MatrixXd*)m_pMatrix)->block( 0, dst_c, ((Eigen::MatrixXd*)m_pMatrix)->rows(), 1 ) = *(Eigen::VectorXd*)src.m_pVector;
}




CPKVectorD_Eigen CPKMatrixD_Eigen::GetRowVector( int i ) const {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = ((Eigen::MatrixXd*)m_pMatrix)->row( i );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKMatrixD_Eigen::GetDiagonalVector() const {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = ((Eigen::MatrixXd*)m_pMatrix)->diagonal();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Transpose() const {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = ((Eigen::MatrixXd*)m_pMatrix)->transpose();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Inverse() const {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = ((Eigen::MatrixXd*)m_pMatrix)->inverse();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::HouseholderQ() const {
	CPKMatrixD_Eigen tmp( m_IN );
	Eigen::HouseholderQR<Eigen::MatrixXd> qr( *(Eigen::MatrixXd*)m_pMatrix );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = qr.householderQ();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::SolveUpperTriangular( const CPKMatrixD_Eigen & m ) const {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix =
		((Eigen::MatrixXd*)m_pMatrix)->triangularView<Eigen::Upper>().solve( *(Eigen::MatrixXd*)m.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




void CPKMatrixD_Eigen::ConservativeResize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	((Eigen::MatrixXd*)m_pMatrix)->conservativeResize( r, c );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
}




void CPKMatrixD_Eigen::ScaleRow( int i, double f ) {
	((Eigen::MatrixXd*)m_pMatrix)->row( i ) *= f;
}




void CPKMatrixD_Eigen::Scale( double f ) {
	*(Eigen::MatrixXd*)m_pMatrix *= f;
}




double CPKMatrixD_Eigen::Determinant() const {
	return ((Eigen::MatrixXd*)m_pMatrix)->determinant();
}




double CPKMatrixD_Eigen::Trace() const {
	return ((Eigen::MatrixXd*)m_pMatrix)->trace();
}




int CPKMatrixD_Eigen::GetRows() const {
	return (int)((Eigen::MatrixXd*)m_pMatrix)->rows();
}




int CPKMatrixD_Eigen::GetCols() const {
	return (int)((Eigen::MatrixXd*)m_pMatrix)->cols();
}




void CPKMatrixD_Eigen::Print( int maxrows, int maxcols, const char *fname, const char *title, double factor ) const {
	FILE *f;
	int rows1, rows2, cols1, cols2, r, c;
	if (fname != NULL) {
		f = fopen( fname, "a+b" );
		if (f == NULL) {
			m_IN.pkiprintf_err( "\nCPKMatrixD_Eigen::Print(): Error: Could not open \"%s\" for writing.\n\n", fname );
			PKABORT;
		}
		if (title != NULL)
			fprintf( f, "\n##########  %s (Matrix %d x %d)", title, GetRows(), GetCols() );
		else
			fprintf( f, "\n##########  Matrix %d x %d", GetRows(), GetCols() );
		if (factor != 1.0)
			fprintf( f, "  [Factor %f]", factor );
		fprintf( f, "  ##########\n" );
	} else
		f = stdout;
	if ((maxrows < 1) || (GetRows() < maxrows)) {
		rows1 = GetRows();
		rows2 = 0;
	} else {
		rows1 = maxrows/2;
		rows2 = maxrows/2;
	}
	if ((maxcols < 1) || (GetCols() < maxcols)) {
		cols1 = GetCols();
		cols2 = 0;
	} else {
		cols1 = maxcols/2;
		cols2 = maxcols/2;
	}
	for (r=0;r<rows1;r++) {
		for (c=0;c<cols1;c++)
			fprintf( f, "  %1.13E", (*this)( r, c ) * factor );
		if (cols2 != 0) {
			fprintf( f, "  ..." );
			for (c=0;c<cols2;c++)
				fprintf( f, "  %1.13E", (*this)( r, c+GetCols()-cols2 ) * factor );
		}
		fprintf( f, "\n" );
	}
	if (rows2 != 0) {
		for (c=0;c<cols1;c++)
			fprintf( f, "  %13s", "..." );
		if (cols2 != 0) {
			fprintf( f, "  ..." );
			for (c=0;c<cols2;c++)
				fprintf( f, "  %13s", "..." );
		}
		fprintf( f, "\n" );
		for (r=0;r<rows2;r++) {
			for (c=0;c<cols1;c++)
				fprintf( f, "  %13E", (*this)( r+GetRows()-rows2, c ) * factor );
			if (cols2 != 0) {
				fprintf( f, "  ..." );
				for (c=0;c<cols2;c++)
					fprintf( f, "  %13E", (*this)( r+GetRows()-rows2, c+GetCols()-cols2 ) * factor );
			}
			fprintf( f, "\n" );
		}
	}
	if (f != stdout)
		fclose( f );
}




// The static members


CPKMatrixD_Eigen CPKMatrixD_Eigen::Identity( CPKInstance & inst, int r, int c ) {
	CPKMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Identity( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Identity( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	CPKMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Identity( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Constant( CPKInstance & inst, int r, int c, double f ) {
	CPKMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Constant( r, c, f );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Constant( CPKInstance & inst, int r, int c, double f, CPKMemLogID id ) {
	CPKMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Constant( r, c, f );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Zero( CPKInstance & inst, int r, int c ) {
	CPKMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Zero( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Unset( CPKInstance & inst, int r, int c ) {
	CPKMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Zero( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	CPKMatrixD_Eigen tmp( inst, id );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Zero( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKMatrixD_Eigen::Unset( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	CPKMatrixD_Eigen tmp( inst, id );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(double) );
	return tmp;
}




// Get raw data pointer (read/write access) for column-major memory layout
double* CPKMatrixD_Eigen::GetRawPointer_CM_RW() {
	return ((Eigen::MatrixXd*)m_pMatrix)->data();
}




// Get raw data pointer (constant read access) for column-major memory layout
const double* CPKMatrixD_Eigen::GetRawPointer_CM_Const() const {
	return ((Eigen::MatrixXd*)m_pMatrix)->data();
}













CPKMatrixC_Eigen::CPKMatrixC_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	m_pMatrix = new Eigen::MatrixXcd();
}




CPKMatrixC_Eigen::CPKMatrixC_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pMatrix = new Eigen::MatrixXcd();
}




CPKMatrixC_Eigen::CPKMatrixC_Eigen( const CPKMatrixC_Eigen & mat ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( mat.m_iMemLogID )
	#endif
{
	m_pMatrix = new Eigen::MatrixXcd( *(Eigen::MatrixXcd*)mat.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
}




#ifdef PK_MEMLOG
	CPKMatrixC_Eigen::CPKMatrixC_Eigen( const CPKMatrixC_Eigen & mat, CPKMemLogID id ) : m_IN( mat.m_IN ),
		m_iMemLogID( id.m_iID ) {
		m_pMatrix = new Eigen::MatrixXcd( *(Eigen::MatrixXcd*)mat.m_pMatrix );
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
	}
#endif




CPKMatrixC_Eigen::CPKMatrixC_Eigen( CPKInstance & inst, int r, int c ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	m_pMatrix = new Eigen::MatrixXcd( r, c );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*2*sizeof(double) );
}




#ifdef PK_MEMLOG
	CPKMatrixC_Eigen::CPKMatrixC_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id ) : m_IN( inst ), m_iMemLogID( id.m_iID ) {
		m_pMatrix = new Eigen::MatrixXcd( r, c );
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*2*sizeof(double) );
	}
#endif




CPKMatrixC_Eigen::CPKMatrixC_Eigen( CPKMatrixC_Eigen && mat ) noexcept : m_IN( mat.m_IN ) {
	m_pMatrix = mat.m_pMatrix;
	mat.m_pMatrix = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = mat.m_iMemLogID;
		mat.m_iMemLogID = PK_MEMLOG_MAT_OTHER;
	#endif
}




CPKMatrixC_Eigen::~CPKMatrixC_Eigen() {
	if (m_pMatrix != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
		delete (Eigen::MatrixXcd*)m_pMatrix;
		m_pMatrix = NULL;
	}
}




CPKMatrixC_Eigen & CPKMatrixC_Eigen::operator = ( const CPKMatrixC_Eigen & mat ) {
	if (m_pMatrix == NULL) {
		m_IN.pkiprintf_err( "\nCPKMatrixC_Eigen::operator =: Error: m_pMatrix == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
	*(Eigen::MatrixXcd*)m_pMatrix = *(Eigen::MatrixXcd*)mat.m_pMatrix;
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
	return *this;
}




CPKMatrixC_Eigen & CPKMatrixC_Eigen::operator = ( CPKMatrixC_Eigen && mat ) noexcept {
	if (this != &mat) {
		if (m_pMatrix != NULL) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
			delete (Eigen::MatrixXcd*)m_pMatrix;
		}
		PK_MEMLOG_FREE_VAR( mat.m_iMemLogID, ((Eigen::MatrixXcd*)mat.m_pMatrix)->rows() * ((Eigen::MatrixXcd*)mat.m_pMatrix)->cols()*2*sizeof(double) );
		m_pMatrix = mat.m_pMatrix;
		mat.m_pMatrix = nullptr;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
	}
	return *this;
}




void CPKMatrixC_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		m_iMemLogID = id;
	#else
		UNUSED(id);
	#endif
}




void CPKMatrixC_Eigen::Resize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
	*(Eigen::MatrixXcd*)m_pMatrix = Eigen::MatrixXcd( r, c );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
}




std::complex<double> & CPKMatrixC_Eigen::operator () ( int r, int c ) {
	return (*(Eigen::MatrixXcd*)m_pMatrix)( r, c );
}




std::complex<double> CPKMatrixC_Eigen::operator () ( int r, int c ) const {
	return (*(Eigen::MatrixXcd*)m_pMatrix)( r, c );
}




int CPKMatrixC_Eigen::GetRows() const {
	return (int)((Eigen::MatrixXcd*)m_pMatrix)->rows();
}




int CPKMatrixC_Eigen::GetCols() const {
	return (int)((Eigen::MatrixXcd*)m_pMatrix)->cols();
}




CPKMatrixC_Eigen CPKMatrixC_Eigen::Zero( CPKInstance & inst, int r, int c ) {
	CPKMatrixC_Eigen tmp( inst );
	*(Eigen::MatrixXcd*)tmp.m_pMatrix = Eigen::MatrixXcd::Zero( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*2*sizeof(double) );
	return tmp;
}




CPKMatrixC_Eigen CPKMatrixC_Eigen::Unset( CPKInstance & inst, int r, int c ) {
	CPKMatrixC_Eigen tmp( inst );
	*(Eigen::MatrixXcd*)tmp.m_pMatrix = Eigen::MatrixXcd( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*2*sizeof(double) );
	return tmp;
}




CPKMatrixC_Eigen CPKMatrixC_Eigen::Zero( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	CPKMatrixC_Eigen tmp( inst, id );
	*(Eigen::MatrixXcd*)tmp.m_pMatrix = Eigen::MatrixXcd::Zero( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*2*sizeof(double) );
	return tmp;
}




// Get raw data pointer (read/write access) for column-major memory layout
std::complex<double>* CPKMatrixC_Eigen::GetRawPointer_CM_RW() {
	return ((Eigen::MatrixXcd*)m_pMatrix)->data();
}




// Get raw data pointer (constant read access) for column-major memory layout
const std::complex<double>* CPKMatrixC_Eigen::GetRawPointer_CM_Const() const {
	return ((Eigen::MatrixXcd*)m_pMatrix)->data();
}















// Write a list of all matrix-matrix multiplications with their dimensions and timings to a text file
//#define PK_DEBUG_MATMUL



CPKMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m1.m_pMatrix * *(Eigen::MatrixXd*)m2.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = HRTimer_Get() - t0;
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x (%d|%d) --> (%d|%d), %.3f GFlops\n",
			t1,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			tmp.GetRows(), tmp.GetCols(),
			2.0*m1.GetRows()*m1.GetCols()*m2.GetCols()/t1/1.0e9
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m1.m_pMatrix * ((Eigen::MatrixXd*)m2.m_pMatrix)->transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = HRTimer_Get() - t0;
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x (%d|%d)^T --> (%d|%d), %.3f GFlops\n",
			t1,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			tmp.GetRows(), tmp.GetCols(),
			2.0*m1.GetRows()*m1.GetCols()*m2.GetRows()/t1/1.0e9
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_TN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = ((Eigen::MatrixXd*)m1.m_pMatrix)->transpose() * *(Eigen::MatrixXd*)m2.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = HRTimer_Get() - t0;
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d)^T x (%d|%d) --> (%d|%d), %.3f GFlops\n",
			t1,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			tmp.GetRows(), tmp.GetCols(),
			2.0*m1.GetRows()*m1.GetCols()*m2.GetCols()/t1/1.0e9
		);
		fclose( a );
	#endif
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Diag( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKVectorD_Eigen tmp( m_IN );
	// Diagonal of A * B^T: element-wise multiply A and B, then sum across the rows.
	*(Eigen::VectorXd*)tmp.m_pVector = (((Eigen::MatrixXd*)m1.m_pMatrix)->cwiseProduct(*(Eigen::MatrixXd*)m2.m_pMatrix)).rowwise().sum();
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim() * sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = HRTimer_Get() - t0;
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		// R*C multiplications + R*(C-1) additions ≈ 2 * R * C operations
		fprintf( a, "%12.7f  Diag((%d|%d) x (%d|%d)^T) --> (%d), %.3f GFlops\n",
			t1,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			tmp.GetDim(),
			2.0*m1.GetRows()*m1.GetCols()/t1/1.0e9
		);
		fclose( a );
	#endif
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::MatMatMul_TN_Diag( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKVectorD_Eigen tmp( m_IN );
	// Diagonal of A^T * B: element-wise multiply A and B, sum down the columns,
	// and transpose the resulting RowVector back into a standard ColumnVector.
	*(Eigen::VectorXd*)tmp.m_pVector = (((Eigen::MatrixXd*)m1.m_pMatrix)->cwiseProduct(*(Eigen::MatrixXd*)m2.m_pMatrix)).colwise().sum().transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim() * sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = HRTimer_Get() - t0;
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		// R*C multiplications + (R-1)*C additions ≈ 2 * R * C operations
		fprintf( a, "%12.7f  Diag((%d|%d)^T x (%d|%d)) --> (%d), %.3f GFlops\n",
			t1,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			tmp.GetDim(),
			2.0*m1.GetRows()*m1.GetCols()/t1/1.0e9
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatMatMatMul( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2,
		const CPKMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m1.m_pMatrix * *(Eigen::MatrixXd*)m2.m_pMatrix * *(Eigen::MatrixXd*)m3.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x (%d|%d) x (%d|%d) --> (%d|%d)\n",
			HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatMatMatMul_TNN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2,
		const CPKMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = ((Eigen::MatrixXd*)m1.m_pMatrix)->transpose() * *(Eigen::MatrixXd*)m2.m_pMatrix * *(Eigen::MatrixXd*)m3.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d)^T x (%d|%d) x (%d|%d) --> (%d|%d)\n",
			HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatMatMatMul_NNT( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2,
		const CPKMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m1.m_pMatrix * *(Eigen::MatrixXd*)m2.m_pMatrix * ((Eigen::MatrixXd*)m3.m_pMatrix)->transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x (%d|%d) x (%d|%d)^T --> (%d|%d)\n",
			HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatDiagMatMul_NNT( const CPKMatrixD_Eigen & m1, const CPKVectorD_Eigen & v2,
		const CPKMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m1.m_pMatrix * ((Eigen::VectorXd*)v2.m_pVector)->asDiagonal() * ((Eigen::MatrixXd*)m3.m_pMatrix)->transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x (%d|%d) x (%d|%d)^T --> (%d|%d)\n",
			HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatDiagMatMul_NNT( const CPKMatrixD_Eigen & m13, const CPKVectorD_Eigen & v2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m13.m_pMatrix * ((Eigen::VectorXd*)v2.m_pVector)->asDiagonal() * ((Eigen::MatrixXd*)m13.m_pMatrix)->transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x (%d|%d) x (%d|%d)^T --> (%d|%d)\n",
			HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatMatMatMatMatMul_TNNNN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2,
		const CPKMatrixD_Eigen & m3, const CPKMatrixD_Eigen & m4, const CPKMatrixD_Eigen & m5 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = ((Eigen::MatrixXd*)m1.m_pMatrix)->transpose() * *(Eigen::MatrixXd*)m2.m_pMatrix *
		*(Eigen::MatrixXd*)m3.m_pMatrix * *(Eigen::MatrixXd*)m4.m_pMatrix * *(Eigen::MatrixXd*)m5.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d)^T x (%d|%d) x (%d|%d) x (%d|%d) x (%d|%d) --> (%d|%d)\n",
			HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			m4.GetRows(), m4.GetCols(),
			m5.GetRows(), m5.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatAdd( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m1.m_pMatrix + *(Eigen::MatrixXd*)m2.m_pMatrix;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatDiff( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m1.m_pMatrix - *(Eigen::MatrixXd*)m2.m_pMatrix;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::MatVecMul( const CPKMatrixD_Eigen & m, const CPKVectorD_Eigen & v ) {
	PK_TIMER_START_4( LINALG_Mat_Vec_Mul );
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = *(Eigen::MatrixXd*)m.m_pMatrix * *(Eigen::VectorXd*)v.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_Vec_Mul );
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::MatVecMul_T( const CPKMatrixD_Eigen & m, const CPKVectorD_Eigen & v ) {
	PK_TIMER_START_4( LINALG_Mat_Vec_Mul );
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = ((Eigen::MatrixXd*)m.m_pMatrix)->transpose() * *(Eigen::VectorXd*)v.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_Vec_Mul );
	return tmp;
}




double CPKLinAlg_Eigen::DotP( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 ) {
	PK_TIMER_START_4( LINALG_DotP );
	const double t = ((Eigen::VectorXd*)v1.m_pVector)->dot( *(Eigen::VectorXd*)v2.m_pVector );
	PK_TIMER_STOP_4( LINALG_DotP );
	return t;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::VecDiff( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 ) {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = *(Eigen::VectorXd*)v1.m_pVector - *(Eigen::VectorXd*)v2.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 ) {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = *(Eigen::VectorXd*)v1.m_pVector + *(Eigen::VectorXd*)v2.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2,
		const CPKVectorD_Eigen & v3 ) {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = *(Eigen::VectorXd*)v1.m_pVector + *(Eigen::VectorXd*)v2.m_pVector + *(Eigen::VectorXd*)v3.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2,
		const CPKVectorD_Eigen & v3, const CPKVectorD_Eigen & v4 ) {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = *(Eigen::VectorXd*)v1.m_pVector + *(Eigen::VectorXd*)v2.m_pVector + *(Eigen::VectorXd*)v3.m_pVector + *(Eigen::VectorXd*)v4.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::VecVecCWMul( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 ) {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = ((Eigen::VectorXd*)v1.m_pVector)->cwiseProduct( *(Eigen::VectorXd*)v2.m_pVector );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::VecScale( double f, const CPKVectorD_Eigen & m ) {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = f * *(Eigen::VectorXd*)m.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatScale( double f, const CPKMatrixD_Eigen & m ) {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = f * *(Eigen::MatrixXd*)m.m_pMatrix;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKVectorD_Eigen::ToDiagonalMatrix() const {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = ((Eigen::VectorXd*)m_pVector)->asDiagonal();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




CPKVectorD_Eigen CPKLinAlg_Eigen::VecKeepVals( const CPKVectorD_Eigen & v, std::vector<int> & i ) {
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = (*(Eigen::VectorXd*)v.m_pVector)( i );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatKeepRows( const CPKMatrixD_Eigen & m, std::vector<int> & i ) {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = (*(Eigen::MatrixXd*)m.m_pMatrix)( i, Eigen::all );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatKeepCols( const CPKMatrixD_Eigen & m, std::vector<int> & j ) {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = (*(Eigen::MatrixXd*)m.m_pMatrix)( Eigen::all, j );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




CPKMatrixD_Eigen CPKLinAlg_Eigen::MatKeepRowsCols( const CPKMatrixD_Eigen & m,
		std::vector<int> & i, std::vector<int> & j ) {
	CPKMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = (*(Eigen::MatrixXd*)m.m_pMatrix)( i, j );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




// Forms A = [ D^1/2 Kuf^T ; L^T ]  →  A^T A = L * L^T + Kuf * D * Kuf^T  →  A^T A = Kuu + Kuf * D * Kuf^T  →  A^T A = Σ^-1 (i.e. the inverse posterior covariance).
void CPKLinAlg_Eigen::Form_A_Matrix( CPKMatrixD_Eigen & A, const CPKMatrixD_Eigen & Kuu,
		const CPKMatrixD_Eigen & Kuf, const CPKVectorD_Eigen & noise_vector_sqrt, const CPKMatrixD_Eigen & L ) {
	PK_MEMLOG_FREE_VAR( A.m_iMemLogID, ((Eigen::MatrixXd*)A.m_pMatrix)->rows() * ((Eigen::MatrixXd*)A.m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)A.m_pMatrix = Eigen::MatrixXd::Zero( Kuf.GetCols() + Kuu.GetCols(), Kuu.GetCols() );
	((Eigen::MatrixXd*)A.m_pMatrix)->block( 0, 0, Kuf.GetCols(), Kuu.GetCols() ) = ((Eigen::VectorXd*)noise_vector_sqrt.m_pVector)->asDiagonal() * ((Eigen::MatrixXd*)Kuf.m_pMatrix)->transpose();
	((Eigen::MatrixXd*)A.m_pMatrix)->block( Kuf.GetCols(), 0, Kuu.GetCols(), Kuu.GetCols() ) = ((Eigen::MatrixXd*)L.m_pMatrix)->transpose();
	PK_MEMLOG_ALLOCATE_VAR( A.m_iMemLogID, ((Eigen::MatrixXd*)A.m_pMatrix)->rows() * ((Eigen::MatrixXd*)A.m_pMatrix)->cols()*sizeof(double) );
}




void CPKLinAlg_Eigen::QR_Stuff( const CPKMatrixD_Eigen & A, const CPKVectorD_Eigen & b, CPKVectorD_Eigen & Q_b,
		const CPKMatrixD_Eigen & Kuu_eye, CPKMatrixD_Eigen & R_inv, bool silent ) {
	PK_TIMER_START_4( LINALG_QR );
	#if 0
		// Print parts of matrix A
		// 1537 x 384
		m_IN.pkiprintf( "@ %d x %d\n", A.GetRows(), A.GetCols() );
		FILE *a;
		int r, c;
		a = fopen( "mat_a.txt", "a+b" );
		fprintf( a, "\n\n###################################################################################\n\n\n" );
		fprintf( a, "%d x %d\n", A.GetRows(), A.GetCols() );
		for (r=0;r<A.GetRows();r++) {
			if (r == 3) {
				r = 1533;
				fprintf( a, "*************************\n" );
				continue;
			}
			if (r == 1540) {
				r = 3007;
				fprintf( a, "*************************\n" );
				continue;
			}
			if (r == 3011)
				break;
			for (c=0;c<A.GetCols();c++) {
				if (c == 3) {
					c = 380;
					fprintf( a, "          ****" );
					continue;
				}
				if (c == 387) {
					c = 701;
					fprintf( a, "          ****" );
					continue;
				}
				if (c == 708)
					break;
				fprintf( a, "%14.5E", A( r, c ) );
			}
			fprintf( a, "\n" );
		}
		fclose( a );
	#endif 
	//m_IN.pkiprintf( "@ A QR %d x %d\n", A.GetRows(), A.GetCols() );
	const Eigen::HouseholderQR<Eigen::MatrixXd> qr( *(Eigen::MatrixXd*)A.m_pMatrix );

	if (!silent) {
		// Determine absolute value of determinant to check for singularity...
		// The test is now on the mean over the diagonal, not on the bare sum:
		// the sum has one term per row, so it grows without bound as the
		// sparse set grows even when every entry is perfectly healthy.
		const Eigen::VectorXd tv = qr.matrixQR().diagonal();
		double logdet = 0.0;
		for (int z=0;z<tv.rows();z++)
			logdet += log10( fabs( tv( z ) ) );
		const double logdet_mean = (tv.rows() > 0) ? (logdet / tv.rows()) : 0.0;
		//m_IN.pkiprintf( "@ LogDet %f\n", logdet );
		if ((logdet_mean < -8.0) || !CheckFinite( logdet ))
			m_IN.pkiprintf( PK_COL_PINK, "CPKLinAlg_Eigen::QR_Stuff(): Warning: Diagonal of the QR input matrix is very small (mean log10( |R_ii| ) = %f, log10( |det R| ) = %f), maybe the matrix is singular.\n", logdet_mean, logdet );
	}

	*(Eigen::VectorXd*)Q_b.m_pVector = qr.householderQ().transpose() * *(Eigen::VectorXd*)b.m_pVector;
	PK_MEMLOG_FREE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)R_inv.m_pMatrix = qr.matrixQR().block( 0, 0, Kuu_eye.GetCols(), Kuu_eye.GetCols() ).triangularView<Eigen::Upper>().solve( *(Eigen::MatrixXd*)Kuu_eye.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );
	//R_inv.Print( 12, 12 );
	PK_TIMER_STOP_4( LINALG_QR );
}



// Forms M = (Kuu + jitter * I) + (Kuf * D * Kuf^T), with D = diag( noise_vector ) and Kuu + jitter * I = L * L^T.
// M is A^T A for the tall matrix A = [ D^1/2 Kuf^T ; L^T ] that PK_Form_A_Matrix() builds, i.e. the inverse posterior covariance Sigma^-1.
// Only the lower triangle of M is filled, PK_QR_Cholesky() reads only that one.
void CPKLinAlg_Eigen::Form_M_Matrix( CPKMatrixD_Eigen & M, const CPKMatrixD_Eigen & Kuu, const CPKMatrixD_Eigen & Kuf,
		const CPKVectorD_Eigen & noise_vector, const CPKMatrixD_Eigen & L ) {

	PK_MEMLOG_FREE_VAR( M.m_iMemLogID, ((Eigen::MatrixXd*)M.m_pMatrix)->rows() * ((Eigen::MatrixXd*)M.m_pMatrix)->cols()*sizeof(double) );

	*(Eigen::MatrixXd*)M.m_pMatrix = Eigen::MatrixXd::Zero( Kuu.GetCols(), Kuu.GetCols() );
	// Lower block of A: L^T, contributing L * L^T.
	((Eigen::MatrixXd*)M.m_pMatrix)->selfadjointView<Eigen::Lower>().rankUpdate( *(Eigen::MatrixXd*)L.m_pMatrix );
	// Upper block of A: D^1/2 Kuf^T, contributing Kuf * D * Kuf^T.
	((Eigen::MatrixXd*)M.m_pMatrix)->selfadjointView<Eigen::Lower>().rankUpdate( *(Eigen::MatrixXd*)Kuf.m_pMatrix * ((Eigen::VectorXd*)noise_vector.m_pVector)->cwiseSqrt().asDiagonal() );

	PK_MEMLOG_ALLOCATE_VAR( M.m_iMemLogID, ((Eigen::MatrixXd*)M.m_pMatrix)->rows() * ((Eigen::MatrixXd*)M.m_pMatrix)->cols()*sizeof(double) );
}



// One-pass Cholesky. Drop-in replacement for PK_QR_Stuff(), with M = A^T A in place
// of A, and b = A^T b in place of b.
//
// Since M = L * L^T, the factor R = L^T is exactly the upper triangular factor that
// PK_QR_Stuff() obtains from the QR of A ( R^T R = A^T A = M ). Both outputs therefore
// mean the same thing as in the Householder path, and the caller's post-processing is
// unchanged.
//
// The price of not touching the tall matrix is that M is formed explicitly, so
// cond( M ) = cond( A )^2. The Cholesky fails once that becomes too large, which is
// what the return value reports, the caller should then fall back to PK_QR_Stuff().
bool CPKLinAlg_Eigen::Cholesky_Stuff( const CPKMatrixD_Eigen & M, const CPKVectorD_Eigen & b, CPKVectorD_Eigen & Q_b,
		const CPKMatrixD_Eigen & Kuu_eye, CPKMatrixD_Eigen & R_inv, bool silent ) {

	PK_TIMER_START_4( LINALG_QR );

	const Eigen::LLT<Eigen::MatrixXd, Eigen::Lower> llt( *(Eigen::MatrixXd*)M.m_pMatrix );

	if (llt.info() != Eigen::Success) {
		PK_TIMER_STOP_4( LINALG_QR );
		return false;
	}

	const Eigen::MatrixXd L = llt.matrixL();   // M = L * L^T, so R = L^T

	if (!silent) {
		// Determine absolute value of determinant to check for singularity...
		// diag( R ) == diag( L^T ) == diag( L ), so this is the same quantity that PK_QR_Stuff() reports.
		// log₁₀ |det R| = log₁₀ |Πᵢ Rᵢᵢ| = log₁₀ Πᵢ|Rᵢᵢ| = Σᵢ log₁₀|Rᵢᵢ|
		double logdet = 0.0;
		for (int z=0;z<L.rows();z++)
			logdet += log10( fabs( L( z, z ) ) );
		const double logdet_mean = (L.rows() > 0) ? (logdet / L.rows()) : 0.0;
		//m_IN.pkiprintf( "@ LogDet %f\n", logdet );
		if ((logdet_mean < -8.0) || !CheckFinite( logdet ))
			m_IN.pkiprintf( PK_COL_PINK, "CPKLinAlg_Eigen::Cholesky_Stuff(): Warning: Diagonal of the input matrix is very small (mean log10( |R_ii| ) = %f), maybe the matrix is singular.\n", logdet_mean );
	}

	// The leading entries of Q^T b are R^-T * (A^T b), and "b" already is A^T b here.
	*(Eigen::VectorXd*)Q_b.m_pVector = L.triangularView<Eigen::Lower>().solve( *(Eigen::VectorXd*)b.m_pVector );

	PK_MEMLOG_FREE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)R_inv.m_pMatrix = L.transpose().triangularView<Eigen::Upper>().solve( *(Eigen::MatrixXd*)Kuu_eye.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );

	PK_TIMER_STOP_4( LINALG_QR );

	return true;
}




void CPKLinAlg_Eigen::Cholesky_Solve( const CPKMatrixD_Eigen & A, CPKMatrixD_Eigen & L, const CPKMatrixD_Eigen & in,
		CPKMatrixD_Eigen & out ) {
	PK_TIMER_START_4( LINALG_Cholesky );
	Eigen::LLT<Eigen::MatrixXd> chol( *(Eigen::MatrixXd*)A.m_pMatrix );
	auto tL = chol.matrixL();
	PK_MEMLOG_FREE_VAR( L.m_iMemLogID, ((Eigen::MatrixXd*)L.m_pMatrix)->rows() * ((Eigen::MatrixXd*)L.m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)L.m_pMatrix = tL;
	PK_MEMLOG_ALLOCATE_VAR( L.m_iMemLogID, ((Eigen::MatrixXd*)L.m_pMatrix)->rows() * ((Eigen::MatrixXd*)L.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_FREE_VAR( out.m_iMemLogID, ((Eigen::MatrixXd*)out.m_pMatrix)->rows() * ((Eigen::MatrixXd*)out.m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)out.m_pMatrix = tL.solve( *(Eigen::MatrixXd*)in.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( out.m_iMemLogID, ((Eigen::MatrixXd*)out.m_pMatrix)->rows() * ((Eigen::MatrixXd*)out.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Cholesky );
}




void CPKLinAlg_Eigen::StableSortVector( CPKVectorD_Eigen & vec, bool reverse ) {
	if (reverse)
		std::stable_sort( ((Eigen::VectorXd*)vec.m_pVector)->begin(), ((Eigen::VectorXd*)vec.m_pVector)->end(), std::greater<double>() );
	else
		std::stable_sort( ((Eigen::VectorXd*)vec.m_pVector)->begin(), ((Eigen::VectorXd*)vec.m_pVector)->end() );
/*	std::vector<int> indices( vec.GetDim() );
	iota( indices.begin(), indices.end(), 0 );
	if (reverse)
		stable_sort( indices.begin(), indices.end(), [&vec](int i1, int i2) { return vec(i1) > vec(i2); } );
	else
		stable_sort( indices.begin(), indices.end(), [&vec](int i1, int i2) { return vec(i1) < vec(i2); } );
	CPKVectorD_Eigen tmp(vec.GetDim());
	for (int z=0;z<vec.GetDim();z++)
		tmp(z) = vec(indices[z]);
	for (int z=0;z<vec.GetDim();z++)
		vec(z) = tmp(z);*/
}




void CPKLinAlg_Eigen::SelfAdjointEigenSolver( const CPKMatrixD_Eigen & kernel, CPKMatrixD_Eigen & eigvecs,
		CPKVectorD_Eigen & eigvals ) {
	PK_TIMER_START_4( LINALG_SelfAdjointEigenSolver );
	//Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
	//es.compute(*(Eigen::MatrixXd*)kernel.m_pMatrix);
	//Eigen::EigenSolver<Eigen::MatrixXd> es(*(Eigen::MatrixXd*)kernel.m_pMatrix);
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es( *(Eigen::MatrixXd*)kernel.m_pMatrix );
	//std::cout << "The eigenvalues of Kernel are:" << std::endl << es.eigenvalues() << std::endl;
	PK_MEMLOG_FREE_VAR( eigvecs.m_iMemLogID, ((Eigen::MatrixXd*)eigvecs.m_pMatrix)->rows() * ((Eigen::MatrixXd*)eigvecs.m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)eigvecs.m_pMatrix = es.eigenvectors();
	PK_MEMLOG_ALLOCATE_VAR( eigvecs.m_iMemLogID, ((Eigen::MatrixXd*)eigvecs.m_pMatrix)->rows() * ((Eigen::MatrixXd*)eigvecs.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_FREE_VAR( eigvals.m_iMemLogID, ((Eigen::VectorXd*)eigvals.m_pVector)->rows()*sizeof(double) );
	*(Eigen::VectorXd*)eigvals.m_pVector = es.eigenvalues();
	PK_MEMLOG_ALLOCATE_VAR( eigvals.m_iMemLogID, ((Eigen::VectorXd*)eigvals.m_pVector)->rows()*sizeof(double) );
	//std::cout << "Again:" << std::endl;
	//for (int i=0; i < eigvals.GetDim(); i++ )
	//  std::cout << eigvals(i) << std::endl;
	PK_TIMER_STOP_4( LINALG_SelfAdjointEigenSolver );
}




// diag((M + shift*I)^-1) for symmetric PSD M, via Cholesky.
CPKVectorD_Eigen CPKLinAlg_Eigen::DiagInverseSPD( const CPKMatrixD_Eigen & M, double shift ) {
	PK_TIMER_START_4( LINALG_DiagInverse );

	const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)M.m_pMatrix;
	const int n = (int)mat.rows();

	// A = M + shift*I  (SPD when M is PSD and shift > 0). A PSD M can still come out
	// numerically indefinite by a few units-in-the-last-place of its largest eigenvalue,
	// so retry with a larger shift instead of failing when that pushes A below the
	// Cholesky's positivity test.
	const int max_attempts = 5;
	Eigen::LLT<Eigen::MatrixXd> llt; // Eigen's Cholesky object for A = LLᵀ with L lower-triangular
	for (int attempt = 0; ; attempt++) {

		Eigen::MatrixXd A = mat;
		A.diagonal().array() += shift;

		llt.compute( A ); // compute the Cholesky decomposition of A
		if (llt.info() == Eigen::Success)
			break;

		if (attempt == max_attempts) {
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::DiagInverseSPD(): Error: Cholesky failed, the matrix is not positive definite.\n\n" );
			PKABORT;
		}

		shift *= 100.0;
		m_IN.pkiprintf( "CPKLinAlg_Eigen::DiagInverseSPD(): Cholesky failed, retrying with shift %.4g\n", shift );
	}

	// L^-1 computed as L.solve(I), solving L·X = I by forward substitution.
	const Eigen::MatrixXd L_inv = llt.matrixL().solve( Eigen::MatrixXd::Identity( n, n ) );

	// diag(A^-1)_i = || column i of L^-1 ||^2, since A^-1 = L^-T L^-1.
	CPKVectorD_Eigen tmp( m_IN );
	*(Eigen::VectorXd*)tmp.m_pVector = L_inv.colwise().squaredNorm().transpose();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );

	PK_TIMER_STOP_4( LINALG_DiagInverse );
	return tmp;
}




// Returns max_i sum_j |M_ij|. By Gershgorin's theorem this bounds the largest eigenvalue of
// a symmetric PSD matrix from above, so it is a factorization-free stand-in for lambda_max.
double CPKLinAlg_Eigen::MatMaxAbsRowSum( const CPKMatrixD_Eigen & M ) {
	const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)M.m_pMatrix;
	if (mat.rows() == 0)
		return 0.0;
	return mat.cwiseAbs().rowwise().sum().maxCoeff();
}




// Greedy sequential removal by largest diag((M + shift*I)^-1) - the exact
// sequential counterpart of PK_DiagInverseSPD's one-shot scores.
// After each removal the survivors' scores are re-computed via the Schur
// identity: with W_cur the inverse of A = M + shift*I over the environments
// still alive, deleting index e gives
//     W_next = W_cur - w*w^T/w(e)   (w = W_cur.col(e), row/col e become 0),
// so scores[j] -= w(j)^2/w(e). The initial inverse W = A^-1 is never modified;
// the downdates are accumulated in factored form as columns u = w/sqrt(w(e))
// of U, so that
//     W_cur = W - U*U^T,   w = W.col(e) - U*U.row(e)^T
// reconstructs only the one column needed per step. That keeps each step at
// O(n*n_downdates) and avoids rewriting W every step.
//
// env_type[i] assigns index i to a type t; caps[t] is the survivor count type
// t is reduced to (types at or below their cap lose nothing). Each step removes
// the highest scoring environment among those still alive and belonging to a
// type still over its cap;
// among candidates whose score is within tie_rel_tol of that step's maximum,
// the lowest index (i.e., oldest) is removed first.
//
// The pivot w(e) is the diagonal of an SPD inverse, hence positive in exact
// arithmetic. Roundoff accumulated over many downdates can still drive it
// non-positive, in which case the factorization is refreshed (re-inverted
// over the surviving indices, U and the downdate count reset).
//
// Returns indices of the to be removed environments, ascending.
std::vector<int> CPKLinAlg_Eigen::SeqDiagInverseDiscard( const CPKMatrixD_Eigen & M, double shift,
		const std::vector<int> & env_type, const std::vector<int> & caps, double tie_rel_tol ) {

	const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)M.m_pMatrix;
	const int n = (int)mat.rows();
	const int n_types = (int)caps.size();

	if ((int)env_type.size() != n) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiagInverseDiscard(): Error: env_type size (%d) does not match the matrix size (%d).\n\n", (int)env_type.size(), n );
		PKABORT;
	}

	// Number of removals each type requires
	std::vector<int> survivors( n_types, 0 );
	for (int i = 0; i < n; i++) {
		if ((env_type[ i ] < 0) || (env_type[ i ] >= n_types)) {
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiagInverseDiscard(): Error: env_type[%d] = %d is out of range (%d types).\n\n", i, env_type[ i ], n_types );
			PKABORT;
		}
		survivors[ env_type[ i ] ]++;
	}
	// Total number of removals
	int k_total = 0;
	for (int t = 0; t < n_types; t++)
		k_total += std::max( 0, survivors[ t ] - caps[ t ] );
	// No type is over its cap, returns empty
	if (k_total == 0)
		return std::vector<int>();

	PK_TIMER_START_4( LINALG_SeqDiscard );

	// (M + shift*I)^-1 over a set of original indices, with the same retry as PK_DiagInverseSPD
	auto invert = [&mat,this]( const std::vector<int> & ids, double shift ) -> Eigen::MatrixXd {
		const int m = (int)ids.size();
		Eigen::MatrixXd A( m, m );
		for (int c = 0; c < m; c++)
			for (int r = 0; r < m; r++)
				A( r, c ) = mat( ids[ r ], ids[ c ] );
		const int max_attempts = 5;
		Eigen::LLT<Eigen::MatrixXd> llt;
		for (int attempt = 0; ; attempt++) {
			Eigen::MatrixXd A_shifted = A;
			A_shifted.diagonal().array() += shift;
			llt.compute( A_shifted );
			if (llt.info() == Eigen::Success)
				break;
			if (attempt == max_attempts) {
				m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiagInverseDiscard(): Error: Cholesky failed, the matrix is not positive definite.\n\n" );
				PKABORT;
			}
			shift *= 100.0;
			m_IN.pkiprintf( "CPKLinAlg_Eigen::SeqDiagInverseDiscard(): Cholesky failed, retrying with shift %.4g\n", shift );
		}
		return llt.solve( Eigen::MatrixXd::Identity( m, m ) ); // return the full inverse W = A^-1 = L^-T L^-1
	};

	// `active` maps the rows/cols of W back to the original indices
	std::vector<int> active( n );
	for (int i = 0; i < n; i++)
		active[ i ] = i;

	Eigen::MatrixXd W = invert( active, shift ); // full inverse of current A formed by active ids
	Eigen::MatrixXd U( n, k_total );  // factored downdates (accumulated corrections), U.col(i) = w_i/sqrt(w_i(e_i))
	Eigen::VectorXd s = W.diagonal(); // running scores
	std::vector<char> alive( n, 1 );  // per-env flags (in the local index space of W)

	std::vector<int> id_discard;
	id_discard.reserve( k_total );

	const int max_refreshes = 5; // max number of re-factorizations
	int n_refreshes = 0; // number of re-factorizations
	int n_downdates = 0; // downdates accumulated since the last (re)factorization

	while ((int)id_discard.size() < k_total) {

		const int m = (int)active.size();

		// The highest score among alive envs of still-over-cap types ...
		double smax = -1.0;
		for (int i = 0; i < m; i++)
			if (alive[ i ] && (survivors[ env_type[ active[ i ] ] ] > caps[ env_type[ active[ i ] ] ]) && (s( i ) > smax))
				smax = s( i );
		// ... then the lowest (oldest) index among its near-ties
		int e = -1;
		for (int i = 0; i < m; i++) {
			if (alive[ i ] && (survivors[ env_type[ active[ i ] ] ] > caps[ env_type[ active[ i ] ] ]) && (s( i ) >= smax * (1.0 - tie_rel_tol))) {
				e = i;
				break;
			}
		}
		if (e < 0) {
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiagInverseDiscard(): Error: no removable environment found, this should not happen and signals a bug!\n\n" );
			PKABORT;
		}

		// Reconstruct column e of the current (downdated) inverse, efficiently:
		// column e of the current inverse = column e of the old inverse - U.leftCols(n_downdates) · U.leftCols(n_downdates)ᵀ
		// w = W.col(e) − ( U.leftCols(n_downdates) * U.leftCols(n_downdates).transpose() ).col(e)
		const Eigen::VectorXd w = W.col( e ) - U.leftCols( n_downdates ) * U.row( e ).head( n_downdates ).transpose();

		// The pivot (current score of e), w(e) = [A⁻¹]_{ee}, must stay positive; roundoff can violate this after many downdates.
		// Refresh: re-factorize over the surviving indices and continue.
		if (w( e ) <= 0.0) {
			if (n_refreshes == max_refreshes) {
				m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiagInverseDiscard(): Error: downdated scores lost positive definiteness after %d refreshes.\n\n", max_refreshes );
				PKABORT;
			}
			n_refreshes++;
			m_IN.pkiprintf( "CPKLinAlg_Eigen::SeqDiagInverseDiscard(): refreshing the factorization (%d/%d)\n",
				n_refreshes, max_refreshes );
			std::vector<int> next;
			next.reserve( m );
			for (int i = 0; i < m; i++)
				if (alive[ i ])
					next.push_back( active[ i ] );
			active.swap( next );
			W = invert( active, shift );
			U.resize( (int)active.size(), k_total - (int)id_discard.size() );
			s = W.diagonal();
			alive.assign( active.size(), 1 );
			n_downdates = 0;
			continue;
		}

		// Downdate the scores, record the factored correction, and retire env e
		s -= w.cwiseAbs2() / w( e );
		U.col( n_downdates ) = w / std::sqrt( w( e ) );
		n_downdates++;
		alive[ e ] = 0;
		survivors[ env_type[ active[ e ] ] ]--;
		id_discard.push_back( active[ e ] );
	}

	std::sort( id_discard.begin(), id_discard.end() );

	PK_TIMER_STOP_4( LINALG_SeqDiscard );
	return id_discard;
}







