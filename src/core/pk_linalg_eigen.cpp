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
#include "pk_math.h"


#ifdef _MSC_VER

	#pragma warning(disable:4127) // Warning "Bedingter Ausdruck ist konstant"

#endif




#ifdef PK_USE_BLAS

	// We have BLAS/LAPACK as backend for Eigen --> Let Eigen know
	#define EIGEN_USE_BLAS
	#define EIGEN_USE_LAPACKE

#endif




// Important: Only include parts of eigen under the MPL2 license, which is compatible with the MIT license
#define EIGEN_MPL2_ONLY

#include "../../contrib/Eigen/Dense"

#include <algorithm>
#include <cstddef>
#include <cstring> // memmove
#include <iostream>
#include <memory>
#include <new>
#include <numeric> // Iota
#include <type_traits>
#include <utility>
#include <vector>




#ifdef __linux__
	#include <sys/mman.h>
#endif




class CPKLAMatrixD_Eigen;






// -----------------------------------------------------------------------------
// Eigen NumTraits specializations for custom float types
// This needs to be in *every* .cpp file which includes Eigen in identical form!
// -----------------------------------------------------------------------------
namespace Eigen {

	template <int Bits, int ExpBits, int ScaleExp>
	struct NumTraits<CPKCustomFloat<Bits, ExpBits, ScaleExp>>
		: GenericNumTraits<CPKCustomFloat<Bits, ExpBits, ScaleExp>> {
		typedef CPKCustomFloat<Bits, ExpBits, ScaleExp> Real;
		typedef CPKCustomFloat<Bits, ExpBits, ScaleExp> NonInteger;
		typedef CPKCustomFloat<Bits, ExpBits, ScaleExp> Nested;

		enum {
			IsComplex             = 0,
			IsInteger             = 0,
			IsSigned              = 1,
			RequireInitialization = 0, // Skip zero-fill loop on matrix allocation
			ReadCost              = 1,
			AddCost               = 1,
			MulCost               = 1
		};
	};

	template <typename FloatT>
	struct NumTraits<CPKCustomComplex<FloatT>>
		: GenericNumTraits<CPKCustomComplex<FloatT>> {
		typedef FloatT                Real;
		typedef CPKCustomComplex<FloatT> NonInteger;
		typedef CPKCustomComplex<FloatT> Nested;

		enum {
			IsComplex             = 1,
			IsInteger             = 0,
			IsSigned              = 1,
			RequireInitialization = 0, // Skip zero-fill loop on matrix allocation
			ReadCost              = 2,
			AddCost               = 2,
			MulCost               = 2
		};
	};

} // namespace Eigen








CPKLAVectorD_Eigen::CPKLAVectorD_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_VEC_OTHER )
	#endif
{
	m_pVector = new Eigen::VectorXd();
}




CPKLAVectorD_Eigen::CPKLAVectorD_Eigen( const CPKLAVectorD_Eigen & vec ) : m_IN( vec.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( vec.m_iMemLogID )
	#endif
{
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)vec.m_pVector)->rows()*sizeof(double) );
	m_pVector = new Eigen::VectorXd( *(Eigen::VectorXd*)vec.m_pVector );
}




CPKLAVectorD_Eigen::CPKLAVectorD_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pVector = new Eigen::VectorXd();
}




CPKLAVectorD_Eigen::CPKLAVectorD_Eigen( CPKInstance & inst, int n ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_VEC_OTHER )
	#endif
{
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)n*sizeof(double) );
	m_pVector = new Eigen::VectorXd( n );
}




CPKLAVectorD_Eigen::CPKLAVectorD_Eigen( CPKInstance & inst, int n, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)n*sizeof(double) );
	m_pVector = new Eigen::VectorXd( n );
}




CPKLAVectorD_Eigen::~CPKLAVectorD_Eigen() {
	if (m_pVector != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
		delete (Eigen::VectorXd*)m_pVector;
		m_pVector = NULL;
	}
}




CPKLAVectorD_Eigen & CPKLAVectorD_Eigen::operator = ( const CPKLAVectorD_Eigen & vec ) {
	if (&vec == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAVectorD_Eigen::operator =: Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (m_pVector == NULL) {
		m_IN.pkiprintf_err( "\nCPKLAVectorD_Eigen::operator =: Error: m_pVector == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	(*(Eigen::VectorXd*)m_pVector).noalias() = *(Eigen::VectorXd*)vec.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	return *this;
}




CPKLAVectorD_Eigen::CPKLAVectorD_Eigen( CPKLAVectorD_Eigen && vec ) noexcept : m_IN( vec.m_IN ) {
	m_pVector = vec.m_pVector;
	vec.m_pVector = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = vec.m_iMemLogID;
		vec.m_iMemLogID = PK_MEMLOG_VEC_OTHER;
	#endif
}




CPKLAVectorD_Eigen & CPKLAVectorD_Eigen::operator = ( CPKLAVectorD_Eigen && vec ) noexcept {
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




void CPKLAVectorD_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		size_t size = 0;
		if (m_pVector != NULL)
			size = ((Eigen::VectorXd*)m_pVector)->rows() * ((Eigen::VectorXd*)m_pVector)->cols()*sizeof(double);
		PK_MEMLOG_FREE_VAR( m_iMemLogID, size );
		m_iMemLogID = id;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, size );
	#else
		UNUSED(id);
	#endif
}




void CPKLAVectorD_Eigen::Resize( int n ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	//*(Eigen::VectorXd*)m_pVector = Eigen::VectorXd( n );
	((Eigen::VectorXd*)m_pVector)->resize( n );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
}




void CPKLAVectorD_Eigen::Clear() {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	((Eigen::VectorXd*)m_pVector)->resize( 0 );
}




double & CPKLAVectorD_Eigen::operator () ( int n ) {
	return (*(Eigen::VectorXd*)m_pVector)( n );
}




double CPKLAVectorD_Eigen::operator () ( int n ) const {
	return (*(Eigen::VectorXd*)m_pVector)( n );
}




void CPKLAVectorD_Eigen::ConservativeResize( int n ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
	((Eigen::VectorXd*)m_pVector)->conservativeResize( n );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXd*)m_pVector)->rows()*sizeof(double) );
}




int CPKLAVectorD_Eigen::GetDim() const {
	return (int)((Eigen::VectorXd*)m_pVector)->rows();
}




CPKLAVectorD_Eigen CPKLAVectorD_Eigen::GetSegment( int i, int n ) const {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = ((Eigen::VectorXd*)m_pVector)->segment( i, n );
	PK_MEMLOG_ALLOCATE_VAR( tmp.m_iMemLogID, ((Eigen::VectorXd*)tmp.m_pVector)->rows()*sizeof(double) );
	return tmp;
}




void CPKLAVectorD_Eigen::AssignSegment( const CPKLAVectorD_Eigen & v, int n, int isrc, int idst ) {
	if (&v == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAVectorD_Eigen::AssignSegment(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	((Eigen::VectorXd*)m_pVector)->segment( idst, n ).noalias() =
		((Eigen::VectorXd*)v.m_pVector)->segment( isrc, n );
}




void CPKLAVectorD_Eigen::Add( const CPKLAVectorD_Eigen & v ) {
	if (&v == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAVectorD_Eigen::Add(): Error: Self addition.\n\n" );
		PKABORT;
	}
	(*(Eigen::VectorXd*)m_pVector).noalias() += *(Eigen::VectorXd*)v.m_pVector;
}




void CPKLAVectorD_Eigen::AddScaled( const CPKLAVectorD_Eigen & v, double scale ) {
	if (&v == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAVectorD_Eigen::AddScaled(): Error: Self addition.\n\n" );
		PKABORT;
	}
	(*(Eigen::VectorXd*)m_pVector).noalias() += scale * *(Eigen::VectorXd*)v.m_pVector;
}




void CPKLAVectorD_Eigen::ZeroFill() {
	((Eigen::VectorXd*)m_pVector)->setZero();
}




double CPKLAVectorD_Eigen::GetNorm() {
	return ((Eigen::VectorXd*)m_pVector)->norm();
}




double* CPKLAVectorD_Eigen::GetRawPointer_RW() {
	return ((Eigen::VectorXd*)m_pVector)->data();
}




const double* CPKLAVectorD_Eigen::GetRawPointer_Const() const {
	return ((Eigen::VectorXd*)m_pVector)->data();
}




void CPKLAVectorD_Eigen::Print( int maxentries, const char *fname, const char *title, double factor ) const {
	FILE *f;
	int n1, n2, i;
	if (fname != NULL) {
		f = fopen( fname, "a+b" );
		if (f == NULL) {
			m_IN.pkiprintf_err( "\nCPKLAVectorD_Eigen::Print(): Error: Could not open \"%s\" for writing.\n\n", fname );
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




CPKLAVectorD_Eigen CPKLAVectorD_Eigen::Zero( CPKInstance & inst, int n ) {
	CPKLAVectorD_Eigen tmp( inst );
	*(Eigen::VectorXd*)tmp.m_pVector = Eigen::VectorXd::Zero( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLAVectorD_Eigen::Unset( CPKInstance & inst, int n ) {
	CPKLAVectorD_Eigen tmp( inst );
	*(Eigen::VectorXd*)tmp.m_pVector = Eigen::VectorXd( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLAVectorD_Eigen::Ones( CPKInstance & inst, int n ) {
	CPKLAVectorD_Eigen tmp( inst );
	*(Eigen::VectorXd*)tmp.m_pVector = Eigen::VectorXd::Ones( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLAVectorD_Eigen::Constant( CPKInstance & inst, int n, double f ) {
	CPKLAVectorD_Eigen tmp( inst );
	*(Eigen::VectorXd*)tmp.m_pVector = Eigen::VectorXd::Constant( n, f );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*sizeof(double) );
	return tmp;
}











CPKLAVectorC_Eigen::CPKLAVectorC_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_VEC_OTHER )
	#endif
{
	m_pVector = new Eigen::VectorXcd();
}




CPKLAVectorC_Eigen::CPKLAVectorC_Eigen( const CPKLAVectorC_Eigen & vec ) : m_IN( vec.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( vec.m_iMemLogID )
	#endif
{
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)vec.m_pVector)->rows()*2*sizeof(double) );
	m_pVector = new Eigen::VectorXcd( *(Eigen::VectorXcd*)vec.m_pVector );
}




CPKLAVectorC_Eigen::CPKLAVectorC_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pVector = new Eigen::VectorXcd();
}




CPKLAVectorC_Eigen::CPKLAVectorC_Eigen( CPKInstance & inst, int n ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_VEC_OTHER )
	#endif
{
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)n*2*sizeof(double) );
	m_pVector = new Eigen::VectorXcd( n );
}




CPKLAVectorC_Eigen::CPKLAVectorC_Eigen( CPKInstance & inst, int n, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)n*2*sizeof(double) );
	m_pVector = new Eigen::VectorXcd( n );
}




CPKLAVectorC_Eigen::~CPKLAVectorC_Eigen() {
	if (m_pVector != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
		delete (Eigen::VectorXcd*)m_pVector;
		m_pVector = NULL;
	}
}




CPKLAVectorC_Eigen & CPKLAVectorC_Eigen::operator = ( const CPKLAVectorC_Eigen & vec ) {
	if (&vec == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAVectorC_Eigen::operator =: Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (m_pVector == NULL) {
		m_IN.pkiprintf_err( "\nCPKLAVectorC_Eigen::operator =: Error: m_pVector == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
	(*(Eigen::VectorXcd*)m_pVector).noalias() = *(Eigen::VectorXcd*)vec.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
	return *this;
}




CPKLAVectorC_Eigen::CPKLAVectorC_Eigen( CPKLAVectorC_Eigen && vec ) noexcept : m_IN( vec.m_IN ) {
	m_pVector = vec.m_pVector;
	vec.m_pVector = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = vec.m_iMemLogID;
		vec.m_iMemLogID = PK_MEMLOG_VEC_OTHER;
	#endif
}




CPKLAVectorC_Eigen & CPKLAVectorC_Eigen::operator = ( CPKLAVectorC_Eigen && vec ) noexcept {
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




void CPKLAVectorC_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		size_t size = 0;
		if (m_pVector != NULL)
			size = ((Eigen::VectorXcd*)m_pVector)->rows() * ((Eigen::VectorXcd*)m_pVector)->cols()*2*sizeof(double);
		PK_MEMLOG_FREE_VAR( m_iMemLogID, size );
		m_iMemLogID = id;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, size );
	#else
		UNUSED(id);
	#endif
}




void CPKLAVectorC_Eigen::Resize( int n ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
	*(Eigen::VectorXcd*)m_pVector = Eigen::VectorXcd( n );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::VectorXcd*)m_pVector)->rows()*2*sizeof(double) );
}




std::complex<double> & CPKLAVectorC_Eigen::operator () ( int n ) {
	return (*(Eigen::VectorXcd*)m_pVector)( n );
}




std::complex<double> CPKLAVectorC_Eigen::operator () ( int n ) const {
	return (*(Eigen::VectorXcd*)m_pVector)( n );
}




int CPKLAVectorC_Eigen::GetDim() const {
	return (int)((Eigen::VectorXcd*)m_pVector)->rows();
}




CPKLAVectorC_Eigen CPKLAVectorC_Eigen::Zero( CPKInstance & inst, int n ) {
	CPKLAVectorC_Eigen tmp( inst );
	*(Eigen::VectorXcd*)tmp.m_pVector = Eigen::VectorXcd::Zero( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*2*sizeof(double) );
	return tmp;
}




CPKLAVectorC_Eigen CPKLAVectorC_Eigen::Unset( CPKInstance & inst, int n ) {
	CPKLAVectorC_Eigen tmp( inst );
	*(Eigen::VectorXcd*)tmp.m_pVector = Eigen::VectorXcd( n );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_VEC_OTHER, (PK_INT_TYPE)n*2*sizeof(double) );
	return tmp;
}













CPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	m_pMatrix = new Eigen::MatrixXd();
}




CPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pMatrix = new Eigen::MatrixXd();
}




CPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen( const CPKLAMatrixD_Eigen & mat ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( mat.m_iMemLogID )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::MatrixXd( *(Eigen::MatrixXd*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
}




CPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen( const CPKLAMatrixD_Eigen & mat, CPKMemLogID id ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::MatrixXd( *(Eigen::MatrixXd*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
}




CPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen( CPKInstance & inst, int r, int c ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_Construct );
	m_pMatrix = new Eigen::MatrixXd( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(double) );
}




CPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_Construct );
	m_pMatrix = new Eigen::MatrixXd( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(double) );
}




CPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen( CPKLAMatrixD_Eigen && mat ) noexcept : m_IN( mat.m_IN ) {
	m_pMatrix = mat.m_pMatrix;
	mat.m_pMatrix = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = mat.m_iMemLogID;
		mat.m_iMemLogID = PK_MEMLOG_MAT_OTHER;
	#endif
}




CPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen( CPKInstance & inst, const std::vector<std::vector<double>> & src ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_Construct );
	const int rows = (int)src.size();
	if (rows == 0) {
		// Empty matrix
		m_pMatrix = new Eigen::MatrixXd();
		PK_TIMER_STOP_4( LINALG_Mat_Construct );
		return;
	}
	const int cols = (int)src[ 0 ].size();
	if (cols == 0) {
		// Empty matrix
		m_pMatrix = new Eigen::MatrixXd();
		PK_TIMER_STOP_4( LINALG_Mat_Construct );
		return;
	}
	m_pMatrix = new Eigen::MatrixXd( rows, cols );
	for (int zr=0;zr<rows;zr++) {
		if ((int)src[ zr ].size() != cols) {
			m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::CPKLAMatrixD_Eigen(): Error: Source 2D array has non-uniform row sizes.\n\n" );
			PKABORT;
		}
		for (int zc=0;zc<cols;zc++) {
			(*(Eigen::MatrixXd*)m_pMatrix)( zr, zc ) = src[ zr ][ zc ];
		}
	}
	PK_TIMER_STOP_4( LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)rows*cols*sizeof(double) );
}




CPKLAMatrixD_Eigen::~CPKLAMatrixD_Eigen() {
	if (m_pMatrix != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
		PK_TIMER_START_4( LINALG_Mat_Destruct );
		delete (Eigen::MatrixXd*)m_pMatrix;
		PK_TIMER_STOP_4( LINALG_Mat_Destruct );
		m_pMatrix = NULL;
	}
}




CPKLAMatrixD_Eigen & CPKLAMatrixD_Eigen::operator = ( const CPKLAMatrixD_Eigen & mat ) {
	if (&mat == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::operator =: Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (m_pMatrix == NULL) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::operator =: Error: m_pMatrix == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_START_4( LINALG_Mat_Assign );
	(*(Eigen::MatrixXd*)m_pMatrix).noalias() = *(Eigen::MatrixXd*)mat.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	return *this;
}




CPKLAMatrixD_Eigen & CPKLAMatrixD_Eigen::operator = ( CPKLAMatrixD_Eigen && mat ) noexcept {
	PK_TIMER_START_4( LINALG_Mat_Assign );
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
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	return *this;
}




void CPKLAMatrixD_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		size_t size = 0;
		if (m_pMatrix != NULL)
			size = ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double);
		PK_MEMLOG_FREE_VAR( m_iMemLogID, size );
		m_iMemLogID = id;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, size );
	#else
		UNUSED(id);
	#endif
}




void CPKLAMatrixD_Eigen::Resize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_START_4( LINALG_Mat_Resize );
	*(Eigen::MatrixXd*)m_pMatrix = Eigen::MatrixXd( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Resize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
}




double & CPKLAMatrixD_Eigen::operator () ( int r, int c ) {
	return (*(Eigen::MatrixXd*)m_pMatrix)( r, c );
}




double CPKLAMatrixD_Eigen::operator () ( int r, int c ) const {
	return (*(Eigen::MatrixXd*)m_pMatrix)( r, c );
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::GetBlock( int r, int c, int nr, int nc ) const {
	PK_TIMER_START_4( LINALG_AssignBlock );
	CPKLAMatrixD_Eigen tmp( m_IN, nr, nc );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXd*)m_pMatrix)->block( r, c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
	return tmp;
}




void CPKLAMatrixD_Eigen::AssignBlock( const CPKLAMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::AssignBlock(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXd*)m_pMatrix)->block( dst_r, dst_c, nr, nc ).noalias() =
		((Eigen::MatrixXd*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




void CPKLAMatrixD_Eigen::AddBlock( const CPKLAMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::AddBlock(): Error: Self addition.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_4( LINALG_AddBlock );
	((Eigen::MatrixXd*)m_pMatrix)->block( dst_r, dst_c, nr, nc ).noalias() +=
		((Eigen::MatrixXd*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AddBlock );
}




void CPKLAMatrixD_Eigen::AssignBlock_T( const CPKLAMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::AssignBlock_T(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXd*)m_pMatrix)->block( dst_r, dst_c, nc, nr ).noalias() =
		((Eigen::MatrixXd*)src.m_pMatrix)->block( src_r, src_c, nr, nc ).transpose();
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




void CPKLAMatrixD_Eigen::AssignBlock_Scale( const CPKLAMatrixD_Eigen & src, double scale, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::AssignBlock_Scale(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXd*)m_pMatrix)->block( dst_r, dst_c, nr, nc ).noalias() =
		scale * ((Eigen::MatrixXd*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




void CPKLAMatrixD_Eigen::AssignRow( const CPKLAMatrixD_Eigen & src, int src_r, int dst_r ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::AssignRow(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_3( LINALG_Mat_AssignRow );
	((Eigen::MatrixXd*)m_pMatrix)->row( dst_r ).noalias() = ((Eigen::MatrixXd*)src.m_pMatrix)->row( src_r );
	PK_TIMER_STOP_3( LINALG_Mat_AssignRow );
}




void CPKLAMatrixD_Eigen::AssignRow( const CPKLAVectorD_Eigen & src, int dst_r ) {
	PK_TIMER_START_3( LINALG_Mat_AssignRow );
	((Eigen::MatrixXd*)m_pMatrix)->row( dst_r ).noalias() = ((Eigen::VectorXd*)src.m_pVector)->transpose();
	PK_TIMER_STOP_3( LINALG_Mat_AssignRow );
}




void CPKLAMatrixD_Eigen::AssignRow_Scale( const CPKLAMatrixD_Eigen & src, double scale, int src_r, int dst_r ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::AssignRow_Scale(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_3( LINALG_Mat_AssignRow );
	((Eigen::MatrixXd*)m_pMatrix)->row( dst_r ).noalias() = scale * ((Eigen::MatrixXd*)src.m_pMatrix)->row( src_r );
	PK_TIMER_STOP_3( LINALG_Mat_AssignRow );
}




void CPKLAMatrixD_Eigen::AppendRows( const CPKLAMatrixD_Eigen & src, const int *src_rows, int n_rows ) {

	// if src_rows == NULL, the first n_rows rows from src are appended

	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::AppendRows(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (n_rows <= 0)
		return;

	PK_TIMER_START_3( LINALG_Mat_AppendRows );

	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );

	Eigen::MatrixXd & dst       = *(Eigen::MatrixXd*)m_pMatrix;
	const Eigen::MatrixXd & sm  = *(const Eigen::MatrixXd*)src.m_pMatrix;

	const Eigen::Index old_rows = dst.rows();
	const Eigen::Index cols     = sm.cols();
	const Eigen::Index new_rows = old_rows + (Eigen::Index)n_rows;
	const Eigen::Index src_ld   = sm.rows();

	if (((old_rows > 0) && (dst.cols() != cols)) || ((Eigen::Index)n_rows > src_ld)) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::AppendRows(): Error: Dimension mismatch.\n\n" );
		PKABORT;
	}

	Eigen::MatrixXd tmp( new_rows, cols );
	const double * __restrict old_ptr = dst.data();
	const double * __restrict src_ptr = sm.data();
	double * __restrict tmp_ptr       = tmp.data();

	PK_PRAGMA_OMP( "omp parallel for schedule(static) if ((size_t)new_rows * (size_t)cols >= 65536)" )
	for (Eigen::Index c = 0; c < cols; ++c) {
		double * __restrict dst_col = tmp_ptr + (size_t)c * (size_t)new_rows;
		if (old_rows > 0) {
			const double * __restrict old_col = old_ptr + (size_t)c * (size_t)old_rows;
			std::memcpy( dst_col, old_col, (size_t)old_rows * sizeof(double) );
		}
		const double * __restrict src_col = src_ptr + (size_t)c * (size_t)src_ld;
		double * __restrict dst_tail      = dst_col + old_rows;
		if (src_rows != nullptr) {
			for (int i = 0; i < n_rows; ++i)
				dst_tail[ i ] = src_col[ src_rows[ i ] ];
		} else
			std::memcpy( dst_tail, src_col, (size_t)n_rows * sizeof(double) );
	}

	dst.swap( tmp );

	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );

	PK_TIMER_STOP_3( LINALG_Mat_AppendRows );
}




void CPKLAMatrixD_Eigen::SetRowZero( int dst_r ) {
	((Eigen::MatrixXd*)m_pMatrix)->row( dst_r ).setZero();
}




void CPKLAMatrixD_Eigen::SetColZero( int dst_c ) {
	((Eigen::MatrixXd*)m_pMatrix)->col( dst_c ).setZero();
}




void CPKLAMatrixD_Eigen::AssignColumn( const CPKLAVectorD_Eigen & src, int dst_c ) {
	((Eigen::MatrixXd*)m_pMatrix)->block( 0, dst_c, ((Eigen::MatrixXd*)m_pMatrix)->rows(), 1 ).noalias() = *(Eigen::VectorXd*)src.m_pVector;
}




CPKLAVectorD_Eigen CPKLAMatrixD_Eigen::GetRowVector( int i ) const {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = ((Eigen::MatrixXd*)m_pMatrix)->row( i );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




double CPKLAMatrixD_Eigen::GetRowNorm( int i ) const {
	const double norm = ((Eigen::MatrixXd*)m_pMatrix)->row( i ).norm();
	return norm;
}




CPKLAVectorD_Eigen CPKLAMatrixD_Eigen::GetDiagonalVector() const {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = ((Eigen::MatrixXd*)m_pMatrix)->diagonal();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Transpose() const {
	CPKLAMatrixD_Eigen tmp( m_IN );
	PK_TIMER_START_4( LINALG_Mat_Transpose );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXd*)m_pMatrix)->transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Transpose );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Inverse() const {
	CPKLAMatrixD_Eigen tmp( m_IN );
	PK_TIMER_START_3( LINALG_Mat_Inverse );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXd*)m_pMatrix)->inverse();
	PK_TIMER_STOP_3( LINALG_Mat_Inverse );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::HouseholderQ() const {
	CPKLAMatrixD_Eigen tmp( m_IN );
	PK_TIMER_START_3( LINALG_QR_Actual );
	Eigen::HouseholderQR<Eigen::MatrixXd> qr( *(Eigen::MatrixXd*)m_pMatrix );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = qr.householderQ();
	PK_TIMER_STOP_3( LINALG_QR_Actual );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




// Computes rank-revealing column-pivoted QR factorization: A * P = Q * R.
// Writes the (rank x rank) upper-triangular factor R1 into R_out,
// writes the column permutation indices (length = number of columns of A) into perm_out,
// and returns the numerical rank using relative pivot tolerance relTol.
int CPKLAMatrixD_Eigen::ColPivQR( CPKLAMatrixD_Eigen & R_out, std::vector<int> & perm_out, double relTol ) const {

	const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)m_pMatrix;
	const int rows = (int)mat.rows();
	const int cols = (int)mat.cols();

	if ((rows <= 0) || (cols <= 0)) {
		R_out.Resize( 0, 0 );
		perm_out.clear();
		return 0;
	}

	Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr( rows, cols );
	qr.setThreshold( relTol );

	PK_TIMER_START_3( LINALG_QR_Actual );
	// The actual QR decomposition is computed in compute() here
	qr.compute( mat );
	PK_TIMER_STOP_3( LINALG_QR_Actual );

	int rank = (int)qr.rank();

	if (qr.maxPivot() <= 1.0e-15)
		rank = 0;

	R_out.Resize( rank, rank );

	if (rank > 0) {
		Eigen::MatrixXd R = Eigen::MatrixXd::Zero( rank, rank );
		R.triangularView<Eigen::Upper>() = qr.matrixQR().topLeftCorner( rank, rank );
		*(Eigen::MatrixXd*)R_out.m_pMatrix = R;
	}

	const Eigen::VectorXi & idx = qr.colsPermutation().indices();
	perm_out.resize( cols );
	for (int j = 0; j < cols; j++)
		perm_out[ j ] = idx( j );

	return rank;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::SolveUpperTriangular( const CPKLAMatrixD_Eigen & m ) const {
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() =
		((Eigen::MatrixXd*)m_pMatrix)->triangularView<Eigen::Upper>().solve( *(Eigen::MatrixXd*)m.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




void CPKLAMatrixD_Eigen::ConservativeResize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_START_4( LINALG_Mat_ConsResize );
	((Eigen::MatrixXd*)m_pMatrix)->conservativeResize( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_ConsResize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXd*)m_pMatrix)->rows() * ((Eigen::MatrixXd*)m_pMatrix)->cols()*sizeof(double) );
}




void CPKLAMatrixD_Eigen::InsertRows( const std::vector<int> & n_old, const std::vector<int> & n_new ) {

	PK_TIMER_START_3( LINALG_Mat_InsertRows );

	Eigen::MatrixXd & m = *(Eigen::MatrixXd*)m_pMatrix;

	// Index, not int: a large Kuf has more than 2^31 entries
	const Eigen::Index r_old = m.rows();
	const Eigen::Index c = m.cols();
	const int n_groups = (int)n_old.size();

	Eigen::Index sum_old = 0;
	Eigen::Index r_new = r_old;
	for (int g = 0; g < n_groups; g++) {
		sum_old += n_old[ g ];
		r_new += n_new[ g ];
	}

	if (((int)n_new.size() != n_groups) || (sum_old != r_old)) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::InsertRows(): Error: %d old rows in %d groups and %d groups of new rows, but the matrix has %ld rows. This signals a bug!\n\n",
			(int)sum_old, n_groups, (int)n_new.size(), (long)r_old );
		PKABORT;
	}

	if (r_new == r_old) {
		PK_TIMER_STOP_3( LINALG_Mat_InsertRows );
		return;
	}

	PK_MEMLOG_FREE_VAR( m_iMemLogID, r_old * c * sizeof(double) );

	// With one row, conservativeResize() keeps the data by a realloc, which grows a large block without copying it.
	// resize() keeps the data, as the size does not change.
	m.resize( 1, r_old * c );
	m.conservativeResize( 1, r_new * c );

	// Waves of columns from the end: in [a, b) with a * r_new >= b * r_old, every destination lies above
	// every source but its own, and the columns below a have not moved yet, so a wave moves in parallel
	double *p = m.data();
PK_PRAGMA_OMP( "omp parallel" )
	{
		Eigen::Index b = c;
		while (b > 0) {
			Eigen::Index a = (b * r_old + r_new - 1) / r_new;
			if (a > b - 1)
				a = b - 1;
PK_PRAGMA_OMP( "omp for schedule(static)" )
			for (Eigen::Index j = a; j < b; j++) {
				// Groups backwards, as each one moves to a higher address within its column
				Eigen::Index src = (j + 1) * r_old;
				Eigen::Index dst = (j + 1) * r_new;
				for (int g = n_groups - 1; g >= 0; g--) {
					dst -= n_old[ g ] + n_new[ g ];
					src -= n_old[ g ];
					memmove( p + dst, p + src, n_old[ g ] * sizeof(double) );
				}
			}
			b = a;
		}
	}

	m.resize( r_new, c );

	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, r_new * c * sizeof(double) );

	PK_TIMER_STOP_3( LINALG_Mat_InsertRows );
}




void CPKLAMatrixD_Eigen::ReplaceRows( const std::vector<int> & n_old, const std::vector<int> & n_keep, const std::vector<CPKLAMatrixD_Eigen> & rows ) {

	PK_TIMER_START_3( LINALG_Mat_ReplaceRows );

	Eigen::MatrixXd & m = *(Eigen::MatrixXd*)m_pMatrix;

	// Index, not int: B^T of the C_mat cache has more than 2^31 entries
	const Eigen::Index r_old = m.rows();
	const Eigen::Index c = m.cols();
	const int n_groups = (int)n_old.size();

	bool sizes_ok = (((int)n_keep.size() == n_groups) && ((int)rows.size() == n_groups));
	Eigen::Index sum_old = 0;
	Eigen::Index r_new = 0;
	for (int g = 0; sizes_ok && (g < n_groups); g++) {
		const Eigen::MatrixXd & rg = *(Eigen::MatrixXd*)rows[ g ].m_pMatrix;
		if ((rg.rows() > 0) && (rg.cols() != c))
			sizes_ok = false;
		if ((n_keep[ g ] < 0) || (n_keep[ g ] + rg.rows() > n_old[ g ]))
			sizes_ok = false;
		sum_old += n_old[ g ];
		r_new += n_keep[ g ] + rg.rows();
	}

	if (!sizes_ok || (sum_old != r_old)) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::ReplaceRows(): Error: %d row groups do not fit the %ld x %ld matrix. This signals a bug!\n\n",
			n_groups, (long)r_old, (long)c );
		PKABORT;
	}

	PK_MEMLOG_FREE_VAR( m_iMemLogID, r_old * c * sizeof(double) );

	// Waves of columns from the start: in [a, b) with b * r_new <= a * r_old, every destination lies below
	// every source but its own, and the columns from b on have not moved yet, so a wave moves in parallel.
	// Within a column the groups go forward, as each one moves to a lower address.
	double *p = m.data();
PK_PRAGMA_OMP( "omp parallel" )
	{
		Eigen::Index a = 0;
		while (a < c) {
			Eigen::Index b = ((r_new == r_old) || (r_new == 0)) ? c : (a * r_old) / r_new;
			if (b < a + 1)
				b = a + 1;
			if (b > c)
				b = c;
PK_PRAGMA_OMP( "omp for schedule(static)" )
			for (Eigen::Index j = a; j < b; j++) {
				Eigen::Index src = j * r_old;
				Eigen::Index dst = j * r_new;
				for (int g = 0; g < n_groups; g++) {
					const Eigen::MatrixXd & rg = *(Eigen::MatrixXd*)rows[ g ].m_pMatrix;
					memmove( p + dst, p + src, n_keep[ g ] * sizeof(double) );
					dst += n_keep[ g ];
					if (rg.rows() > 0) {
						memcpy( p + dst, rg.data() + j * rg.rows(), rg.rows() * sizeof(double) );
						dst += rg.rows();
					}
					src += n_old[ g ];
				}
			}
			a = b;
		}
	}

	// With one row, conservativeResize() keeps the data by a realloc, which shrinks the block without copying it.
	// resize() keeps the data, as the size does not change.
	m.resize( 1, r_old * c );
	m.conservativeResize( 1, r_new * c );
	m.resize( r_new, c );

	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, r_new * c * sizeof(double) );

	PK_TIMER_STOP_3( LINALG_Mat_ReplaceRows );
}




void CPKLAMatrixD_Eigen::ScaleRow( int i, double f ) {
	((Eigen::MatrixXd*)m_pMatrix)->row( i ) *= f;
}




void CPKLAMatrixD_Eigen::Scale( double f ) {
	*(Eigen::MatrixXd*)m_pMatrix *= f;
}




double CPKLAMatrixD_Eigen::Determinant() const {
	return ((Eigen::MatrixXd*)m_pMatrix)->determinant();
}




double CPKLAMatrixD_Eigen::Trace() const {
	return ((Eigen::MatrixXd*)m_pMatrix)->trace();
}




int CPKLAMatrixD_Eigen::GetRows() const {
	return (int)((Eigen::MatrixXd*)m_pMatrix)->rows();
}




int CPKLAMatrixD_Eigen::GetCols() const {
	return (int)((Eigen::MatrixXd*)m_pMatrix)->cols();
}




bool CPKLAMatrixD_Eigen::IsSymmetric( double thresh ) const {
	return ((Eigen::MatrixXd*)m_pMatrix)->isApprox( ((Eigen::MatrixXd*)m_pMatrix)->transpose(), thresh );
}




double CPKLAMatrixD_Eigen::MaxEntry() const {
	return ((Eigen::MatrixXd*)m_pMatrix)->maxCoeff();
}




void CPKLAMatrixD_Eigen::Print( int maxrows, int maxcols, const char *fname, const char *title, double factor ) const {
	FILE *f;
	int rows1, rows2, cols1, cols2, r, c;
	if (fname != NULL) {
		f = fopen( fname, "a+b" );
		if (f == NULL) {
			m_IN.pkiprintf_err( "\nCPKLAMatrixD_Eigen::Print(): Error: Could not open \"%s\" for writing.\n\n", fname );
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




void CPKLAMatrixD_Eigen::ZeroFill() {
	PK_TIMER_START_3( LINALG_Mat_ZeroFill );
	Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)m_pMatrix;
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const Eigen::Index rows = mat.rows();
		const Eigen::Index cols = mat.cols();
		const std::size_t total_bytes =
			(size_t)rows * (size_t)cols * sizeof(double);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		constexpr std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if ((total_bytes < kParallelThresholdBytes) || (cols == 0) || (rows == 0)) {
			std::memset( mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (cols * tid) / nthreads;
			const Eigen::Index col_end    = (cols * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				double *ptr = mat.data() + col_begin * rows;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)rows * sizeof(double);
				std::memset( ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
		_end:;
	#else
		mat.setZero();
	#endif
	PK_TIMER_STOP_3( LINALG_Mat_ZeroFill );
}




void CPKLAMatrixD_Eigen::PrintValueRange() const {
	Eigen::MatrixXd & pmat = *(Eigen::MatrixXd*)m_pMatrix;
	const double *pdata = pmat.data();
	const size_t count = pmat.rows() * pmat.cols();
	double mi=1.0e30, ma=-1.0e30, absmi=1.0e30;
	for (size_t z=0;z<count;z++) {
		if (pdata[ z ] < mi)
			mi = pdata[ z ];
		if (pdata[ z ] > ma)
			ma = pdata[ z ];
		if ((pdata[ z ] != 0) && (fabs( pdata[ z ] ) < absmi))
			absmi = fabs( pdata[ z ] );
	}
	m_IN.pkiprintf( "Matrix ( %d x %d ), Value range: Min %.10E, Max %.10E, AbsMin %.10E\n",
		(int)pmat.rows(), (int)pmat.cols(), mi, ma, absmi );
}




void CPKLAMatrixD_Eigen::ExportValueHistogram( const char *s ) const {
	Eigen::MatrixXd & pmat = *(Eigen::MatrixXd*)m_pMatrix;
	const double *pdata = pmat.data();
	const size_t count = pmat.rows() * pmat.cols();
	double mi=1.0e30, ma=-1.0e30, absmi=1.0e30;
	for (size_t z=0;z<count;z++) {
		if (pdata[ z ] < mi)
			mi = pdata[ z ];
		if (pdata[ z ] > ma)
			ma = pdata[ z ];
		if ((pdata[ z ] != 0) && (fabs( pdata[ z ] ) < absmi))
			absmi = fabs( pdata[ z ] );
	}
	m_IN.pkiprintf( "Matrix ( %d x %d ), Value range: Min %.10E, Max %.10E, AbsMin %.10E\n",
		(int)pmat.rows(), (int)pmat.cols(), mi, ma, absmi );
	m_IN.pkiprintf( "Exporting histogram to \"%s\" ... ", s );
	FILE *a = fopen( s, "wb" );
	if (a == NULL)
		PKABORT;
	const double logmi = log10( absmi );
	const double logma = log10( std::max( fabs( ma ), fabs( mi ) ) );
	const double logrange = logma - logmi;
	const int bins = (int)(logrange * 20.0) + 1;
	std::vector<double> fabin( bins+1, 0.0 );
	for (size_t z=0;z<count;z++) {
		if (pdata[ z ] == 0.0) {
			fabin[ 0 ]++;
			continue;
		}
		const double logval = log10( fabs( pdata[ z ] ) );
		fabin[ (int)((logval-logmi)/(logma-logmi)*(bins-1)) ]++;
	}
	for (int i=0;i<(int)fabin.size();i++) {
		if (i == 0)
			fprintf( a, "0.0;  " );
		else
			fprintf( a, "%.10E;  ", pow( 10.0, (((double)i/(bins-1))*(logma-logmi)+logmi) ) );
		fprintf( a, "%.10E\n", fabin[ i ] );
	}
	fclose( a );
	m_IN.pkiprintf( "Done.\n" );
}




// The static members


CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Identity( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Identity );
	CPKLAMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Identity( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Identity );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Identity( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_3B( inst, LINALG_Mat_Identity );
	CPKLAMatrixD_Eigen tmp( inst, id );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Identity( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Identity );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Constant( CPKInstance & inst, int r, int c, double f ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Constant );
	CPKLAMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Constant( r, c, f );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Constant );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Constant( CPKInstance & inst, int r, int c, double f, CPKMemLogID id ) {
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_3B( inst, LINALG_Mat_Constant );
	CPKLAMatrixD_Eigen tmp( inst, id );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Constant( r, c, f );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Constant );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Zero( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixD_Eigen tmp( inst );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		// Quick multi-threaded zero fill
		Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)tmp.m_pMatrix;
		mat = Eigen::MatrixXd( r, c );
		const std::size_t total_bytes =
			(size_t)r * (size_t)c * sizeof(double);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		const std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if (total_bytes < kParallelThresholdBytes) {
			std::memset( mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (c * tid) / nthreads;
			const Eigen::Index col_end    = (c * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				double *ptr = mat.data() + col_begin * r;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)r * sizeof(double);
				std::memset( ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
_end:;
	#else
		*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Zero( r, c );
	#endif
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Zero( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixD_Eigen tmp( inst, id );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		// Quick multi-threaded zero fill
		Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)tmp.m_pMatrix;
		mat = Eigen::MatrixXd( r, c );
		const std::size_t total_bytes =
			(size_t)r * (size_t)c * sizeof(double);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		const std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if (total_bytes < kParallelThresholdBytes) {
			std::memset( mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (c * tid) / nthreads;
			const Eigen::Index col_end    = (c * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				double *ptr = mat.data() + col_begin * r;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)r * sizeof(double);
				std::memset( ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
_end:;
	#else
		*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd::Zero( r, c );
	#endif
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Unset( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixD_Eigen tmp( inst );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLAMatrixD_Eigen::Unset( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixD_Eigen tmp( inst, id );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = Eigen::MatrixXd( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}




// Get raw data pointer (read/write access) for column-major memory layout
double* CPKLAMatrixD_Eigen::GetRawPointer_CM_RW() {
	return ((Eigen::MatrixXd*)m_pMatrix)->data();
}




// Get raw data pointer (constant read access) for column-major memory layout
const double* CPKLAMatrixD_Eigen::GetRawPointer_CM_Const() const {
	return ((Eigen::MatrixXd*)m_pMatrix)->data();
}




// Get raw data pointer (read/write access) for column-major memory layout
double* CPKLAMatrixD_Eigen::GetRawPointer_Column_CM_RW( int c ) {
	return ((Eigen::MatrixXd*)m_pMatrix)->col( c ).data();
}




// Get raw data pointer (constant read access) for column-major memory layout
const double* CPKLAMatrixD_Eigen::GetRawPointer_Column_CM_Const( int c ) const {
	return ((Eigen::MatrixXd*)m_pMatrix)->col( c ).data();
}













CPKLAMatrixF_Eigen::CPKLAMatrixF_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_SP_OTHER )
	#endif
{
	m_pMatrix = new Eigen::MatrixXf();
}




CPKLAMatrixF_Eigen::CPKLAMatrixF_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pMatrix = new Eigen::MatrixXf();
}




CPKLAMatrixF_Eigen::CPKLAMatrixF_Eigen( const CPKLAMatrixF_Eigen & mat ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( mat.m_iMemLogID )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::MatrixXf( *(Eigen::MatrixXf*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
}




CPKLAMatrixF_Eigen::CPKLAMatrixF_Eigen( const CPKLAMatrixF_Eigen & mat, CPKMemLogID id ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::MatrixXf( *(Eigen::MatrixXf*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
}




CPKLAMatrixF_Eigen::CPKLAMatrixF_Eigen( CPKInstance & inst, int r, int c ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_SP_OTHER )
	#endif
{
	PK_TIMER_START_4B( inst, LINALG_Mat_Construct );
	m_pMatrix = new Eigen::MatrixXf( r, c );
	PK_TIMER_STOP_4B( inst, LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(float) );
}




CPKLAMatrixF_Eigen::CPKLAMatrixF_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4B( inst, LINALG_Mat_Construct );
	m_pMatrix = new Eigen::MatrixXf( r, c );
	PK_TIMER_STOP_4B( inst, LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(float) );
}




CPKLAMatrixF_Eigen::CPKLAMatrixF_Eigen( CPKLAMatrixF_Eigen && mat ) noexcept : m_IN( mat.m_IN ) {
	m_pMatrix = mat.m_pMatrix;
	mat.m_pMatrix = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = mat.m_iMemLogID;
		mat.m_iMemLogID = PK_MEMLOG_MAT_SP_OTHER;
	#endif
}




CPKLAMatrixF_Eigen::~CPKLAMatrixF_Eigen() {
	if (m_pMatrix != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
		PK_TIMER_START_4( LINALG_Mat_Destruct );
		delete (Eigen::MatrixXf*)m_pMatrix;
		PK_TIMER_STOP_4( LINALG_Mat_Destruct );
		m_pMatrix = NULL;
	}
}




CPKLAMatrixF_Eigen & CPKLAMatrixF_Eigen::operator = ( const CPKLAMatrixF_Eigen & mat ) {
	if (&mat == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixF_Eigen::operator =: Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (m_pMatrix == NULL) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixF_Eigen::operator =: Error: m_pMatrix == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
	PK_TIMER_START_4( LINALG_Mat_Assign );
	(*(Eigen::MatrixXf*)m_pMatrix).noalias() = *(Eigen::MatrixXf*)mat.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
	return *this;
}




CPKLAMatrixF_Eigen & CPKLAMatrixF_Eigen::operator = ( CPKLAMatrixF_Eigen && mat ) noexcept {
	PK_TIMER_START_4( LINALG_Mat_Assign );
	if (this != &mat) {
		if (m_pMatrix != NULL) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
			delete (Eigen::MatrixXf*)m_pMatrix;
		}
		PK_MEMLOG_FREE_VAR( mat.m_iMemLogID, ((Eigen::MatrixXf*)mat.m_pMatrix)->rows() * ((Eigen::MatrixXf*)mat.m_pMatrix)->cols()*sizeof(float) );
		m_pMatrix = mat.m_pMatrix;
		mat.m_pMatrix = nullptr;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
	}
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	return *this;
}




void CPKLAMatrixF_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		size_t size = 0;
		if (m_pMatrix != NULL)
			size = ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float);
		PK_MEMLOG_FREE_VAR( m_iMemLogID, size );
		m_iMemLogID = id;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, size );
	#else
		UNUSED(id);
	#endif
}




void CPKLAMatrixF_Eigen::Resize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
	PK_TIMER_START_4( LINALG_Mat_Resize );
	*(Eigen::MatrixXf*)m_pMatrix = Eigen::MatrixXf( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Resize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
}




float & CPKLAMatrixF_Eigen::operator () ( int r, int c ) {
	return (*(Eigen::MatrixXf*)m_pMatrix)( r, c );
}




float CPKLAMatrixF_Eigen::operator () ( int r, int c ) const {
	return (*(Eigen::MatrixXf*)m_pMatrix)( r, c );
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::GetBlock( int r, int c, int nr, int nc ) const {
	PK_TIMER_START_4( LINALG_AssignBlock );
	CPKLAMatrixF_Eigen tmp( m_IN, nr, nc );
	(*(Eigen::MatrixXf*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXf*)m_pMatrix)->block( r, c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
	return tmp;
}




void CPKLAMatrixF_Eigen::AssignBlock( const CPKLAMatrixF_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixF_Eigen::AssignBlock(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXf*)m_pMatrix)->block( dst_r, dst_c, nr, nc ).noalias() =
		((Eigen::MatrixXf*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




void CPKLAMatrixF_Eigen::AddBlock( const CPKLAMatrixF_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixF_Eigen::AddBlock(): Error: Self addition.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_4( LINALG_AddBlock );
	((Eigen::MatrixXf*)m_pMatrix)->block( dst_r, dst_c, nr, nc ).noalias() +=
		((Eigen::MatrixXf*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AddBlock );
}




void CPKLAMatrixF_Eigen::AssignBlock_T( const CPKLAMatrixF_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixF_Eigen::AssignBlock_T(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXf*)m_pMatrix)->block( dst_r, dst_c, nc, nr ).noalias() =
		((Eigen::MatrixXf*)src.m_pMatrix)->block( src_r, src_c, nr, nc ).transpose();
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




void CPKLAMatrixF_Eigen::AssignBlock_Scale( const CPKLAMatrixF_Eigen & src, float scale, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixF_Eigen::AssignBlock_Scale(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_4( LINALG_AssignBlock );
	((Eigen::MatrixXf*)m_pMatrix)->block( dst_r, dst_c, nr, nc ).noalias() =
		scale * ((Eigen::MatrixXf*)src.m_pMatrix)->block( src_r, src_c, nr, nc );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Transpose() const {
	CPKLAMatrixF_Eigen tmp( m_IN );
	PK_TIMER_START_4( LINALG_Mat_Transpose );
	(*(Eigen::MatrixXf*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXf*)m_pMatrix)->transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Transpose );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_SP_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(float) );
	return tmp;
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Inverse() const {
	CPKLAMatrixF_Eigen tmp( m_IN );
	PK_TIMER_START_3( LINALG_Mat_Inverse );
	(*(Eigen::MatrixXf*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXf*)m_pMatrix)->inverse();
	PK_TIMER_STOP_3( LINALG_Mat_Inverse );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_SP_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(float) );
	return tmp;
}




void CPKLAMatrixF_Eigen::ConservativeResize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
	PK_TIMER_START_4( LINALG_Mat_ConsResize );
	((Eigen::MatrixXf*)m_pMatrix)->conservativeResize( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_ConsResize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXf*)m_pMatrix)->rows() * ((Eigen::MatrixXf*)m_pMatrix)->cols()*sizeof(float) );
}




void CPKLAMatrixF_Eigen::ScaleRow( int i, float f ) {
	((Eigen::MatrixXf*)m_pMatrix)->row( i ) *= f;
}




void CPKLAMatrixF_Eigen::Scale( float f ) {
	*(Eigen::MatrixXf*)m_pMatrix *= f;
}




float CPKLAMatrixF_Eigen::Determinant() const {
	return ((Eigen::MatrixXf*)m_pMatrix)->determinant();
}




float CPKLAMatrixF_Eigen::Trace() const {
	return ((Eigen::MatrixXf*)m_pMatrix)->trace();
}




int CPKLAMatrixF_Eigen::GetRows() const {
	return (int)((Eigen::MatrixXf*)m_pMatrix)->rows();
}




int CPKLAMatrixF_Eigen::GetCols() const {
	return (int)((Eigen::MatrixXf*)m_pMatrix)->cols();
}




void CPKLAMatrixF_Eigen::Print( int maxrows, int maxcols, const char *fname, const char *title, float factor ) const {
	FILE *f;
	int rows1, rows2, cols1, cols2, r, c;
	if (fname != NULL) {
		f = fopen( fname, "a+b" );
		if (f == NULL) {
			m_IN.pkiprintf_err( "\nCPKLAMatrixF_Eigen::Print(): Error: Could not open \"%s\" for writing.\n\n", fname );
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


CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Identity( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Identity );
	CPKLAMatrixF_Eigen tmp( inst );
	*(Eigen::MatrixXf*)tmp.m_pMatrix = Eigen::MatrixXf::Identity( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_SP_OTHER, (PK_INT_TYPE)r*c*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Identity );
	return tmp;
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Identity( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_3B( inst, LINALG_Mat_Identity );
	CPKLAMatrixF_Eigen tmp( inst, id );
	*(Eigen::MatrixXf*)tmp.m_pMatrix = Eigen::MatrixXf::Identity( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Identity );
	return tmp;
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Constant( CPKInstance & inst, int r, int c, float f ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Constant );
	CPKLAMatrixF_Eigen tmp( inst );
	*(Eigen::MatrixXf*)tmp.m_pMatrix = Eigen::MatrixXf::Constant( r, c, f );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_SP_OTHER, (PK_INT_TYPE)r*c*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Constant );
	return tmp;
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Constant( CPKInstance & inst, int r, int c, float f, CPKMemLogID id ) {
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_3B( inst, LINALG_Mat_Constant );
	CPKLAMatrixF_Eigen tmp( inst, id );
	*(Eigen::MatrixXf*)tmp.m_pMatrix = Eigen::MatrixXf::Constant( r, c, f );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Constant );
	return tmp;
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Zero( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixF_Eigen tmp( inst );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		// Quick multi-threaded zero fill
		Eigen::MatrixXf & mat = *(Eigen::MatrixXf*)tmp.m_pMatrix;
		mat = Eigen::MatrixXf( r, c );
		const std::size_t total_bytes =
			(size_t)r * (size_t)c * sizeof(float);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		const std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if (total_bytes < kParallelThresholdBytes) {
			std::memset( mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (c * tid) / nthreads;
			const Eigen::Index col_end    = (c * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				float *ptr = mat.data() + col_begin * r;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)r * sizeof(float);
				std::memset( ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
_end:;
	#else
		*(Eigen::MatrixXf*)tmp.m_pMatrix = Eigen::MatrixXf::Zero( r, c );
	#endif
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_SP_OTHER, (PK_INT_TYPE)r*c*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Zero( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixF_Eigen tmp( inst, id );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		// Quick multi-threaded zero fill
		Eigen::MatrixXf & mat = *(Eigen::MatrixXf*)tmp.m_pMatrix;
		mat = Eigen::MatrixXf( r, c );
		const std::size_t total_bytes =
			(size_t)r * (size_t)c * sizeof(float);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		const std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if (total_bytes < kParallelThresholdBytes) {
			std::memset( mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (c * tid) / nthreads;
			const Eigen::Index col_end    = (c * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				float *ptr = mat.data() + col_begin * r;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)r * sizeof(float);
				std::memset( ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
_end:;
	#else
		*(Eigen::MatrixXf*)tmp.m_pMatrix = Eigen::MatrixXf::Zero( r, c );
	#endif
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Unset( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixF_Eigen tmp( inst );
	*(Eigen::MatrixXf*)tmp.m_pMatrix = Eigen::MatrixXf( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_SP_OTHER, (PK_INT_TYPE)r*c*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}




CPKLAMatrixF_Eigen CPKLAMatrixF_Eigen::Unset( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixF_Eigen tmp( inst, id );
	*(Eigen::MatrixXf*)tmp.m_pMatrix = Eigen::MatrixXf( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}




// Get raw data pointer (read/write access) for column-major memory layout
float* CPKLAMatrixF_Eigen::GetRawPointer_CM_RW() {
	return ((Eigen::MatrixXf*)m_pMatrix)->data();
}




// Get raw data pointer (constant read access) for column-major memory layout
const float* CPKLAMatrixF_Eigen::GetRawPointer_CM_Const() const {
	return ((Eigen::MatrixXf*)m_pMatrix)->data();
}













CPKLAMatrixC_Eigen::CPKLAMatrixC_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	m_pMatrix = new Eigen::MatrixXcd();
}




CPKLAMatrixC_Eigen::CPKLAMatrixC_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pMatrix = new Eigen::MatrixXcd();
}




CPKLAMatrixC_Eigen::CPKLAMatrixC_Eigen( const CPKLAMatrixC_Eigen & mat ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( mat.m_iMemLogID )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::MatrixXcd( *(Eigen::MatrixXcd*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
}




CPKLAMatrixC_Eigen::CPKLAMatrixC_Eigen( const CPKLAMatrixC_Eigen & mat, CPKMemLogID id ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::MatrixXcd( *(Eigen::MatrixXcd*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
}




CPKLAMatrixC_Eigen::CPKLAMatrixC_Eigen( CPKInstance & inst, int r, int c ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_OTHER )
	#endif
{
	PK_TIMER_START_4B( inst, LINALG_Mat_Construct );
	m_pMatrix = new Eigen::MatrixXcd( r, c );
	PK_TIMER_STOP_4B( inst, LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*2*sizeof(double) );
}




CPKLAMatrixC_Eigen::CPKLAMatrixC_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4B( inst, LINALG_Mat_Construct );
	m_pMatrix = new Eigen::MatrixXcd( r, c );
	PK_TIMER_STOP_4B( inst, LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*2*sizeof(double) );
}




CPKLAMatrixC_Eigen::CPKLAMatrixC_Eigen( CPKLAMatrixC_Eigen && mat ) noexcept : m_IN( mat.m_IN ) {
	m_pMatrix = mat.m_pMatrix;
	mat.m_pMatrix = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = mat.m_iMemLogID;
		mat.m_iMemLogID = PK_MEMLOG_MAT_OTHER;
	#endif
}




CPKLAMatrixC_Eigen::~CPKLAMatrixC_Eigen() {
	if (m_pMatrix != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
		PK_TIMER_START_4( LINALG_Mat_Destruct );
		delete (Eigen::MatrixXcd*)m_pMatrix;
		PK_TIMER_STOP_4( LINALG_Mat_Destruct );
		m_pMatrix = NULL;
	}
}




CPKLAMatrixC_Eigen & CPKLAMatrixC_Eigen::operator = ( const CPKLAMatrixC_Eigen & mat ) {
	if (&mat == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixC_Eigen::operator =: Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (m_pMatrix == NULL) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixC_Eigen::operator =: Error: m_pMatrix == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
	PK_TIMER_START_4( LINALG_Mat_Assign );
	(*(Eigen::MatrixXcd*)m_pMatrix).noalias() = *(Eigen::MatrixXcd*)mat.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
	return *this;
}




CPKLAMatrixC_Eigen & CPKLAMatrixC_Eigen::operator = ( CPKLAMatrixC_Eigen && mat ) noexcept {
	PK_TIMER_START_4( LINALG_Mat_Assign );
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
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	return *this;
}




void CPKLAMatrixC_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		size_t size = 0;
		if (m_pMatrix != NULL)
			size = ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double);
		PK_MEMLOG_FREE_VAR( m_iMemLogID, size );
		m_iMemLogID = id;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, size );
	#else
		UNUSED(id);
	#endif
}




void CPKLAMatrixC_Eigen::Resize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
	PK_TIMER_START_4( LINALG_Mat_Resize );
	*(Eigen::MatrixXcd*)m_pMatrix = Eigen::MatrixXcd( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Resize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcd*)m_pMatrix)->rows() * ((Eigen::MatrixXcd*)m_pMatrix)->cols()*2*sizeof(double) );
}




void CPKLAMatrixC_Eigen::ZeroFill() {
	PK_TIMER_START_3( LINALG_Mat_ZeroFill );
	Eigen::MatrixXcd & mat = *(Eigen::MatrixXcd*)m_pMatrix;
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const Eigen::Index rows = mat.rows();
		const Eigen::Index cols = mat.cols();
		const std::size_t total_bytes =
			(size_t)rows * (size_t)cols * 2 * sizeof(double);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		constexpr std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if ((total_bytes < kParallelThresholdBytes) || (cols == 0) || (rows == 0)) {
			//std::memset( mat.data(), 0, total_bytes );
			std::memset( (double*)mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (cols * tid) / nthreads;
			const Eigen::Index col_end    = (cols * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				//std::complex<double> *ptr = mat.data() + col_begin * rows;
				double *ptr = (double*)(mat.data() + col_begin * rows);
				const std::size_t bytes =
					(size_t)local_cols * (size_t)rows * 2 * sizeof(double);
				std::memset( ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
		_end:;
	#else
		mat.setZero();
	#endif
	PK_TIMER_STOP_3( LINALG_Mat_ZeroFill );
}




std::complex<double> & CPKLAMatrixC_Eigen::operator () ( int r, int c ) {
	return (*(Eigen::MatrixXcd*)m_pMatrix)( r, c );
}




std::complex<double> CPKLAMatrixC_Eigen::operator () ( int r, int c ) const {
	return (*(Eigen::MatrixXcd*)m_pMatrix)( r, c );
}




int CPKLAMatrixC_Eigen::GetRows() const {
	return (int)((Eigen::MatrixXcd*)m_pMatrix)->rows();
}




int CPKLAMatrixC_Eigen::GetCols() const {
	return (int)((Eigen::MatrixXcd*)m_pMatrix)->cols();
}




CPKLAMatrixC_Eigen CPKLAMatrixC_Eigen::Zero( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixC_Eigen tmp( inst );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		// Quick multi-threaded zero fill
		Eigen::MatrixXcd & mat = *(Eigen::MatrixXcd*)tmp.m_pMatrix;
		mat = Eigen::MatrixXcd( r, c );
		const std::size_t total_bytes =
			(size_t)r * (size_t)c * 2 * sizeof(double);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		const std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if (total_bytes < kParallelThresholdBytes) {
			// Compilers may warn, but this is guaranteed to work under the C++ standard
			std::memset( (double*)mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (c * tid) / nthreads;
			const Eigen::Index col_end    = (c * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				std::complex<double> *ptr = mat.data() + col_begin * r;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)r * 2 * sizeof(double);
				// Compilers may warn, but this is guaranteed to work under the C++ standard
				std::memset( (double*)ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
_end:;
	#else
		*(Eigen::MatrixXcd*)tmp.m_pMatrix = Eigen::MatrixXcd::Zero( r, c );
	#endif
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*2*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




CPKLAMatrixC_Eigen CPKLAMatrixC_Eigen::Unset( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixC_Eigen tmp( inst );
	*(Eigen::MatrixXcd*)tmp.m_pMatrix = Eigen::MatrixXcd( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_OTHER, (PK_INT_TYPE)r*c*2*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}




CPKLAMatrixC_Eigen CPKLAMatrixC_Eigen::Zero( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixC_Eigen tmp( inst, id );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		// Quick multi-threaded zero fill
		Eigen::MatrixXcd & mat = *(Eigen::MatrixXcd*)tmp.m_pMatrix;
		mat = Eigen::MatrixXcd( r, c );
		const std::size_t total_bytes =
			(size_t)r * (size_t)c * 2 * sizeof(double);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		const std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if (total_bytes < kParallelThresholdBytes) {
			// Compilers may warn, but this is guaranteed to work under the C++ standard
			std::memset( (double*)mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (c * tid) / nthreads;
			const Eigen::Index col_end    = (c * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				std::complex<double> *ptr = mat.data() + col_begin * r;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)r * 2 * sizeof(double);
				// Compilers may warn, but this is guaranteed to work under the C++ standard
				std::memset( (double*)ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
_end:;
	#else
		*(Eigen::MatrixXcd*)tmp.m_pMatrix = Eigen::MatrixXcd::Zero( r, c );
	#endif
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*2*sizeof(double) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




// Get raw data pointer (read/write access) for column-major memory layout
std::complex<double>* CPKLAMatrixC_Eigen::GetRawPointer_CM_RW() {
	return ((Eigen::MatrixXcd*)m_pMatrix)->data();
}




// Get raw data pointer (constant read access) for column-major memory layout
const std::complex<double>* CPKLAMatrixC_Eigen::GetRawPointer_CM_Const() const {
	return ((Eigen::MatrixXcd*)m_pMatrix)->data();
}













CPKLAMatrixCF_Eigen::CPKLAMatrixCF_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_SP_OTHER )
	#endif
{
	m_pMatrix = new Eigen::MatrixXcf();
}




CPKLAMatrixCF_Eigen::CPKLAMatrixCF_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pMatrix = new Eigen::MatrixXcf();
}




CPKLAMatrixCF_Eigen::CPKLAMatrixCF_Eigen( const CPKLAMatrixCF_Eigen & mat ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( mat.m_iMemLogID )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::MatrixXcf( *(Eigen::MatrixXcf*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
}




CPKLAMatrixCF_Eigen::CPKLAMatrixCF_Eigen( const CPKLAMatrixCF_Eigen & mat, CPKMemLogID id ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::MatrixXcf( *(Eigen::MatrixXcf*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
}




CPKLAMatrixCF_Eigen::CPKLAMatrixCF_Eigen( CPKInstance & inst, int r, int c ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_MAT_SP_OTHER )
	#endif
{
	PK_TIMER_START_4B( inst, LINALG_Mat_Construct );
	m_pMatrix = new Eigen::MatrixXcf( r, c );
	PK_TIMER_STOP_4B( inst, LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*2*sizeof(float) );
}




CPKLAMatrixCF_Eigen::CPKLAMatrixCF_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4B( inst, LINALG_Mat_Construct );
	m_pMatrix = new Eigen::MatrixXcf( r, c );
	PK_TIMER_STOP_4B( inst, LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*2*sizeof(float) );
}




CPKLAMatrixCF_Eigen::CPKLAMatrixCF_Eigen( CPKLAMatrixCF_Eigen && mat ) noexcept : m_IN( mat.m_IN ) {
	m_pMatrix = mat.m_pMatrix;
	mat.m_pMatrix = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = mat.m_iMemLogID;
		mat.m_iMemLogID = PK_MEMLOG_MAT_SP_OTHER;
	#endif
}




CPKLAMatrixCF_Eigen::~CPKLAMatrixCF_Eigen() {
	if (m_pMatrix != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
		PK_TIMER_START_4( LINALG_Mat_Destruct );
		delete (Eigen::MatrixXcf*)m_pMatrix;
		PK_TIMER_STOP_4( LINALG_Mat_Destruct );
		m_pMatrix = NULL;
	}
}




CPKLAMatrixCF_Eigen & CPKLAMatrixCF_Eigen::operator = ( const CPKLAMatrixCF_Eigen & mat ) {
	if (&mat == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixCF_Eigen::operator =: Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (m_pMatrix == NULL) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixCF_Eigen::operator =: Error: m_pMatrix == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
	PK_TIMER_START_4( LINALG_Mat_Assign );
	(*(Eigen::MatrixXcf*)m_pMatrix).noalias() = *(Eigen::MatrixXcf*)mat.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
	return *this;
}




CPKLAMatrixCF_Eigen & CPKLAMatrixCF_Eigen::operator = ( CPKLAMatrixCF_Eigen && mat ) noexcept {
	PK_TIMER_START_4( LINALG_Mat_Assign );
	if (this != &mat) {
		if (m_pMatrix != NULL) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
			delete (Eigen::MatrixXcf*)m_pMatrix;
		}
		PK_MEMLOG_FREE_VAR( mat.m_iMemLogID, ((Eigen::MatrixXcf*)mat.m_pMatrix)->rows() * ((Eigen::MatrixXcf*)mat.m_pMatrix)->cols()*2*sizeof(float) );
		m_pMatrix = mat.m_pMatrix;
		mat.m_pMatrix = nullptr;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
	}
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	return *this;
}




void CPKLAMatrixCF_Eigen::SetID( int id ) {
	#ifdef PK_MEMLOG
		size_t size = 0;
		if (m_pMatrix != NULL)
			size = ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float);
		PK_MEMLOG_FREE_VAR( m_iMemLogID, size );
		m_iMemLogID = id;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, size );
	#else
		UNUSED(id);
	#endif
}




void CPKLAMatrixCF_Eigen::Resize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
	PK_TIMER_START_4( LINALG_Mat_Resize );
	*(Eigen::MatrixXcf*)m_pMatrix = Eigen::MatrixXcf( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Resize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::MatrixXcf*)m_pMatrix)->rows() * ((Eigen::MatrixXcf*)m_pMatrix)->cols()*2*sizeof(float) );
}




std::complex<float> & CPKLAMatrixCF_Eigen::operator () ( int r, int c ) {
	return (*(Eigen::MatrixXcf*)m_pMatrix)( r, c );
}




std::complex<float> CPKLAMatrixCF_Eigen::operator () ( int r, int c ) const {
	return (*(Eigen::MatrixXcf*)m_pMatrix)( r, c );
}




int CPKLAMatrixCF_Eigen::GetRows() const {
	return (int)((Eigen::MatrixXcf*)m_pMatrix)->rows();
}




int CPKLAMatrixCF_Eigen::GetCols() const {
	return (int)((Eigen::MatrixXcf*)m_pMatrix)->cols();
}




CPKLAMatrixCF_Eigen CPKLAMatrixCF_Eigen::Zero( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixCF_Eigen tmp( inst );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		// Quick multi-threaded zero fill
		Eigen::MatrixXcf & mat = *(Eigen::MatrixXcf*)tmp.m_pMatrix;
		mat = Eigen::MatrixXcf( r, c );
		const std::size_t total_bytes =
			(size_t)r * (size_t)c * 2 * sizeof(float);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		const std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if (total_bytes < kParallelThresholdBytes) {
			// Compilers may warn, but this is guaranteed to work under the C++ standard
			std::memset( (float*)mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (c * tid) / nthreads;
			const Eigen::Index col_end    = (c * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				std::complex<float> *ptr = mat.data() + col_begin * r;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)r * 2 * sizeof(float);
				// Compilers may warn, but this is guaranteed to work under the C++ standard
				std::memset( (float*)ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
_end:;
	#else
		*(Eigen::MatrixXcf*)tmp.m_pMatrix = Eigen::MatrixXcf::Zero( r, c );
	#endif
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_SP_OTHER, (PK_INT_TYPE)r*c*2*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




CPKLAMatrixCF_Eigen CPKLAMatrixCF_Eigen::Unset( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixCF_Eigen tmp( inst );
	*(Eigen::MatrixXcf*)tmp.m_pMatrix = Eigen::MatrixXcf( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_MAT_SP_OTHER, (PK_INT_TYPE)r*c*2*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}




CPKLAMatrixCF_Eigen CPKLAMatrixCF_Eigen::Zero( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixCF_Eigen tmp( inst, id );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		// Quick multi-threaded zero fill
		Eigen::MatrixXcf & mat = *(Eigen::MatrixXcf*)tmp.m_pMatrix;
		mat = Eigen::MatrixXcf( r, c );
		const std::size_t total_bytes =
			(size_t)r * (size_t)c * 2 * sizeof(float);

		// Avoid OpenMP overhead on small matrices (tune threshold for your hardware)
		const std::size_t kParallelThresholdBytes = 2 * 1024 * 1024; // 2 MB
		if (total_bytes < kParallelThresholdBytes) {
			// Compilers may warn, but this is guaranteed to work under the C++ standard
			std::memset( (float*)mat.data(), 0, total_bytes );
			goto _end;
		}

PK_PRAGMA_OMP( "omp parallel" )
		{
			const int tid = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();

			// Static contiguous column partitioning (matches schedule(static) loops)
			const Eigen::Index col_begin  = (c * tid) / nthreads;
			const Eigen::Index col_end    = (c * (tid + 1)) / nthreads;
			const Eigen::Index local_cols = col_end - col_begin;

			if (local_cols > 0) {
				std::complex<float> *ptr = mat.data() + col_begin * r;
				const std::size_t bytes =
					(size_t)local_cols * (size_t)r * 2 * sizeof(float);
				// Compilers may warn, but this is guaranteed to work under the C++ standard
				std::memset( (float*)ptr, 0, bytes );
				// Equivalent Eigen alternative (if your compiler lowers setZero to memset):
				// mat.middleCols(col_begin, local_cols).setZero();
			}
		}
_end:;
	#else
		*(Eigen::MatrixXcf*)tmp.m_pMatrix = Eigen::MatrixXcf::Zero( r, c );
	#endif
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*2*sizeof(float) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




// Get raw data pointer (read/write access) for column-major memory layout
std::complex<float>* CPKLAMatrixCF_Eigen::GetRawPointer_CM_RW() {
	return ((Eigen::MatrixXcf*)m_pMatrix)->data();
}




// Get raw data pointer (constant read access) for column-major memory layout
const std::complex<float>* CPKLAMatrixCF_Eigen::GetRawPointer_CM_Const() const {
	return ((Eigen::MatrixXcf*)m_pMatrix)->data();
}















// Write a list of all matrix-matrix multiplications with their dimensions and timings to a text file
//#define PK_DEBUG_MATMUL



CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix * *(Eigen::MatrixXd*)m2.m_pMatrix;
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = m_IN.m_Timer.HRTimer_Get() - t0;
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




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix * ((Eigen::MatrixXd*)m2.m_pMatrix)->transpose();
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = m_IN.m_Timer.HRTimer_Get() - t0;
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




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_TN( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXd*)m1.m_pMatrix)->transpose() * *(Eigen::MatrixXd*)m2.m_pMatrix;
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = m_IN.m_Timer.HRTimer_Get() - t0;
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




// m1 * m2( row .. row + m1.cols() - 1, : ), without copying the rows of m2 out first
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_Rows( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, int row ) {
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix * ((Eigen::MatrixXd*)m2.m_pMatrix)->middleRows( row, m1.GetCols() );
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




// m1 * m2( row .. row + n_rows - 1, : )^T, without copying the rows of m2 out first
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Rows( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, int row, int n_rows ) {
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix * ((Eigen::MatrixXd*)m2.m_pMatrix)->middleRows( row, n_rows ).transpose();
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




// m1^T * m2( row .. row + m1.rows() - 1, : ), without copying the rows of m2 out first
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_TN_Rows( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, int row ) {
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXd*)m1.m_pMatrix)->transpose() * ((Eigen::MatrixXd*)m2.m_pMatrix)->middleRows( row, m1.GetRows() );
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Diag( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAVectorD_Eigen tmp( m_IN );
	// Diagonal of A * B^T: element-wise multiply A and B, then sum across the rows.
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = (((Eigen::MatrixXd*)m1.m_pMatrix)->cwiseProduct(*(Eigen::MatrixXd*)m2.m_pMatrix)).rowwise().sum();
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim() * sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = m_IN.m_Timer.HRTimer_Get() - t0;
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




CPKLAVectorD_Eigen CPKLinAlg_Eigen::MatMatMul_TN_Diag( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAVectorD_Eigen tmp( m_IN );
	// Diagonal of A^T * B: element-wise multiply A and B, sum down the columns,
	// and transpose the resulting RowVector back into a standard ColumnVector.
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = (((Eigen::MatrixXd*)m1.m_pMatrix)->cwiseProduct(*(Eigen::MatrixXd*)m2.m_pMatrix)).colwise().sum().transpose();
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim() * sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		const double t1 = m_IN.m_Timer.HRTimer_Get() - t0;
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




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMatMul( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2,
		const CPKLAMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix * *(Eigen::MatrixXd*)m2.m_pMatrix * *(Eigen::MatrixXd*)m3.m_pMatrix;
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x (%d|%d) x (%d|%d) --> (%d|%d)\n",
			m_IN.m_Timer.HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMatMul_TNN( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2,
		const CPKLAMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXd*)m1.m_pMatrix)->transpose() * *(Eigen::MatrixXd*)m2.m_pMatrix * *(Eigen::MatrixXd*)m3.m_pMatrix;
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d)^T x (%d|%d) x (%d|%d) --> (%d|%d)\n",
			m_IN.m_Timer.HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMatMul_NNT( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2,
		const CPKLAMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix * *(Eigen::MatrixXd*)m2.m_pMatrix * ((Eigen::MatrixXd*)m3.m_pMatrix)->transpose();
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x (%d|%d) x (%d|%d)^T --> (%d|%d)\n",
			m_IN.m_Timer.HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			m2.GetRows(), m2.GetCols(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatDiagMatMul_NNT( const CPKLAMatrixD_Eigen & m1, const CPKLAVectorD_Eigen & v2,
		const CPKLAMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix * ((Eigen::VectorXd*)v2.m_pVector)->asDiagonal() * ((Eigen::MatrixXd*)m3.m_pMatrix)->transpose();
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x diag(%d) x (%d|%d)^T --> (%d|%d)\n",
			m_IN.m_Timer.HRTimer_Get() - t0,
			m1.GetRows(), m1.GetCols(),
			v2.GetDim(),
			m3.GetRows(), m3.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatDiagMatMul_NNT( const CPKLAMatrixD_Eigen & m13, const CPKLAVectorD_Eigen & v2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	const Eigen::VectorXd & d = *(Eigen::VectorXd*)v2.m_pVector;
	Eigen::MatrixXd & res = *(Eigen::MatrixXd*)tmp.m_pMatrix;
	if ((m13.GetRows() == 0) || (d.size() == 0))
		// Eigen's rank update divides by the factor's dimensions, so keep empty factors away from it
		res = Eigen::MatrixXd::Zero( m13.GetRows(), m13.GetRows() );
	else {
		#ifdef PK_USE_BLAS
			// dsyrk fills only the lower triangle (half the flops) and is multithreaded
			const bool rank_update = (d.minCoeff() >= 0.0);
		#else
			// Eigen parallelizes only the general product, not the rank update
			const bool rank_update = false;
		#endif
		if (rank_update) {
			res = Eigen::MatrixXd::Zero( m13.GetRows(), m13.GetRows() );
			res.selfadjointView<Eigen::Lower>().rankUpdate( *(Eigen::MatrixXd*)m13.m_pMatrix * d.cwiseSqrt().asDiagonal() );
		} else
			res.noalias() = *(Eigen::MatrixXd*)m13.m_pMatrix * d.asDiagonal() * ((Eigen::MatrixXd*)m13.m_pMatrix)->transpose();
		// The result is symmetric: copy the lower triangle into the upper one
		res = res.selfadjointView<Eigen::Lower>();
	}
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d) x diag(%d) x (%d|%d)^T --> (%d|%d)\n",
			m_IN.m_Timer.HRTimer_Get() - t0,
			m13.GetRows(), m13.GetCols(),
			v2.GetDim(),
			m13.GetRows(), m13.GetCols(),
			tmp.GetRows(), tmp.GetCols()
		);
		fclose( a );
	#endif
	return tmp;
}




// C += alpha * m1 * diag( v2 ) * m3^T, accumulated by the product itself: no temporary of C's size
void CPKLinAlg_Eigen::MatDiagMatMul_NNT_Add( CPKLAMatrixD_Eigen & C, double alpha, const CPKLAMatrixD_Eigen & m1, const CPKLAVectorD_Eigen & v2,
		const CPKLAMatrixD_Eigen & m3 ) {

	Eigen::MatrixXd & mC = *(Eigen::MatrixXd*)C.m_pMatrix;
	const Eigen::VectorXd & d = *(Eigen::VectorXd*)v2.m_pVector;

	if ((mC.rows() != m1.GetRows()) || (mC.cols() != m3.GetRows())) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::MatDiagMatMul_NNT_Add(): Error: C is %ld x %ld, but the product %d x %d. This signals a bug!\n\n",
			(long)mC.rows(), (long)mC.cols(), m1.GetRows(), m3.GetRows() );
		PKABORT;
	}

	if ((m1.GetRows() == 0) || (m3.GetRows() == 0) || (d.size() == 0))
		return;

	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	mC.noalias() += alpha * (*(Eigen::MatrixXd*)m1.m_pMatrix * d.asDiagonal()) * ((Eigen::MatrixXd*)m3.m_pMatrix)->transpose();
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
}




// C += alpha * m13 * diag( v2 ) * m13^T for a symmetric C, as MatDiagMatMul_NNT( m13, v2 ) but accumulated in C
void CPKLinAlg_Eigen::MatDiagMatMul_NNT_Add( CPKLAMatrixD_Eigen & C, double alpha, const CPKLAMatrixD_Eigen & m13, const CPKLAVectorD_Eigen & v2 ) {

	Eigen::MatrixXd & mC = *(Eigen::MatrixXd*)C.m_pMatrix;
	const Eigen::MatrixXd & mA = *(Eigen::MatrixXd*)m13.m_pMatrix;
	const Eigen::VectorXd & d = *(Eigen::VectorXd*)v2.m_pVector;
	const Eigen::Index n = mA.rows();

	if ((mC.rows() != n) || (mC.cols() != n)) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::MatDiagMatMul_NNT_Add(): Error: C is %ld x %ld, but the product %ld x %ld. This signals a bug!\n\n",
			(long)mC.rows(), (long)mC.cols(), (long)n, (long)n );
		PKABORT;
	}

	// Eigen's rank update divides by the factor's dimensions, so keep empty factors away from it
	if ((n == 0) || (d.size() == 0))
		return;

	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );

	#ifdef PK_USE_BLAS
		// dsyrk updates only the lower triangle (half the flops) and is multithreaded
		const bool rank_update = (d.minCoeff() >= 0.0);
	#else
		// Eigen parallelizes only the general product, not the rank update
		const bool rank_update = false;
	#endif

	if (rank_update)
		mC.selfadjointView<Eigen::Lower>().rankUpdate( mA * d.cwiseSqrt().asDiagonal(), alpha );
	else
		mC.noalias() += alpha * (mA * d.asDiagonal()) * mA.transpose();

	// Lower triangle into the upper one, column by column on all threads
	double *p = mC.data();
PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 64)" )
	for (Eigen::Index j = 1; j < n; j++)
		for (Eigen::Index i = 0; i < j; i++)
			p[ j * n + i ] = p[ i * n + j ];

	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMatMatMatMul_TNNNN( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2,
		const CPKLAMatrixD_Eigen & m3, const CPKLAMatrixD_Eigen & m4, const CPKLAMatrixD_Eigen & m5 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = m_IN.m_Timer.HRTimer_Get();
	#endif
	PK_TIMER_START_3( LINALG_Mat_Mat_Mul );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = ((Eigen::MatrixXd*)m1.m_pMatrix)->transpose() * *(Eigen::MatrixXd*)m2.m_pMatrix *
		*(Eigen::MatrixXd*)m3.m_pMatrix * *(Eigen::MatrixXd*)m4.m_pMatrix * *(Eigen::MatrixXd*)m5.m_pMatrix;
	PK_TIMER_STOP_3( LINALG_Mat_Mat_Mul );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	#ifdef PK_DEBUG_MATMUL
		FILE *a = fopen( "debug_matmul.txt", "a+b" );
		fprintf( a, "%12.7f  (%d|%d)^T x (%d|%d) x (%d|%d) x (%d|%d) x (%d|%d) --> (%d|%d)\n",
			m_IN.m_Timer.HRTimer_Get() - t0,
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




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatAdd( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	PK_TIMER_START_4( LINALG_Mat_Add );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix + *(Eigen::MatrixXd*)m2.m_pMatrix;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_Add );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatAddDiagonalMat( const CPKLAMatrixD_Eigen & m1, const CPKLAVectorD_Eigen & v2 ) {
	PK_TIMER_START_4( LINALG_Mat_Add );
	CPKLAMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = *(Eigen::MatrixXd*)m1.m_pMatrix;
	((Eigen::MatrixXd*)tmp.m_pMatrix)->diagonal() += *(Eigen::VectorXd*)v2.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_Add );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatDiff( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	PK_TIMER_START_4( LINALG_Mat_Diff );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = *(Eigen::MatrixXd*)m1.m_pMatrix - *(Eigen::MatrixXd*)m2.m_pMatrix;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_Diff );
	return tmp;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::MatVecMul( const CPKLAMatrixD_Eigen & m, const CPKLAVectorD_Eigen & v ) {
	PK_TIMER_START_3( LINALG_Mat_Vec_Mul );
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = *(Eigen::MatrixXd*)m.m_pMatrix * *(Eigen::VectorXd*)v.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	PK_TIMER_STOP_3( LINALG_Mat_Vec_Mul );
	return tmp;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::MatVecMul_T( const CPKLAMatrixD_Eigen & m, const CPKLAVectorD_Eigen & v ) {
	PK_TIMER_START_3( LINALG_Mat_Vec_Mul );
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = ((Eigen::MatrixXd*)m.m_pMatrix)->transpose() * *(Eigen::VectorXd*)v.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	PK_TIMER_STOP_3( LINALG_Mat_Vec_Mul );
	return tmp;
}




double CPKLinAlg_Eigen::DotP( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2 ) {
	PK_TIMER_START_3( LINALG_DotP );
	const double t = ((Eigen::VectorXd*)v1.m_pVector)->dot( *(Eigen::VectorXd*)v2.m_pVector );
	PK_TIMER_STOP_3( LINALG_DotP );
	return t;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::VecDiff( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2 ) {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = *(Eigen::VectorXd*)v1.m_pVector - *(Eigen::VectorXd*)v2.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::VecAdd( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2 ) {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = *(Eigen::VectorXd*)v1.m_pVector + *(Eigen::VectorXd*)v2.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::VecAdd( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2,
		const CPKLAVectorD_Eigen & v3 ) {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = *(Eigen::VectorXd*)v1.m_pVector + *(Eigen::VectorXd*)v2.m_pVector + *(Eigen::VectorXd*)v3.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::VecAdd( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2,
		const CPKLAVectorD_Eigen & v3, const CPKLAVectorD_Eigen & v4 ) {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = *(Eigen::VectorXd*)v1.m_pVector + *(Eigen::VectorXd*)v2.m_pVector + *(Eigen::VectorXd*)v3.m_pVector + *(Eigen::VectorXd*)v4.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::VecVecCWMul( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2 ) {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = ((Eigen::VectorXd*)v1.m_pVector)->cwiseProduct( *(Eigen::VectorXd*)v2.m_pVector );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::VecScale( double f, const CPKLAVectorD_Eigen & m ) {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = f * *(Eigen::VectorXd*)m.m_pVector;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatScale( double f, const CPKLAMatrixD_Eigen & m ) {
	PK_TIMER_START_4( LINALG_Mat_Scale );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = f * *(Eigen::MatrixXd*)m.m_pMatrix;
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_Scale );
	return tmp;
}




double CPKLinAlg_Eigen::MatMaxAbsCWDiff( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	if ((m1.GetRows() != m2.GetRows()) || (m1.GetCols() != m2.GetCols())) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::MatMaxAbsCWDiff(): Error: Dimension mismatch.\n\n" );
		PKABORT;
	}
	if ((m1.GetRows() == 0) || (m1.GetCols() == 0))
		return 0.0;
	const Eigen::MatrixXd & pm1 = *(Eigen::MatrixXd*)m1.m_pMatrix;
	const Eigen::MatrixXd & pm2 = *(Eigen::MatrixXd*)m2.m_pMatrix;
	return (pm2 - pm1).cwiseAbs().maxCoeff();
}




double CPKLinAlg_Eigen::MatMaxRelCWDiff( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 ) {
	if ((m1.GetRows() != m2.GetRows()) || (m1.GetCols() != m2.GetCols())) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::MatMaxRelCWDiff(): Error: Dimension mismatch.\n\n" );
		PKABORT;
	}
	if ((m1.GetRows() == 0) || (m1.GetCols() == 0))
		return 0.0;
	const Eigen::MatrixXd & pm1 = *(Eigen::MatrixXd*)m1.m_pMatrix;
	const Eigen::MatrixXd & pm2 = *(Eigen::MatrixXd*)m2.m_pMatrix;
	return (pm2 - pm1).cwiseAbs().maxCoeff() / pm1.cwiseAbs().maxCoeff();
}




CPKLAMatrixD_Eigen CPKLAVectorD_Eigen::ToDiagonalMatrix() const {
	PK_TIMER_START_4( LINALG_ToDiagonalMatrix );
	CPKLAMatrixD_Eigen tmp( m_IN );
	*(Eigen::MatrixXd*)tmp.m_pMatrix = ((Eigen::VectorXd*)m_pVector)->asDiagonal();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_ToDiagonalMatrix );
	return tmp;
}




int CPKLinAlg_Eigen::GetMaxThreads() {
	return Eigen::nbThreads();
}




void CPKLinAlg_Eigen::SetMaxThreads( int n ) {
	m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SetMaxThreads(): Error: This should never be called. Discuss with MB.\n\n" );
	PKABORT;
	Eigen::setNbThreads( n );
}




CPKLAVectorD_Eigen CPKLinAlg_Eigen::VecKeepVals( const CPKLAVectorD_Eigen & v, std::vector<int> & i ) {
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = (*(Eigen::VectorXd*)v.m_pVector)( i );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




//CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatKeepRows( const CPKLAMatrixD_Eigen & m, std::vector<int> & i ) {
//	PK_TIMER_START_4( LINALG_Mat_KeepRows );
//	CPKLAMatrixD_Eigen tmp( m_IN );
//	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = (*(Eigen::MatrixXd*)m.m_pMatrix)( i, Eigen::placeholders::all );
//	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
//	PK_TIMER_STOP_4( LINALG_Mat_KeepRows );
//	return tmp;
//}




//#define PK_PROFILE_MAT_KEEP_ROWS


CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatKeepRows( const CPKLAMatrixD_Eigen & m, std::vector<int> & i ) {

	PK_TIMER_START_4( LINALG_Mat_KeepRows );

	#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
		const double t0 = omp_get_wtime();
	#endif

	CPKLAMatrixD_Eigen tmp( m_IN );
	const Eigen::MatrixXd & src = *(const Eigen::MatrixXd *)m.m_pMatrix;
	Eigen::MatrixXd & dst       = *(Eigen::MatrixXd *)tmp.m_pMatrix;

	const Eigen::Index src_rows = src.rows();
	const Eigen::Index cols     = src.cols();
	const Eigen::Index dst_rows = (Eigen::Index)i.size();

	dst.resize( dst_rows, cols ); // uninitialized allocation; parallel loop performs first-touch

	#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
		const double t1 = omp_get_wtime();
		double t2 = t1;
		bool prof_in_par  = (omp_in_parallel() != 0);
		bool prof_use_omp = false;
		bool prof_runs    = false;
		size_t prof_nruns = 0;
		int actual_thr    = 1;
		double min_thr_t  = 0.0, max_thr_t = 0.0;
	#endif

	if ((dst_rows > 0) && (cols > 0)) {

		const double * __restrict src_ptr = src.data();
		double * __restrict dst_ptr       = dst.data();
		const int * __restrict idx        = i.data();

		// Coalesce contiguous runs in `i` (handles sorted, unsorted, and duplicate indices)
		struct RowRun { Eigen::Index dst_r; Eigen::Index src_r; Eigen::Index len; };
		std::vector<RowRun> runs;
		runs.reserve( (size_t)dst_rows );
		{
			Eigen::Index r_start = 0;
			Eigen::Index s_start = idx[ 0 ];
			Eigen::Index len     = 1;
			for (Eigen::Index r = 1; r < dst_rows; r++) {
				if (idx[ r ] == s_start + len) {
					len++;
				} else {
					runs.push_back( { r_start, s_start, len } );
					r_start = r;
					s_start = idx[ r ];
					len     = 1;
				}
			}
			runs.push_back( { r_start, s_start, len } );
		}

		const bool use_runs = (runs.size() * 4 <= (size_t)dst_rows);

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const bool use_omp = (!omp_in_parallel()) && ((size_t)dst_rows * (size_t)cols >= 32768);
		#endif

		#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
			t2           = omp_get_wtime();
			prof_use_omp = use_omp;
			prof_runs    = use_runs;
			prof_nruns   = runs.size();
			std::vector<double> prof_thr( (size_t)(use_omp ? omp_get_max_threads() : 1), 0.0 );
		#endif

		if (use_runs) {
			const size_t n_runs = runs.size();
			const RowRun * __restrict run_ptr = runs.data();

			PK_PRAGMA_OMP( "omp parallel if(use_omp)" )
			{
				#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
					const int tid = omp_get_thread_num();
					if (tid == 0)
						actual_thr = omp_get_num_threads();
					const double tw0 = omp_get_wtime();
				#endif

				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (Eigen::Index c = 0; c < cols; c++) {
					const double * __restrict sc = src_ptr + (size_t)c * (size_t)src_rows;
					double * __restrict dc       = dst_ptr + (size_t)c * (size_t)dst_rows;
					for (size_t u = 0; u < n_runs; u++) {
						std::memcpy(
							dc + run_ptr[ u ].dst_r,
							sc + run_ptr[ u ].src_r,
							(size_t)run_ptr[ u ].len * sizeof(double)
						);
					}
				}

				#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
					prof_thr[ (size_t)tid ] = omp_get_wtime() - tw0;
				#endif
			}
		} else {
			PK_PRAGMA_OMP( "omp parallel if(use_omp)" )
			{
				#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
					const int tid = omp_get_thread_num();
					if (tid == 0)
						actual_thr = omp_get_num_threads();
					const double tw0 = omp_get_wtime();
				#endif

				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (Eigen::Index c = 0; c < cols; c++) {
					const double * __restrict sc = src_ptr + (size_t)c * (size_t)src_rows;
					double * __restrict dc       = dst_ptr + (size_t)c * (size_t)dst_rows;
					for (Eigen::Index r = 0; r < dst_rows; r++)
						dc[ r ] = sc[ idx[ r ] ];
				}

				#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
					prof_thr[ (size_t)tid ] = omp_get_wtime() - tw0;
				#endif
			}
		}

		#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
			min_thr_t = prof_thr[ 0 ];
			max_thr_t = prof_thr[ 0 ];
			for (int t = 1; t < actual_thr; t++) {
				if (prof_thr[ (size_t)t ] < min_thr_t) min_thr_t = prof_thr[ (size_t)t ];
				if (prof_thr[ (size_t)t ] > max_thr_t) max_thr_t = prof_thr[ (size_t)t ];
			}
		#endif
	}

	#if defined(PK_PROFILE_MAT_KEEP_ROWS) && defined(PK_USE_OMP) && defined(_OPENMP)
		const double t3 = omp_get_wtime();
		const double copy_s  = t3 - t2;
		const double dst_mb  = (double)dst_rows * (double)cols * sizeof(double) / (1024.0 * 1024.0);
		const double bw_gbs  = (copy_s > 0.0)
			? (2.0 * (double)dst_rows * (double)cols * sizeof(double) / (copy_s * 1.0e9))
			: 0.0;
		const double avg_run = (prof_nruns > 0) ? ((double)dst_rows / (double)prof_nruns) : 0.0;
		std::printf(
			"  MatKeepRows: (%lldx%lld)->(%lldx%lld) [%.1f MB] | total=%.2f (alloc=%.2f runs=%.2f copy=%.2f ms) | "
			"in_par=%d omp=%d thr=%d | mode=%s (n_runs=%zu, avg=%.1f) | BW=%.1f GB/s | thr[%.2f..%.2f] ms\n",
			(long long)src_rows, (long long)cols, (long long)dst_rows, (long long)cols, dst_mb,
			(t3 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3, copy_s * 1e3,
			prof_in_par ? 1 : 0, prof_use_omp ? 1 : 0, actual_thr,
			prof_runs ? "runs" : "gather", prof_nruns, avg_run,
			bw_gbs, min_thr_t * 1e3, max_thr_t * 1e3
		);
	#endif

	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, (size_t)dst.rows() * (size_t)dst.cols() * sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_KeepRows );
	return tmp;
}




//template <typename basetype>
//CPKLAMatrixCustom_Eigen<basetype> CPKLinAlg_Eigen::MatKeepRows( const CPKLAMatrixCustom_Eigen<basetype> & m, std::vector<int> & i ) {
//	PK_TIMER_START_4( LINALG_Mat_KeepRows );
//	CPKLAMatrixCustom_Eigen<basetype> tmp( m_IN );
//	(*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix).noalias() = (*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m.m_pMatrix)( i, Eigen::placeholders::all );
//	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_LPMAT_OTHER, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix)->cols()*sizeof(basetype) );
//	PK_TIMER_STOP_4( LINALG_Mat_KeepRows );
//	return tmp;
//}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype> CPKLinAlg_Eigen::MatKeepRows( const CPKLAMatrixCustom_Eigen<basetype> & m, std::vector<int> & i ) {

	PK_TIMER_START_4( LINALG_Mat_KeepRows );

	using EigenMat = Eigen::Matrix<basetype, Eigen::Dynamic, Eigen::Dynamic>;

	CPKLAMatrixCustom_Eigen<basetype> tmp( m_IN );
	const EigenMat & src = *(const EigenMat *)m.m_pMatrix;
	EigenMat & dst       = *(EigenMat *)tmp.m_pMatrix;

	const Eigen::Index src_rows = src.rows();
	const Eigen::Index cols     = src.cols();
	const Eigen::Index dst_rows = (Eigen::Index)i.size();

	dst.resize( dst_rows, cols );

	if ((dst_rows > 0) && (cols > 0)) {

		const basetype * __restrict src_ptr = src.data();
		basetype * __restrict dst_ptr       = dst.data();
		const int * __restrict idx          = i.data();

		// Coalesce contiguous runs in `i` (handles sorted, unsorted, and duplicate indices)
		struct RowRun { Eigen::Index dst_r; Eigen::Index src_r; Eigen::Index len; };
		std::vector<RowRun> runs;
		runs.reserve( (size_t)dst_rows );
		{
			Eigen::Index r_start = 0;
			Eigen::Index s_start = idx[ 0 ];
			Eigen::Index len     = 1;
			for (Eigen::Index r = 1; r < dst_rows; r++) {
				if (idx[ r ] == s_start + len) {
					len++;
				} else {
					runs.push_back( { r_start, s_start, len } );
					r_start = r;
					s_start = idx[ r ];
					len     = 1;
				}
			}
			runs.push_back( { r_start, s_start, len } );
		}

		const bool use_runs = (runs.size() * 4 <= (size_t)dst_rows);

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const bool use_omp = (!omp_in_parallel())
				&& ((size_t)dst_rows * (size_t)cols * sizeof(basetype) >= 262144);
		#endif

		if (use_runs) {
			const size_t n_runs = runs.size();
			const RowRun * __restrict run_ptr = runs.data();

			PK_PRAGMA_OMP( "omp parallel for schedule(static) if(use_omp)" )
			for (Eigen::Index c = 0; c < cols; c++) {
				const basetype * __restrict sc = src_ptr + (size_t)c * (size_t)src_rows;
				basetype * __restrict dc       = dst_ptr + (size_t)c * (size_t)dst_rows;
				for (size_t u = 0; u < n_runs; u++) {
					if constexpr (std::is_trivially_copyable_v<basetype>) {
						std::memcpy(
							(void *)(dc + run_ptr[ u ].dst_r),
							(const void *)(sc + run_ptr[ u ].src_r),
							(size_t)run_ptr[ u ].len * sizeof(basetype)
						);
					} else {
						const Eigen::Index len = run_ptr[ u ].len;
						const basetype * __restrict s = sc + run_ptr[ u ].src_r;
						basetype * __restrict d       = dc + run_ptr[ u ].dst_r;
						for (Eigen::Index k = 0; k < len; k++)
							d[ k ] = s[ k ];
					}
				}
			}
		} else {
			PK_PRAGMA_OMP( "omp parallel for schedule(static) if(use_omp)" )
			for (Eigen::Index c = 0; c < cols; c++) {
				const basetype * __restrict sc = src_ptr + (size_t)c * (size_t)src_rows;
				basetype * __restrict dc       = dst_ptr + (size_t)c * (size_t)dst_rows;
				for (Eigen::Index r = 0; r < dst_rows; r++)
					dc[ r ] = sc[ idx[ r ] ];
			}
		}
	}

	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_LPMAT_OTHER, (size_t)dst.rows() * (size_t)dst.cols() * sizeof(basetype) );
	PK_TIMER_STOP_4( LINALG_Mat_KeepRows );
	return tmp;
}




//CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatKeepCols( const CPKLAMatrixD_Eigen & m, std::vector<int> & j ) {
//	PK_TIMER_START_4( LINALG_Mat_KeepCols );
//	CPKLAMatrixD_Eigen tmp( m_IN );
//	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = (*(Eigen::MatrixXd*)m.m_pMatrix)( Eigen::placeholders::all, j );
//	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
//	PK_TIMER_STOP_4( LINALG_Mat_KeepCols );
//	return tmp;
//}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatKeepCols( const CPKLAMatrixD_Eigen & m, std::vector<int> & j ) {

	PK_TIMER_START_4( LINALG_Mat_KeepCols );

	CPKLAMatrixD_Eigen tmp( m_IN );
	const Eigen::MatrixXd & src = *(const Eigen::MatrixXd *)m.m_pMatrix;
	Eigen::MatrixXd & dst       = *(Eigen::MatrixXd *)tmp.m_pMatrix;

	const Eigen::Index rows     = src.rows();
	const Eigen::Index dst_cols = (Eigen::Index)j.size();

	dst.resize( rows, dst_cols );

	if ((rows > 0) && (dst_cols > 0)) {

		const double * __restrict src_ptr = src.data();
		double * __restrict dst_ptr       = dst.data();
		const int * __restrict idx        = j.data();
		const size_t col_bytes            = (size_t)rows * sizeof(double);

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const bool use_omp = (!omp_in_parallel()) && ((size_t)rows * (size_t)dst_cols >= 32768);
		#endif

		PK_PRAGMA_OMP( "omp parallel for schedule(static) if(use_omp)" )
		for (Eigen::Index c = 0; c < dst_cols; c++) {
			std::memcpy(
				dst_ptr + (size_t)c * (size_t)rows,
				src_ptr + (size_t)idx[ c ] * (size_t)rows,
				col_bytes
			);
		}
	}

	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, (size_t)dst.rows() * (size_t)dst.cols() * sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_KeepCols );
	return tmp;
}




CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatKeepRowsCols( const CPKLAMatrixD_Eigen & m,
		std::vector<int> & i, std::vector<int> & j ) {
	PK_TIMER_START_4( LINALG_Mat_KeepRowsCols );
	CPKLAMatrixD_Eigen tmp( m_IN );
	(*(Eigen::MatrixXd*)tmp.m_pMatrix).noalias() = (*(Eigen::MatrixXd*)m.m_pMatrix)( i, j );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, ((Eigen::MatrixXd*)tmp.m_pMatrix)->rows() * ((Eigen::MatrixXd*)tmp.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_4( LINALG_Mat_KeepRowsCols );
	return tmp;
}




// m with n_new_r[ g ] rows inserted after the n_old_r[ g ] rows of each row group g, and n_new_c[ h ] columns
// after the n_old_c[ h ] columns of each column group h. The new rows and columns are left unset.
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatInsertRowsCols( const CPKLAMatrixD_Eigen & m, const std::vector<int> & n_old_r, const std::vector<int> & n_new_r,
		const std::vector<int> & n_old_c, const std::vector<int> & n_new_c ) {

	PK_TIMER_START_3( LINALG_Mat_InsertRowsCols );

	const Eigen::MatrixXd & mm = *(Eigen::MatrixXd*)m.m_pMatrix;

	Eigen::Index r_old = 0, r_new = 0, c_old = 0, c_new = 0;
	for (int g = 0; g < (int)n_old_r.size(); g++) {
		r_old += n_old_r[ g ];
		r_new += n_old_r[ g ] + n_new_r[ g ];
	}
	for (int h = 0; h < (int)n_old_c.size(); h++) {
		c_old += n_old_c[ h ];
		c_new += n_old_c[ h ] + n_new_c[ h ];
	}

	if ((n_new_r.size() != n_old_r.size()) || (n_new_c.size() != n_old_c.size()) || (r_old != mm.rows()) || (c_old != mm.cols())) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::MatInsertRowsCols(): Error: %ld old rows and %ld old columns in the groups, but the matrix is %ld x %ld. This signals a bug!\n\n",
			(long)r_old, (long)c_old, (long)mm.rows(), (long)mm.cols() );
		PKABORT;
	}

	CPKLAMatrixD_Eigen tmp( m_IN );
	Eigen::MatrixXd & res = *(Eigen::MatrixXd*)tmp.m_pMatrix;
	res.resize( r_new, c_new );

	// New column of every old one
	std::vector<Eigen::Index> dst_col( c_old );
	Eigen::Index src = 0, dst = 0;
	for (int h = 0; h < (int)n_old_c.size(); h++) {
		for (int k = 0; k < n_old_c[ h ]; k++)
			dst_col[ src++ ] = dst + k;
		dst += n_old_c[ h ] + n_new_c[ h ];
	}

	// Column by column on all threads, the row groups of a column as contiguous pieces
	const double *ps = mm.data();
	double *pd = res.data();
PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
	for (Eigen::Index j = 0; j < c_old; j++) {
		const double *s = ps + j * r_old;
		double *d = pd + dst_col[ j ] * r_new;
		for (int g = 0; g < (int)n_old_r.size(); g++) {
			memcpy( d, s, n_old_r[ g ] * sizeof(double) );
			s += n_old_r[ g ];
			d += n_old_r[ g ] + n_new_r[ g ];
		}
	}

	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, res.rows() * res.cols() * sizeof(double) );
	PK_TIMER_STOP_3( LINALG_Mat_InsertRowsCols );
	return tmp;
}




// dst( dst_row + r, : ) = scale * src( src_row + r, : ) - sub( r, : ) for r < n_rows, an empty sub for a plain scaled copy.
// The same roundings as MatScale() followed by MatDiff(), column by column on all threads.
void CPKLinAlg_Eigen::AssignRows_ScaleDiff( CPKLAMatrixD_Eigen & dst, int dst_row, const CPKLAMatrixD_Eigen & src, int src_row, int n_rows,
		double scale, const CPKLAMatrixD_Eigen & sub ) {

	PK_TIMER_START_4( LINALG_Mat_AssignRows );

	Eigen::MatrixXd & mD = *(Eigen::MatrixXd*)dst.m_pMatrix;
	const Eigen::MatrixXd & mS = *(Eigen::MatrixXd*)src.m_pMatrix;
	const Eigen::MatrixXd & mG = *(Eigen::MatrixXd*)sub.m_pMatrix;
	const bool with_sub = (mG.rows() > 0);
	const Eigen::Index c = mD.cols();

	if ((mS.cols() != c) || (dst_row < 0) || (src_row < 0) || (n_rows < 0) || (dst_row + n_rows > mD.rows()) || (src_row + n_rows > mS.rows())
			|| (with_sub && ((mG.rows() != n_rows) || (mG.cols() != c)))) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::AssignRows_ScaleDiff(): Error: Rows %d .. %d of a %ld x %ld matrix into rows %d .. %d of a %ld x %ld one do not fit. This signals a bug!\n\n",
			src_row, src_row + n_rows - 1, (long)mS.rows(), (long)mS.cols(), dst_row, dst_row + n_rows - 1, (long)mD.rows(), (long)c );
		PKABORT;
	}

	// Two statements, so that the product is rounded before the difference (no fused multiply-add)
PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
	for (Eigen::Index j = 0; j < c; j++) {
		auto d = mD.col( j ).segment( dst_row, n_rows );
		d = scale * mS.col( j ).segment( src_row, n_rows );
		if (with_sub)
			d -= mG.col( j );
	}

	PK_TIMER_STOP_4( LINALG_Mat_AssignRows );
}




// C( dst_r + r, dst_c + k ) += scale[ z ] * X[ z ]( r, k ) for each z in turn, for r >= k only with lower (a diagonal block
// of a symmetric C). The same roundings as MatScale() followed by AddBlock() for each z, column by column on all threads.
void CPKLinAlg_Eigen::AddBlocks_Scale( CPKLAMatrixD_Eigen & C, int dst_r, int dst_c, const std::vector<const CPKLAMatrixD_Eigen*> & X,
		const std::vector<double> & scale, bool lower ) {

	PK_TIMER_START_4( LINALG_AddBlocks_Scale );

	Eigen::MatrixXd & mC = *(Eigen::MatrixXd*)C.m_pMatrix;
	const int n_z = (int)X.size();
	const Eigen::Index nr = (n_z > 0) ? ((Eigen::MatrixXd*)X[ 0 ]->m_pMatrix)->rows() : 0;
	const Eigen::Index nc = (n_z > 0) ? ((Eigen::MatrixXd*)X[ 0 ]->m_pMatrix)->cols() : 0;

	bool sizes_ok = (((int)scale.size() == n_z) && (dst_r >= 0) && (dst_c >= 0) && (dst_r + nr <= mC.rows()) && (dst_c + nc <= mC.cols())
		&& (!lower || (nr == nc)));
	for (int z = 0; sizes_ok && (z < n_z); z++)
		if ((((Eigen::MatrixXd*)X[ z ]->m_pMatrix)->rows() != nr) || (((Eigen::MatrixXd*)X[ z ]->m_pMatrix)->cols() != nc))
			sizes_ok = false;

	if (!sizes_ok) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::AddBlocks_Scale(): Error: %d blocks of %ld x %ld do not fit the %ld x %ld matrix at ( %d, %d ). This signals a bug!\n\n",
			n_z, (long)nr, (long)nc, (long)mC.rows(), (long)mC.cols(), dst_r, dst_c );
		PKABORT;
	}

PK_PRAGMA_OMP( "omp parallel" )
	{
		Eigen::VectorXd t( nr );
PK_PRAGMA_OMP( "omp for schedule(dynamic, 16)" )
		for (Eigen::Index k = 0; k < nc; k++) {
			const Eigen::Index r0 = lower ? k : 0;
			const Eigen::Index m = nr - r0;
			auto d = mC.col( dst_c + k ).segment( dst_r + r0, m );
			auto tm = t.head( m );
			// Two statements, so that each product is rounded before its sum (no fused multiply-add)
			for (int z = 0; z < n_z; z++) {
				tm = scale[ z ] * ((Eigen::MatrixXd*)X[ z ]->m_pMatrix)->col( k ).segment( r0, m );
				d += tm;
			}
		}
	}

	PK_TIMER_STOP_4( LINALG_AddBlocks_Scale );
}




// m^T, tile by tile on all threads; small matrices in one piece, as in Zero()
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatTranspose( const CPKLAMatrixD_Eigen & m ) {

	PK_TIMER_START_4( LINALG_Mat_Transpose );

	const Eigen::MatrixXd & mm = *(Eigen::MatrixXd*)m.m_pMatrix;
	CPKLAMatrixD_Eigen tmp( m_IN );
	Eigen::MatrixXd & res = *(Eigen::MatrixXd*)tmp.m_pMatrix;
	const Eigen::Index r = mm.rows();
	const Eigen::Index c = mm.cols();

	if ((std::size_t)r * (std::size_t)c * sizeof(double) < 2 * 1024 * 1024)
		res.noalias() = mm.transpose();
	else {
		res.resize( c, r );
		const Eigen::Index tile = 64;
PK_PRAGMA_OMP( "omp parallel for collapse(2) schedule(static)" )
		for (Eigen::Index jb = 0; jb < c; jb += tile)
			for (Eigen::Index ib = 0; ib < r; ib += tile) {
				const Eigen::Index nj = std::min( tile, c - jb );
				const Eigen::Index ni = std::min( tile, r - ib );
				res.block( jb, ib, nj, ni ).noalias() = mm.block( ib, jb, ni, nj ).transpose();
			}
	}

	PK_TIMER_STOP_4( LINALG_Mat_Transpose );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_MAT_OTHER, tmp.GetRows()*tmp.GetCols()*sizeof(double) );
	return tmp;
}




#ifdef UNUSED_CODE

// Forms A = [ D^1/2 Kuf^T ; L^T ]  →  A^T A = L * L^T + Kuf * D * Kuf^T  →  A^T A = Kuu + Kuf * D * Kuf^T  →  A^T A = Σ^-1 (i.e. the inverse posterior covariance).
void CPKLinAlg_Eigen::Form_A_Matrix( CPKLAMatrixD_Eigen & A, const CPKLAMatrixD_Eigen & Kuu,
		const CPKLAMatrixD_Eigen & Kuf, const CPKLAVectorD_Eigen & noise_vector_sqrt, const CPKLAMatrixD_Eigen & L ) {
	PK_TIMER_START_3( LINALG_Form_A_Matrix );
	PK_MEMLOG_FREE_VAR( A.m_iMemLogID, ((Eigen::MatrixXd*)A.m_pMatrix)->rows() * ((Eigen::MatrixXd*)A.m_pMatrix)->cols()*sizeof(double) );
	*(Eigen::MatrixXd*)A.m_pMatrix = Eigen::MatrixXd::Zero( Kuf.GetCols() + Kuu.GetCols(), Kuu.GetCols() );
	((Eigen::MatrixXd*)A.m_pMatrix)->block( 0, 0, Kuf.GetCols(), Kuu.GetCols() ).noalias() = ((Eigen::VectorXd*)noise_vector_sqrt.m_pVector)->asDiagonal() * ((Eigen::MatrixXd*)Kuf.m_pMatrix)->transpose();
	((Eigen::MatrixXd*)A.m_pMatrix)->block( Kuf.GetCols(), 0, Kuu.GetCols(), Kuu.GetCols() ).noalias() = ((Eigen::MatrixXd*)L.m_pMatrix)->transpose();
	PK_MEMLOG_ALLOCATE_VAR( A.m_iMemLogID, ((Eigen::MatrixXd*)A.m_pMatrix)->rows() * ((Eigen::MatrixXd*)A.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_3( LINALG_Form_A_Matrix );
}

#endif // UNUSED_CODE




// Forms A = [ D^1/2 Kuf^T ; L^T ]  →  A^T A = L * L^T + Kuf * D * Kuf^T  →  A^T A = Kuu + Kuf * D * Kuf^T  →  A^T A = Σ^-1 (i.e. the inverse posterior covariance).
void CPKLinAlg_Eigen::Form_A_Matrix_SplitKuf( CPKLAMatrixD_Eigen & A, const CPKLAMatrixD_Eigen & Kuu,
		const std::vector<CPKLAMatrixD_Eigen> & Kuf_kernels, const CPKLAVectorD_Eigen & noise_vector_sqrt, const CPKLAMatrixD_Eigen & L ) {

	PK_TIMER_START_3( LINALG_Form_A_Matrix );
	PK_MEMLOG_FREE_VAR( A.m_iMemLogID, ((Eigen::MatrixXd*)A.m_pMatrix)->rows() * ((Eigen::MatrixXd*)A.m_pMatrix)->cols()*sizeof(double) );

	const int kuf_cols = Kuf_kernels[ 0 ].GetCols();

	*(Eigen::MatrixXd*)A.m_pMatrix = Eigen::MatrixXd::Zero( kuf_cols + Kuu.GetCols(), Kuu.GetCols() );

	int count = 0;

	for (int z=0;z<(int)Kuf_kernels.size();z++) {

		((Eigen::MatrixXd*)A.m_pMatrix)->block( 0, count, kuf_cols, Kuf_kernels[ z ].GetRows() ).noalias() =
			((Eigen::VectorXd*)noise_vector_sqrt.m_pVector)->asDiagonal() * ((Eigen::MatrixXd*)Kuf_kernels[ z ].m_pMatrix)->transpose();

		count += Kuf_kernels[ z ].GetRows();
	}

	((Eigen::MatrixXd*)A.m_pMatrix)->block( kuf_cols, 0, Kuu.GetCols(), Kuu.GetCols() ).noalias() = ((Eigen::MatrixXd*)L.m_pMatrix)->transpose();

	PK_MEMLOG_ALLOCATE_VAR( A.m_iMemLogID, ((Eigen::MatrixXd*)A.m_pMatrix)->rows() * ((Eigen::MatrixXd*)A.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_3( LINALG_Form_A_Matrix );
}




void CPKLinAlg_Eigen::QR_Stuff( const CPKLAMatrixD_Eigen & A, const CPKLAVectorD_Eigen & b, CPKLAVectorD_Eigen & Q_b,
		const CPKLAMatrixD_Eigen & Kuu_eye, CPKLAMatrixD_Eigen & R_inv, bool silent ) {
	PK_TIMER_START_3( LINALG_QR_Stuff );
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

	PK_TIMER_START_3( LINALG_QR_Actual );

	// Here, the actual QR decomposition is computed.
	const Eigen::HouseholderQR<Eigen::MatrixXd> qr( *(Eigen::MatrixXd*)A.m_pMatrix );

	PK_TIMER_STOP_3( LINALG_QR_Actual );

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
			m_IN.pkiprintf_warn( "CPKLinAlg_Eigen::QR_Stuff(): Warning: Diagonal of the QR input matrix is very small (mean log10( |R_ii| ) = %f, log10( |det R| ) = %f), maybe the matrix is singular.\n",
				logdet_mean, logdet );
	}

	(*(Eigen::VectorXd*)Q_b.m_pVector).noalias() = qr.householderQ().transpose() * *(Eigen::VectorXd*)b.m_pVector;
	PK_MEMLOG_FREE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );
	(*(Eigen::MatrixXd*)R_inv.m_pMatrix).noalias() = qr.matrixQR().block( 0, 0, Kuu_eye.GetCols(), Kuu_eye.GetCols() ).triangularView<Eigen::Upper>().solve( *(Eigen::MatrixXd*)Kuu_eye.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_3( LINALG_QR_Stuff );
}




#ifdef UNUSED_CODE

// Forms M = (Kuu + jitter * I) + (Kuf * D * Kuf^T), with D = diag( noise_vector ) and Kuu + jitter * I = L * L^T.
// M is A^T A for the tall matrix A = [ D^1/2 Kuf^T ; L^T ] that Form_A_Matrix() builds, i.e. the inverse posterior covariance Sigma^-1.
// Only the lower triangle of M is filled, Cholesky_M_Stuff() reads only that one.
void CPKLinAlg_Eigen::Form_M_Matrix( CPKLAMatrixD_Eigen & M, const CPKLAMatrixD_Eigen & Kuu, const CPKLAMatrixD_Eigen & Kuf,
		const CPKLAVectorD_Eigen & noise_vector, const CPKLAMatrixD_Eigen & L ) {

	PK_TIMER_START_3( LINALG_Form_M_Matrix );
	PK_MEMLOG_FREE_VAR( M.m_iMemLogID, ((Eigen::MatrixXd*)M.m_pMatrix)->rows() * ((Eigen::MatrixXd*)M.m_pMatrix)->cols()*sizeof(double) );

	*(Eigen::MatrixXd*)M.m_pMatrix = Eigen::MatrixXd::Zero( Kuu.GetCols(), Kuu.GetCols() );
	// Lower block of A: L^T, contributing L * L^T.
	((Eigen::MatrixXd*)M.m_pMatrix)->selfadjointView<Eigen::Lower>().rankUpdate( *(Eigen::MatrixXd*)L.m_pMatrix );
	// Upper block of A: D^1/2 Kuf^T, contributing Kuf * D * Kuf^T.
	((Eigen::MatrixXd*)M.m_pMatrix)->selfadjointView<Eigen::Lower>().rankUpdate( *(Eigen::MatrixXd*)Kuf.m_pMatrix * ((Eigen::VectorXd*)noise_vector.m_pVector)->cwiseSqrt().asDiagonal() );

	PK_MEMLOG_ALLOCATE_VAR( M.m_iMemLogID, ((Eigen::MatrixXd*)M.m_pMatrix)->rows() * ((Eigen::MatrixXd*)M.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_3( LINALG_Form_M_Matrix );
}

#endif // UNUSED_CODE




// Forms M = (Kuu + jitter * I) + (Kuf * D * Kuf^T), with D = diag( noise_vector ) and Kuu + jitter * I = L * L^T.
// M is A^T A for the tall matrix A = [ D^1/2 Kuf^T ; L^T ] that Form_A_Matrix() builds, i.e. the inverse posterior covariance Sigma^-1.
// Only the lower triangle of M is filled, Cholesky_M_Stuff() reads only that one.
void CPKLinAlg_Eigen::Form_M_Matrix_SplitKuf( CPKLAMatrixD_Eigen & M, const CPKLAMatrixD_Eigen & Kuu,
		const std::vector<CPKLAMatrixD_Eigen> & Kuf_kernels, const CPKLAVectorD_Eigen & noise_vector, const CPKLAMatrixD_Eigen & L ) {

	PK_TIMER_START_3( LINALG_Form_M_Matrix );
	PK_MEMLOG_FREE_VAR( M.m_iMemLogID, ((Eigen::MatrixXd*)M.m_pMatrix)->rows() * ((Eigen::MatrixXd*)M.m_pMatrix)->cols()*sizeof(double) );

	*(Eigen::MatrixXd*)M.m_pMatrix = Eigen::MatrixXd::Zero( Kuu.GetCols(), Kuu.GetCols() );
	// Lower block of A: L^T, contributing L * L^T.
	((Eigen::MatrixXd*)M.m_pMatrix)->selfadjointView<Eigen::Lower>().rankUpdate( *(Eigen::MatrixXd*)L.m_pMatrix );

	const int n = Kuu.GetCols(); // = sum of the Kuf_kernels rows
	const int m = Kuf_kernels[ 0 ].GetCols();
	const Eigen::VectorXd sD = ((Eigen::VectorXd*)noise_vector.m_pVector)->cwiseSqrt();

	// Upper block of A: D^1/2 Kuf^T, contributing Kuf * D * Kuf^T.
	// Labels per block, as in Form_C_Matrix_SplitKuf(): an n x 4096 temporary
	const int block = 4096;
	Eigen::MatrixXd tmat( n, std::min( block, m ) );

	for (int j0=0;j0<m;j0+=block) {

		const int nb = std::min( block, m - j0 );
		auto tmat_b = tmat.leftCols( nb );

		// Column by column on all threads: Eigen runs the scaled copy on one
PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
		for (int j=0;j<nb;j++) {
			int r = 0;
			for (int z=0;z<(int)Kuf_kernels.size();z++) {
				const int nz = Kuf_kernels[ z ].GetRows();
				tmat_b.col( j ).segment( r, nz ).noalias() = sD( j0 + j ) * ((Eigen::MatrixXd*)Kuf_kernels[ z ].m_pMatrix)->col( j0 + j );
				r += nz;
			}
		}

		((Eigen::MatrixXd*)M.m_pMatrix)->selfadjointView<Eigen::Lower>().rankUpdate( tmat_b );
	}

	PK_MEMLOG_ALLOCATE_VAR( M.m_iMemLogID, ((Eigen::MatrixXd*)M.m_pMatrix)->rows() * ((Eigen::MatrixXd*)M.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_3( LINALG_Form_M_Matrix );
}




// One-pass Cholesky. Drop-in replacement for QR_Stuff(), with M = A^T A in place
// of A, and b = A^T b in place of b.
//
// Since M = L * L^T, the factor R = L^T is exactly the upper triangular factor that
// QR_Stuff() obtains from the QR of A ( R^T R = A^T A = M ). Both outputs therefore
// mean the same thing as in the Householder path, and the caller's post-processing is
// unchanged.
//
// The price of not touching the tall matrix is that M is formed explicitly, so
// cond( M ) = cond( A )^2. The Cholesky fails once that becomes too large, which is
// what the return value reports, the caller should then fall back to QR_Stuff().
bool CPKLinAlg_Eigen::Cholesky_M_Stuff( const CPKLAMatrixD_Eigen & M, const CPKLAVectorD_Eigen & b, CPKLAVectorD_Eigen & Q_b,
		const CPKLAMatrixD_Eigen & Kuu_eye, CPKLAMatrixD_Eigen & R_inv, bool silent ) {

	PK_TIMER_START_3( LINALG_Cholesky_M_Stuff );

	PK_TIMER_START_3( LINALG_Cholesky_Actual );
	const Eigen::LLT<Eigen::MatrixXd, Eigen::Lower> llt( *(Eigen::MatrixXd*)M.m_pMatrix );
	PK_TIMER_STOP_3( LINALG_Cholesky_Actual );

	if (llt.info() != Eigen::Success) {
		PK_TIMER_STOP_3( LINALG_Cholesky_M_Stuff );
		return false;
	}

	const Eigen::MatrixXd L = llt.matrixL();   // M = L * L^T, so R = L^T

	if (!silent) {
		// Determine absolute value of determinant to check for singularity...
		// diag( R ) == diag( L^T ) == diag( L ), so this is the same quantity that QR_Stuff() reports.
		// log₁₀ |det R| = log₁₀ |Πᵢ Rᵢᵢ| = log₁₀ Πᵢ|Rᵢᵢ| = Σᵢ log₁₀|Rᵢᵢ|
		double logdet = 0.0;
		for (int z=0;z<L.rows();z++)
			logdet += log10( fabs( L( z, z ) ) );
		const double logdet_mean = (L.rows() > 0) ? (logdet / L.rows()) : 0.0;
		//m_IN.pkiprintf( "@ LogDet %f\n", logdet );
		if ((logdet_mean < -8.0) || !CheckFinite( logdet ))
			m_IN.pkiprintf_warn( "CPKLinAlg_Eigen::Cholesky_M_Stuff(): Warning: Diagonal of the input matrix is very small (mean log10( |R_ii| ) = %f), maybe the matrix is singular.\n",
				logdet_mean );
	}

	// The leading entries of Q^T b are R^-T * (A^T b), and "b" already is A^T b here.
	(*(Eigen::VectorXd*)Q_b.m_pVector).noalias() = L.triangularView<Eigen::Lower>().solve( *(Eigen::VectorXd*)b.m_pVector );

	PK_MEMLOG_FREE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );
	(*(Eigen::MatrixXd*)R_inv.m_pMatrix).noalias() = L.transpose().triangularView<Eigen::Upper>().solve( *(Eigen::MatrixXd*)Kuu_eye.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );

	PK_TIMER_STOP_3( LINALG_Cholesky_M_Stuff );

	return true;
}




#ifdef UNUSED_CODE

// Forms C = L^-1 M L^-T = I + B^T B and c = B^T D^1/2 y, with B^T = L^-1 Kuf D^1/2, D = diag( noise_vector )
// and Kuu + jitter * I = L * L^T. M itself is never formed, see Cholesky_C_Stuff().
// B^T is built in blocks of labels, so no n_sparse x n_labels temporary is needed. Only the lower triangle of C is filled.
// L is block-diagonal with blocks of L_blocks[ k ] rows, so each block of B^T rows needs only its own block of L.
void CPKLinAlg_Eigen::Form_C_Matrix( CPKLAMatrixD_Eigen & C, CPKLAVectorD_Eigen & c, const CPKLAMatrixD_Eigen & Kuf,
		const CPKLAVectorD_Eigen & noise_vector, const CPKLAVectorD_Eigen & y, const CPKLAMatrixD_Eigen & L, const std::vector<int> & L_blocks ) {

	PK_TIMER_START_3( LINALG_Form_C_Matrix );

	PK_MEMLOG_FREE_VAR( C.m_iMemLogID, ((Eigen::MatrixXd*)C.m_pMatrix)->rows() * ((Eigen::MatrixXd*)C.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_FREE_VAR( c.m_iMemLogID, ((Eigen::VectorXd*)c.m_pVector)->rows()*sizeof(double) );

	const Eigen::MatrixXd & mL = *(Eigen::MatrixXd*)L.m_pMatrix;
	const Eigen::MatrixXd & mKuf = *(Eigen::MatrixXd*)Kuf.m_pMatrix;
	Eigen::MatrixXd & mC = *(Eigen::MatrixXd*)C.m_pMatrix;
	Eigen::VectorXd & vc = *(Eigen::VectorXd*)c.m_pVector;

	const int n = (int)mL.rows();
	const int m = (int)mKuf.cols();
	const Eigen::VectorXd sD = ((Eigen::VectorXd*)noise_vector.m_pVector)->cwiseSqrt();
	const Eigen::VectorXd sDy = sD.cwiseProduct( *(Eigen::VectorXd*)y.m_pVector );

	int n_blocks = 0;
	for (int k=0;k<(int)L_blocks.size();k++)
		n_blocks += L_blocks[ k ];

	if (n_blocks != n) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::Form_C_Matrix(): Error: The diagonal blocks of L have %d rows, but L has %d. This signals a bug!\n\n", n_blocks, n );
		PKABORT;
	}

	mC = Eigen::MatrixXd::Identity( n, n );
	vc = Eigen::VectorXd::Zero( n );

	// Labels per block: an n x 4096 temporary
	const int block = 4096;
	Eigen::MatrixXd BT( n, std::min( block, m ) );

	for (int j0=0;j0<m;j0+=block) {

		const int nb = std::min( block, m - j0 );
		auto BTb = BT.leftCols( nb );

		// Column by column on all threads: Eigen runs the scaled copy on one
PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
		for (int j=0;j<nb;j++)
			BTb.col( j ).noalias() = sD( j0 + j ) * mKuf.col( j0 + j );

		int row_counter = 0;
		for (int k=0;k<(int)L_blocks.size();k++) {
			const int nk = L_blocks[ k ];
			auto BTk = BTb.middleRows( row_counter, nk );
			mL.block( row_counter, row_counter, nk, nk ).triangularView<Eigen::Lower>().solveInPlace( BTk );
			row_counter += nk;
		}

		mC.selfadjointView<Eigen::Lower>().rankUpdate( BTb );
		vc.noalias() += BTb * sDy.segment( j0, nb );
	}

	PK_MEMLOG_ALLOCATE_VAR( C.m_iMemLogID, ((Eigen::MatrixXd*)C.m_pMatrix)->rows() * ((Eigen::MatrixXd*)C.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_ALLOCATE_VAR( c.m_iMemLogID, ((Eigen::VectorXd*)c.m_pVector)->rows()*sizeof(double) );

	PK_TIMER_STOP_3( LINALG_Form_C_Matrix );
}

#endif // UNUSED_CODE




// Forms C = L^-1 M L^-T = I + B^T B and c = B^T D^1/2 y as Form_C_Matrix(), from the per-kernel Kuf blocks.
// L is block-diagonal with blocks of L_blocks[ k ] rows, which do not cross kernels.
void CPKLinAlg_Eigen::Form_C_Matrix_SplitKuf( CPKLAMatrixD_Eigen & C, CPKLAVectorD_Eigen & c, const std::vector<CPKLAMatrixD_Eigen> & Kuf_kernels,
		const CPKLAVectorD_Eigen & noise_vector, const CPKLAVectorD_Eigen & y, const CPKLAMatrixD_Eigen & L, const std::vector<int> & L_blocks ) {

	PK_TIMER_START_3( LINALG_Form_C_Matrix );

	PK_MEMLOG_FREE_VAR( C.m_iMemLogID, ((Eigen::MatrixXd*)C.m_pMatrix)->rows() * ((Eigen::MatrixXd*)C.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_FREE_VAR( c.m_iMemLogID, ((Eigen::VectorXd*)c.m_pVector)->rows()*sizeof(double) );

	const Eigen::MatrixXd & mL = *(Eigen::MatrixXd*)L.m_pMatrix;
	Eigen::MatrixXd & mC = *(Eigen::MatrixXd*)C.m_pMatrix;
	Eigen::VectorXd & vc = *(Eigen::VectorXd*)c.m_pVector;

	const int n = (int)mL.rows(); // = sum of the Kuf_kernels rows
	const int m = Kuf_kernels[ 0 ].GetCols();
	const Eigen::VectorXd sD = ((Eigen::VectorXd*)noise_vector.m_pVector)->cwiseSqrt();
	const Eigen::VectorXd sDy = sD.cwiseProduct( *(Eigen::VectorXd*)y.m_pVector );

	int n_blocks = 0;
	for (int k=0;k<(int)L_blocks.size();k++)
		n_blocks += L_blocks[ k ];

	if (n_blocks != n) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::Form_C_Matrix_SplitKuf(): Error: The diagonal blocks of L have %d rows, but L has %d. This signals a bug!\n\n", n_blocks, n );
		PKABORT;
	}

	mC = Eigen::MatrixXd::Identity( n, n );
	vc = Eigen::VectorXd::Zero( n );

	// Labels per block: an n x 4096 temporary
	const int block = 4096;
	Eigen::MatrixXd BT( n, std::min( block, m ) );

	for (int j0=0;j0<m;j0+=block) {

		const int nb = std::min( block, m - j0 );
		auto BTb = BT.leftCols( nb );

		// Column by column on all threads: Eigen runs the scaled copy on one
PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
		for (int j=0;j<nb;j++) {
			int r = 0;
			for (int z=0;z<(int)Kuf_kernels.size();z++) {
				const int nz = Kuf_kernels[ z ].GetRows();
				BTb.col( j ).segment( r, nz ).noalias() = sD( j0 + j ) * ((Eigen::MatrixXd*)Kuf_kernels[ z ].m_pMatrix)->col( j0 + j );
				r += nz;
			}
		}

		int row_counter = 0;
		for (int k=0;k<(int)L_blocks.size();k++) {
			const int nk = L_blocks[ k ];
			auto BTk = BTb.middleRows( row_counter, nk );
			mL.block( row_counter, row_counter, nk, nk ).triangularView<Eigen::Lower>().solveInPlace( BTk );
			row_counter += nk;
		}

		mC.selfadjointView<Eigen::Lower>().rankUpdate( BTb );
		vc.noalias() += BTb * sDy.segment( j0, nb );
	}

	PK_MEMLOG_ALLOCATE_VAR( C.m_iMemLogID, ((Eigen::MatrixXd*)C.m_pMatrix)->rows() * ((Eigen::MatrixXd*)C.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_ALLOCATE_VAR( c.m_iMemLogID, ((Eigen::VectorXd*)c.m_pVector)->rows()*sizeof(double) );

	PK_TIMER_STOP_3( LINALG_Form_C_Matrix );
}




// Second pass of the Cholesky_C solver. Drop-in replacement for Cholesky_M_Stuff(), with C = L^-1 M L^-T
// in place of M, and c = L^-1 b in place of b ("b" being A^T b).
//
// With C = LB * LB^T, the factor R = LB^T L^T satisfies R^T R = L C L^T = M, the same R as in
// QR_Stuff() and Cholesky_M_Stuff(), so the caller's post-processing is unchanged. C >= I, so its
// Cholesky fails only when rounding reaches the margin of 1, and M is never formed: its rounding is
// measured against I, not against the jitter.
void CPKLinAlg_Eigen::Cholesky_C_Stuff( const CPKLAMatrixD_Eigen & C, const CPKLAVectorD_Eigen & c, CPKLAVectorD_Eigen & Q_b,
		const CPKLAMatrixD_Eigen & L_inv, CPKLAMatrixD_Eigen & R_inv, bool silent ) {

	PK_TIMER_START_3( LINALG_Cholesky_Stuff );

	PK_TIMER_START_3( LINALG_Cholesky_Actual );
	const Eigen::LLT<Eigen::MatrixXd, Eigen::Lower> llt( *(Eigen::MatrixXd*)C.m_pMatrix );
	PK_TIMER_STOP_3( LINALG_Cholesky_Actual );

	// C >= I, so it fails only for non-finite entries or ones so large that rounding reaches the margin of 1.
	if ((llt.info() != Eigen::Success) || !llt.matrixLLT().diagonal().allFinite()) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::Cholesky_C_Stuff(): Error: The Cholesky factorization of the %d x %d matrix C = I + B^T B failed. "
			"C >= I, so C has non-finite entries, or entries so large (a noise far below sigma) that rounding reaches the margin of 1.\n\n",
			C.GetRows(), C.GetCols() );
		PKABORT;
	}

	const Eigen::MatrixXd LB = llt.matrixL();
	const Eigen::MatrixXd & mL_inv = *(Eigen::MatrixXd*)L_inv.m_pMatrix;

	if (!silent) {
		// Determine absolute value of determinant to check for singularity...
		// diag( R ) == diag( LB ) * diag( L ) == diag( LB ) / diag( L_inv ), the same quantity that QR_Stuff() reports.
		double logdet = 0.0;
		for (int z=0;z<LB.rows();z++)
			logdet += log10( fabs( LB( z, z ) / mL_inv( z, z ) ) );
		const double logdet_mean = (LB.rows() > 0) ? (logdet / LB.rows()) : 0.0;
		if ((logdet_mean < -8.0) || !CheckFinite( logdet ))
			m_IN.pkiprintf_warn( "CPKLinAlg_Eigen::Cholesky_C_Stuff(): Warning: Diagonal of the input matrix is very small (mean log10( |R_ii| ) = %f), maybe the matrix is singular.\n",
				logdet_mean );
	}

	// Q^T b = R^-T (A^T b) = LB^-1 L^-1 (A^T b) = LB^-1 c
	(*(Eigen::VectorXd*)Q_b.m_pVector).noalias() = LB.triangularView<Eigen::Lower>().solve( *(Eigen::VectorXd*)c.m_pVector );

	// R_inv = L^-T LB^-T = ( LB^-1 L_inv )^T: one triangular solve, with L_inv as right-hand side
	const Eigen::MatrixXd R_invT = LB.triangularView<Eigen::Lower>().solve( mL_inv );

	PK_MEMLOG_FREE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );
	(*(Eigen::MatrixXd*)R_inv.m_pMatrix).noalias() = R_invT.transpose();
	PK_MEMLOG_ALLOCATE_VAR( R_inv.m_iMemLogID, ((Eigen::MatrixXd*)R_inv.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_inv.m_pMatrix)->cols()*sizeof(double) );

	PK_TIMER_STOP_3( LINALG_Cholesky_Stuff );
}




void CPKLinAlg_Eigen::Cholesky_Solve( CPKLAMatrixD_Eigen & L, const CPKLAMatrixD_Eigen & in, CPKLAMatrixD_Eigen & out ) {
	PK_TIMER_START_3( LINALG_Cholesky_Solve );
	Eigen::MatrixXd & mL = *(Eigen::MatrixXd*)L.m_pMatrix;
	// In-place factorization, so LLT keeps no n^2 copy of its own
	PK_TIMER_START_3( LINALG_Cholesky_Actual );
	Eigen::LLT<Eigen::Ref<Eigen::MatrixXd> > chol( mL );
	PK_TIMER_STOP_3( LINALG_Cholesky_Actual );
	// A failed factor would make every result computed from it wrong
	if (chol.info() != Eigen::Success) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::Cholesky_Solve(): Error: The %ld x %ld matrix is not positive definite, its Cholesky factorization failed.\n\n",
			(long)mL.rows(), (long)mL.cols() );
		PKABORT;
	}
	// The factor is in the lower triangle only, callers expect zeros above the diagonal
	mL.triangularView<Eigen::StrictlyUpper>().setZero();
	PK_MEMLOG_FREE_VAR( out.m_iMemLogID, ((Eigen::MatrixXd*)out.m_pMatrix)->rows() * ((Eigen::MatrixXd*)out.m_pMatrix)->cols()*sizeof(double) );
	(*(Eigen::MatrixXd*)out.m_pMatrix).noalias() = mL.triangularView<Eigen::Lower>().solve( *(Eigen::MatrixXd*)in.m_pMatrix );
	PK_MEMLOG_ALLOCATE_VAR( out.m_iMemLogID, ((Eigen::MatrixXd*)out.m_pMatrix)->rows() * ((Eigen::MatrixXd*)out.m_pMatrix)->cols()*sizeof(double) );
	PK_TIMER_STOP_3( LINALG_Cholesky_Solve );
}




// Rows row .. row + L.rows() - 1 of X are overwritten by L^-1 times them, for lower triangular L.
// In place, so a block of a large matrix (the C_mat cache's B^T) needs no copy.
void CPKLinAlg_Eigen::SolveLowerTriangularInPlace( const CPKLAMatrixD_Eigen & L, CPKLAMatrixD_Eigen & X, int row ) {

	const Eigen::MatrixXd & mL = *(Eigen::MatrixXd*)L.m_pMatrix;
	Eigen::MatrixXd & mX = *(Eigen::MatrixXd*)X.m_pMatrix;

	if ((mL.rows() == 0) || (mX.cols() == 0))
		return;

	PK_TIMER_START_3( LINALG_SolveLowerTriangular );

	auto block = mX.middleRows( row, mL.rows() );
	mL.triangularView<Eigen::Lower>().solveInPlace( block );

	PK_TIMER_STOP_3( LINALG_SolveLowerTriangular );
}




// The QR of a triangular-pentagonal matrix as in LAPACK's tpqrt, A = L_KK^T on top of B = L_KR^T, by blocks of reflectors
// in compact WY form ( dlarft ), with the non-negative beta of dlarfgp
void CPKLinAlg_Eigen::QR_RemoveRows( const CPKLAMatrixD_Eigen & L, int row, const std::vector<int> & keep, CPKLAMatrixD_Eigen & R_T,
		CPKLAMatrixD_Eigen & V, CPKLAMatrixD_Eigen & T ) {

	PK_TIMER_START_3( LINALG_QR_RemoveRows );

	const Eigen::MatrixXd & mL = *(Eigen::MatrixXd*)L.m_pMatrix;
	const int s = (int)mL.rows() - row;
	const int n_K = (int)keep.size();
	const int k = s - n_K;
	const int nb = 64; // Reflectors per block

	bool keep_ok = ((row >= 0) && (k >= 0) && (mL.rows() == mL.cols()));
	for (int j = 0; keep_ok && (j < n_K); j++)
		if ((keep[ j ] < ((j > 0) ? keep[ j - 1 ] + 1 : 0)) || (keep[ j ] >= s))
			keep_ok = false;

	if (!keep_ok) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::QR_RemoveRows(): Error: %d kept rows do not fit the %ld x %ld factor from row %d on. This signals a bug!\n\n",
			n_K, (long)mL.rows(), (long)mL.cols(), row );
		PKABORT;
	}

	std::vector<int> removed;
	for (int i = 0, j = 0; i < s; i++) {
		if ((j < n_K) && (keep[ j ] == i))
			j++;
		else
			removed.push_back( i );
	}

	PK_MEMLOG_FREE_VAR( R_T.m_iMemLogID, ((Eigen::MatrixXd*)R_T.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_T.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_FREE_VAR( V.m_iMemLogID, ((Eigen::MatrixXd*)V.m_pMatrix)->rows() * ((Eigen::MatrixXd*)V.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_FREE_VAR( T.m_iMemLogID, ((Eigen::MatrixXd*)T.m_pMatrix)->rows() * ((Eigen::MatrixXd*)T.m_pMatrix)->cols()*sizeof(double) );

	Eigen::MatrixXd & mR = *(Eigen::MatrixXd*)R_T.m_pMatrix;
	Eigen::MatrixXd & B = *(Eigen::MatrixXd*)V.m_pMatrix;
	Eigen::MatrixXd & mT = *(Eigen::MatrixXd*)T.m_pMatrix;

	// A has the positive diagonal of L. Column j of B is nonzero only in its first kb_j = keep[ j ] - j rows,
	// the removed rows before kept row j, and the reflectors keep it so
	Eigen::MatrixXd A = Eigen::MatrixXd::Zero( n_K, n_K );
	B.setZero( k, n_K );
	mT.setZero( nb, n_K );

	for (int i = 0; i < n_K; i++)
		for (int j = i; j < n_K; j++)
			A( i, j ) = mL( row + keep[ j ], row + keep[ i ] );

	for (int i = 0; i < k; i++)
		for (int j = removed[ i ] - i; j < n_K; j++)
			B( i, j ) = mL( row + keep[ j ], row + removed[ i ] );

	for (int b0 = 0; b0 < n_K; b0 += nb) {

		const int mb = std::min( nb, n_K - b0 );
		const int kk = keep[ b0 + mb - 1 ] - (b0 + mb - 1); // Removed rows the block touches

		// Panel: H_j = I - tau v v^T with v = ( 1 ; B( 0 : kb_j, j ) ), tau on the diagonal of the block's T.
		// A( j, j ) is untouched until its own reflector, so alpha > 0 and alpha - beta needs no subtraction
		for (int jj = 0; jj < mb; jj++) {

			const int j = b0 + jj;
			const int kb = keep[ j ] - j;
			const double xx = B.col( j ).head( kb ).squaredNorm();
			if (xx == 0.0)
				continue;

			const double alpha = A( j, j );
			const double beta = sqrt( alpha * alpha + xx );
			const double alpha_beta = -xx / (alpha + beta);
			const double tau = -alpha_beta / beta;

			B.col( j ).head( kb ) /= alpha_beta;
			A( j, j ) = beta;
			mT( jj, j ) = tau;

			const int nc = b0 + mb - j - 1;
			if (nc > 0) {
				const Eigen::RowVectorXd w = A.row( j ).segment( j + 1, nc ) + B.col( j ).head( kb ).transpose() * B.block( 0, j + 1, kb, nc );
				A.row( j ).segment( j + 1, nc ) -= tau * w;
				B.block( 0, j + 1, kb, nc ) -= (tau * B.col( j ).head( kb )) * w;
			}
		}

		// T of the block: H_b0 .. H_b0+mb-1 = I - V T V^T, the unit parts of v lie in different rows
		for (int i = 1; i < mb; i++) {
			const double tau = mT( i, b0 + i );
			if (tau == 0.0)
				continue;
			const int kb = keep[ b0 + i ] - (b0 + i);
			const Eigen::VectorXd y = B.block( 0, b0, kb, i ).transpose() * B.col( b0 + i ).head( kb );
			const Eigen::VectorXd z = mT.block( 0, b0, i, i ).triangularView<Eigen::Upper>() * y;
			mT.block( 0, b0 + i, i, 1 ) = -tau * z;
		}

		// The rest of the block rows of A and of the touched rows of B by Q_b^T = I - V T^T V^T
		const int nt = n_K - b0 - mb;
		if ((nt > 0) && (kk > 0)) {
			Eigen::MatrixXd W = A.block( b0, b0 + mb, mb, nt );
			W.noalias() += B.block( 0, b0, kk, mb ).transpose() * B.block( 0, b0 + mb, kk, nt );
			const Eigen::MatrixXd TW = mT.block( 0, b0, mb, mb ).transpose() * W;
			A.block( b0, b0 + mb, mb, nt ) -= TW;
			B.block( 0, b0 + mb, kk, nt ).noalias() -= B.block( 0, b0, kk, mb ) * TW;
		}
	}

	mR = A.transpose();

	PK_MEMLOG_ALLOCATE_VAR( R_T.m_iMemLogID, ((Eigen::MatrixXd*)R_T.m_pMatrix)->rows() * ((Eigen::MatrixXd*)R_T.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_ALLOCATE_VAR( V.m_iMemLogID, ((Eigen::MatrixXd*)V.m_pMatrix)->rows() * ((Eigen::MatrixXd*)V.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_ALLOCATE_VAR( T.m_iMemLogID, ((Eigen::MatrixXd*)T.m_pMatrix)->rows() * ((Eigen::MatrixXd*)T.m_pMatrix)->cols()*sizeof(double) );

	PK_TIMER_STOP_3( LINALG_QR_RemoveRows );
}




void CPKLinAlg_Eigen::QR_RemoveRows_Apply( const CPKLAMatrixD_Eigen & V, const CPKLAMatrixD_Eigen & T, const std::vector<int> & keep,
		CPKLAMatrixD_Eigen & X, int row ) {

	Eigen::MatrixXd & mX = *(Eigen::MatrixXd*)X.m_pMatrix;
	QR_RemoveRows_Apply_Raw( V, T, keep, mX.data(), (long)mX.rows(), (long)mX.cols(), row );
}




void CPKLinAlg_Eigen::QR_RemoveRows_Apply( const CPKLAMatrixD_Eigen & V, const CPKLAMatrixD_Eigen & T, const std::vector<int> & keep,
		CPKLAVectorD_Eigen & x, int row ) {

	Eigen::VectorXd & vx = *(Eigen::VectorXd*)x.m_pVector;
	QR_RemoveRows_Apply_Raw( V, T, keep, vx.data(), (long)vx.size(), 1, row );
}




void CPKLinAlg_Eigen::QR_RemoveRows_Apply_Raw( const CPKLAMatrixD_Eigen & V, const CPKLAMatrixD_Eigen & T, const std::vector<int> & keep,
		double *x, long rows_x, long cols, int row ) {

	PK_TIMER_START_3( LINALG_QR_RemoveRows_Apply );

	const Eigen::MatrixXd & mV = *(Eigen::MatrixXd*)V.m_pMatrix;
	const Eigen::MatrixXd & mT = *(Eigen::MatrixXd*)T.m_pMatrix;
	const int n_K = (int)keep.size();
	const int k = (int)mV.rows();
	const int s = n_K + k;
	const int nb = (int)mT.rows();

	if ((mV.cols() != n_K) || (mT.cols() != n_K) || (row < 0) || (row + s > rows_x) || ((n_K > 0) && (keep[ n_K - 1 ] >= s))) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::QR_RemoveRows_Apply(): Error: %d kept and %d removed rows from row %d on do not fit the %ld rows. This signals a bug!\n\n",
			n_K, k, row, rows_x );
		PKABORT;
	}

	// The kept rows first, then the removed ones, local to the block
	std::vector<int> order( keep );
	for (int i = 0, j = 0; i < s; i++) {
		if ((j < n_K) && (keep[ j ] == i))
			j++;
		else
			order.push_back( i );
	}

	// Fixed columns per chunk, so that the result does not depend on the number of threads
	const long chunk = 64;
	const long n_chunks = (cols + chunk - 1) / chunk;
	Eigen::Map<Eigen::MatrixXd> mX( x, rows_x, cols );

PK_PRAGMA_OMP( "omp parallel" )
	{
		Eigen::MatrixXd Y, G, W;

PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (long ic = 0; ic < n_chunks; ic++) {

			const long c0 = ic * chunk;
			const long w = (cols - c0 < chunk) ? (cols - c0) : chunk;

			Y.resize( s, w );
			for (long c = 0; c < w; c++)
				for (int i = 0; i < s; i++)
					Y( i, c ) = mX( row + order[ i ], c0 + c );

			for (int b0 = 0; b0 < n_K; b0 += nb) {
				const int mb = std::min( nb, n_K - b0 );
				const int kk = keep[ b0 + mb - 1 ] - (b0 + mb - 1);
				if (kk == 0)
					continue;
				G = Y.middleRows( b0, mb );
				G.noalias() += mV.block( 0, b0, kk, mb ).transpose() * Y.middleRows( n_K, kk );
				W.noalias()  = mT.block( 0, b0, mb, mb ).transpose() * G; // Dense, Eigen's triangular product is slower here
				Y.middleRows( b0, mb ) -= W;
				Y.middleRows( n_K, kk ).noalias() -= mV.block( 0, b0, kk, mb ) * W;
			}

			for (long c = 0; c < w; c++)
				for (int i = 0; i < n_K; i++)
					mX( row + i, c0 + c ) = Y( i, c );
		}
	}

	PK_TIMER_STOP_3( LINALG_QR_RemoveRows_Apply );
}




void CPKLinAlg_Eigen::StableSortVector( CPKLAVectorD_Eigen & vec, bool reverse ) {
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
	CPKLAVectorD_Eigen tmp( vec.GetDim() );
	for (int z=0;z<vec.GetDim();z++)
		tmp( z ) = vec( indices[ z ] );
	for (int z=0;z<vec.GetDim();z++)
		vec( z ) = tmp( z );*/
}




void CPKLinAlg_Eigen::SelfAdjointEigenSolver( const CPKLAMatrixD_Eigen & kernel, CPKLAMatrixD_Eigen & eigvecs,
		CPKLAVectorD_Eigen & eigvals ) {
	PK_TIMER_START_3( LINALG_SelfAdjointEigenSolver );
	//Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
	//es.compute( *(Eigen::MatrixXd*)kernel.m_pMatrix );
	//Eigen::EigenSolver<Eigen::MatrixXd> es( *(Eigen::MatrixXd*)kernel.m_pMatrix );
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es( *(Eigen::MatrixXd*)kernel.m_pMatrix );
	//std::cout << "The eigenvalues of Kernel are:" << std::endl << es.eigenvalues() << std::endl;
	PK_MEMLOG_FREE_VAR( eigvecs.m_iMemLogID, ((Eigen::MatrixXd*)eigvecs.m_pMatrix)->rows() * ((Eigen::MatrixXd*)eigvecs.m_pMatrix)->cols()*sizeof(double) );
	(*(Eigen::MatrixXd*)eigvecs.m_pMatrix).noalias() = es.eigenvectors();
	PK_MEMLOG_ALLOCATE_VAR( eigvecs.m_iMemLogID, ((Eigen::MatrixXd*)eigvecs.m_pMatrix)->rows() * ((Eigen::MatrixXd*)eigvecs.m_pMatrix)->cols()*sizeof(double) );
	PK_MEMLOG_FREE_VAR( eigvals.m_iMemLogID, ((Eigen::VectorXd*)eigvals.m_pVector)->rows()*sizeof(double) );
	(*(Eigen::VectorXd*)eigvals.m_pVector).noalias() = es.eigenvalues();
	PK_MEMLOG_ALLOCATE_VAR( eigvals.m_iMemLogID, ((Eigen::VectorXd*)eigvals.m_pVector)->rows()*sizeof(double) );
	//std::cout << "Again:" << std::endl;
	//for (int i=0; i < eigvals.GetDim(); i++ )
	//  std::cout << eigvals( i ) << std::endl;
	PK_TIMER_STOP_3( LINALG_SelfAdjointEigenSolver );
}




// diag((M + shift*I)^-1) for symmetric PSD M, via Cholesky.
CPKLAVectorD_Eigen CPKLinAlg_Eigen::DiagRegInverse( const CPKLAMatrixD_Eigen & M, double shift ) {
	PK_TIMER_START_3( LINALG_DiagInverse );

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

		PK_TIMER_START_3( LINALG_Cholesky_Actual );
		llt.compute( A ); // compute the Cholesky decomposition of A
		PK_TIMER_STOP_3( LINALG_Cholesky_Actual );
		if (llt.info() == Eigen::Success)
			break;

		if (attempt == max_attempts) {
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::DiagRegInverse(): Error: Cholesky failed, the matrix is not positive definite.\n\n" );
			PKABORT;
		}

		shift *= 100.0;
		m_IN.pkiprintf( "CPKLinAlg_Eigen::DiagRegInverse(): Cholesky failed, retrying with shift %.4g\n", shift );
	}

	// L^-1 computed as L.solve(I), solving L·X = I by forward substitution.
	const Eigen::MatrixXd L_inv = llt.matrixL().solve( Eigen::MatrixXd::Identity( n, n ) );

	// diag(A^-1)_i = || column i of L^-1 ||^2, since A^-1 = L^-T L^-1.
	CPKLAVectorD_Eigen tmp( m_IN );
	(*(Eigen::VectorXd*)tmp.m_pVector).noalias() = L_inv.colwise().squaredNorm().transpose();
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );

	PK_TIMER_STOP_3( LINALG_DiagInverse );
	return tmp;
}




// Returns max_i sum_j |M_ij|. By Gershgorin's theorem this bounds the largest eigenvalue of
// a symmetric PSD matrix from above, so it is a factorization-free stand-in for lambda_max.
double CPKLinAlg_Eigen::MatMaxAbsRowSum( const CPKLAMatrixD_Eigen & M ) {
	const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)M.m_pMatrix;
	if (mat.rows() == 0)
		return 0.0;
	return mat.cwiseAbs().rowwise().sum().maxCoeff();
}




// The same bound for the square block of M at rows and columns offset .. offset + size - 1, read in place
double CPKLinAlg_Eigen::MatMaxAbsRowSum( const CPKLAMatrixD_Eigen & M, int offset, int size ) {
	const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)M.m_pMatrix;
	if ((offset < 0) || (size < 0) || (offset + size > mat.rows()) || (offset + size > mat.cols())) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::MatMaxAbsRowSum(): Error: Block at offset %d with size %d exceeds the %ld x %ld matrix.\n\n",
			offset, size, (long)mat.rows(), (long)mat.cols() );
		PKABORT;
	}
	if (size == 0)
		return 0.0;
	return mat.block( offset, offset, size, size ).cwiseAbs().rowwise().sum().maxCoeff();
}




// Greedy sequential removal by largest diag((M + shift*I)^-1) - the exact
// sequential counterpart of DiagRegInverse's one-shot scores.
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
std::vector<int> CPKLinAlg_Eigen::DiagRegInvSeqDiscard( const CPKLAMatrixD_Eigen & M, double shift,
		const std::vector<int> & env_type, const std::vector<int> & caps, double tie_rel_tol ) {

	const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)M.m_pMatrix;
	const int n = (int)mat.rows();
	const int n_types = (int)caps.size();

	if ((int)env_type.size() != n) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::DiagRegInvSeqDiscard(): Error: env_type size (%d) does not match the matrix size (%d).\n\n", (int)env_type.size(), n );
		PKABORT;
	}

	// Number of removals each type requires
	std::vector<int> survivors( n_types, 0 );
	for (int i = 0; i < n; i++) {
		if ((env_type[ i ] < 0) || (env_type[ i ] >= n_types)) {
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::DiagRegInvSeqDiscard(): Error: env_type[%d] = %d is out of range (%d types).\n\n", i, env_type[ i ], n_types );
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

	PK_TIMER_START_3( LINALG_SeqDiscard );

	// (M + shift*I)^-1 over a set of original indices, with the same retry as DiagRegInverse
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
			PK_TIMER_START_3( LINALG_Cholesky_Actual );
			llt.compute( A_shifted );
			PK_TIMER_STOP_3( LINALG_Cholesky_Actual );
			if (llt.info() == Eigen::Success)
				break;
			if (attempt == max_attempts) {
				m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::DiagRegInvSeqDiscard(): Error: Cholesky failed, the matrix is not positive definite.\n\n" );
				PKABORT;
			}
			shift *= 100.0;
			m_IN.pkiprintf( "CPKLinAlg_Eigen::DiagRegInvSeqDiscard(): Cholesky failed, retrying with shift %.4g\n", shift );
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
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::DiagRegInvSeqDiscard(): Error: no removable environment found, this should not happen and signals a bug!\n\n" );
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
				m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::DiagRegInvSeqDiscard(): Error: downdated scores lost positive definiteness after %d refreshes.\n\n", max_refreshes );
				PKABORT;
			}
			n_refreshes++;
			m_IN.pkiprintf( "CPKLinAlg_Eigen::DiagRegInvSeqDiscard(): refreshing the factorization (%d/%d)\n",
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

	PK_TIMER_STOP_3( LINALG_SeqDiscard );
	return id_discard;
}




// Greedy sequential removal of whole groups of indices (e.g. reference frames) by the lowest score
//     score_g = sum_{e in g} ( weight_e * rho_e )^(1/root),   rho_e = [ (W_SS)^-1 ]_ee / M_ee,
// summed over the blocks M (symmetric PSD, e.g. the type blocks of Kuu). W = (M + shift*I)^-1 over the
// indices still alive, S the alive indices of group g in the block. By the Schur complement,
// [ (W_SS)^-1 ]_ee is what remains of M_ee + shift once all indices outside S explain e, so rho_e is
// the normalized uncertainty of e after all of group g is gone. Removing group g downdates the
// blocks it touches,
//     W_next = W - W_:S (W_SS)^-1 W_S:   (rows/cols S become 0),
// and only the groups in these blocks are rescored.
//
// Block b is the square block of *mats[b] at rows and columns offsets[b] .. offsets[b] + group[b].size() - 1,
// read in place. group[b][i] is the group of index i of block b, weight[b][i] its weight (a weight <= 0 adds 0).
// A group with removable[g] = 0 stays, and so does a group that holds all alive indices of a block.
// A group without indices scores 0. Among scores within tie_rel_tol of the lowest, the lowest group
// (i.e., oldest) is removed first. Stops after n_remove groups, or earlier when no group is removable.
//
// A failed Cholesky of W_SS (roundoff after many downdates) refreshes the block, re-inverted over
// its alive indices, as in DiagRegInvSeqDiscard.
//
// Returns the removed groups, ascending.
std::vector<int> CPKLinAlg_Eigen::SeqDiscardGroups( const std::vector<const CPKLAMatrixD_Eigen*> & mats, const std::vector<int> & offsets,
		const std::vector<double> & shifts, const std::vector<std::vector<int> > & group, const std::vector<std::vector<double> > & weight,
		const std::vector<char> & removable, int n_remove, int root, double tie_rel_tol ) {

	const int n_blocks = (int)mats.size();
	const int n_groups = (int)removable.size();

	if (((int)offsets.size() != n_blocks) || ((int)shifts.size() != n_blocks) || ((int)group.size() != n_blocks) ||
			((int)weight.size() != n_blocks)) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiscardGroups(): Error: %d blocks, but %d offsets, %d shifts, %d group lists and %d weight lists.\n\n",
			n_blocks, (int)offsets.size(), (int)shifts.size(), (int)group.size(), (int)weight.size() );
		PKABORT;
	}

	if (root < 1) {
		m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiscardGroups(): Error: root must be at least 1, but is %d.\n\n", root );
		PKABORT;
	}

	std::vector<int> removed;

	if (n_remove <= 0)
		return removed;

	PK_TIMER_START_3( LINALG_SeqDiscardGroups );

	// members[ b ][ g ]: the alive indices of group g in block b, ascending
	std::vector<std::vector<std::vector<int> > > members( n_blocks, std::vector<std::vector<int> >( n_groups ) );
	std::vector<int> n_alive( n_blocks, 0 );

	for (int b = 0; b < n_blocks; b++) {
		const int n = (int)group[ b ].size();
		if ((int)weight[ b ].size() != n) {
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiscardGroups(): Error: Block %d has %d groups, but %d weights.\n\n",
				b, n, (int)weight[ b ].size() );
			PKABORT;
		}
		if ((offsets[ b ] < 0) || (offsets[ b ] + n > mats[ b ]->GetRows()) || (offsets[ b ] + n > mats[ b ]->GetCols())) {
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiscardGroups(): Error: Block %d at offset %d with %d indices exceeds its %d x %d matrix.\n\n",
				b, offsets[ b ], n, mats[ b ]->GetRows(), mats[ b ]->GetCols() );
			PKABORT;
		}
		for (int i = 0; i < n; i++) {
			if ((group[ b ][ i ] < 0) || (group[ b ][ i ] >= n_groups)) {
				m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiscardGroups(): Error: group[%d][%d] = %d is out of range (%d groups).\n\n",
					b, i, group[ b ][ i ], n_groups );
				PKABORT;
			}
			members[ b ][ group[ b ][ i ] ].push_back( i );
		}
		n_alive[ b ] = n;
	}

	// (M + shift*I)^-1 over the alive indices of block b, 0 in the rows/cols of the others, with the same retry as DiagRegInverse
	auto invert = [&]( int b ) -> Eigen::MatrixXd {
		const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)mats[ b ]->m_pMatrix;
		const int off = offsets[ b ];
		const int n = (int)group[ b ].size();
		std::vector<int> ids;
		ids.reserve( n_alive[ b ] );
		for (int g = 0; g < n_groups; g++)
			ids.insert( ids.end(), members[ b ][ g ].begin(), members[ b ][ g ].end() );
		std::sort( ids.begin(), ids.end() );
		const int m = (int)ids.size();
		Eigen::MatrixXd A( m, m );
		for (int c = 0; c < m; c++)
			for (int r = 0; r < m; r++)
				A( r, c ) = mat( off + ids[ r ], off + ids[ c ] );
		const int max_attempts = 5;
		double shift = shifts[ b ];
		Eigen::LLT<Eigen::MatrixXd> llt;
		for (int attempt = 0; ; attempt++) {
			Eigen::MatrixXd A_shifted = A;
			A_shifted.diagonal().array() += shift;
			PK_TIMER_START_3( LINALG_Cholesky_Actual );
			llt.compute( A_shifted );
			PK_TIMER_STOP_3( LINALG_Cholesky_Actual );
			if (llt.info() == Eigen::Success)
				break;
			if (attempt == max_attempts) {
				m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiscardGroups(): Error: Cholesky failed, block %d is not positive definite.\n\n", b );
				PKABORT;
			}
			shift *= 100.0;
			m_IN.pkiprintf( "CPKLinAlg_Eigen::SeqDiscardGroups(): Cholesky failed, retrying with shift %.4g\n", shift );
		}
		const Eigen::MatrixXd A_inv = llt.solve( Eigen::MatrixXd::Identity( m, m ) );
		Eigen::MatrixXd W_b = Eigen::MatrixXd::Zero( n, n );
		for (int c = 0; c < m; c++)
			for (int r = 0; r < m; r++)
				W_b( ids[ r ], ids[ c ] ) = A_inv( r, c );
		return W_b;
	};

	std::vector<Eigen::MatrixXd> W( n_blocks );
	for (int b = 0; b < n_blocks; b++)
		W[ b ] = invert( b );

	const int max_refreshes = 5; // max number of re-factorizations per block
	std::vector<int> n_refreshes( n_blocks, 0 );

	auto refresh = [&]( int b ) {
		if (n_refreshes[ b ] == max_refreshes) {
			m_IN.pkiprintf_err( "\nCPKLinAlg_Eigen::SeqDiscardGroups(): Error: block %d lost positive definiteness after %d refreshes.\n\n",
				b, max_refreshes );
			PKABORT;
		}
		n_refreshes[ b ]++;
		m_IN.pkiprintf( "CPKLinAlg_Eigen::SeqDiscardGroups(): refreshing block %d (%d/%d)\n", b, n_refreshes[ b ], max_refreshes );
		W[ b ] = invert( b );
	};

	// The Cholesky factor of W_SS of group g in block b, refreshing the block until it succeeds
	auto factor_W_SS = [&]( int b, int g, Eigen::LLT<Eigen::MatrixXd> & llt ) {
		const std::vector<int> & S = members[ b ][ g ];
		const int m = (int)S.size();
		Eigen::MatrixXd X( m, m );
		for (;;) {
			for (int c = 0; c < m; c++)
				for (int r = 0; r < m; r++)
					X( r, c ) = W[ b ]( S[ r ], S[ c ] );
			llt.compute( X );
			// Eigen's LLT can pass a non-finite matrix
			if ((llt.info() == Eigen::Success) && llt.matrixLLT().diagonal().allFinite())
				return;
			refresh( b );
		}
	};

	// Contribution of group g in block b to its score
	auto score_part = [&]( int b, int g ) -> double {
		const std::vector<int> & S = members[ b ][ g ];
		const int m = (int)S.size();
		if (m == 0)
			return 0.0;
		Eigen::LLT<Eigen::MatrixXd> llt;
		factor_W_SS( b, g, llt );
		// diag( (W_SS)^-1 )_i = || column i of L^-1 ||^2
		const Eigen::MatrixXd L_inv = llt.matrixL().solve( Eigen::MatrixXd::Identity( m, m ) );
		const Eigen::VectorXd d = L_inv.colwise().squaredNorm().transpose();
		const Eigen::MatrixXd & mat = *(Eigen::MatrixXd*)mats[ b ]->m_pMatrix;
		const int off = offsets[ b ];
		double s = 0.0;
		for (int i = 0; i < m; i++) {
			const double m_ee = mat( off + S[ i ], off + S[ i ] );
			const double v = (m_ee > 0.0) ? weight[ b ][ S[ i ] ] * d( i ) / m_ee : 0.0;
			if (v > 0.0)
				s += (root == 1) ? v : std::pow( v, 1.0 / root );
		}
		return s;
	};

	// part[ g ][ b ]: the score of group g in block b, for the removable groups
	std::vector<std::vector<double> > part( n_groups, std::vector<double>( n_blocks, 0.0 ) );
	for (int g = 0; g < n_groups; g++)
		if (removable[ g ])
			for (int b = 0; b < n_blocks; b++)
				part[ g ][ b ] = score_part( b, g );

	std::vector<char> gone( n_groups, 0 );
	std::vector<double> score( n_groups, 0.0 );
	std::vector<char> candidate( n_groups, 0 );

	while ((int)removed.size() < n_remove) {

		// The lowest score among the removable groups that do not hold the last alive indices of a block ...
		bool found = false;
		double smin = 0.0;
		for (int g = 0; g < n_groups; g++) {
			candidate[ g ] = 0;
			if (!removable[ g ] || gone[ g ])
				continue;
			bool last = false;
			for (int b = 0; b < n_blocks; b++)
				if (!members[ b ][ g ].empty() && ((int)members[ b ][ g ].size() == n_alive[ b ]))
					last = true;
			if (last)
				continue;
			candidate[ g ] = 1;
			score[ g ] = 0.0;
			for (int b = 0; b < n_blocks; b++)
				score[ g ] += part[ g ][ b ];
			if (!found || (score[ g ] < smin))
				smin = score[ g ];
			found = true;
		}
		if (!found)
			break;

		// ... then the lowest (oldest) group among its near-ties
		int g_rm = -1;
		for (int g = 0; g < n_groups; g++) {
			if (candidate[ g ] && (score[ g ] <= smin * (1.0 + tie_rel_tol))) {
				g_rm = g;
				break;
			}
		}

		// Downdate every block the group touches, then rescore the groups left in it
		for (int b = 0; b < n_blocks; b++) {
			const std::vector<int> S = members[ b ][ g_rm ];
			const int m = (int)S.size();
			if (m == 0)
				continue;
			Eigen::LLT<Eigen::MatrixXd> llt;
			factor_W_SS( b, g_rm, llt );
			Eigen::MatrixXd W_S( W[ b ].rows(), m );
			for (int c = 0; c < m; c++)
				W_S.col( c ) = W[ b ].col( S[ c ] );
			W[ b ].noalias() -= W_S * llt.solve( W_S.transpose() );
			for (int c = 0; c < m; c++) {
				W[ b ].row( S[ c ] ).setZero();
				W[ b ].col( S[ c ] ).setZero();
			}
			members[ b ][ g_rm ].clear();
			n_alive[ b ] -= m;
			for (int g = 0; g < n_groups; g++)
				if (removable[ g ] && !gone[ g ] && (g != g_rm) && !members[ b ][ g ].empty())
					part[ g ][ b ] = score_part( b, g );
		}

		gone[ g_rm ] = 1;
		removed.push_back( g_rm );
	}

	std::sort( removed.begin(), removed.end() );

	PK_TIMER_STOP_3( LINALG_SeqDiscardGroups );
	return removed;
}


















template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype>::CPKLAMatrixCustom_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_LPMAT_OTHER )
	#endif
{
	m_pMatrix = new Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>();
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype>::CPKLAMatrixCustom_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pMatrix = new Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>();
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype>::CPKLAMatrixCustom_Eigen( const CPKLAMatrixCustom_Eigen<basetype> & mat ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( mat.m_iMemLogID )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>( *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype>::CPKLAMatrixCustom_Eigen( const CPKLAMatrixCustom_Eigen<basetype> & mat, CPKMemLogID id ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>( *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype>::CPKLAMatrixCustom_Eigen( CPKInstance & inst, int r, int c ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_LPMAT_OTHER )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_Construct );
	m_pMatrix = new Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(basetype) );
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype>::CPKLAMatrixCustom_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_Construct );
	m_pMatrix = new Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(basetype) );
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype>::CPKLAMatrixCustom_Eigen( CPKLAMatrixCustom_Eigen<basetype> && mat ) noexcept : m_IN( mat.m_IN ) {
	m_pMatrix = mat.m_pMatrix;
	mat.m_pMatrix = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = mat.m_iMemLogID;
		mat.m_iMemLogID = PK_MEMLOG_LPMAT_OTHER;
	#endif
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype>::~CPKLAMatrixCustom_Eigen() {
	if (m_pMatrix != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
		PK_TIMER_START_4( LINALG_Mat_Destruct );
		delete (Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
		PK_TIMER_STOP_4( LINALG_Mat_Destruct );
		m_pMatrix = NULL;
	}
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype> & CPKLAMatrixCustom_Eigen<basetype>::operator = ( const CPKLAMatrixCustom_Eigen<basetype> & mat ) {
	if (&mat == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixCustom_Eigen::operator =: Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (m_pMatrix == NULL) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixCustom_Eigen::operator =: Error: m_pMatrix == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
	PK_TIMER_START_4( LINALG_Mat_Assign );
	(*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix).noalias() = *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
	return *this;
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype> & CPKLAMatrixCustom_Eigen<basetype>::operator = ( CPKLAMatrixCustom_Eigen<basetype> && mat ) noexcept {
	PK_TIMER_START_4( LINALG_Mat_Assign );
	if (this != &mat) {
		if (m_pMatrix != NULL) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
			delete (Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
		}
		PK_MEMLOG_FREE_VAR( mat.m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix)->cols()*sizeof(basetype) );
		m_pMatrix = mat.m_pMatrix;
		mat.m_pMatrix = nullptr;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
	}
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	return *this;
}




template <typename basetype>
void CPKLAMatrixCustom_Eigen<basetype>::SetID( int id ) {
	#ifdef PK_MEMLOG
		size_t size = 0;
		if (m_pMatrix != NULL)
			size = ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype);
		PK_MEMLOG_FREE_VAR( m_iMemLogID, size );
		m_iMemLogID = id;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, size );
	#else
		UNUSED(id);
	#endif
}




template <typename basetype>
void CPKLAMatrixCustom_Eigen<basetype>::Resize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
	PK_TIMER_START_4( LINALG_Mat_Resize );
	*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix = Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Resize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
}




template <typename basetype>
int CPKLAMatrixCustom_Eigen<basetype>::GetRows() const {
	return (int)((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows();
}




template <typename basetype>
int CPKLAMatrixCustom_Eigen<basetype>::GetCols() const {
	return (int)((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols();
}




template <typename basetype>
basetype & CPKLAMatrixCustom_Eigen<basetype>::operator () ( int r, int c ) {
	return (*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)( r, c );
}




template <typename basetype>
basetype CPKLAMatrixCustom_Eigen<basetype>::operator () ( int r, int c ) const {
	return (*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)( r, c );
}




template <typename basetype>
void CPKLAMatrixCustom_Eigen<basetype>::ConservativeResize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
	PK_TIMER_START_4( LINALG_Mat_ConsResize );
	((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->conservativeResize( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_ConsResize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );
}




template <typename basetype>
void CPKLAMatrixCustom_Eigen<basetype>::AssignRow( const CPKLAMatrixCustom_Eigen & src, int src_r, int dst_r ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixCustom_Eigen::AssignRow(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_3( LINALG_Mat_AssignRow );
	((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->row( dst_r ).noalias() = ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)src.m_pMatrix)->row( src_r );
	PK_TIMER_STOP_3( LINALG_Mat_AssignRow );
}




template <typename basetype>
void CPKLAMatrixCustom_Eigen<basetype>::AssignRow_Scale( const CPKLAMatrixCustom_Eigen & src, double scale, int src_r, int dst_r ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixCustom_Eigen::AssignRow_Scale(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_3( LINALG_Mat_AssignRow );
	Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & dst = *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & sm = *(const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)src.m_pMatrix;
	for (int z=0;z<(int)sm.cols();z++)
		dst( dst_r, z ).store( scale * (double)sm( src_r, z ) );
	PK_TIMER_STOP_3( LINALG_Mat_AssignRow );
}




template <typename basetype>
void CPKLAMatrixCustom_Eigen<basetype>::AssignBlock( const CPKLAMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
	PK_TIMER_START_4( LINALG_AssignBlock );
	Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & dst = *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
	const double *sp = src.GetRawPointer_CM_Const();
	const size_t ld = (size_t)src.GetRows();
	for (int c=0;c<nc;c++)
		for (int r=0;r<nr;r++)
			dst( dst_r + r, dst_c + c ).store( sp[ (size_t)(src_c + c) * ld + (size_t)(src_r + r) ] );
	PK_TIMER_STOP_4( LINALG_AssignBlock );
}




template <typename basetype>
CPKLAVectorD_Eigen CPKLAMatrixCustom_Eigen<basetype>::GetRowVector( int i ) const {
	Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & pmat = *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
	CPKLAVectorD_Eigen tmp( m_IN, (int)pmat.cols() );
	for (int z=0;z<(int)pmat.cols();z++)
		tmp( z ) = (double)pmat( i, z );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*sizeof(double) );
	return tmp;
}




template <typename basetype>
CPKLAMatrixD_Eigen CPKLAMatrixCustom_Eigen<basetype>::ToMatrixD() const {
	PK_TIMER_START_3( LINALG_Mat_ToMatrixD );
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & pmat = *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
	CPKLAMatrixD_Eigen tmp( m_IN, (int)pmat.rows(), (int)pmat.cols() );
	double *d = tmp.GetRawPointer_CM_RW();
	const basetype *p = pmat.data();
	const size_t n = (size_t)pmat.rows() * (size_t)pmat.cols();
	for (size_t z=0;z<n;z++)
		d[ z ] = (double)p[ z ];
	PK_TIMER_STOP_3( LINALG_Mat_ToMatrixD );
	return tmp;
}




template <typename basetype>
bool CPKLAMatrixCustom_Eigen<basetype>::HasNonFinite() const {
	PK_TIMER_START_3( LINALG_Mat_HasNonFinite );
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & pmat = *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
	const basetype *p = pmat.data();
	const size_t n = (size_t)pmat.rows() * (size_t)pmat.cols();
	bool result = false;
	for (size_t z=0;z<n;z++) {
		if (!p[ z ].is_finite()) {
			result = true;
			break;
		}
	}
	PK_TIMER_STOP_3( LINALG_Mat_HasNonFinite );
	return result;
}




template <typename basetype>
void CPKLAMatrixCustom_Eigen<basetype>::AppendRows( const CPKLAMatrixCustom_Eigen & src, const int *src_rows, int n_rows ) {

	// if src_rows == NULL, the first n_rows rows from src are appended

	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixCustom_Eigen::AppendRows(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (n_rows <= 0)
		return;

	PK_TIMER_START_3( LINALG_Mat_AppendRows );

	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );

	Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & dst       = *(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & sm  = *(const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)src.m_pMatrix;

	const Eigen::Index old_rows = dst.rows();
	const Eigen::Index cols     = sm.cols();
	const Eigen::Index new_rows = old_rows + (Eigen::Index)n_rows;
	const Eigen::Index src_ld   = sm.rows();

	if (((old_rows > 0) && (dst.cols() != cols)) || ((Eigen::Index)n_rows > src_ld)) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixCustom_Eigen::AppendRows(): Error: Dimension mismatch.\n\n" );
		PKABORT;
	}

	Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> tmp( new_rows, cols );
	const basetype * __restrict old_ptr = dst.data();
	const basetype * __restrict src_ptr = sm.data();
	basetype * __restrict tmp_ptr       = tmp.data();

	PK_PRAGMA_OMP( "omp parallel for schedule(static) if ((size_t)new_rows * (size_t)cols >= 65536)" )
	for (Eigen::Index c = 0; c < cols; ++c) {
		basetype * __restrict dst_col = tmp_ptr + (size_t)c * (size_t)new_rows;
		if (old_rows > 0) {
			const basetype * __restrict old_col = old_ptr + (size_t)c * (size_t)old_rows;
			std::memcpy( dst_col, old_col, (size_t)old_rows * sizeof(basetype) );
		}
		const basetype * __restrict src_col = src_ptr + (size_t)c * (size_t)src_ld;
		basetype * __restrict dst_tail      = dst_col + old_rows;
		if (src_rows != nullptr) {
			for (int i = 0; i < n_rows; ++i)
				dst_tail[ i ] = src_col[ src_rows[ i ] ];
		} else
			std::memcpy( dst_tail, src_col, (size_t)n_rows * sizeof(basetype) );
	}

	dst.swap( tmp );

	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(basetype) );

	PK_TIMER_STOP_3( LINALG_Mat_AppendRows );
}




// Get raw data pointer (read/write access) for column-major memory layout
template <typename basetype>
basetype* CPKLAMatrixCustom_Eigen<basetype>::GetRawPointer_CM_RW() {
	return ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->data();
}




// Get raw data pointer (constant read access) for column-major memory layout
template <typename basetype>
const basetype* CPKLAMatrixCustom_Eigen<basetype>::GetRawPointer_CM_Const() const {
	return ((Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->data();
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype> CPKLAMatrixCustom_Eigen<basetype>::Zero( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixCustom_Eigen<basetype> tmp( inst );
	*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix = Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>::Zero( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_LPMAT_OTHER, (PK_INT_TYPE)r*c*sizeof(basetype) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype> CPKLAMatrixCustom_Eigen<basetype>::Zero( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixCustom_Eigen<basetype> tmp( inst, id );
	*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix = Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>::Zero( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(basetype) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype> CPKLAMatrixCustom_Eigen<basetype>::Unset( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixCustom_Eigen<basetype> tmp( inst );
	*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix = Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_LPMAT_OTHER, (PK_INT_TYPE)r*c*sizeof(basetype) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}




template <typename basetype>
CPKLAMatrixCustom_Eigen<basetype> CPKLAMatrixCustom_Eigen<basetype>::Unset( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixCustom_Eigen<basetype> tmp( inst, id );
	*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix = Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(basetype) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}



















template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype>::CPKLAMatrixComplexCustom_Eigen( CPKInstance & inst ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_LPMAT_OTHER )
	#endif
{
	m_pMatrix = new Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>();
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype>::CPKLAMatrixComplexCustom_Eigen( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	m_pMatrix = new Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>();
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype>::CPKLAMatrixComplexCustom_Eigen( const CPKLAMatrixComplexCustom_Eigen<basetype> & mat ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( mat.m_iMemLogID )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>( *(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype>::CPKLAMatrixComplexCustom_Eigen( const CPKLAMatrixComplexCustom_Eigen<basetype> & mat, CPKMemLogID id ) : m_IN( mat.m_IN )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_CopyConstruct );
	m_pMatrix = new Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>( *(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix );
	PK_TIMER_STOP_4( LINALG_Mat_CopyConstruct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype>::CPKLAMatrixComplexCustom_Eigen( CPKInstance & inst, int r, int c ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( PK_MEMLOG_LPMAT_OTHER )
	#endif
{
	PK_TIMER_START_4( LINALG_Mat_Construct );
	m_pMatrix = new Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(CPKCustomComplex<basetype>) );
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype>::CPKLAMatrixComplexCustom_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id ) : m_IN( inst )
	#ifdef PK_MEMLOG
		, m_iMemLogID( id.m_iID )
	#endif
{
	#ifndef PK_MEMLOG
		UNUSED(id);
	#endif
	PK_TIMER_START_4( LINALG_Mat_Construct );
	m_pMatrix = new Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Construct );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, (PK_INT_TYPE)r*c*sizeof(CPKCustomComplex<basetype>) );
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype>::CPKLAMatrixComplexCustom_Eigen( CPKLAMatrixComplexCustom_Eigen<basetype> && mat ) noexcept : m_IN( mat.m_IN ) {
	m_pMatrix = mat.m_pMatrix;
	mat.m_pMatrix = nullptr;
	#ifdef PK_MEMLOG
		m_iMemLogID = mat.m_iMemLogID;
		mat.m_iMemLogID = PK_MEMLOG_LPMAT_OTHER;
	#endif
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype>::~CPKLAMatrixComplexCustom_Eigen() {
	if (m_pMatrix != NULL) {
		PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
		PK_TIMER_START_4( LINALG_Mat_Destruct );
		delete (Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
		PK_TIMER_STOP_4( LINALG_Mat_Destruct );
		m_pMatrix = NULL;
	}
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype> & CPKLAMatrixComplexCustom_Eigen<basetype>::operator = ( const CPKLAMatrixComplexCustom_Eigen<basetype> & mat ) {
	if (&mat == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixComplexCustom_Eigen::operator =: Error: Self assignment.\n\n" );
		PKABORT;
	}
	if (m_pMatrix == NULL) {
		m_IN.pkiprintf_err( "\nCPKLAMatrixComplexCustom_Eigen::operator =: Error: m_pMatrix == NULL.\n\n" );
		PKABORT;
	}
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
	PK_TIMER_START_4( LINALG_Mat_Assign );
	(*(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix).noalias() = *(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
	return *this;
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype> & CPKLAMatrixComplexCustom_Eigen<basetype>::operator = ( CPKLAMatrixComplexCustom_Eigen<basetype> && mat ) noexcept {
	PK_TIMER_START_4( LINALG_Mat_Assign );
	if (this != &mat) {
		if (m_pMatrix != NULL) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
			delete (Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
		}
		PK_MEMLOG_FREE_VAR( mat.m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)mat.m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
		m_pMatrix = mat.m_pMatrix;
		mat.m_pMatrix = nullptr;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
	}
	PK_TIMER_STOP_4( LINALG_Mat_Assign );
	return *this;
}




template <typename basetype>
void CPKLAMatrixComplexCustom_Eigen<basetype>::SetID( int id ) {
	#ifdef PK_MEMLOG
		size_t size = 0;
		if (m_pMatrix != NULL)
			size = ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>);
		PK_MEMLOG_FREE_VAR( m_iMemLogID, size );
		m_iMemLogID = id;
		PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, size );
	#else
		UNUSED(id);
	#endif
}




template <typename basetype>
void CPKLAMatrixComplexCustom_Eigen<basetype>::Resize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
	PK_TIMER_START_4( LINALG_Mat_Resize );
	*(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix = Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_Resize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
}




template <typename basetype>
int CPKLAMatrixComplexCustom_Eigen<basetype>::GetRows() const {
	return (int)((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows();
}




template <typename basetype>
int CPKLAMatrixComplexCustom_Eigen<basetype>::GetCols() const {
	return (int)((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols();
}




template <typename basetype>
CPKCustomComplex<basetype> & CPKLAMatrixComplexCustom_Eigen<basetype>::operator () ( int r, int c ) {
	return (*(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)( r, c );
}




template <typename basetype>
CPKCustomComplex<basetype> CPKLAMatrixComplexCustom_Eigen<basetype>::operator () ( int r, int c ) const {
	return (*(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)( r, c );
}




template <typename basetype>
void CPKLAMatrixComplexCustom_Eigen<basetype>::ConservativeResize( int r, int c ) {
	PK_MEMLOG_FREE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
	PK_TIMER_START_4( LINALG_Mat_ConsResize );
	((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->conservativeResize( r, c );
	PK_TIMER_STOP_4( LINALG_Mat_ConsResize );
	PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->rows() * ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->cols()*sizeof(CPKCustomComplex<basetype>) );
}




template <typename basetype>
void CPKLAMatrixComplexCustom_Eigen<basetype>::AssignRow( const CPKLAMatrixComplexCustom_Eigen & src, int src_r, int dst_r ) {
	if (&src == this) { // We assume below that there is no aliasing. If we ever need that case, add a specialized function for it.
		m_IN.pkiprintf_err( "\nCPKLAMatrixComplexCustom_Eigen::AssignRow(): Error: Self assignment.\n\n" );
		PKABORT;
	}
	PK_TIMER_START_3( LINALG_Mat_AssignRow );
	((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->row( dst_r ).noalias() = ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)src.m_pMatrix)->row( src_r );
	PK_TIMER_STOP_3( LINALG_Mat_AssignRow );
}




template <typename basetype>
CPKLAVectorC_Eigen CPKLAMatrixComplexCustom_Eigen<basetype>::GetRowVector( int i ) const {
	Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic> & pmat = *(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
	CPKLAVectorC_Eigen tmp( m_IN, (int)pmat.cols() );
	for (int z=0;z<(int)pmat.cols();z++)
		tmp( z ) = (std::complex<double>)pmat( i, z );
	PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_VEC_OTHER, tmp.GetDim()*2*sizeof(double) );
	return tmp;
}




template <typename basetype>
bool CPKLAMatrixComplexCustom_Eigen<basetype>::HasNonFinite() const {
	PK_TIMER_START_3( LINALG_Mat_HasNonFinite );
	const Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic> & pmat = *(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix;
	const CPKCustomComplex<basetype> *p = pmat.data();
	const size_t n = (size_t)pmat.rows() * (size_t)pmat.cols();
	bool result = false;
	for (size_t z=0;z<n;z++) {
		if (!p[ z ].re.is_finite() || !p[ z ].im.is_finite()) {
			result = true;
			break;
		}
	}
	PK_TIMER_STOP_3( LINALG_Mat_HasNonFinite );
	return result;
}





// Get raw data pointer (read/write access) for column-major memory layout
template <typename basetype>
CPKCustomComplex<basetype>* CPKLAMatrixComplexCustom_Eigen<basetype>::GetRawPointer_CM_RW() {
	return ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->data();
}




// Get raw data pointer (constant read access) for column-major memory layout
template <typename basetype>
const CPKCustomComplex<basetype>* CPKLAMatrixComplexCustom_Eigen<basetype>::GetRawPointer_CM_Const() const {
	return ((Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)m_pMatrix)->data();
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype> CPKLAMatrixComplexCustom_Eigen<basetype>::Zero( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixComplexCustom_Eigen<basetype> tmp( inst );
	*(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix = Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>::Zero( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_LPMAT_OTHER, (PK_INT_TYPE)r*c*sizeof(CPKCustomComplex<basetype>) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype> CPKLAMatrixComplexCustom_Eigen<basetype>::Zero( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Zero );
	CPKLAMatrixComplexCustom_Eigen<basetype> tmp( inst, id );
	*(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix = Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>::Zero( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(CPKCustomComplex<basetype>) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Zero );
	return tmp;
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype> CPKLAMatrixComplexCustom_Eigen<basetype>::Unset( CPKInstance & inst, int r, int c ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixComplexCustom_Eigen<basetype> tmp( inst );
	*(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix = Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, PK_MEMLOG_LPMAT_OTHER, (PK_INT_TYPE)r*c*sizeof(CPKCustomComplex<basetype>) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}




template <typename basetype>
CPKLAMatrixComplexCustom_Eigen<basetype> CPKLAMatrixComplexCustom_Eigen<basetype>::Unset( CPKInstance & inst, int r, int c, CPKMemLogID id ) {
	PK_TIMER_START_3B( inst, LINALG_Mat_Unset );
	CPKLAMatrixComplexCustom_Eigen<basetype> tmp( inst, id );
	*(Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>*)tmp.m_pMatrix = Eigen::Matrix<CPKCustomComplex<basetype>,Eigen::Dynamic,Eigen::Dynamic>( r, c );
	PK_MEMLOG_ALLOCATE_VAR3( inst, id.m_iID, (PK_INT_TYPE)r*c*sizeof(CPKCustomComplex<basetype>) );
	PK_TIMER_STOP_3B( inst, LINALG_Mat_Unset );
	return tmp;
}







// Explicitly instantiate the template class for all parameters we are using


namespace detail {

	struct DummyTag {
	};
}




template<>
class CPKLAMatrixCustom_Eigen<detail::DummyTag> {
};




// Explicitly instantiate the types we need
template class CPKLAMatrixCustom_Eigen<CPKCustomFloat_ForceDervs>;
template class CPKLAMatrixComplexCustom_Eigen<CPKCustomFloat_ForceDervs>;

// Trick to avoid duplicate instantiation if both types are identical
template class CPKLAMatrixCustom_Eigen< std::conditional_t< std::is_same_v< CPKCustomFloat_ForceDervs, CPKCustomFloat_DescVals >, detail::DummyTag,  CPKCustomFloat_DescVals > >;













namespace custom_gemm {



// Optional runtime tuning (zeros select cache-aware defaults).
struct GemmConfig {
	std::ptrdiff_t k_block     = 0; // Panel width along K (auto: 128..512, multiple of 32)
	int            num_threads = 0; // OpenMP threads (0 = omp_get_max_threads())
};


// Non-owning read-only view of a ColMajor matrix (innerStride == 1).
template <typename T>
struct ColMajorView {
	const T       *data         = nullptr;
	std::ptrdiff_t rows         = 0;
	std::ptrdiff_t cols         = 0;
	std::ptrdiff_t outer_stride = 0; // 0 means densely packed (outer_stride == rows)
};


// Non-owning mutable view of a ColMajor double output matrix (innerStride == 1).
struct ColMajorMutView {
	double        *data         = nullptr;
	std::ptrdiff_t rows         = 0;
	std::ptrdiff_t cols         = 0;
	std::ptrdiff_t outer_stride = 0; // 0 means densely packed (outer_stride == rows)
};


// Computes C = A * B^T in double precision.
// Preconditions: A.cols == B.cols, C.rows == A.rows, C.cols == B.rows, C does not alias A or B.
// Explicit instantiations for the supported (ScalarA, ScalarB) pairs are at the end of this namespace.
template <typename ScalarA, typename ScalarB>
void matmul_transposed_fp64( ColMajorView<ScalarA> A, ColMajorView<ScalarB> B,
		ColMajorMutView C, const GemmConfig & cfg = {} );


// Computes C = A * B in double precision (non-transposed).
// Preconditions: A.cols == B.rows, C.rows == A.rows, C.cols == B.cols, C does not alias A or B.
// Explicit instantiations for the supported (ScalarA, ScalarB) pairs are at the end of this namespace.
template <typename ScalarA, typename ScalarB>
void matmul_fp64( ColMajorView<ScalarA> A, ColMajorView<ScalarB> B, ColMajorMutView C );



namespace {


template <typename T, std::size_t Alignment = 64>
class AlignedBuffer {
public:

	AlignedBuffer() noexcept = default;

	explicit AlignedBuffer( std::size_t count ) {
		resize( count );
	}

	~AlignedBuffer() noexcept {
		reset();
	}

	AlignedBuffer( const AlignedBuffer & )               = delete;

	AlignedBuffer & operator = ( const AlignedBuffer & ) = delete;

	void resize( std::size_t count ) {
		if (count == size_)
			return;
		reset();
		if (count > 0) {
			ptr_  = static_cast<T*>(::operator new(count * sizeof(T), std::align_val_t{Alignment}));
			size_ = count;
		}
	}

	void reset() noexcept {
		if (ptr_) {
			::operator delete(ptr_, std::align_val_t{Alignment});
			ptr_  = nullptr;
			size_ = 0;
		}
	}

	T* data() noexcept {
		return ptr_;
	}

private:
	T          *ptr_  = nullptr;
	std::size_t size_ = 0;
};




// Overflow-safe, balanced partitioning of [0, total) across nthreads.
inline std::pair<Eigen::Index, Eigen::Index> split_range( Eigen::Index total,
		int tid, int nthreads ) noexcept {

	const Eigen::Index q     = total / nthreads;
	const Eigen::Index r     = total % nthreads;
	const Eigen::Index begin = tid * q + std::min<Eigen::Index>( tid, r );
	const Eigen::Index end   = begin + q + (tid < r ? 1 : 0);
	return { begin, end };
}




// Decoupled batch conversion to double (auto-vectorizes to AVX-512 on Zen 4).
template <typename Scalar>
inline void convert_contiguous_to_double( const Scalar * __restrict src,
		double * __restrict dst, std::size_t count ) noexcept {

	PK_PRAGMA_OMP( "omp simd" )
	for (std::size_t i = 0; i < count; ++i)
		dst[ i ] = (double)src[ i ];
}




template <typename Scalar>
inline void convert_panel_to_double( const Scalar *src, Eigen::Index rows,
		Eigen::Index cols, Eigen::Index src_outer_stride, double *dst ) noexcept {

	if (src_outer_stride == rows) {
		convert_contiguous_to_double(
			src, dst, (size_t)rows * (size_t)cols );
	} else {
		for (Eigen::Index c = 0; c < cols; c++)
			convert_contiguous_to_double(
				src + c * src_outer_stride,
				dst + c * rows,
				(size_t)rows
			);
	}
}




inline Eigen::Index choose_k_block( Eigen::Index M, Eigen::Index N,
		bool convert_a, bool convert_b, Eigen::Index user_kb ) noexcept {

	if (user_kb > 0)
		return user_kb;

	const Eigen::Index converted_rows = (convert_a ? M : 0) + (convert_b ? N : 0);

	if (converted_rows == 0)
		return 0;

	// Target ~1.5 MB converted panel footprint per thread (hot in Zen 4 L2/L3).
	constexpr std::size_t TargetBytes = 1536ULL * 1024ULL;
	Eigen::Index kb = (Eigen::Index)(TargetBytes / ((std::size_t)converted_rows * sizeof(double)));
	kb = std::clamp<Eigen::Index>( kb, 128, 512 );
	kb = (kb / 32) * 32;
	return std::max<Eigen::Index>( kb, 32 );
}




using StridedConstMatXd =
	Eigen::Map<const Eigen::MatrixXd, Eigen::Unaligned, Eigen::OuterStride<>>;


using StridedMutMatXd =
	Eigen::Map<Eigen::MatrixXd, Eigen::Unaligned, Eigen::OuterStride<>>;




template <typename ScalarA, typename ScalarB, typename OutMatrix>
inline void accumulate_k_range( const ScalarA *a_base, Eigen::Index M, Eigen::Index a_stride,
		const ScalarB *b_base, Eigen::Index N, Eigen::Index b_stride, Eigen::Index k_begin,
		Eigen::Index k_end, Eigen::Index kb, OutMatrix & C_acc, double *a_buf_ptr, double *b_buf_ptr ) {

	constexpr bool ConvertA = !std::is_same_v<ScalarA, double>;
	constexpr bool ConvertB = !std::is_same_v<ScalarB, double>;

	if constexpr (!ConvertA && !ConvertB) {
		const Eigen::Index w = k_end - k_begin;
		StridedConstMatXd A_map( a_base + k_begin * a_stride, M, w, Eigen::OuterStride<>(a_stride) );
		StridedConstMatXd B_map( b_base + k_begin * b_stride, N, w, Eigen::OuterStride<>(b_stride) );
		C_acc.noalias() = A_map * B_map.transpose();
		return;
	}

	bool first = true;
	for (Eigen::Index k = k_begin; k < k_end; k += kb) {
		const Eigen::Index w = std::min(kb, k_end - k);

		if constexpr (ConvertA && ConvertB) {
			convert_panel_to_double(a_base + k * a_stride, M, w, a_stride, a_buf_ptr);
			convert_panel_to_double(b_base + k * b_stride, N, w, b_stride, b_buf_ptr);
			Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> A_map(a_buf_ptr, M, w);
			Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> B_map(b_buf_ptr, N, w);
			if (first) {
				C_acc.noalias() = A_map * B_map.transpose();
				first = false;
			} else
				C_acc.noalias() += A_map * B_map.transpose();
		} else if constexpr (!ConvertA && ConvertB) {
			convert_panel_to_double(b_base + k * b_stride, N, w, b_stride, b_buf_ptr);
			StridedConstMatXd A_map(a_base + k * a_stride, M, w, Eigen::OuterStride<>(a_stride));
			Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> B_map(b_buf_ptr, N, w);
			if (first) {
				C_acc.noalias() = A_map * B_map.transpose();
				first = false;
			} else
				C_acc.noalias() += A_map * B_map.transpose();
		} else if constexpr (ConvertA && !ConvertB) {
			convert_panel_to_double(a_base + k * a_stride, M, w, a_stride, a_buf_ptr);
			Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> A_map(a_buf_ptr, M, w);
			StridedConstMatXd B_map(b_base + k * b_stride, N, w, Eigen::OuterStride<>(b_stride));
			if (first) {
				C_acc.noalias() = A_map * B_map.transpose();
				first = false;
			} else
				C_acc.noalias() += A_map * B_map.transpose();
		}
	}
}




inline void reduce_strip( const std::vector<const double*> & locals, int nthreads, Eigen::Index src_offset,
		double * __restrict dst, Eigen::Index len, double * __restrict acc ) noexcept {

	bool initialized = false;
	for (int t = 0; t < nthreads; t++) {
		const double* src_base = locals[ t ];
		if (!src_base)
			continue;
		const double* __restrict src = src_base + src_offset;

		if (!initialized) {
			PK_PRAGMA_OMP( "omp simd" )
			for (Eigen::Index i = 0; i < len; i++)
				acc[ i ] = src[ i ];
			initialized = true;
		} else {
			PK_PRAGMA_OMP( "omp simd" )
			for (Eigen::Index i = 0; i < len; i++)
				acc[ i ] += src[ i ];
		}
	}

	PK_PRAGMA_OMP( "omp simd" )
	for (Eigen::Index i = 0; i < len; i++)
		dst[ i ] = acc[ i ];
}







// Unaligned-safe SIMD conversion helper (for strided sub-blocks where column offsets
// may not fall on 64-byte boundaries).
template <typename Scalar>
inline void convert_contiguous_unaligned( const Scalar * __restrict src,
		double * __restrict dst, std::size_t count ) noexcept {

	PK_PRAGMA_OMP( "omp simd" )
	for (std::size_t i = 0; i < count; i++)
		dst[ i ] = (double)src[ i ];
}




// Converts an entire ColMajor matrix (rows x cols) into a densely packed,
// 64-byte-aligned double buffer using OpenMP when large enough to amortize fork/join.
template <typename Scalar>
inline void convert_matrix_to_double_parallel( const Scalar *src, Eigen::Index rows,
		Eigen::Index cols, Eigen::Index src_outer_stride, double *dst ) noexcept {

	const Eigen::Index total = rows * cols;
	constexpr Eigen::Index ParallelThreshold = 32768;

	if (src_outer_stride == rows) {
		if (total < ParallelThreshold) {
			convert_contiguous_to_double( src, dst, (size_t)total );
			return;
		}
		// Partition on 64-byte cache-line boundaries (8 doubles) to preserve alignment
		// and prevent false sharing across cores.
		const Eigen::Index total_lines = (total + 7) / 8;
		PK_PRAGMA_OMP( "omp parallel" )
		{
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				const int tid      = omp_get_thread_num();
				const int nthreads = omp_get_num_threads();
			#else
				constexpr int tid      = 0;
				constexpr int nthreads = 1;
			#endif

			const auto [l_begin, l_end] = split_range( total_lines, tid, nthreads );
			const Eigen::Index begin    = std::min( l_begin * 8, total );
			const Eigen::Index end      = std::min( l_end * 8, total );
			if (begin < end)
				convert_contiguous_to_double( src + begin, dst + begin, (size_t)(end - begin) );
		}
	} else {
		if (total < ParallelThreshold) {
			for (Eigen::Index c = 0; c < cols; c++)
				convert_contiguous_unaligned( src + c * src_outer_stride, dst + c * rows, (size_t)rows );
			return;
		}
		PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
		for (Eigen::Index c = 0; c < cols; c++)
			convert_contiguous_unaligned( src + c * src_outer_stride, dst + c * rows, (size_t)rows );
	}
}


} // namespace






template <typename ScalarA, typename ScalarB>
void matmul_transposed_fp64( ColMajorView<ScalarA> A, ColMajorView<ScalarB> B,
		ColMajorMutView C, const GemmConfig & cfg ) {

	if (A.rows < 0 || A.cols < 0 || B.rows < 0 || B.cols < 0 || C.rows < 0 || C.cols < 0) {
		pkprintf_err( "\nmatmul_transposed_fp64(): Error: Negative matrix dimension.\n\n" );
		PKABORT;
	}

	if (A.cols != B.cols || C.rows != A.rows || C.cols != B.rows) {
		pkprintf_err( "\nmatmul_transposed_fp64(): Error: Incompatible matrix dimensions.\n\n" );
		PKABORT;
	}

	const Eigen::Index M = A.rows;
	const Eigen::Index N = B.rows;
	const Eigen::Index K = A.cols;

	const Eigen::Index a_stride = (A.outer_stride > 0) ? A.outer_stride : M;
	const Eigen::Index b_stride = (B.outer_stride > 0) ? B.outer_stride : N;
	const Eigen::Index c_stride = (C.outer_stride > 0) ? C.outer_stride : M;

	if (a_stride < M || b_stride < N || c_stride < M) {
		pkprintf_err( "\nmatmul_transposed_fp64(): Error: Outer stride smaller than rows.\n\n" );
		PKABORT;
	}

	if (M == 0 || N == 0)
		return;

	if (!C.data) {
		pkprintf_err( "\nmatmul_transposed_fp64(): Error: Null output pointer.\n\n" );
		PKABORT;
	}

	StridedMutMatXd C_out_map( C.data, M, N, Eigen::OuterStride<>(c_stride) );

	if (K == 0) {
		C_out_map.setZero();
		return;
	}

	if (!A.data || !B.data) {
		pkprintf_err( "\nmatmul_transposed_fp64(): Error: Null input pointer.\n\n" );
		PKABORT;
	}

	constexpr bool ConvertA = !std::is_same_v<ScalarA, double>;
	constexpr bool ConvertB = !std::is_same_v<ScalarB, double>;
	const Eigen::Index kb   = choose_k_block( M, N, ConvertA, ConvertB, cfg.k_block );

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int req_threads = (cfg.num_threads > 0) ? cfg.num_threads : omp_get_max_threads();
	#else
		constexpr int req_threads = 1;
	#endif

	const Eigen::Index min_k_per_thread = std::max<Eigen::Index>(kb, 64);
	const int max_useful_threads = (int)(std::max<Eigen::Index>( 1, (K + min_k_per_thread - 1) / min_k_per_thread ));
	const int active_threads = std::min(std::max(1, req_threads), max_useful_threads);

	// Single-threaded fast path (writes straight into C; BLAS/Eigen free to parallelize M/N).
	if (active_threads == 1) {
		AlignedBuffer<double, 64> a_buf( ConvertA ? (size_t)M * (size_t)kb : 0 );
		AlignedBuffer<double, 64> b_buf( ConvertB ? (size_t)N * (size_t)kb : 0 );
		accumulate_k_range(
			A.data, M, a_stride, B.data, N, b_stride, 0, K, kb, C_out_map, a_buf.data(), b_buf.data());
		return;
	}

	// Multi-threaded Split-K path (OpenBLAS/Eigen automatically run single-threaded inside OpenMP).
	std::vector<const double*> locals( active_threads, nullptr );

	const Eigen::Index total_elems = M * N;
	const Eigen::Index total_lines = (total_elems + 7) / 8; // 8 doubles per 64-byte cache line

	PK_PRAGMA_OMP( "omp parallel num_threads(active_threads)" )
	{
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int tid      = omp_get_thread_num();
			const int nthreads = omp_get_num_threads();
		#else
			constexpr int tid      = 0;
			constexpr int nthreads = 1;
		#endif

		const auto [k_begin, k_end] = split_range(K, tid, nthreads);

		// First-touch NUMA-local allocation inside the parallel region.
		Eigen::MatrixXd C_local;
		if (k_begin < k_end) {
			C_local.resize(M, N);
			AlignedBuffer<double, 64> a_buf( ConvertA ? (size_t)M * (size_t)kb : 0 );
			AlignedBuffer<double, 64> b_buf( ConvertB ? (size_t)N * (size_t)kb : 0 );

			accumulate_k_range( A.data, M, a_stride, B.data, N, b_stride,
							    k_begin, k_end, kb, C_local, a_buf.data(), b_buf.data() );
			locals[ tid ] = C_local.data();
		}

		PK_PRAGMA_OMP( "omp barrier" )

		constexpr Eigen::Index Strip = 512; // 4 KB L1d-resident stack buffer
		alignas(64) double acc[Strip];

		if (c_stride == M) {
			// Fast path: densely packed output C, cache-line-aligned 1D parallel reduction.
			const auto [line_begin, line_end] = split_range(total_lines, tid, nthreads);
			const Eigen::Index elem_begin     = std::min(line_begin * 8, total_elems);
			const Eigen::Index elem_end       = std::min(line_end * 8, total_elems);

			for (Eigen::Index base = elem_begin; base < elem_end; base += Strip) {
				const Eigen::Index len = std::min(Strip, elem_end - base);
				reduce_strip(locals, nthreads, base, C.data + base, len, acc);
			}
		} else {
			// General strided output C (e.g., writing into a sub-block): split by columns.
			const auto [col_begin, col_end] = split_range(N, tid, nthreads);
			for (Eigen::Index col = col_begin; col < col_end; ++col) {
				for (Eigen::Index row = 0; row < M; row += Strip) {
					const Eigen::Index len = std::min(Strip, M - row);
					reduce_strip(locals, nthreads, col * M + row,
								 C.data + col * c_stride + row, len, acc);
				}
			}
		}

		// C_local must outlive the reads of all other threads
		PK_PRAGMA_OMP( "omp barrier" )
	}
}




template <typename ScalarA, typename ScalarB>
void matmul_fp64( ColMajorView<ScalarA> A, ColMajorView<ScalarB> B, ColMajorMutView C ) {

	if (A.rows < 0 || A.cols < 0 || B.rows < 0 || B.cols < 0 || C.rows < 0 || C.cols < 0) {
		pkprintf_err( "\nmatmul_fp64(): Error: Negative matrix dimension.\n\n" );
		PKABORT;
	}

	if (A.cols != B.rows || C.rows != A.rows || C.cols != B.cols) {
		pkprintf_err( "\nmatmul_fp64(): Error: Incompatible matrix dimensions.\n\n" );
		PKABORT;
	}

	const Eigen::Index M = A.rows;
	const Eigen::Index K = A.cols;
	const Eigen::Index N = B.cols;

	const Eigen::Index a_stride = (A.outer_stride > 0) ? A.outer_stride : M;
	const Eigen::Index b_stride = (B.outer_stride > 0) ? B.outer_stride : K;
	const Eigen::Index c_stride = (C.outer_stride > 0) ? C.outer_stride : M;

	if (a_stride < M || b_stride < K || c_stride < M) {
		pkprintf_err( "\nmatmul_fp64(): Error: Outer stride smaller than rows.\n\n" );
		PKABORT;
	}

	if (M == 0 || N == 0)
		return;

	if (!C.data) {
		pkprintf_err( "\nmatmul_fp64(): Error: Null output pointer.\n\n" );
		PKABORT;
	}

	StridedMutMatXd C_out_map(C.data, M, N, Eigen::OuterStride<>(c_stride));

	if (K == 0) {
		C_out_map.setZero();
		return;
	}

	if (!A.data || !B.data) {
		pkprintf_err( "\nmatmul_fp64(): Error: Null input pointer.\n\n" );
		PKABORT;
	}

	constexpr bool ConvertA = !std::is_same_v<ScalarA, double>;
	constexpr bool ConvertB = !std::is_same_v<ScalarB, double>;

	if constexpr (ConvertA && ConvertB) {
		AlignedBuffer<double, 64> a_buf( (size_t)M * (size_t)K );
		AlignedBuffer<double, 64> b_buf( (size_t)K * (size_t)N );
		convert_matrix_to_double_parallel(A.data, M, K, a_stride, a_buf.data());
		convert_matrix_to_double_parallel(B.data, K, N, b_stride, b_buf.data());

		Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> A_map(a_buf.data(), M, K);
		Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> B_map(b_buf.data(), K, N);
		C_out_map.noalias() = A_map * B_map;
	} else if constexpr (!ConvertA && ConvertB) {
		AlignedBuffer<double, 64> b_buf( (size_t)K * (size_t)N );
		convert_matrix_to_double_parallel(B.data, K, N, b_stride, b_buf.data());

		StridedConstMatXd A_map(A.data, M, K, Eigen::OuterStride<>(a_stride));
		Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> B_map(b_buf.data(), K, N);
		C_out_map.noalias() = A_map * B_map;
	} else if constexpr (ConvertA && !ConvertB) {
		AlignedBuffer<double, 64> a_buf( (size_t)M * (size_t)K );
		convert_matrix_to_double_parallel(A.data, M, K, a_stride, a_buf.data());

		Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> A_map(a_buf.data(), M, K);
		StridedConstMatXd B_map(B.data, K, N, Eigen::OuterStride<>(b_stride));
		C_out_map.noalias() = A_map * B_map;
	} else {
		StridedConstMatXd A_map(A.data, M, K, Eigen::OuterStride<>(a_stride));
		StridedConstMatXd B_map(B.data, K, N, Eigen::OuterStride<>(b_stride));
		C_out_map.noalias() = A_map * B_map;
	}
}




// ============================================================================
// Explicit template instantiations (add/remove scalar pairs as needed)
// ============================================================================

template void matmul_transposed_fp64<double, CPKCustomFloat_DescVals>(
	ColMajorView<double>, ColMajorView<CPKCustomFloat_DescVals>, ColMajorMutView, const GemmConfig & );

template void matmul_transposed_fp64<CPKCustomFloat_DescVals, double>(
	ColMajorView<CPKCustomFloat_DescVals>, ColMajorView<double>, ColMajorMutView, const GemmConfig & );

template void matmul_transposed_fp64<CPKCustomFloat_DescVals, CPKCustomFloat_DescVals>(
	ColMajorView<CPKCustomFloat_DescVals>, ColMajorView<CPKCustomFloat_DescVals>, ColMajorMutView, const GemmConfig & );

template void matmul_fp64<double, CPKCustomFloat_DescVals>(
	ColMajorView<double>, ColMajorView<CPKCustomFloat_DescVals>, ColMajorMutView );

template void matmul_fp64<CPKCustomFloat_DescVals, double>(
	ColMajorView<CPKCustomFloat_DescVals>, ColMajorView<double>, ColMajorMutView );

template void matmul_fp64<CPKCustomFloat_DescVals, CPKCustomFloat_DescVals>(
	ColMajorView<CPKCustomFloat_DescVals>, ColMajorView<CPKCustomFloat_DescVals>, ColMajorMutView );


} // namespace custom_gemm





template <typename basetype>
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Custom( const CPKLAMatrixCustom_Eigen<basetype> & A,
		const CPKLAMatrixCustom_Eigen<basetype> & B ) {

	CPKLAMatrixD_Eigen C( m_IN, A.GetRows(), B.GetRows() );
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & ea =
		*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)A.m_pMatrix;
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & eb =
		*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)B.m_pMatrix;
	Eigen::MatrixXd & ec = *(Eigen::MatrixXd*)C.m_pMatrix;
	const custom_gemm::GemmConfig & cfg = {};

	custom_gemm::matmul_transposed_fp64(
		custom_gemm::ColMajorView<basetype>{ ea.data(), ea.rows(), ea.cols(), ea.outerStride() },
		custom_gemm::ColMajorView<basetype>{ eb.data(), eb.rows(), eb.cols(), eb.outerStride() },
		custom_gemm::ColMajorMutView{        ec.data(), ec.rows(), ec.cols(), ec.outerStride() },
		cfg
	);

	return C;
}




template <typename basetype>
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Custom( const CPKLAMatrixD_Eigen & A,
		const CPKLAMatrixCustom_Eigen<basetype> & B ) {

	CPKLAMatrixD_Eigen C( m_IN, A.GetRows(), B.GetRows() );
	const Eigen::MatrixXd & ea = *(Eigen::MatrixXd*)A.m_pMatrix;
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & eb =
		*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)B.m_pMatrix;
	Eigen::MatrixXd & ec = *(Eigen::MatrixXd*)C.m_pMatrix;
	const custom_gemm::GemmConfig & cfg = {};

	custom_gemm::matmul_transposed_fp64(
		custom_gemm::ColMajorView<double>{   ea.data(), ea.rows(), ea.cols(), ea.outerStride() },
		custom_gemm::ColMajorView<basetype>{ eb.data(), eb.rows(), eb.cols(), eb.outerStride() },
		custom_gemm::ColMajorMutView{        ec.data(), ec.rows(), ec.cols(), ec.outerStride() },
		cfg
	);

	return C;
}




template <typename basetype>
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Custom( const CPKLAMatrixCustom_Eigen<basetype> & A,
		const CPKLAMatrixD_Eigen & B ) {

	CPKLAMatrixD_Eigen C( m_IN, A.GetRows(), B.GetRows() );
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & ea =
		*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)A.m_pMatrix;
	const Eigen::MatrixXd & eb = *(Eigen::MatrixXd*)B.m_pMatrix;
	Eigen::MatrixXd & ec = *(Eigen::MatrixXd*)C.m_pMatrix;
	const custom_gemm::GemmConfig & cfg = {};

	custom_gemm::matmul_transposed_fp64(
		custom_gemm::ColMajorView<basetype>{ ea.data(), ea.rows(), ea.cols(), ea.outerStride() },
		custom_gemm::ColMajorView<double>{   eb.data(), eb.rows(), eb.cols(), eb.outerStride() },
		custom_gemm::ColMajorMutView{        ec.data(), ec.rows(), ec.cols(), ec.outerStride() },
		cfg
	);

	return C;
}




template <typename basetype>
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_Custom( const CPKLAMatrixD_Eigen & A,
		const CPKLAMatrixCustom_Eigen<basetype> & B ) {

	CPKLAMatrixD_Eigen C( m_IN, A.GetRows(), B.GetCols() );
	const Eigen::MatrixXd & ea = *(Eigen::MatrixXd*)A.m_pMatrix;
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & eb =
		*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)B.m_pMatrix;
	Eigen::MatrixXd & ec = *(Eigen::MatrixXd*)C.m_pMatrix;

	custom_gemm::matmul_fp64(
		custom_gemm::ColMajorView<double>{   ea.data(), ea.rows(), ea.cols(), ea.outerStride() },
		custom_gemm::ColMajorView<basetype>{ eb.data(), eb.rows(), eb.cols(), eb.outerStride() },
		custom_gemm::ColMajorMutView{        ec.data(), ec.rows(), ec.cols(), ec.outerStride() }
	);

	return C;
}




template <typename basetype>
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_Custom( const CPKLAMatrixCustom_Eigen<basetype> & A,
		const CPKLAMatrixD_Eigen & B ) {

	CPKLAMatrixD_Eigen C( m_IN, A.GetRows(), B.GetCols() );
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & ea =
		*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)A.m_pMatrix;
	const Eigen::MatrixXd & eb = *(Eigen::MatrixXd*)B.m_pMatrix;
	Eigen::MatrixXd & ec = *(Eigen::MatrixXd*)C.m_pMatrix;

	custom_gemm::matmul_fp64(
		custom_gemm::ColMajorView<basetype>{ ea.data(), ea.rows(), ea.cols(), ea.outerStride() },
		custom_gemm::ColMajorView<double>{   eb.data(), eb.rows(), eb.cols(), eb.outerStride() },
		custom_gemm::ColMajorMutView{        ec.data(), ec.rows(), ec.cols(), ec.outerStride() }
	);

	return C;
}




template <typename basetype>
CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_Custom( const CPKLAMatrixCustom_Eigen<basetype> & A,
		const CPKLAMatrixCustom_Eigen<basetype> & B ) {

	CPKLAMatrixD_Eigen C( m_IN, A.GetRows(), B.GetCols() );
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & ea =
		*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)A.m_pMatrix;
	const Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic> & eb =
		*(Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>*)B.m_pMatrix;
	Eigen::MatrixXd & ec = *(Eigen::MatrixXd*)C.m_pMatrix;

	custom_gemm::matmul_fp64(
		custom_gemm::ColMajorView<basetype>{ ea.data(), ea.rows(), ea.cols(), ea.outerStride() },
		custom_gemm::ColMajorView<basetype>{ eb.data(), eb.rows(), eb.cols(), eb.outerStride() },
		custom_gemm::ColMajorMutView{        ec.data(), ec.rows(), ec.cols(), ec.outerStride() }
	);

	return C;
}





// Explicitly instantiate the template member functions here


template CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Custom<CPKCustomFloat_DescVals>(
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & A,
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & B );


template CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Custom<CPKCustomFloat_DescVals>(
		const CPKLAMatrixD_Eigen & A,
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & B );


template CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_NT_Custom<CPKCustomFloat_DescVals>(
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & A,
		const CPKLAMatrixD_Eigen & B );


template CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_Custom<CPKCustomFloat_DescVals>(
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & A,
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & B );


template CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_Custom<CPKCustomFloat_DescVals>(
		const CPKLAMatrixD_Eigen & A,
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & B );


template CPKLAMatrixD_Eigen CPKLinAlg_Eigen::MatMatMul_Custom<CPKCustomFloat_DescVals>(
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & A,
		const CPKLAMatrixD_Eigen & B );


template CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> CPKLinAlg_Eigen::MatKeepRows(
		const CPKLAMatrixCustom_Eigen<CPKCustomFloat_DescVals> & m, std::vector<int> & i );


