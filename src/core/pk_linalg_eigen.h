/*########################################################################
######       ______               _                                 ######
######       | ___ \             | |                                ######
######       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ######
######       |  __/ | '__| / _ \ | |/ /| | | | / _ \ | '_ \         ######
######       | |    | |   | (_) ||   < | |_| || (_) || | | |        ######
######       |_|    |_|    \___/ |_|\_\ \__, | \___/ |_| |_|        ######
######                                   __/ |                      ######
######    On-the-fly machine learning   |___/                       ######
######        force field library                                   ######
######                                                              ######
######    https://prokyon-lib.org/                                  ######
######                                                              ######
######    (c) Hossam Elgabarty, Omid Shayestehpour,                 ######
######        Robert Schade, Martin Brehm                           ######
######        2024 - 2026                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software, licensed under GNU L-GPL v3                ######
######                                                              ######
########################################################################*/


//>>>HEADER


#ifndef __PK_LINALG_EIGEN_NI_H
#define __PK_LINALG_EIGEN_NI_H

// This file must always be the first include
#include "../pk_config.h"

#include <complex>

#include "pk_memlog.h"
#include "pk_timing.h"



class CPKMatrixD_Eigen_NI;




class CPKVectorD_Eigen_NI {
public:

	friend class CPKMatrixD_Eigen_NI;
	friend CPKVectorD_Eigen_NI PK_MatVecMul( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_MatVecMul_T( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_MatMatMul_NT_Diag( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_MatMatMul_TN_Diag( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend double PK_DotP( const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_VecDiff( const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_VecAdd( const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_VecAdd( const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_VecAdd( const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_VecVecCWMul( const CPKVectorD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_VecScale( double, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_VecKeepVals( const CPKVectorD_Eigen_NI &, std::vector<int> & );
	friend void PK_QR_Stuff( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI &, bool );
	friend bool PK_QR_Cholesky( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI &, bool );
	friend void PK_Form_A_Matrix( CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend void PK_Form_M_Matrix( CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend void StableSortVector( CPKVectorD_Eigen_NI & vec, bool reverse );
	friend void PK_SelfAdjointEigenSolver( const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI &, CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_DiagInverseSPD( const CPKMatrixD_Eigen_NI &, double );

	CPKVectorD_Eigen_NI();

	CPKVectorD_Eigen_NI( const CPKVectorD_Eigen_NI & vec );

	#ifdef PK_MEMLOG
		CPKVectorD_Eigen_NI( CPKMemLogID id );
	#endif

	CPKVectorD_Eigen_NI( int n );

	#ifdef PK_MEMLOG
		CPKVectorD_Eigen_NI( int n, CPKMemLogID id );
	#endif

	~CPKVectorD_Eigen_NI();

	CPKVectorD_Eigen_NI & operator = ( const CPKVectorD_Eigen_NI & vec );

	CPKVectorD_Eigen_NI( CPKVectorD_Eigen_NI && ) noexcept;

	CPKVectorD_Eigen_NI & operator = ( CPKVectorD_Eigen_NI && vec ) noexcept;

	void SetID( int id );

	void Resize( int n );

	void Clear();

	double & operator () ( int n );

	double operator () ( int n ) const;

	void ConservativeResize( int n );

	int GetDim() const;

	CPKVectorD_Eigen_NI GetSegment( int i, int n ) const;

	void AssignSegment( const CPKVectorD_Eigen_NI & v, int n, int isrc, int idst );

	CPKMatrixD_Eigen_NI ToDiagonalMatrix() const;

	void Print( int maxentries, const char *fname=NULL, const char *title=NULL, double factor=1.0 ) const;

	// The static members

	static CPKVectorD_Eigen_NI Zero( int n );

	static CPKVectorD_Eigen_NI Unset( int n );

	static CPKVectorD_Eigen_NI Ones( int n );

	static CPKVectorD_Eigen_NI Constant( int n, double f );

private:
	/* Eigen::VectorXd* */ void *m_pVector;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




class CPKVectorC_Eigen_NI {
public:

	CPKVectorC_Eigen_NI();

	CPKVectorC_Eigen_NI( const CPKVectorC_Eigen_NI & vec );

	#ifdef PK_MEMLOG
		CPKVectorC_Eigen_NI( CPKMemLogID id );
	#endif

	CPKVectorC_Eigen_NI( int n );

	#ifdef PK_MEMLOG
		CPKVectorC_Eigen_NI( int n, CPKMemLogID id );
	#endif

	~CPKVectorC_Eigen_NI();

	CPKVectorC_Eigen_NI & operator = ( const CPKVectorC_Eigen_NI & vec );

	CPKVectorC_Eigen_NI( CPKVectorC_Eigen_NI && ) noexcept;

	CPKVectorC_Eigen_NI & operator = ( CPKVectorC_Eigen_NI && vec ) noexcept;

	void SetID( int id );

	void Resize( int n );

	std::complex<double> & operator () ( int n );

	std::complex<double> operator () ( int n ) const;

	int GetDim() const;

	// The static members

	static CPKVectorC_Eigen_NI Zero( int n );

	static CPKVectorC_Eigen_NI Unset( int n );

private:
	/* Eigen::VectorXcd* */ void *m_pVector;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




class CPKMatrixD_Eigen_NI {
public:

	friend class CPKVectorD_Eigen_NI;
	friend CPKMatrixD_Eigen_NI PK_MatMatMul( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatMatMul_NT( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatMatMul_TN( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_MatMatMul_NT_Diag( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_MatMatMul_TN_Diag( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatMatMatMul( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatMatMatMul_TNN( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatMatMatMul_NNT( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatMatMatMatMatMul_TNNNN( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatAdd( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatDiff( const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_MatVecMul( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_MatVecMul_T( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatScale( double, const CPKMatrixD_Eigen_NI & );
	friend CPKMatrixD_Eigen_NI PK_MatKeepRows( const CPKMatrixD_Eigen_NI &, std::vector<int> & );
	friend CPKMatrixD_Eigen_NI PK_MatKeepCols( const CPKMatrixD_Eigen_NI &, std::vector<int> & );
	friend CPKMatrixD_Eigen_NI PK_MatKeepRowsCols( const CPKMatrixD_Eigen_NI &, std::vector<int> &, std::vector<int> & );
	friend void PK_QR_Stuff( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI &, bool );
	friend bool PK_QR_Cholesky( const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI &, bool );
	friend void PK_Cholesky_Solve( const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI & );
	friend void PK_Form_A_Matrix( CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend void PK_Form_M_Matrix( CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKMatrixD_Eigen_NI &, const CPKVectorD_Eigen_NI &, const CPKMatrixD_Eigen_NI & );
	friend void PK_SelfAdjointEigenSolver( const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI &, CPKVectorD_Eigen_NI & );
	friend CPKVectorD_Eigen_NI PK_DiagInverseSPD( const CPKMatrixD_Eigen_NI &, double );
	friend double PK_MatMaxAbsRowSum( const CPKMatrixD_Eigen_NI & );
	friend std::vector<int> PK_SeqDiagInverseDiscard( const CPKMatrixD_Eigen_NI &, double, const std::vector<int> &, const std::vector<int> &, double );

	CPKMatrixD_Eigen_NI();

	CPKMatrixD_Eigen_NI( CPKMemLogID id );

	CPKMatrixD_Eigen_NI( const CPKMatrixD_Eigen_NI & mat );

	#ifdef PK_MEMLOG
		CPKMatrixD_Eigen_NI( const CPKMatrixD_Eigen_NI & mat, CPKMemLogID id );
	#endif

	CPKMatrixD_Eigen_NI( int r, int c );

	#ifdef PK_MEMLOG
		CPKMatrixD_Eigen_NI( int r, int c, CPKMemLogID id );
	#endif

	~CPKMatrixD_Eigen_NI();

	CPKMatrixD_Eigen_NI & operator = ( const CPKMatrixD_Eigen_NI & mat );

	CPKMatrixD_Eigen_NI( CPKMatrixD_Eigen_NI && ) noexcept;

	CPKMatrixD_Eigen_NI & operator = ( CPKMatrixD_Eigen_NI && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );

	double & operator () ( int r, int c );

	double operator () ( int r, int c ) const;

	CPKMatrixD_Eigen_NI GetBlock( int r, int c, int nr, int nc ) const;

	void AssignBlock( const CPKMatrixD_Eigen_NI & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignBlock_T( const CPKMatrixD_Eigen_NI & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignBlock_Scale( const CPKMatrixD_Eigen_NI & src, double scale, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignRow( const CPKMatrixD_Eigen_NI & src, int src_r, int dst_r );

	void AssignRow_Scale( const CPKMatrixD_Eigen_NI & src, double scale, int src_r, int dst_r );

	void AssignColumn( const CPKVectorD_Eigen_NI & src, int dst_c );

	void AddBlock( const CPKMatrixD_Eigen_NI & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	CPKVectorD_Eigen_NI GetRowVector( int i ) const;

	CPKVectorD_Eigen_NI GetDiagonalVector() const;

	CPKMatrixD_Eigen_NI Transpose() const;

	CPKMatrixD_Eigen_NI Inverse() const;

	CPKMatrixD_Eigen_NI HouseholderQ() const;

	CPKMatrixD_Eigen_NI SolveUpperTriangular( const CPKMatrixD_Eigen_NI & m ) const;

	void ConservativeResize( int r, int c );

	void ScaleRow( int i, double f );

	void Scale( double f );

	double Determinant() const;

	double Trace() const;

	int GetRows() const;

	int GetCols() const;

	void Print( int maxrows=-1, int maxcols=-1, const char *fname=NULL, const char *title=NULL, double factor=1.0 ) const;

	// Get raw data pointer (read/write access) for column-major memory layout
	double* GetRawPointer_CM_RW();

	// Get raw data pointer (constant read access) for column-major memory layout
	const double* GetRawPointer_CM_Const() const;

	// The static members

	static CPKMatrixD_Eigen_NI Identity( int r, int c );

	static CPKMatrixD_Eigen_NI Identity( int r, int c, CPKMemLogID id );

	static CPKMatrixD_Eigen_NI Constant( int r, int c, double f );

	static CPKMatrixD_Eigen_NI Constant( int r, int c, double f, CPKMemLogID id );

	static CPKMatrixD_Eigen_NI Zero( int r, int c );

	static CPKMatrixD_Eigen_NI Unset( int r, int c );

	static CPKMatrixD_Eigen_NI Zero( int r, int c, CPKMemLogID id );

	static CPKMatrixD_Eigen_NI Unset( int r, int c, CPKMemLogID id );


private:
	/* Eigen::MatrixXd* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};






class CPKMatrixC_Eigen_NI {
public:

	CPKMatrixC_Eigen_NI();

	CPKMatrixC_Eigen_NI( CPKMemLogID id );

	CPKMatrixC_Eigen_NI( const CPKMatrixC_Eigen_NI & mat );

	#ifdef PK_MEMLOG
		CPKMatrixC_Eigen_NI( const CPKMatrixC_Eigen_NI & mat, CPKMemLogID id );
	#endif

	CPKMatrixC_Eigen_NI( int r, int c );

	#ifdef PK_MEMLOG
		CPKMatrixC_Eigen_NI( int r, int c, CPKMemLogID id );
	#endif

	~CPKMatrixC_Eigen_NI();

	CPKMatrixC_Eigen_NI & operator = ( const CPKMatrixC_Eigen_NI & mat );

	CPKMatrixC_Eigen_NI( CPKMatrixC_Eigen_NI && ) noexcept;

	CPKMatrixC_Eigen_NI & operator = ( CPKMatrixC_Eigen_NI && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );

	std::complex<double> & operator () ( int r, int c );

	std::complex<double> operator () ( int r, int c ) const;

	int GetRows() const;

	int GetCols() const;

	// Get raw data pointer (read/write access) for column-major memory layout
	std::complex<double>* GetRawPointer_CM_RW();

	// Get raw data pointer (constant read access) for column-major memory layout
	const std::complex<double>* GetRawPointer_CM_Const() const;

	// The static members

	static CPKMatrixC_Eigen_NI Zero( int r, int c );

	static CPKMatrixC_Eigen_NI Unset( int r, int c );

	static CPKMatrixC_Eigen_NI Zero( int r, int c, CPKMemLogID id );


private:
	/* Eigen::MatrixXcd* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};






CPKMatrixD_Eigen_NI PK_MatMatMul( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2 );

CPKMatrixD_Eigen_NI PK_MatMatMul_NT( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2 );

CPKMatrixD_Eigen_NI PK_MatMatMul_TN( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2 );

CPKVectorD_Eigen_NI PK_MatMatMul_NT_Diag( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2 );

CPKVectorD_Eigen_NI PK_MatMatMul_TN_Diag( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2 );

CPKMatrixD_Eigen_NI PK_MatMatMatMul( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2, const CPKMatrixD_Eigen_NI & m3 );

CPKMatrixD_Eigen_NI PK_MatMatMatMul_TNN( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2, const CPKMatrixD_Eigen_NI & m3 );

CPKMatrixD_Eigen_NI PK_MatMatMatMul_NNT( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2, const CPKMatrixD_Eigen_NI & m3 );

CPKMatrixD_Eigen_NI PK_MatMatMatMatMatMul_TNNNN( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2, const CPKMatrixD_Eigen_NI & m3, const CPKMatrixD_Eigen_NI & m4, const CPKMatrixD_Eigen_NI & m5 );

CPKMatrixD_Eigen_NI PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen_NI & m1, const CPKVectorD_Eigen_NI & v2, const CPKMatrixD_Eigen_NI & m3 );

CPKMatrixD_Eigen_NI PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen_NI & m13, const CPKVectorD_Eigen_NI & v2 );

CPKMatrixD_Eigen_NI PK_MatAdd( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2 );

CPKMatrixD_Eigen_NI PK_MatDiff( const CPKMatrixD_Eigen_NI & m1, const CPKMatrixD_Eigen_NI & m2 );

CPKVectorD_Eigen_NI PK_MatVecMul( const CPKMatrixD_Eigen_NI & m, const CPKVectorD_Eigen_NI & v );

CPKVectorD_Eigen_NI PK_MatVecMul_T( const CPKMatrixD_Eigen_NI & m, const CPKVectorD_Eigen_NI & v );

double PK_DotP( const CPKVectorD_Eigen_NI & v1, const CPKVectorD_Eigen_NI & v2 );

CPKVectorD_Eigen_NI PK_VecDiff( const CPKVectorD_Eigen_NI & v1, const CPKVectorD_Eigen_NI & v2 );

CPKVectorD_Eigen_NI PK_VecAdd( const CPKVectorD_Eigen_NI & v1, const CPKVectorD_Eigen_NI & v2 );

CPKVectorD_Eigen_NI PK_VecAdd( const CPKVectorD_Eigen_NI & v1, const CPKVectorD_Eigen_NI & v2, const CPKVectorD_Eigen_NI & v3 );

CPKVectorD_Eigen_NI PK_VecAdd( const CPKVectorD_Eigen_NI & v1, const CPKVectorD_Eigen_NI & v2, const CPKVectorD_Eigen_NI & v3, const CPKVectorD_Eigen_NI & v4 );

CPKVectorD_Eigen_NI PK_VecVecCWMul( const CPKVectorD_Eigen_NI & v1, const CPKVectorD_Eigen_NI & v2 );

CPKVectorD_Eigen_NI PK_VecScale( double f, const CPKVectorD_Eigen_NI & m );

CPKMatrixD_Eigen_NI PK_MatScale( double f, const CPKMatrixD_Eigen_NI & m );

CPKVectorD_Eigen_NI PK_VecKeepVals( const CPKVectorD_Eigen_NI & v, std::vector<int> & i );

CPKMatrixD_Eigen_NI PK_MatKeepRows( const CPKMatrixD_Eigen_NI & m, std::vector<int> & i );

CPKMatrixD_Eigen_NI PK_MatKeepCols( const CPKMatrixD_Eigen_NI & m, std::vector<int> & j );

CPKMatrixD_Eigen_NI PK_MatKeepRowsCols( const CPKMatrixD_Eigen_NI & m, std::vector<int> & i, std::vector<int> & j );

void PK_QR_Stuff( const CPKMatrixD_Eigen_NI & A, const CPKVectorD_Eigen_NI & b, CPKVectorD_Eigen_NI & Q_b, const CPKMatrixD_Eigen_NI & Kuu_eye,
		CPKMatrixD_Eigen_NI & R_inv, bool silent );

bool PK_QR_Cholesky( const CPKMatrixD_Eigen_NI & M, const CPKVectorD_Eigen_NI & b, CPKVectorD_Eigen_NI & Q_b, const CPKMatrixD_Eigen_NI & Kuu_eye,
		CPKMatrixD_Eigen_NI & R_inv, bool silent );

void PK_Form_A_Matrix( CPKMatrixD_Eigen_NI & A, const CPKMatrixD_Eigen_NI & Kuu, const CPKMatrixD_Eigen_NI & Kuf, const CPKVectorD_Eigen_NI & noise_vector_sqrt, const CPKMatrixD_Eigen_NI & L );

void PK_Form_M_Matrix( CPKMatrixD_Eigen_NI & M, const CPKMatrixD_Eigen_NI & Kuu, const CPKMatrixD_Eigen_NI & Kuf, const CPKVectorD_Eigen_NI & noise_vector, const CPKMatrixD_Eigen_NI & L );

void PK_Cholesky_Solve( const CPKMatrixD_Eigen_NI & A, CPKMatrixD_Eigen_NI & L, const CPKMatrixD_Eigen_NI & in, CPKMatrixD_Eigen_NI & out );

void StableSortVector( CPKVectorD_Eigen_NI & vec, bool reverse );

void PK_SelfAdjointEigenSolver( const CPKMatrixD_Eigen_NI &, CPKMatrixD_Eigen_NI &, CPKVectorD_Eigen_NI & );

CPKVectorD_Eigen_NI PK_DiagInverseSPD( const CPKMatrixD_Eigen_NI & M, double shift );

double PK_MatMaxAbsRowSum( const CPKMatrixD_Eigen_NI & M );

std::vector<int> PK_SeqDiagInverseDiscard( const CPKMatrixD_Eigen_NI & M, double shift,
		const std::vector<int> & env_type, const std::vector<int> & caps, double tie_rel_tol );




#endif



