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


#ifndef INC__PK_LINALG_EIGEN_H
#define INC__PK_LINALG_EIGEN_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_memlog.h"
#include "pk_timing.h"

#include <complex>



class CPKMatrixD_Eigen;
class CPKInstance;




class CPKVectorD_Eigen {
public:

	friend class CPKMatrixD_Eigen;
	friend class CPKLinAlg_Eigen;
/*	friend CPKVectorD_Eigen PK_MatVecMul( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_MatVecMul_T( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_MatMatMul_NT_Diag( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKVectorD_Eigen PK_MatMatMul_TN_Diag( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend double PK_DotP( const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecDiff( const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen &, const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen &, const CPKVectorD_Eigen &, const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecVecCWMul( const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecScale( double, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecKeepVals( const CPKVectorD_Eigen &, std::vector<int> & );
	friend void PK_QR_Stuff( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, CPKVectorD_Eigen &, const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, bool );
	friend bool PK_Cholesky_Stuff( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, CPKVectorD_Eigen &, const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, bool );
	friend void PK_Form_A_Matrix( CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, const CPKMatrixD_Eigen & );
	friend void PK_Form_M_Matrix( CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, const CPKMatrixD_Eigen & );
	friend void StableSortVector( CPKVectorD_Eigen & vec, bool reverse );
	friend void PK_SelfAdjointEigenSolver( const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_DiagInverseSPD( const CPKMatrixD_Eigen &, double );
*/

	explicit CPKVectorD_Eigen( CPKInstance & inst );

	CPKVectorD_Eigen( const CPKVectorD_Eigen & vec );

	#ifdef PK_MEMLOG
		CPKVectorD_Eigen( CPKInstance & inst, CPKMemLogID id );
	#endif

	CPKVectorD_Eigen( CPKInstance & inst, int n );

	#ifdef PK_MEMLOG
		CPKVectorD_Eigen( CPKInstance & inst, int n, CPKMemLogID id );
	#endif

	~CPKVectorD_Eigen();

	CPKVectorD_Eigen & operator = ( const CPKVectorD_Eigen & vec );

	CPKVectorD_Eigen( CPKVectorD_Eigen && ) noexcept;

	CPKVectorD_Eigen & operator = ( CPKVectorD_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int n );

	void Clear();

	double & operator () ( int n );

	double operator () ( int n ) const;

	void ConservativeResize( int n );

	int GetDim() const;

	CPKVectorD_Eigen GetSegment( int i, int n ) const;

	void AssignSegment( const CPKVectorD_Eigen & v, int n, int isrc, int idst );

	CPKMatrixD_Eigen ToDiagonalMatrix() const;

	void Print( int maxentries, const char *fname=NULL, const char *title=NULL, double factor=1.0 ) const;

	// The static members

	static CPKVectorD_Eigen Zero( CPKInstance & inst, int n );

	static CPKVectorD_Eigen Unset( CPKInstance & inst, int n );

	static CPKVectorD_Eigen Ones( CPKInstance & inst, int n );

	static CPKVectorD_Eigen Constant( CPKInstance & inst, int n, double f );

private:
	CPKInstance & m_IN;
	/* Eigen::VectorXd* */ void *m_pVector;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




class CPKVectorC_Eigen {
public:

	friend class CPKLinAlg_Eigen;


	explicit CPKVectorC_Eigen( CPKInstance & inst );

	CPKVectorC_Eigen( const CPKVectorC_Eigen & vec );

	#ifdef PK_MEMLOG
		CPKVectorC_Eigen( CPKInstance & inst, CPKMemLogID id );
	#endif

	CPKVectorC_Eigen( CPKInstance & inst, int n );

	#ifdef PK_MEMLOG
		CPKVectorC_Eigen( CPKInstance & inst, int n, CPKMemLogID id );
	#endif

	~CPKVectorC_Eigen();

	CPKVectorC_Eigen & operator = ( const CPKVectorC_Eigen & vec );

	CPKVectorC_Eigen( CPKVectorC_Eigen && ) noexcept;

	CPKVectorC_Eigen & operator = ( CPKVectorC_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int n );

	std::complex<double> & operator () ( int n );

	std::complex<double> operator () ( int n ) const;

	int GetDim() const;

	// The static members

	static CPKVectorC_Eigen Zero( CPKInstance & inst, int n );

	static CPKVectorC_Eigen Unset( CPKInstance & inst, int n );

private:
	CPKInstance & m_IN;
	/* Eigen::VectorXcd* */ void *m_pVector;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




class CPKMatrixD_Eigen {
public:

	friend class CPKVectorD_Eigen;
	friend class CPKLinAlg_Eigen;

/*	friend CPKMatrixD_Eigen PK_MatMatMul( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMul_NT( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMul_TN( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKVectorD_Eigen PK_MatMatMul_NT_Diag( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKVectorD_Eigen PK_MatMatMul_TN_Diag( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMatMul( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMatMul_TNN( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMatMul_NNT( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMatMatMatMul_TNNNN( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatDiagMatMul_NNT( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatAdd( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatDiff( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKVectorD_Eigen PK_MatVecMul( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_MatVecMul_T( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatScale( double, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatKeepRows( const CPKMatrixD_Eigen &, std::vector<int> & );
	friend CPKMatrixD_Eigen PK_MatKeepCols( const CPKMatrixD_Eigen &, std::vector<int> & );
	friend CPKMatrixD_Eigen PK_MatKeepRowsCols( const CPKMatrixD_Eigen &, std::vector<int> &, std::vector<int> & );
	friend void PK_QR_Stuff( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, CPKVectorD_Eigen &, const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, bool );
	friend bool PK_Cholesky_Stuff( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, CPKVectorD_Eigen &, const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, bool );
	friend void PK_Cholesky_Solve( const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, CPKMatrixD_Eigen & );
	friend void PK_Form_A_Matrix( CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, const CPKMatrixD_Eigen & );
	friend void PK_Form_M_Matrix( CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, const CPKMatrixD_Eigen & );
	friend void PK_SelfAdjointEigenSolver( const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_DiagInverseSPD( const CPKMatrixD_Eigen &, double );
	friend double PK_MatMaxAbsRowSum( const CPKMatrixD_Eigen & );
	friend std::vector<int> PK_SeqDiagInverseDiscard( const CPKMatrixD_Eigen &, double, const std::vector<int> &, const std::vector<int> &, double );
*/

	explicit CPKMatrixD_Eigen( CPKInstance & inst );

	CPKMatrixD_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKMatrixD_Eigen( const CPKMatrixD_Eigen & mat );

	#ifdef PK_MEMLOG
		CPKMatrixD_Eigen( const CPKMatrixD_Eigen & mat, CPKMemLogID id );
	#endif

	CPKMatrixD_Eigen( CPKInstance & inst, int r, int c );

	#ifdef PK_MEMLOG
		CPKMatrixD_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id );
	#endif

	~CPKMatrixD_Eigen();

	CPKMatrixD_Eigen & operator = ( const CPKMatrixD_Eigen & mat );

	CPKMatrixD_Eigen( CPKMatrixD_Eigen && ) noexcept;

	CPKMatrixD_Eigen & operator = ( CPKMatrixD_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );

	double & operator () ( int r, int c );

	double operator () ( int r, int c ) const;

	CPKMatrixD_Eigen GetBlock( int r, int c, int nr, int nc ) const;

	void AssignBlock( const CPKMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignBlock_T( const CPKMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignBlock_Scale( const CPKMatrixD_Eigen & src, double scale, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignRow( const CPKMatrixD_Eigen & src, int src_r, int dst_r );

	void AssignRow_Scale( const CPKMatrixD_Eigen & src, double scale, int src_r, int dst_r );

	void AssignColumn( const CPKVectorD_Eigen & src, int dst_c );

	void AddBlock( const CPKMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	CPKVectorD_Eigen GetRowVector( int i ) const;

	CPKVectorD_Eigen GetDiagonalVector() const;

	CPKMatrixD_Eigen Transpose() const;

	CPKMatrixD_Eigen Inverse() const;

	CPKMatrixD_Eigen HouseholderQ() const;

	CPKMatrixD_Eigen SolveUpperTriangular( const CPKMatrixD_Eigen & m ) const;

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

	static CPKMatrixD_Eigen Identity( CPKInstance & inst, int r, int c );

	static CPKMatrixD_Eigen Identity( CPKInstance & inst, int r, int c, CPKMemLogID id );

	static CPKMatrixD_Eigen Constant( CPKInstance & inst, int r, int c, double f );

	static CPKMatrixD_Eigen Constant( CPKInstance & inst, int r, int c, double f, CPKMemLogID id );

	static CPKMatrixD_Eigen Zero( CPKInstance & inst, int r, int c );

	static CPKMatrixD_Eigen Unset( CPKInstance & inst, int r, int c );

	static CPKMatrixD_Eigen Zero( CPKInstance & inst, int r, int c, CPKMemLogID id );

	static CPKMatrixD_Eigen Unset( CPKInstance & inst, int r, int c, CPKMemLogID id );


private:
	CPKInstance & m_IN;
	/* Eigen::MatrixXd* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};






class CPKMatrixC_Eigen {
public:

	friend class CPKLinAlg_Eigen;


	explicit CPKMatrixC_Eigen( CPKInstance & inst );

	CPKMatrixC_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKMatrixC_Eigen( const CPKMatrixC_Eigen & mat );

	#ifdef PK_MEMLOG
		CPKMatrixC_Eigen( const CPKMatrixC_Eigen & mat, CPKMemLogID id );
	#endif

	CPKMatrixC_Eigen( CPKInstance & inst, int r, int c );

	#ifdef PK_MEMLOG
		CPKMatrixC_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id );
	#endif

	~CPKMatrixC_Eigen();

	CPKMatrixC_Eigen & operator = ( const CPKMatrixC_Eigen & mat );

	CPKMatrixC_Eigen( CPKMatrixC_Eigen && ) noexcept;

	CPKMatrixC_Eigen & operator = ( CPKMatrixC_Eigen && vec ) noexcept;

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

	static CPKMatrixC_Eigen Zero( CPKInstance & inst, int r, int c );

	static CPKMatrixC_Eigen Unset( CPKInstance & inst, int r, int c );

	static CPKMatrixC_Eigen Zero( CPKInstance & inst, int r, int c, CPKMemLogID id );


private:
	CPKInstance & m_IN;
	/* Eigen::MatrixXcd* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};





class CPKLinAlg_Eigen {

public:

	explicit CPKLinAlg_Eigen( CPKInstance & inst ) : m_IN( inst ) {
	}


	~CPKLinAlg_Eigen() {
	}


	CPKMatrixD_Eigen MatMatMul( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 );

	CPKMatrixD_Eigen MatMatMul_NT( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 );

	CPKMatrixD_Eigen MatMatMul_TN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 );

	CPKVectorD_Eigen MatMatMul_NT_Diag( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 );

	CPKVectorD_Eigen MatMatMul_TN_Diag( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 );

	CPKMatrixD_Eigen MatMatMatMul( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2, const CPKMatrixD_Eigen & m3 );

	CPKMatrixD_Eigen MatMatMatMul_TNN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2, const CPKMatrixD_Eigen & m3 );

	CPKMatrixD_Eigen MatMatMatMul_NNT( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2, const CPKMatrixD_Eigen & m3 );

	CPKMatrixD_Eigen MatMatMatMatMatMul_TNNNN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2, const CPKMatrixD_Eigen & m3, const CPKMatrixD_Eigen & m4, const CPKMatrixD_Eigen & m5 );

	CPKMatrixD_Eigen MatDiagMatMul_NNT( const CPKMatrixD_Eigen & m1, const CPKVectorD_Eigen & v2, const CPKMatrixD_Eigen & m3 );

	CPKMatrixD_Eigen MatDiagMatMul_NNT( const CPKMatrixD_Eigen & m13, const CPKVectorD_Eigen & v2 );

	CPKMatrixD_Eigen MatAdd( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 );

	CPKMatrixD_Eigen MatDiff( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 );

	CPKVectorD_Eigen MatVecMul( const CPKMatrixD_Eigen & m, const CPKVectorD_Eigen & v );

	CPKVectorD_Eigen MatVecMul_T( const CPKMatrixD_Eigen & m, const CPKVectorD_Eigen & v );

	double DotP( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 );

	CPKVectorD_Eigen VecDiff( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 );

	CPKVectorD_Eigen VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 );

	CPKVectorD_Eigen VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2, const CPKVectorD_Eigen & v3 );

	CPKVectorD_Eigen VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2, const CPKVectorD_Eigen & v3, const CPKVectorD_Eigen & v4 );

	CPKVectorD_Eigen VecVecCWMul( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 );

	CPKVectorD_Eigen VecScale( double f, const CPKVectorD_Eigen & m );

	CPKMatrixD_Eigen MatScale( double f, const CPKMatrixD_Eigen & m );

	CPKVectorD_Eigen VecKeepVals( const CPKVectorD_Eigen & v, std::vector<int> & i );

	CPKMatrixD_Eigen MatKeepRows( const CPKMatrixD_Eigen & m, std::vector<int> & i );

	CPKMatrixD_Eigen MatKeepCols( const CPKMatrixD_Eigen & m, std::vector<int> & j );

	CPKMatrixD_Eigen MatKeepRowsCols( const CPKMatrixD_Eigen & m, std::vector<int> & i, std::vector<int> & j );

	void QR_Stuff( const CPKMatrixD_Eigen & A, const CPKVectorD_Eigen & b, CPKVectorD_Eigen & Q_b, const CPKMatrixD_Eigen & Kuu_eye,
			CPKMatrixD_Eigen & R_inv, bool silent );

	bool Cholesky_Stuff( const CPKMatrixD_Eigen & M, const CPKVectorD_Eigen & b, CPKVectorD_Eigen & Q_b, const CPKMatrixD_Eigen & Kuu_eye,
			CPKMatrixD_Eigen & R_inv, bool silent );

	void Form_A_Matrix( CPKMatrixD_Eigen & A, const CPKMatrixD_Eigen & Kuu, const CPKMatrixD_Eigen & Kuf, const CPKVectorD_Eigen & noise_vector_sqrt, const CPKMatrixD_Eigen & L );

	void Form_M_Matrix( CPKMatrixD_Eigen & M, const CPKMatrixD_Eigen & Kuu, const CPKMatrixD_Eigen & Kuf, const CPKVectorD_Eigen & noise_vector, const CPKMatrixD_Eigen & L );

	void Cholesky_Solve( const CPKMatrixD_Eigen & A, CPKMatrixD_Eigen & L, const CPKMatrixD_Eigen & in, CPKMatrixD_Eigen & out );

	void StableSortVector( CPKVectorD_Eigen & vec, bool reverse );

	void SelfAdjointEigenSolver( const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, CPKVectorD_Eigen & );

	CPKVectorD_Eigen DiagInverseSPD( const CPKMatrixD_Eigen & M, double shift );

	double MatMaxAbsRowSum( const CPKMatrixD_Eigen & M );

	std::vector<int> SeqDiagInverseDiscard( const CPKMatrixD_Eigen & M, double shift,
			const std::vector<int> & env_type, const std::vector<int> & caps, double tie_rel_tol );


private:

	CPKInstance & m_IN;
};




#define LA_MatMatMul                 m_LA.MatMatMul
#define LA_MatMatMul_NT              m_LA.MatMatMul_NT
#define LA_MatMatMul_TN              m_LA.MatMatMul_TN
#define LA_MatMatMul_NT_Diag         m_LA.MatMatMul_NT_Diag
#define LA_MatMatMul_TN_Diag         m_LA.MatMatMul_TN_Diag
#define LA_MatMatMatMul              m_LA.MatMatMatMul
#define LA_MatMatMatMul_TNN          m_LA.MatMatMatMul_TNN
#define LA_MatMatMatMul_NNT          m_LA.MatMatMatMul_NNT
#define LA_MatMatMatMatMatMul_TNNNN  m_LA.MatMatMatMatMatMul_TNNNN
#define LA_MatDiagMatMul_NNT         m_LA.MatDiagMatMul_NNT
#define LA_MatAdd                    m_LA.MatAdd
#define LA_MatDiff                   m_LA.MatDiff
#define LA_MatVecMul                 m_LA.MatVecMul
#define LA_MatVecMul_T               m_LA.MatVecMul_T
#define LA_DotP                      m_LA.DotP
#define LA_VecDiff                   m_LA.VecDiff
#define LA_VecAdd                    m_LA.VecAdd
#define LA_VecVecCWMul               m_LA.VecVecCWMul
#define LA_VecScale                  m_LA.VecScale
#define LA_MatScale                  m_LA.MatScale
#define LA_VecKeepVals               m_LA.VecKeepVals
#define LA_MatKeepRows               m_LA.MatKeepRows
#define LA_MatKeepCols               m_LA.MatKeepCols
#define LA_MatKeepRowsCols           m_LA.MatKeepRowsCols
#define LA_QR_Stuff                  m_LA.QR_Stuff
#define LA_Cholesky_Stuff            m_LA.Cholesky_Stuff
#define LA_Form_A_Matrix             m_LA.Form_A_Matrix
#define LA_Form_M_Matrix             m_LA.Form_M_Matrix
#define LA_Cholesky_Solve            m_LA.Cholesky_Solve
#define LA_StableSortVector          m_LA.StableSortVector
#define LA_SelfAdjointEigenSolver    m_LA.SelfAdjointEigenSolver
#define LA_DiagInverseSPD            m_LA.DiagInverseSPD
#define LA_MatMaxAbsRowSum           m_LA.MatMaxAbsRowSum
#define LA_SeqDiagInverseDiscard     m_LA.SeqDiagInverseDiscard





#endif



