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
######    (c) Hossam Elgabarty, Omid Shayestehpour, Martin Brehm    ######
######        2024-2025                                             ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software, licensed under GNU L-GPL v3                ######
######                                                              ######
########################################################################*/


//>>>HEADER


#ifndef __PK_LINALG_EIGEN_H
#define __PK_LINALG_EIGEN_H

// This file must always be the first include
#include "pk_config.h"

#include "pk_linalg.h"
#include "pk_timing.h"
#include "pk_memlog.h"

#include "contrib/Eigen/Dense"

#include <algorithm>
#include <numeric> // Iota



class CPKMatrixD_Eigen;




class CPKVectorD_Eigen {
public:

	friend class CPKMatrixD_Eigen;
	friend CPKVectorD_Eigen PK_MatVecMul( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_MatVecMul_T( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend double PK_DotP( const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecDiff( const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen &, const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen &, const CPKVectorD_Eigen &, const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecVecCWMul( const CPKVectorD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_VecScale( double, const CPKVectorD_Eigen & );
	friend void PK_QR_Stuff( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, CPKVectorD_Eigen &, const CPKMatrixD_Eigen &, CPKMatrixD_Eigen & );
	friend void PK_Form_A_Matrix( CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, const CPKMatrixD_Eigen & );
	friend void StableSortVector( CPKVectorD_Eigen & vec, bool reverse );

	CPKVectorD_Eigen() : m_oVector()
		#ifdef PK_MEMLOG
			, m_iMemLogID(0) 
		#endif
	{
	}

	#ifdef PK_MEMLOG
		CPKVectorD_Eigen( CPKMemLogID id ) : m_oVector(), m_iMemLogID(id.m_iID) {
		}
	#endif

	CPKVectorD_Eigen( int n ) : m_oVector( n )
		#ifdef PK_MEMLOG
			, m_iMemLogID(0) 
		#endif
	{
	}

	#ifdef PK_MEMLOG
		CPKVectorD_Eigen( int n, CPKMemLogID id ) : m_oVector( n ), m_iMemLogID(id.m_iID) {
		}
	#endif

	~CPKVectorD_Eigen() {
	}

	void Resize( int n ) {
		m_oVector = Eigen::VectorXd( n );
	}

	double & operator () ( int n ) {
		return m_oVector( n );
	}

	double operator () ( int n ) const {
		return m_oVector( n );
	}

	void ConservativeResize( int n ) {
		m_oVector.conservativeResize( n );
	}

	int GetDim() const {
		return (int)m_oVector.rows();
	}

	CPKVectorD_Eigen GetSegment( int i, int n ) const {
		CPKVectorD_Eigen tmp;
		tmp.m_oVector = m_oVector.segment( i, n );
		return tmp;
	}

	void AssignSegment( const CPKVectorD_Eigen & v, int n, int isrc, int idst ) {
		m_oVector.segment( idst, n ) = v.m_oVector.segment( isrc, n );
	}

	CPKMatrixD_Eigen ToDiagonalMatrix() const;

	static CPKVectorD_Eigen Zero( int n ) {
		CPKVectorD_Eigen tmp;
		tmp.m_oVector = Eigen::VectorXd::Zero( n );
		return tmp;
	}

	static CPKVectorD_Eigen Ones( int n ) {
		CPKVectorD_Eigen tmp;
		tmp.m_oVector = Eigen::VectorXd::Ones( n );
		return tmp;
	}
	
	static CPKVectorD_Eigen Constant( int n, double f ) {
		CPKVectorD_Eigen tmp;
		tmp.m_oVector = Eigen::VectorXd::Constant( n, f );
		return tmp;
	}

private:
	Eigen::VectorXd m_oVector;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




class CPKMatrixD_Eigen {
public:

	friend class CPKVectorD_Eigen;
	friend CPKMatrixD_Eigen PK_MatMatMul( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMul_NT( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMul_TN( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMatMul( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMatMul_TNN( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMatMul_NNT( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatMatMatMatMatMul_TNNNN( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatAdd( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatDiff( const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen & );
	friend CPKVectorD_Eigen PK_MatVecMul( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKVectorD_Eigen PK_MatVecMul_T( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen & );
	friend CPKMatrixD_Eigen PK_MatScale( double, const CPKMatrixD_Eigen & );
	friend void PK_QR_Stuff( const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, CPKVectorD_Eigen &, const CPKMatrixD_Eigen &, CPKMatrixD_Eigen & );
	friend void PK_Cholesky_Solve( const CPKMatrixD_Eigen &, CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, CPKMatrixD_Eigen & );
	friend void PK_Form_A_Matrix( CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKMatrixD_Eigen &, const CPKVectorD_Eigen &, const CPKMatrixD_Eigen & );

	CPKMatrixD_Eigen() : m_oMatrix()
		#ifdef PK_MEMLOG
			, m_iMemLogID(0)
		#endif
	{
	}

	#ifdef PK_MEMLOG
		CPKMatrixD_Eigen( CPKMemLogID id ) : m_oMatrix(), m_iMemLogID(id.m_iID) {
		}
	#endif

	CPKMatrixD_Eigen( int r, int c ) : m_oMatrix( r, c )
		#ifdef PK_MEMLOG
			, m_iMemLogID(0)
		#endif
	{
	}

	#ifdef PK_MEMLOG
		CPKMatrixD_Eigen( int r, int c, CPKMemLogID id ) : m_oMatrix( r, c ), m_iMemLogID(id.m_iID) {
		}
	#endif

	~CPKMatrixD_Eigen() {
		#ifdef PK_MEMLOG
			PK_INT_TYPE t = m_oMatrix.rows() * m_oMatrix.cols();
			if (t != 0) {
				PK_MEMLOG_FREE_VAR( m_iMemLogID, t*sizeof(double ) );
			}
		#endif
	}

	void Resize( int r, int c ) {
		m_oMatrix = Eigen::MatrixXd( r, c );
	}

	double & operator () ( int r, int c ) {
		return m_oMatrix( r, c );
	}

	double operator () ( int r, int c ) const {
		return m_oMatrix( r, c );
	}

	CPKMatrixD_Eigen GetBlock( int r, int c, int nr, int nc ) const {
		PK_TIMER_START_4( LINALG_AssignBlock );
		CPKMatrixD_Eigen tmp( nr, nc );
		tmp.m_oMatrix = m_oMatrix.block( r, c, nr, nc );
		PK_TIMER_STOP_4( LINALG_AssignBlock );
		return tmp;
	}

	void AssignBlock( const CPKMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
		PK_TIMER_START_4( LINALG_AssignBlock );
		m_oMatrix.block( dst_r, dst_c, nr, nc ) = src.m_oMatrix.block( src_r, src_c, nr, nc );
		PK_TIMER_STOP_4( LINALG_AssignBlock );
	}

	void AssignBlock_T( const CPKMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
		PK_TIMER_START_4( LINALG_AssignBlock );
		m_oMatrix.block( dst_r, dst_c, nc, nr ) = src.m_oMatrix.block( src_r, src_c, nr, nc ).transpose();
		PK_TIMER_STOP_4( LINALG_AssignBlock );
	}

	void AssignBlock_Scale( const CPKMatrixD_Eigen & src, double scale, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c ) {
		PK_TIMER_START_4( LINALG_AssignBlock );
		m_oMatrix.block( dst_r, dst_c, nr, nc ) = scale * src.m_oMatrix.block( src_r, src_c, nr, nc );
		PK_TIMER_STOP_4( LINALG_AssignBlock );
	}

	void AssignRow( const CPKMatrixD_Eigen & src, int src_r, int dst_r ) {
		m_oMatrix.row( dst_r ) = src.m_oMatrix.row( src_r );
	}

	void AssignColumn( const CPKVectorD_Eigen & src, int dst_c ) {
		m_oMatrix.block( 0, dst_c, m_oMatrix.rows(), 1 ) = src.m_oVector;
	}

	CPKVectorD_Eigen GetRowVector( int i ) const {
		CPKVectorD_Eigen tmp;
		tmp.m_oVector = m_oMatrix.row( i );
		return tmp;
	}

	CPKVectorD_Eigen GetDiagonalVector() const {
		CPKVectorD_Eigen tmp;
		tmp.m_oVector = m_oMatrix.diagonal();
		return tmp;
	}

	CPKMatrixD_Eigen Transpose() const {
		CPKMatrixD_Eigen tmp;
		tmp.m_oMatrix = m_oMatrix.transpose();
		return tmp;
	}

	CPKMatrixD_Eigen Inverse() const {
		CPKMatrixD_Eigen tmp;
		tmp.m_oMatrix = m_oMatrix.inverse();
		return tmp;
	}

	CPKMatrixD_Eigen HouseholderQ() const {
		CPKMatrixD_Eigen tmp;
		Eigen::HouseholderQR<Eigen::MatrixXd> qr( m_oMatrix );
		tmp.m_oMatrix = qr.householderQ();
		return tmp;
	}

	CPKMatrixD_Eigen SolveUpperTriangular( const CPKMatrixD_Eigen & m ) const {
		CPKMatrixD_Eigen tmp;
		tmp.m_oMatrix = m_oMatrix.triangularView<Eigen::Upper>().solve( m.m_oMatrix );
		return tmp;
	}

	void ConservativeResize( int r, int c ) {
		m_oMatrix.conservativeResize( r, c );
	}

	void ScaleRow( int i, double f ) {
		m_oMatrix.row( i ) *= f;
	}

	void Scale( double f ) {
		m_oMatrix *= f;
	}

	double Determinant() const {
		return m_oMatrix.determinant();
	}

	double Trace() const {
		return m_oMatrix.trace();
	}

	int GetRows() const {
		return (int)m_oMatrix.rows();
	}

	int GetCols() const {
		return (int)m_oMatrix.cols();
	}

	static CPKMatrixD_Eigen Identity( int r, int c ) {
		CPKMatrixD_Eigen tmp;
		tmp.m_oMatrix = Eigen::MatrixXd::Identity( r, c );
		return tmp;
	}

	static CPKMatrixD_Eigen Constant( int r, int c, double f ) {
		CPKMatrixD_Eigen tmp;
		tmp.m_oMatrix = Eigen::MatrixXd::Constant( r, c, f );
		return tmp;
	}

	static CPKMatrixD_Eigen Zero( int r, int c ) {
		CPKMatrixD_Eigen tmp;
		tmp.m_oMatrix = Eigen::MatrixXd::Zero( r, c );
		return tmp;
	}

	#ifdef PK_MEMLOG
		static CPKMatrixD_Eigen Zero( int r, int c, CPKMemLogID id ) {
			CPKMatrixD_Eigen tmp( id );
			tmp.m_oMatrix = Eigen::MatrixXd::Zero( r, c );
			PK_MEMLOG_ALLOCATE_VAR( id.m_iID, r*c*sizeof(double ) );
			return tmp;
		}
	#endif

private:
	Eigen::MatrixXd m_oMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};



// Write a list of all matrix-matrix multiplications with their dimensions and timins to a text file
//#define PK_DEBUG_MATMUL



inline CPKMatrixD_Eigen PK_MatMatMul( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix * m2.m_oMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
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



inline CPKMatrixD_Eigen PK_MatMatMul_NT( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix * m2.m_oMatrix.transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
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



inline CPKMatrixD_Eigen PK_MatMatMul_TN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix.transpose() * m2.m_oMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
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



inline CPKMatrixD_Eigen PK_MatMatMatMul( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2, const CPKMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix * m2.m_oMatrix * m3.m_oMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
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



inline CPKMatrixD_Eigen PK_MatMatMatMul_TNN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2, const CPKMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix.transpose() * m2.m_oMatrix * m3.m_oMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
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



inline CPKMatrixD_Eigen PK_MatMatMatMul_NNT( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2, const CPKMatrixD_Eigen & m3 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix * m2.m_oMatrix * m3.m_oMatrix.transpose();
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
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



inline CPKMatrixD_Eigen PK_MatMatMatMatMatMul_TNNNN( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2, const CPKMatrixD_Eigen & m3, const CPKMatrixD_Eigen & m4, const CPKMatrixD_Eigen & m5 ) {
	#ifdef PK_DEBUG_MATMUL
		const double t0 = HRTimer_Get();
	#endif
	PK_TIMER_START_4( LINALG_Mat_Mat_Mul );
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix.transpose() * m2.m_oMatrix * m3.m_oMatrix * m4.m_oMatrix * m5.m_oMatrix;
	PK_TIMER_STOP_4( LINALG_Mat_Mat_Mul );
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



inline CPKMatrixD_Eigen PK_MatAdd( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix + m2.m_oMatrix;
	return tmp;
}



inline CPKMatrixD_Eigen PK_MatDiff( const CPKMatrixD_Eigen & m1, const CPKMatrixD_Eigen & m2 ) {
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m1.m_oMatrix - m2.m_oMatrix;
	return tmp;
}



inline CPKVectorD_Eigen PK_MatVecMul( const CPKMatrixD_Eigen & m, const CPKVectorD_Eigen & v ) {
	PK_TIMER_START_4( LINALG_Mat_Vec_Mul );
	CPKVectorD_Eigen tmp;
	tmp.m_oVector = m.m_oMatrix * v.m_oVector;
	PK_TIMER_STOP_4( LINALG_Mat_Vec_Mul );
	return tmp;
}



inline CPKVectorD_Eigen PK_MatVecMul_T( const CPKMatrixD_Eigen & m, const CPKVectorD_Eigen & v ) {
	PK_TIMER_START_4( LINALG_Mat_Vec_Mul );
	CPKVectorD_Eigen tmp;
	tmp.m_oVector = m.m_oMatrix.transpose() * v.m_oVector;
	PK_TIMER_STOP_4( LINALG_Mat_Vec_Mul );
	return tmp;
}



inline double PK_DotP( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 ) {
	PK_TIMER_START_4( LINALG_DotP );
	const double t = v1.m_oVector.dot( v2.m_oVector );
	PK_TIMER_STOP_4( LINALG_DotP );
	return t;
}



inline CPKVectorD_Eigen PK_VecDiff( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 ) {
	CPKVectorD_Eigen tmp;
	tmp.m_oVector = v1.m_oVector - v2.m_oVector;
	return tmp;
}



inline CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 ) {
	CPKVectorD_Eigen tmp;
	tmp.m_oVector = v1.m_oVector + v2.m_oVector;
	return tmp;
}



inline CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2, const CPKVectorD_Eigen & v3 ) {
	CPKVectorD_Eigen tmp;
	tmp.m_oVector = v1.m_oVector + v2.m_oVector + v3.m_oVector;
	return tmp;
}



inline CPKVectorD_Eigen PK_VecAdd( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2, const CPKVectorD_Eigen & v3, const CPKVectorD_Eigen & v4 ) {
	CPKVectorD_Eigen tmp;
	tmp.m_oVector = v1.m_oVector + v2.m_oVector + v3.m_oVector + v4.m_oVector;
	return tmp;
}



inline CPKVectorD_Eigen PK_VecVecCWMul( const CPKVectorD_Eigen & v1, const CPKVectorD_Eigen & v2 ) {
	CPKVectorD_Eigen tmp;
	tmp.m_oVector = v1.m_oVector.cwiseProduct( v2.m_oVector );
	return tmp;
}



inline CPKVectorD_Eigen PK_VecScale( double f, const CPKVectorD_Eigen & m ) {
	CPKVectorD_Eigen tmp;
	tmp.m_oVector = f * m.m_oVector;
	return tmp;
}



inline CPKMatrixD_Eigen PK_MatScale( double f, const CPKMatrixD_Eigen & m ) {
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = f * m.m_oMatrix;
	return tmp;
}



inline CPKMatrixD_Eigen CPKVectorD_Eigen::ToDiagonalMatrix() const {
	CPKMatrixD_Eigen tmp;
	tmp.m_oMatrix = m_oVector.asDiagonal();
	return tmp;
}



inline void PK_QR_Stuff( const CPKMatrixD_Eigen & A, const CPKVectorD_Eigen & b, CPKVectorD_Eigen & Q_b, const CPKMatrixD_Eigen & Kuu_eye, CPKMatrixD_Eigen & R_inv ) {
	PK_TIMER_START_4( LINALG_QR );
	Eigen::HouseholderQR<Eigen::MatrixXd> qr( A.m_oMatrix );
	Q_b.m_oVector = qr.householderQ().transpose() * b.m_oVector;
	R_inv.m_oMatrix = qr.matrixQR().block( 0, 0, Kuu_eye.GetCols(), Kuu_eye.GetCols() ).triangularView<Eigen::Upper>().solve( Kuu_eye.m_oMatrix );
	PK_TIMER_STOP_4( LINALG_QR );
}



inline void PK_Form_A_Matrix( CPKMatrixD_Eigen & A, const CPKMatrixD_Eigen & Kuu, const CPKMatrixD_Eigen & Kuf, const CPKVectorD_Eigen & noise_vector_sqrt, const CPKMatrixD_Eigen & L ) {
	A.m_oMatrix = Eigen::MatrixXd::Zero( Kuf.GetCols() + Kuu.GetCols(), Kuu.GetCols() );
	A.m_oMatrix.block( 0, 0, Kuf.GetCols(), Kuu.GetCols() ) = noise_vector_sqrt.m_oVector.asDiagonal() * Kuf.m_oMatrix.transpose();
	A.m_oMatrix.block( Kuf.GetCols(), 0, Kuu.GetCols(), Kuu.GetCols() ) = L.m_oMatrix.transpose();
}



inline void PK_Cholesky_Solve( const CPKMatrixD_Eigen & A, CPKMatrixD_Eigen & L, const CPKMatrixD_Eigen & in, CPKMatrixD_Eigen & out ) {
	PK_TIMER_START_4( LINALG_Cholesky );
	Eigen::LLT<Eigen::MatrixXd> chol( A.m_oMatrix );
	auto tL = chol.matrixL();
	L.m_oMatrix = tL;
	out.m_oMatrix = tL.solve( in.m_oMatrix );
	PK_TIMER_STOP_4( LINALG_Cholesky );
}



inline void StableSortVector( CPKVectorD_Eigen & vec, bool reverse ) {
	if (reverse)
		std::stable_sort( vec.m_oVector.begin(), vec.m_oVector.end(), std::greater<double>() );
	else
		std::stable_sort( vec.m_oVector.begin(), vec.m_oVector.end() );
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



#endif



