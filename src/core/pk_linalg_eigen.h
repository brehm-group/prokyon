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
#include "pk_math.h"

#include <complex>

// No Eigen includes may appear here. We keep Eigen purely in the .cpp file




class CPKLAMatrixD_Eigen;
class CPKInstance;




class CPKLAVectorD_Eigen {
public:

	friend class CPKLAMatrixD_Eigen;
	friend class CPKLinAlg_Eigen;


	explicit CPKLAVectorD_Eigen( CPKInstance & inst );

	CPKLAVectorD_Eigen( const CPKLAVectorD_Eigen & vec );

	CPKLAVectorD_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKLAVectorD_Eigen( CPKInstance & inst, int n );

	CPKLAVectorD_Eigen( CPKInstance & inst, int n, CPKMemLogID id );

	CPKLAVectorD_Eigen( CPKLAVectorD_Eigen && ) noexcept;

	~CPKLAVectorD_Eigen();

	CPKLAVectorD_Eigen & operator = ( const CPKLAVectorD_Eigen & vec );

	CPKLAVectorD_Eigen & operator = ( CPKLAVectorD_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int n );

	void Clear();

	double & operator () ( int n );

	double operator () ( int n ) const;

	void ConservativeResize( int n );

	int GetDim() const;

	CPKLAVectorD_Eigen GetSegment( int i, int n ) const;

	void AssignSegment( const CPKLAVectorD_Eigen & v, int n, int isrc, int idst );
	
	void Add( const CPKLAVectorD_Eigen & v );

	void AddScaled( const CPKLAVectorD_Eigen & v, double scale );

	void ZeroFill();

	double GetNorm();

	double* GetRawPointer_RW();

	const double* GetRawPointer_Const() const;

	CPKLAMatrixD_Eigen ToDiagonalMatrix() const;

	void Print( int maxentries, const char *fname=NULL, const char *title=NULL, double factor=1.0 ) const;

	// The static members

	static CPKLAVectorD_Eigen Zero( CPKInstance & inst, int n );

	static CPKLAVectorD_Eigen Unset( CPKInstance & inst, int n );

	static CPKLAVectorD_Eigen Ones( CPKInstance & inst, int n );

	static CPKLAVectorD_Eigen Constant( CPKInstance & inst, int n, double f );

private:
	CPKInstance & m_IN;
	/* Eigen::VectorXd* */ void *m_pVector;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




class CPKLAVectorC_Eigen {
public:

	friend class CPKLinAlg_Eigen;


	explicit CPKLAVectorC_Eigen( CPKInstance & inst );

	CPKLAVectorC_Eigen( const CPKLAVectorC_Eigen & vec );

	CPKLAVectorC_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKLAVectorC_Eigen( CPKInstance & inst, int n );

	CPKLAVectorC_Eigen( CPKInstance & inst, int n, CPKMemLogID id );

	CPKLAVectorC_Eigen( CPKLAVectorC_Eigen && ) noexcept;

	~CPKLAVectorC_Eigen();

	CPKLAVectorC_Eigen & operator = ( const CPKLAVectorC_Eigen & vec );

	CPKLAVectorC_Eigen & operator = ( CPKLAVectorC_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int n );

	std::complex<double> & operator () ( int n );

	std::complex<double> operator () ( int n ) const;

	int GetDim() const;

	// The static members

	static CPKLAVectorC_Eigen Zero( CPKInstance & inst, int n );

	static CPKLAVectorC_Eigen Unset( CPKInstance & inst, int n );

private:
	CPKInstance & m_IN;
	/* Eigen::VectorXcd* */ void *m_pVector;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




class CPKLAMatrixD_Eigen {
public:

	friend class CPKLAVectorD_Eigen;
	friend class CPKLinAlg_Eigen;


	explicit CPKLAMatrixD_Eigen( CPKInstance & inst );

	CPKLAMatrixD_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKLAMatrixD_Eigen( const CPKLAMatrixD_Eigen & mat );

	CPKLAMatrixD_Eigen( const CPKLAMatrixD_Eigen & mat, CPKMemLogID id );

	CPKLAMatrixD_Eigen( CPKInstance & inst, int r, int c );

	CPKLAMatrixD_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id );

	CPKLAMatrixD_Eigen( CPKLAMatrixD_Eigen && ) noexcept;

	~CPKLAMatrixD_Eigen();

	CPKLAMatrixD_Eigen & operator = ( const CPKLAMatrixD_Eigen & mat );

	CPKLAMatrixD_Eigen & operator = ( CPKLAMatrixD_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );

	double & operator () ( int r, int c );

	double operator () ( int r, int c ) const;

	CPKLAMatrixD_Eigen GetBlock( int r, int c, int nr, int nc ) const;

	void AssignBlock( const CPKLAMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignBlock_T( const CPKLAMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignBlock_Scale( const CPKLAMatrixD_Eigen & src, double scale, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignRow( const CPKLAMatrixD_Eigen & src, int src_r, int dst_r );

	void AssignRow( const CPKLAVectorD_Eigen & src, int dst_r );

	void AssignRow_Scale( const CPKLAMatrixD_Eigen & src, double scale, int src_r, int dst_r );

	void AppendRows( const CPKLAMatrixD_Eigen & src, const int *src_rows, int n_rows );

	void SetRowZero( int dst_r );

	void SetColZero( int dst_r );

	void AssignColumn( const CPKLAVectorD_Eigen & src, int dst_c );

	void AddBlock( const CPKLAMatrixD_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	CPKLAVectorD_Eigen GetRowVector( int i ) const;

	double GetRowNorm( int i ) const;

	CPKLAVectorD_Eigen GetDiagonalVector() const;

	CPKLAMatrixD_Eigen Transpose() const;

	CPKLAMatrixD_Eigen Inverse() const;

	CPKLAMatrixD_Eigen HouseholderQ() const;

	CPKLAMatrixD_Eigen SolveUpperTriangular( const CPKLAMatrixD_Eigen & m ) const;

	void ConservativeResize( int r, int c );

	// Inserts n_new[ g ] rows after the n_old[ g ] rows of each row group g, in place; the new rows are left unset
	void InsertRows( const std::vector<int> & n_old, const std::vector<int> & n_new );

	// Keeps the first n_keep[ g ] of the n_old[ g ] rows of each row group g, puts rows[ g ] after them and drops the rest, in place
	void ReplaceRows( const std::vector<int> & n_old, const std::vector<int> & n_keep, const std::vector<CPKLAMatrixD_Eigen> & rows );

	void ScaleRow( int i, double f );

	void Scale( double f );

	double Determinant() const;

	double Trace() const;

	int GetRows() const;

	int GetCols() const;

	void Print( int maxrows=-1, int maxcols=-1, const char *fname=NULL, const char *title=NULL, double factor=1.0 ) const;

	void ZeroFill();

	void PrintValueRange() const;

	void ExportValueHistogram( const char *s ) const;

	// Get raw data pointer (read/write access) for column-major memory layout
	double* GetRawPointer_CM_RW();

	// Get raw data pointer (constant read access) for column-major memory layout
	const double* GetRawPointer_CM_Const() const;

	// Get raw data pointer to column c (read/write access) for column-major memory layout
	double* GetRawPointer_Column_CM_RW( int c );

	// Get raw data pointer to column c (constant read access) for column-major memory layout
	const double* GetRawPointer_Column_CM_Const( int c ) const;


	// Temporary hack, only used one single time in sparse_gp_fast.cpp
	const void* GetEigenMatrix_Const() const {
		return m_pMatrix;
	}


	// The static members

	static CPKLAMatrixD_Eigen Identity( CPKInstance & inst, int r, int c );

	static CPKLAMatrixD_Eigen Identity( CPKInstance & inst, int r, int c, CPKMemLogID id );

	static CPKLAMatrixD_Eigen Constant( CPKInstance & inst, int r, int c, double f );

	static CPKLAMatrixD_Eigen Constant( CPKInstance & inst, int r, int c, double f, CPKMemLogID id );

	static CPKLAMatrixD_Eigen Zero( CPKInstance & inst, int r, int c );

	static CPKLAMatrixD_Eigen Unset( CPKInstance & inst, int r, int c );

	static CPKLAMatrixD_Eigen Zero( CPKInstance & inst, int r, int c, CPKMemLogID id );

	static CPKLAMatrixD_Eigen Unset( CPKInstance & inst, int r, int c, CPKMemLogID id );


private:
	CPKInstance & m_IN;
	/* Eigen::MatrixXd* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




class CPKLAMatrixF_Eigen {
public:


	explicit CPKLAMatrixF_Eigen( CPKInstance & inst );

	CPKLAMatrixF_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKLAMatrixF_Eigen( const CPKLAMatrixF_Eigen & mat );

	CPKLAMatrixF_Eigen( const CPKLAMatrixF_Eigen & mat, CPKMemLogID id );

	CPKLAMatrixF_Eigen( CPKInstance & inst, int r, int c );

	CPKLAMatrixF_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id );

	CPKLAMatrixF_Eigen( CPKLAMatrixF_Eigen && ) noexcept;

	~CPKLAMatrixF_Eigen();

	CPKLAMatrixF_Eigen & operator = ( const CPKLAMatrixF_Eigen & mat );

	CPKLAMatrixF_Eigen & operator = ( CPKLAMatrixF_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );

	float & operator () ( int r, int c );

	float operator () ( int r, int c ) const;

	CPKLAMatrixF_Eigen GetBlock( int r, int c, int nr, int nc ) const;

	void AssignBlock( const CPKLAMatrixF_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignBlock_T( const CPKLAMatrixF_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AssignBlock_Scale( const CPKLAMatrixF_Eigen & src, float scale, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	void AddBlock( const CPKLAMatrixF_Eigen & src, int nr, int nc, int src_r, int src_c, int dst_r, int dst_c );

	CPKLAMatrixF_Eigen Transpose() const;

	CPKLAMatrixF_Eigen Inverse() const;

	void ConservativeResize( int r, int c );

	void ScaleRow( int i, float f );

	void Scale( float f );

	float Determinant() const;

	float Trace() const;

	int GetRows() const;

	int GetCols() const;

	void Print( int maxrows=-1, int maxcols=-1, const char *fname=NULL, const char *title=NULL, float factor=1.0 ) const;

	// Get raw data pointer (read/write access) for column-major memory layout
	float* GetRawPointer_CM_RW();

	// Get raw data pointer (constant read access) for column-major memory layout
	const float* GetRawPointer_CM_Const() const;

	// The static members

	static CPKLAMatrixF_Eigen Identity( CPKInstance & inst, int r, int c );

	static CPKLAMatrixF_Eigen Identity( CPKInstance & inst, int r, int c, CPKMemLogID id );

	static CPKLAMatrixF_Eigen Constant( CPKInstance & inst, int r, int c, float f );

	static CPKLAMatrixF_Eigen Constant( CPKInstance & inst, int r, int c, float f, CPKMemLogID id );

	static CPKLAMatrixF_Eigen Zero( CPKInstance & inst, int r, int c );

	static CPKLAMatrixF_Eigen Unset( CPKInstance & inst, int r, int c );

	static CPKLAMatrixF_Eigen Zero( CPKInstance & inst, int r, int c, CPKMemLogID id );

	static CPKLAMatrixF_Eigen Unset( CPKInstance & inst, int r, int c, CPKMemLogID id );


private:
	CPKInstance & m_IN;
	/* Eigen::MatrixXf* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};






class CPKLAMatrixC_Eigen {
public:

	friend class CPKLinAlg_Eigen;


	explicit CPKLAMatrixC_Eigen( CPKInstance & inst );

	CPKLAMatrixC_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKLAMatrixC_Eigen( const CPKLAMatrixC_Eigen & mat );

	CPKLAMatrixC_Eigen( const CPKLAMatrixC_Eigen & mat, CPKMemLogID id );

	CPKLAMatrixC_Eigen( CPKInstance & inst, int r, int c );

	CPKLAMatrixC_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id );

	CPKLAMatrixC_Eigen( CPKLAMatrixC_Eigen && ) noexcept;

	~CPKLAMatrixC_Eigen();

	CPKLAMatrixC_Eigen & operator = ( const CPKLAMatrixC_Eigen & mat );

	CPKLAMatrixC_Eigen & operator = ( CPKLAMatrixC_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );
	
	void ZeroFill();

	std::complex<double> & operator () ( int r, int c );

	std::complex<double> operator () ( int r, int c ) const;

	int GetRows() const;

	int GetCols() const;

	// Get raw data pointer (read/write access) for column-major memory layout
	std::complex<double>* GetRawPointer_CM_RW();

	// Get raw data pointer (constant read access) for column-major memory layout
	const std::complex<double>* GetRawPointer_CM_Const() const;

	// The static members

	static CPKLAMatrixC_Eigen Zero( CPKInstance & inst, int r, int c );

	static CPKLAMatrixC_Eigen Unset( CPKInstance & inst, int r, int c );

	static CPKLAMatrixC_Eigen Zero( CPKInstance & inst, int r, int c, CPKMemLogID id );


private:
	CPKInstance & m_IN;
	/* Eigen::MatrixXcd* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};






class CPKLAMatrixCF_Eigen {
public:

	friend class CPKLinAlg_Eigen;


	explicit CPKLAMatrixCF_Eigen( CPKInstance & inst );

	CPKLAMatrixCF_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKLAMatrixCF_Eigen( const CPKLAMatrixCF_Eigen & mat );

	CPKLAMatrixCF_Eigen( const CPKLAMatrixCF_Eigen & mat, CPKMemLogID id );

	CPKLAMatrixCF_Eigen( CPKInstance & inst, int r, int c );

	CPKLAMatrixCF_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id );

	CPKLAMatrixCF_Eigen( CPKLAMatrixCF_Eigen && ) noexcept;

	~CPKLAMatrixCF_Eigen();

	CPKLAMatrixCF_Eigen & operator = ( const CPKLAMatrixCF_Eigen & mat );

	CPKLAMatrixCF_Eigen & operator = ( CPKLAMatrixCF_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );

	std::complex<float> & operator () ( int r, int c );

	std::complex<float> operator () ( int r, int c ) const;

	int GetRows() const;

	int GetCols() const;

	// Get raw data pointer (read/write access) for column-major memory layout
	std::complex<float>* GetRawPointer_CM_RW();

	// Get raw data pointer (constant read access) for column-major memory layout
	const std::complex<float>* GetRawPointer_CM_Const() const;

	// The static members

	static CPKLAMatrixCF_Eigen Zero( CPKInstance & inst, int r, int c );

	static CPKLAMatrixCF_Eigen Unset( CPKInstance & inst, int r, int c );

	static CPKLAMatrixCF_Eigen Zero( CPKInstance & inst, int r, int c, CPKMemLogID id );


private:
	CPKInstance & m_IN;
	/* Eigen::MatrixXcf* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




template <typename basetype>
class CPKLAMatrixCustom_Eigen {
public:

	friend class CPKLinAlg_Eigen;


	explicit CPKLAMatrixCustom_Eigen( CPKInstance & inst );

	CPKLAMatrixCustom_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKLAMatrixCustom_Eigen( const CPKLAMatrixCustom_Eigen & mat );

	CPKLAMatrixCustom_Eigen( const CPKLAMatrixCustom_Eigen & mat, CPKMemLogID id );

	CPKLAMatrixCustom_Eigen( CPKInstance & inst, int r, int c );

	CPKLAMatrixCustom_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id );

	CPKLAMatrixCustom_Eigen( CPKLAMatrixCustom_Eigen && ) noexcept;

	~CPKLAMatrixCustom_Eigen();

	CPKLAMatrixCustom_Eigen & operator = ( const CPKLAMatrixCustom_Eigen & mat );

	CPKLAMatrixCustom_Eigen & operator = ( CPKLAMatrixCustom_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );

	basetype & operator () ( int r, int c );

	basetype operator () ( int r, int c ) const;

	void AssignRow( const CPKLAMatrixCustom_Eigen & src, int src_r, int dst_r );

	void ConservativeResize( int r, int c );

	// Get raw data pointer (read/write access) for column-major memory layout
	basetype* GetRawPointer_CM_RW();

	// Get raw data pointer (constant read access) for column-major memory layout
	const basetype* GetRawPointer_CM_Const() const;

	int GetRows() const;

	int GetCols() const;

	CPKLAVectorD_Eigen GetRowVector( int i ) const;


	// The static members

	static CPKLAMatrixCustom_Eigen Zero( CPKInstance & inst, int r, int c );

	static CPKLAMatrixCustom_Eigen Zero( CPKInstance & inst, int r, int c, CPKMemLogID id );

	static CPKLAMatrixCustom_Eigen Unset( CPKInstance & inst, int r, int c );

	static CPKLAMatrixCustom_Eigen Unset( CPKInstance & inst, int r, int c, CPKMemLogID id );


private:
	CPKInstance & m_IN;
	/* Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




template <typename basetype>
class CPKLAMatrixComplexCustom_Eigen {
public:

	friend class CPKLinAlg_Eigen;


	explicit CPKLAMatrixComplexCustom_Eigen( CPKInstance & inst );

	CPKLAMatrixComplexCustom_Eigen( CPKInstance & inst, CPKMemLogID id );

	CPKLAMatrixComplexCustom_Eigen( const CPKLAMatrixComplexCustom_Eigen & mat );

	CPKLAMatrixComplexCustom_Eigen( const CPKLAMatrixComplexCustom_Eigen & mat, CPKMemLogID id );

	CPKLAMatrixComplexCustom_Eigen( CPKInstance & inst, int r, int c );

	CPKLAMatrixComplexCustom_Eigen( CPKInstance & inst, int r, int c, CPKMemLogID id );

	CPKLAMatrixComplexCustom_Eigen( CPKLAMatrixComplexCustom_Eigen && ) noexcept;

	~CPKLAMatrixComplexCustom_Eigen();

	CPKLAMatrixComplexCustom_Eigen & operator = ( const CPKLAMatrixComplexCustom_Eigen & mat );

	CPKLAMatrixComplexCustom_Eigen & operator = ( CPKLAMatrixComplexCustom_Eigen && vec ) noexcept;

	void SetID( int id );

	void Resize( int r, int c );

	CPKCustomComplex<basetype> & operator () ( int r, int c );

	CPKCustomComplex<basetype> operator () ( int r, int c ) const;

	void AssignRow( const CPKLAMatrixComplexCustom_Eigen & src, int src_r, int dst_r );

	void ConservativeResize( int r, int c );

	// Get raw data pointer (read/write access) for column-major memory layout
	CPKCustomComplex<basetype>* GetRawPointer_CM_RW();

	// Get raw data pointer (constant read access) for column-major memory layout
	const CPKCustomComplex<basetype>* GetRawPointer_CM_Const() const;

	int GetRows() const;

	int GetCols() const;

	CPKLAVectorC_Eigen GetRowVector( int i ) const;


	// The static members

	static CPKLAMatrixComplexCustom_Eigen Zero( CPKInstance & inst, int r, int c );

	static CPKLAMatrixComplexCustom_Eigen Zero( CPKInstance & inst, int r, int c, CPKMemLogID id );

	static CPKLAMatrixComplexCustom_Eigen Unset( CPKInstance & inst, int r, int c );

	static CPKLAMatrixComplexCustom_Eigen Unset( CPKInstance & inst, int r, int c, CPKMemLogID id );


private:
	CPKInstance & m_IN;
	/* Eigen::Matrix<basetype,Eigen::Dynamic,Eigen::Dynamic>* */ void *m_pMatrix;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};






namespace skinny_gemm {


// Optional runtime tuning (zeros select cache-aware defaults).
struct GemmConfig {
    std::ptrdiff_t k_block     = 0; // Panel width along K (auto: 128..512, multiple of 32)
    int            num_threads = 0; // OpenMP threads (0 = omp_get_max_threads())
};


// Non-owning read-only view of a ColMajor matrix (innerStride == 1).
template <typename T>
struct ColMajorView {
    const T*       data         = nullptr;
    std::ptrdiff_t rows         = 0;
    std::ptrdiff_t cols         = 0;
    std::ptrdiff_t outer_stride = 0; // 0 means densely packed (outer_stride == rows)
};

// Non-owning mutable view of a ColMajor double output matrix (innerStride == 1).
struct ColMajorMutView {
    double*        data         = nullptr;
    std::ptrdiff_t rows         = 0;
    std::ptrdiff_t cols         = 0;
    std::ptrdiff_t outer_stride = 0; // 0 means densely packed (outer_stride == rows)
};

// Computes C = A * B^T in double precision.
// Preconditions: A.cols == B.cols, C.rows == A.rows, C.cols == B.rows, C does not alias A or B.
// Explicit instantiations for the supported (ScalarA, ScalarB) pairs live in skinny_gemm_fp64.cpp.
template <typename ScalarA, typename ScalarB>
void matmul_transposed_fp64(ColMajorView<ScalarA> A,
                            ColMajorView<ScalarB> B,
                            ColMajorMutView C,
                            const GemmConfig& cfg = {});


// Computes C = A * B in double precision (non-transposed).
// Preconditions: A.cols == B.rows, C.rows == A.rows, C.cols == B.cols, C does not alias A or B.
// Explicit instantiations for the supported (ScalarA, ScalarB) pairs live in skinny_gemm_fp64.cpp.
template <typename ScalarA, typename ScalarB>
void matmul_fp64(ColMajorView<ScalarA> A,
                 ColMajorView<ScalarB> B,
                 ColMajorMutView C);


} // namespace skinny_gemm






class CPKLinAlg_Eigen {

public:

	explicit CPKLinAlg_Eigen( CPKInstance & inst ) : m_IN( inst ) {
	}


	~CPKLinAlg_Eigen() {
	}


	// Avoid copies: Delete copy constructors and assignment operators
	CPKLinAlg_Eigen( const CPKLinAlg_Eigen & ) = delete;
	CPKLinAlg_Eigen( CPKLinAlg_Eigen && ) = delete;
	CPKLinAlg_Eigen & operator = ( const CPKLinAlg_Eigen & ) = delete;
	CPKLinAlg_Eigen & operator = ( CPKLinAlg_Eigen && ) = delete;


	CPKLAMatrixD_Eigen MatMatMul( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	CPKLAMatrixD_Eigen MatMatMul_NT( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	CPKLAMatrixD_Eigen MatMatMul_TN( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	// m1 * m2( row .. row + m1.cols() - 1, : )
	CPKLAMatrixD_Eigen MatMatMul_Rows( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, int row );

	// m1 * m2( row .. row + n_rows - 1, : )^T
	CPKLAMatrixD_Eigen MatMatMul_NT_Rows( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, int row, int n_rows );

	// m1^T * m2( row .. row + m1.rows() - 1, : )
	CPKLAMatrixD_Eigen MatMatMul_TN_Rows( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, int row );

	CPKLAVectorD_Eigen MatMatMul_NT_Diag( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	CPKLAVectorD_Eigen MatMatMul_TN_Diag( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	CPKLAMatrixD_Eigen MatMatMatMul( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, const CPKLAMatrixD_Eigen & m3 );

	CPKLAMatrixD_Eigen MatMatMatMul_TNN( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, const CPKLAMatrixD_Eigen & m3 );

	CPKLAMatrixD_Eigen MatMatMatMul_NNT( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, const CPKLAMatrixD_Eigen & m3 );

	CPKLAMatrixD_Eigen MatMatMatMatMatMul_TNNNN( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2, const CPKLAMatrixD_Eigen & m3, const CPKLAMatrixD_Eigen & m4, const CPKLAMatrixD_Eigen & m5 );

	CPKLAMatrixD_Eigen MatDiagMatMul_NNT( const CPKLAMatrixD_Eigen & m1, const CPKLAVectorD_Eigen & v2, const CPKLAMatrixD_Eigen & m3 );

	CPKLAMatrixD_Eigen MatDiagMatMul_NNT( const CPKLAMatrixD_Eigen & m13, const CPKLAVectorD_Eigen & v2 );

	// C += alpha * m1 * diag( v2 ) * m3^T, and the symmetric C += alpha * m13 * diag( v2 ) * m13^T
	void MatDiagMatMul_NNT_Add( CPKLAMatrixD_Eigen & C, double alpha, const CPKLAMatrixD_Eigen & m1, const CPKLAVectorD_Eigen & v2, const CPKLAMatrixD_Eigen & m3 );

	void MatDiagMatMul_NNT_Add( CPKLAMatrixD_Eigen & C, double alpha, const CPKLAMatrixD_Eigen & m13, const CPKLAVectorD_Eigen & v2 );

	CPKLAMatrixD_Eigen MatAdd( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	CPKLAMatrixD_Eigen MatAddDiagonalMat( const CPKLAMatrixD_Eigen & m1, const CPKLAVectorD_Eigen & v2 );

	CPKLAMatrixD_Eigen MatDiff( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	CPKLAVectorD_Eigen MatVecMul( const CPKLAMatrixD_Eigen & m, const CPKLAVectorD_Eigen & v );

	CPKLAVectorD_Eigen MatVecMul_T( const CPKLAMatrixD_Eigen & m, const CPKLAVectorD_Eigen & v );

	double DotP( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2 );

	CPKLAVectorD_Eigen VecDiff( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2 );

	CPKLAVectorD_Eigen VecAdd( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2 );

	CPKLAVectorD_Eigen VecAdd( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2, const CPKLAVectorD_Eigen & v3 );

	CPKLAVectorD_Eigen VecAdd( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2, const CPKLAVectorD_Eigen & v3, const CPKLAVectorD_Eigen & v4 );

	CPKLAVectorD_Eigen VecVecCWMul( const CPKLAVectorD_Eigen & v1, const CPKLAVectorD_Eigen & v2 );

	CPKLAVectorD_Eigen VecScale( double f, const CPKLAVectorD_Eigen & m );

	CPKLAMatrixD_Eigen MatScale( double f, const CPKLAMatrixD_Eigen & m );

	double MatMaxAbsCWDiff( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	double MatMaxRelCWDiff( const CPKLAMatrixD_Eigen & m1, const CPKLAMatrixD_Eigen & m2 );

	int GetMaxThreads();

	void SetMaxThreads( int n );

	CPKLAVectorD_Eigen VecKeepVals( const CPKLAVectorD_Eigen & v, std::vector<int> & i );

	CPKLAMatrixD_Eigen MatKeepRows( const CPKLAMatrixD_Eigen & m, std::vector<int> & i );

	template <typename basetype>
	CPKLAMatrixCustom_Eigen<basetype> MatKeepRows( const CPKLAMatrixCustom_Eigen<basetype> & m, std::vector<int> & i );

	CPKLAMatrixD_Eigen MatKeepCols( const CPKLAMatrixD_Eigen & m, std::vector<int> & j );

	CPKLAMatrixD_Eigen MatKeepRowsCols( const CPKLAMatrixD_Eigen & m, std::vector<int> & i, std::vector<int> & j );

	// m with new rows and columns after the old ones of each group, left unset
	CPKLAMatrixD_Eigen MatInsertRowsCols( const CPKLAMatrixD_Eigen & m, const std::vector<int> & n_old_r, const std::vector<int> & n_new_r,
			const std::vector<int> & n_old_c, const std::vector<int> & n_new_c );

	// dst( dst_row + r, : ) = scale * src( src_row + r, : ) - sub( r, : ), on all threads; an empty sub for a scaled copy
	void AssignRows_ScaleDiff( CPKLAMatrixD_Eigen & dst, int dst_row, const CPKLAMatrixD_Eigen & src, int src_row, int n_rows,
			double scale, const CPKLAMatrixD_Eigen & sub );

	// C( dst_r.., dst_c.. ) += sum of scale[ z ] * X[ z ], on all threads; with lower, only the lower triangle of the block
	void AddBlocks_Scale( CPKLAMatrixD_Eigen & C, int dst_r, int dst_c, const std::vector<const CPKLAMatrixD_Eigen*> & X,
			const std::vector<double> & scale, bool lower );

	// m^T on all threads
	CPKLAMatrixD_Eigen MatTranspose( const CPKLAMatrixD_Eigen & m );

	void QR_Stuff( const CPKLAMatrixD_Eigen & A, const CPKLAVectorD_Eigen & b, CPKLAVectorD_Eigen & Q_b, const CPKLAMatrixD_Eigen & Kuu_eye,
			CPKLAMatrixD_Eigen & R_inv, bool silent );

	bool Cholesky_M_Stuff( const CPKLAMatrixD_Eigen & M, const CPKLAVectorD_Eigen & b, CPKLAVectorD_Eigen & Q_b, const CPKLAMatrixD_Eigen & Kuu_eye,
			CPKLAMatrixD_Eigen & R_inv, bool silent );

	void Cholesky_C_Stuff( const CPKLAMatrixD_Eigen & C, const CPKLAVectorD_Eigen & c, CPKLAVectorD_Eigen & Q_b, const CPKLAMatrixD_Eigen & L_inv,
			CPKLAMatrixD_Eigen & R_inv, bool silent );

	void Form_A_Matrix( CPKLAMatrixD_Eigen & A, const CPKLAMatrixD_Eigen & Kuu, const CPKLAMatrixD_Eigen & Kuf, const CPKLAVectorD_Eigen & noise_vector_sqrt,
			const CPKLAMatrixD_Eigen & L );

	void Form_A_Matrix_SplitKuf( CPKLAMatrixD_Eigen & A, const CPKLAMatrixD_Eigen & Kuu, const std::vector<CPKLAMatrixD_Eigen> & Kuf_kernels,
			const CPKLAVectorD_Eigen & noise_vector_sqrt, const CPKLAMatrixD_Eigen & L );

	void Form_M_Matrix( CPKLAMatrixD_Eigen & M, const CPKLAMatrixD_Eigen & Kuu, const CPKLAMatrixD_Eigen & Kuf, const CPKLAVectorD_Eigen & noise_vector,
			const CPKLAMatrixD_Eigen & L );

	void Form_M_Matrix_SplitKuf( CPKLAMatrixD_Eigen & M, const CPKLAMatrixD_Eigen & Kuu, const std::vector<CPKLAMatrixD_Eigen> & Kuf_kernels,
			const CPKLAVectorD_Eigen & noise_vector, const CPKLAMatrixD_Eigen & L );

	void Form_C_Matrix( CPKLAMatrixD_Eigen & C, CPKLAVectorD_Eigen & c, const CPKLAMatrixD_Eigen & Kuf, const CPKLAVectorD_Eigen & noise_vector,
			const CPKLAVectorD_Eigen & y, const CPKLAMatrixD_Eigen & L, const std::vector<int> & L_blocks );

	void Form_C_Matrix_SplitKuf( CPKLAMatrixD_Eigen & C, CPKLAVectorD_Eigen & c, const std::vector<CPKLAMatrixD_Eigen> & Kuf_kernels,
			const CPKLAVectorD_Eigen & noise_vector, const CPKLAVectorD_Eigen & y, const CPKLAMatrixD_Eigen & L, const std::vector<int> & L_blocks );

	// L holds the SPD matrix on entry and its lower Cholesky factor on return
	void Cholesky_Solve( CPKLAMatrixD_Eigen & L, const CPKLAMatrixD_Eigen & in, CPKLAMatrixD_Eigen & out );

	// Rows row .. row + L.rows() - 1 of X are overwritten by L^-1 times them (L lower triangular)
	void SolveLowerTriangularInPlace( const CPKLAMatrixD_Eigen & L, CPKLAMatrixD_Eigen & X, int row );

	// Kept rows keep (ascending, local) of the lower triangular L from row on, L_KS = L( row + keep, row.. ): with the removed rows
	// moved to the end, L_KS^T is triangular plus k rows, so each reflector touches one kept row and the removed rows before it.
	// R_T = R^T with a positive diagonal; V the removed-row parts of the reflectors, T the triangular factors of their blocks side by side
	void QR_RemoveRows( const CPKLAMatrixD_Eigen & L, int row, const std::vector<int> & keep, CPKLAMatrixD_Eigen & R_T,
			CPKLAMatrixD_Eigen & V, CPKLAMatrixD_Eigen & T );

	// Q^T of QR_RemoveRows() on the keep.size() + V.GetRows() rows of X from row on, in place, on all threads: the new rows
	// end up in the first keep.size() of them, the others are left for the caller to drop
	void QR_RemoveRows_Apply( const CPKLAMatrixD_Eigen & V, const CPKLAMatrixD_Eigen & T, const std::vector<int> & keep,
			CPKLAMatrixD_Eigen & X, int row );

	void QR_RemoveRows_Apply( const CPKLAMatrixD_Eigen & V, const CPKLAMatrixD_Eigen & T, const std::vector<int> & keep,
			CPKLAVectorD_Eigen & x, int row );

	void StableSortVector( CPKLAVectorD_Eigen & vec, bool reverse );

	void SelfAdjointEigenSolver( const CPKLAMatrixD_Eigen &, CPKLAMatrixD_Eigen &, CPKLAVectorD_Eigen & );

	CPKLAVectorD_Eigen DiagRegInverse( const CPKLAMatrixD_Eigen & M, double shift );

	double MatMaxAbsRowSum( const CPKLAMatrixD_Eigen & M );

	std::vector<int> DiagRegInvSeqDiscard( const CPKLAMatrixD_Eigen & M, double shift,
			const std::vector<int> & env_type, const std::vector<int> & caps, double tie_rel_tol );

	template <typename basetype>
	CPKLAMatrixD_Eigen MatMatMul_NT_Custom( const CPKLAMatrixCustom_Eigen<basetype> & A,
											const CPKLAMatrixCustom_Eigen<basetype> & B,
											const skinny_gemm::GemmConfig& cfg= {} );


	template <typename basetype>
	CPKLAMatrixD_Eigen MatMatMul_NT_Custom( const CPKLAMatrixD_Eigen & A,
											const CPKLAMatrixCustom_Eigen<basetype> & B,
											const skinny_gemm::GemmConfig& cfg= {});


	template <typename basetype>
	CPKLAMatrixD_Eigen MatMatMul_NT_Custom( const CPKLAMatrixCustom_Eigen<basetype> & A,
											const CPKLAMatrixD_Eigen & B,
											const skinny_gemm::GemmConfig& cfg= {});


	template <typename basetype>
	CPKLAMatrixD_Eigen MatMatMul_Custom( const CPKLAMatrixD_Eigen & A,
											const CPKLAMatrixCustom_Eigen<basetype> & B);


	template <typename basetype>
	CPKLAMatrixD_Eigen MatMatMul_Custom( const CPKLAMatrixCustom_Eigen<basetype> & A,
											const CPKLAMatrixD_Eigen & B);


	template <typename basetype>
	CPKLAMatrixD_Eigen MatMatMul_Custom( const CPKLAMatrixCustom_Eigen<basetype> & A,
											const CPKLAMatrixCustom_Eigen<basetype> & B);

private:

	// The column-major rows x rows_x cols block x of both QR_RemoveRows_Apply()
	void QR_RemoveRows_Apply_Raw( const CPKLAMatrixD_Eigen & V, const CPKLAMatrixD_Eigen & T, const std::vector<int> & keep,
			double *x, long rows_x, long cols, int row );

	CPKInstance & m_IN;
};

















#define LA_MatMatMul                    m_LA.MatMatMul
#define LA_MatMatMul_NT                 m_LA.MatMatMul_NT
#define LA_MatMatMul_TN                 m_LA.MatMatMul_TN
#define LA_MatMatMul_Rows               m_LA.MatMatMul_Rows
#define LA_MatMatMul_NT_Rows            m_LA.MatMatMul_NT_Rows
#define LA_MatMatMul_TN_Rows            m_LA.MatMatMul_TN_Rows
#define LA_MatMatMul_NT_Diag            m_LA.MatMatMul_NT_Diag
#define LA_MatMatMul_TN_Diag            m_LA.MatMatMul_TN_Diag
#define LA_MatMatMatMul                 m_LA.MatMatMatMul
#define LA_MatMatMatMul_TNN             m_LA.MatMatMatMul_TNN
#define LA_MatMatMatMul_NNT             m_LA.MatMatMatMul_NNT
#define LA_MatMatMatMatMatMul_TNNNN     m_LA.MatMatMatMatMatMul_TNNNN
#define LA_MatDiagMatMul_NNT            m_LA.MatDiagMatMul_NNT
#define LA_MatDiagMatMul_NNT_Add        m_LA.MatDiagMatMul_NNT_Add
#define LA_MatAdd                       m_LA.MatAdd
#define LA_MatAddDiagonalMat            m_LA.MatAddDiagonalMat
#define LA_MatDiff                      m_LA.MatDiff
#define LA_MatVecMul                    m_LA.MatVecMul
#define LA_MatVecMul_T                  m_LA.MatVecMul_T
#define LA_DotP                         m_LA.DotP
#define LA_VecDiff                      m_LA.VecDiff
#define LA_VecAdd                       m_LA.VecAdd
#define LA_VecVecCWMul                  m_LA.VecVecCWMul
#define LA_VecScale                     m_LA.VecScale
#define LA_MatScale                     m_LA.MatScale
#define LA_VecKeepVals                  m_LA.VecKeepVals
#define LA_MatKeepRows                  m_LA.MatKeepRows
#define LA_MatKeepCols                  m_LA.MatKeepCols
#define LA_MatKeepRowsCols              m_LA.MatKeepRowsCols
#define LA_MatInsertRowsCols            m_LA.MatInsertRowsCols
#define LA_AssignRows_ScaleDiff         m_LA.AssignRows_ScaleDiff
#define LA_AddBlocks_Scale              m_LA.AddBlocks_Scale
#define LA_MatTranspose                 m_LA.MatTranspose
#define LA_QR_Stuff                     m_LA.QR_Stuff
#define LA_Cholesky_M_Stuff             m_LA.Cholesky_M_Stuff
#define LA_Cholesky_C_Stuff             m_LA.Cholesky_C_Stuff
#define LA_Form_A_Matrix                m_LA.Form_A_Matrix
#define LA_Form_A_Matrix_SplitKuf       m_LA.Form_A_Matrix_SplitKuf
#define LA_Form_M_Matrix                m_LA.Form_M_Matrix
#define LA_Form_M_Matrix_SplitKuf       m_LA.Form_M_Matrix_SplitKuf
#define LA_Form_C_Matrix                m_LA.Form_C_Matrix
#define LA_Form_C_Matrix_SplitKuf       m_LA.Form_C_Matrix_SplitKuf
#define LA_Cholesky_Solve               m_LA.Cholesky_Solve
#define LA_SolveLowerTriangularInPlace  m_LA.SolveLowerTriangularInPlace
#define LA_QR_RemoveRows                m_LA.QR_RemoveRows
#define LA_QR_RemoveRows_Apply          m_LA.QR_RemoveRows_Apply
#define LA_StableSortVector             m_LA.StableSortVector
#define LA_SelfAdjointEigenSolver       m_LA.SelfAdjointEigenSolver
#define LA_DiagRegInverse               m_LA.DiagRegInverse
#define LA_MatMaxAbsRowSum              m_LA.MatMaxAbsRowSum
#define LA_DiagRegInvSeqDiscard         m_LA.DiagRegInvSeqDiscard
#define LA_MatMaxAbsCWDiff              m_LA.MatMaxAbsCWDiff
#define LA_MatMaxRelCWDiff              m_LA.MatMaxRelCWDiff
#define LA_MatMatMul_Custom             m_LA.MatMatMul_Custom
#define LA_MatMatMul_NT_Custom          m_LA.MatMatMul_NT_Custom





#endif



