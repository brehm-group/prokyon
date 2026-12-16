/*######################################################################
######               _____   _       ___    _____   _____         ######
######              |  ___| | |     / _ \  | ___ \ |  ___|        ######
######       __  __ | |_    | |    / /_\ \ | |_/ / | |__          ######
######       \ \/ / |  _|   | |    |  _  | |    /  |  __|         ######
######        >  <  | |     | |__  | | | | | |\ \  | |___         ######
######       /_/\_\ \_|     \____| \_| |_/ \_| \_| \____/         ######
######                                                            ######
######         Machine Learning for Atomistic Simulation          ######
######         using Sparse Gaussian Process Regression           ######
######                                                            ######
######    (c) Hossam Elgabarty, Omid Shayestehpour,               ######
######        Robert Schade, Martin Brehm                         ######
######        2024 - 2026                                         ######
######        Paderborn University, Germany                       ######
######                                                            ######
######    https://prokyon-lib.org/xflare                          ######
######                                                            ######
######    Free software under MIT license                         ######
######                                                            ######
######    This code is based on the original FLARE library        ######
######    from J. Vandermause and B. Kozinsky, see                ######
######                                                            ######
######      https://mir-group.github.io/flare/                    ######
######      Nat. Commun. 2022, 13(1), 5183.                       ######
######                                                            ######
######################################################################*/


//>>>HEADER


// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_XFLARE
#define PK_COMPILATION_LANG_CPP
#include "../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE



#ifdef PK_FASTPRED_STANDALONE



#include "fastpred_standalone.h"



#ifndef _MSC_VER
	#define CXF_FASTPOT_USE_CBLAS
#endif




// =============================================================================
// cxf_fast_potential.cpp — Part 1 of 4:
//   Compile Switches, Macros, Aligned Buffers, GEMM Backends (CBLAS/BF16/Eigen),
//   Assimilated Cutoffs, Radial Bases, and Cubic Hermite Radial Spline Table
// =============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
	#include <sys/mman.h>
#endif

// Auto-enable OpenMP when compiled with -fopenmp (or explicit PK_USE_OMP / CXF_FASTPOT_USE_OMP)
#if defined(_OPENMP) && !defined(CXF_FASTPOT_NO_OMP)
	#ifndef CXF_FASTPOT_USE_OMP
		#define CXF_FASTPOT_USE_OMP
	#endif
	#include <omp.h>
#endif




// Detailed micro-benchmarking printouts (phase timings, TF/s, thread min/max)
#define CXF_FASTPOT_PROFILE




// Default GEMM backend selection if neither CBLAS nor Eigen was explicitly chosen
#if !defined(CXF_FASTPOT_USE_CBLAS) && !defined(CXF_FASTPOT_USE_EIGEN)
	#if defined(PK_USE_BLAS)
		#define CXF_FASTPOT_USE_CBLAS
	#else
		#define CXF_FASTPOT_USE_EIGEN
	#endif
#endif

#ifdef CXF_FASTPOT_USE_CBLAS
	#ifdef CXF_FASTPOT_CBLAS_HEADER
		#include CXF_FASTPOT_CBLAS_HEADER
	#else
		#include <cblas.h>
	#endif
#endif

// Eigen is needed either as the fallback GEMM backend or inside build_from_sparse_gp()
// for thin Householder QR and symmetric eigendecomposition.
#if defined(CXF_FASTPOT_USE_EIGEN) || defined(CXF_FASTPOT_WITH_FLARE)
	#define CXF_FASTPOT_HAVE_EIGEN
#endif

#ifdef CXF_FASTPOT_WITH_FLARE
	#include "../core/pk_instance.h"
	#include "../core/pk_tools.h"
	#include "../core/pk_linalg.h"
	#include "sparse_gp.h"
	#include "structure.h"
	#include "kernels/kernel.h"
	#include "kernels/normalized_dot_product.h"
	#include "descriptors/descriptor.h"
	#include "descriptors/b1.h"
	#include "descriptors/b2.h"
	#include "descriptors/b3.h"
#endif

#ifdef CXF_FASTPOT_HAVE_EIGEN
	#if defined(PK_USE_BLAS) && defined(CXF_FASTPOT_WITH_FLARE)
		#ifndef EIGEN_USE_BLAS
			#define EIGEN_USE_BLAS
		#endif
		#ifndef EIGEN_USE_LAPACKE
			#define EIGEN_USE_LAPACKE
		#endif
	#endif
	#ifndef EIGEN_MPL2_ONLY
		#define EIGEN_MPL2_ONLY
	#endif
	#ifdef CXF_FASTPOT_WITH_FLARE
		#include "../../contrib/Eigen/Dense"
		// NumTraits specializations matching sparse_gp_fast.cpp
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
					RequireInitialization = 0,
					ReadCost              = 1,
					AddCost               = 1,
					MulCost               = 1
				};
			};
			template <typename FloatT>
			struct NumTraits<CPKCustomComplex<FloatT>>
				: GenericNumTraits<CPKCustomComplex<FloatT>> {
				typedef FloatT                   Real;
				typedef CPKCustomComplex<FloatT> NonInteger;
				typedef CPKCustomComplex<FloatT> Nested;
				enum {
					IsComplex             = 1,
					IsInteger             = 0,
					IsSigned              = 1,
					RequireInitialization = 0,
					ReadCost              = 2,
					AddCost               = 2,
					MulCost               = 2
				};
			};
		} // namespace Eigen
	#else
		#include <Eigen/Dense>
	#endif
#endif


// Auto-enable LAPACKE for 64-core OpenBLAS QR & divide-and-conquer eigensolve during build
#if defined(CXF_FASTPOT_USE_CBLAS) && defined(PK_USE_BLAS) && !defined(CXF_FASTPOT_NO_LAPACKE)
	#ifndef CXF_FASTPOT_USE_LAPACKE
		#define CXF_FASTPOT_USE_LAPACKE
	#endif
#endif

#if defined(CXF_FASTPOT_USE_LAPACKE) && !defined(EIGEN_USE_LAPACKE)
	#ifdef CXF_FASTPOT_LAPACKE_HEADER
		#include CXF_FASTPOT_LAPACKE_HEADER
	#else
		#include <lapacke.h>
	#endif
#endif


// -----------------------------------------------------------------------------
// OpenMP & Logging Macros (unified for FLARE CPKInstance vs. standalone mode)
// -----------------------------------------------------------------------------
#ifdef CXF_FASTPOT_USE_OMP
	#define FP_DO_PRAGMA( x ) _Pragma( #x )
	#define FP_OMP( clause )  FP_DO_PRAGMA( omp clause )
	#define FP_OMP_PRIMARY    FP_DO_PRAGMA( omp single )
#else
	#define FP_OMP( clause )
	#define FP_OMP_PRIMARY
#endif

#ifdef CXF_FASTPOT_WITH_FLARE
	#define FP_PRINTF( inst, ... ) (inst).pkiprintf( __VA_ARGS__ )
	#define FP_ERR( inst, ... )    (inst).pkiprintf_err( __VA_ARGS__ )
	#define FP_ABORT()             PKABORT
	#define FP_INST_PARAM          CPKInstance & inst,
	#define FP_INST_ARG            inst,
	#define FP_INST_MEMBER_ARG     m_IN,
#else
	#define FP_PRINTF( inst, ... ) do { (void)(inst); std::printf( __VA_ARGS__ ); } while (0)
	#define FP_ERR( inst, ... )    do { (void)(inst); std::fprintf( stderr, __VA_ARGS__ ); } while (0)
	#define FP_ABORT()             std::abort()
	#define FP_INST_PARAM          int inst,
	#define FP_INST_ARG            inst,
	#define FP_INST_MEMBER_ARG     0,
#endif


namespace {

constexpr double kFastPotPi  = 3.141592653589793238462643383279502884;
constexpr double kEmptyNorm  = 1.0e-8;
constexpr int    kMaxRadN    = 64;


static inline double fp_wtime() noexcept {
#ifdef CXF_FASTPOT_USE_OMP
	return omp_get_wtime();
#else
	//using clock_t = std::chrono::steady_clock;
	const auto now = std::chrono::steady_clock::now().time_since_epoch();
	return std::chrono::duration<double>( now ).count();
#endif
}


static inline int fp_max_threads() noexcept {
#ifdef CXF_FASTPOT_USE_OMP
	return omp_get_max_threads();
#else
	return 1;
#endif
}


static inline int fp_thread_id() noexcept {
#ifdef CXF_FASTPOT_USE_OMP
	return omp_get_thread_num();
#else
	return 0;
#endif
}


static inline bool fp_str_ieq( const char * a, const char * b ) {
	while (*a && *b) {
		char ca = *a++;
		char cb = *b++;
		if ((ca >= 'A') && (ca <= 'Z')) ca = (char)(ca - 'A' + 'a');
		if ((cb >= 'A') && (cb <= 'Z')) cb = (char)(cb - 'A' + 'a');
		if (ca != cb)
			return false;
	}
	return (*a == '\0') && (*b == '\0');
}


// -----------------------------------------------------------------------------
// 1. 64-byte aligned, hugepage-backed scratch buffer & cache-line spinlock
// -----------------------------------------------------------------------------
template <typename T>
struct AlignedBuffer {

	AlignedBuffer() : m_ptr( nullptr ), m_cap( 0 ) {}

	~AlignedBuffer() {
		release();
	}

	AlignedBuffer( const AlignedBuffer & ) = delete;
	AlignedBuffer & operator = ( const AlignedBuffer & ) = delete;

	AlignedBuffer( AlignedBuffer && other ) noexcept
			: m_ptr( other.m_ptr ), m_cap( other.m_cap ) {
		other.m_ptr = nullptr;
		other.m_cap = 0;
	}

	AlignedBuffer & operator = ( AlignedBuffer && other ) noexcept {
		if (this != &other) {
			release();
			m_ptr = other.m_ptr;
			m_cap = other.m_cap;
			other.m_ptr = nullptr;
			other.m_cap = 0;
		}
		return *this;
	}

	void release() {
		if (m_ptr) {
			::operator delete( m_ptr, std::align_val_t{ 64 } );
			m_ptr = nullptr;
			m_cap = 0;
		}
	}

	T * ensure( size_t needed ) {
		if (needed > m_cap) {
			release();
			m_cap = needed + needed / 4;
			if (m_cap == 0)
				m_cap = 1;
			const size_t bytes = m_cap * sizeof(T);
			m_ptr = (T *)::operator new( bytes, std::align_val_t{ 64 } );
			#ifdef __linux__
				if (bytes >= 2 * 1024 * 1024)
					madvise( m_ptr, bytes, MADV_HUGEPAGE );
			#endif
		}
		return m_ptr;
	}

	T *    m_ptr;
	size_t m_cap;
};


struct alignas(64) PaddedSpinLock {
	std::atomic<uint8_t> locked{ 0 };

	void lock() noexcept {
		while (locked.exchange( 1, std::memory_order_acquire ) != 0) {
			while (locked.load( std::memory_order_relaxed ) != 0) {
			}
		}
	}

	void unlock() noexcept {
		locked.store( 0, std::memory_order_release );
	}
};


// -----------------------------------------------------------------------------
// 2. Column-major GEMM backend abstraction (CBLAS / optional BF16 / Eigen)
// -----------------------------------------------------------------------------
static inline void fp_gemm_d(
		const bool transA, const bool transB,
		const int M, const int N, const int K,
		const double alpha,
		const double * A, const int lda,
		const double * B, const int ldb,
		const double beta,
		double * C, const int ldc
	) {

	if ((M <= 0) || (N <= 0) || (K <= 0))
		return;

#ifdef CXF_FASTPOT_USE_CBLAS
	cblas_dgemm(
		CblasColMajor,
		transA ? CblasTrans : CblasNoTrans,
		transB ? CblasTrans : CblasNoTrans,
		M, N, K,
		alpha, A, lda, B, ldb, beta, C, ldc
	);
#elif defined(CXF_FASTPOT_USE_EIGEN)
	Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> Cm( C, M, N, Eigen::OuterStride<>( ldc ) );
	const int a_rows = transA ? K : M;
	const int a_cols = transA ? M : K;
	const int b_rows = transB ? N : K;
	const int b_cols = transB ? K : N;
	Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Am( A, a_rows, a_cols, Eigen::OuterStride<>( lda ) );
	Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Bm( B, b_rows, b_cols, Eigen::OuterStride<>( ldb ) );

	if (beta == 0.0) {
		if (!transA && !transB)      Cm.noalias() = alpha * (Am * Bm);
		else if (transA && !transB)  Cm.noalias() = alpha * (Am.transpose() * Bm);
		else if (!transA && transB)  Cm.noalias() = alpha * (Am * Bm.transpose());
		else                         Cm.noalias() = alpha * (Am.transpose() * Bm.transpose());
	} else {
		if (beta != 1.0)
			Cm *= beta;
		if (!transA && !transB)      Cm.noalias() += alpha * (Am * Bm);
		else if (transA && !transB)  Cm.noalias() += alpha * (Am.transpose() * Bm);
		else if (!transA && transB)  Cm.noalias() += alpha * (Am * Bm.transpose());
		else                         Cm.noalias() += alpha * (Am.transpose() * Bm.transpose());
	}
#else
	#error "Define CXF_FASTPOT_USE_CBLAS or CXF_FASTPOT_USE_EIGEN"
#endif
}


static inline void fp_gemm_s(
		const bool transA, const bool transB,
		const int M, const int N, const int K,
		const float alpha,
		const float * A, const int lda,
		const float * B, const int ldb,
		const float beta,
		float * C, const int ldc
	) {

	if ((M <= 0) || (N <= 0) || (K <= 0))
		return;

#ifdef CXF_FASTPOT_USE_CBLAS
	cblas_sgemm(
		CblasColMajor,
		transA ? CblasTrans : CblasNoTrans,
		transB ? CblasTrans : CblasNoTrans,
		M, N, K,
		alpha, A, lda, B, ldb, beta, C, ldc
	);
#elif defined(CXF_FASTPOT_USE_EIGEN)
	Eigen::Map<Eigen::MatrixXf, 0, Eigen::OuterStride<>> Cm( C, M, N, Eigen::OuterStride<>( ldc ) );
	const int a_rows = transA ? K : M;
	const int a_cols = transA ? M : K;
	const int b_rows = transB ? N : K;
	const int b_cols = transB ? K : N;
	Eigen::Map<const Eigen::MatrixXf, 0, Eigen::OuterStride<>> Am( A, a_rows, a_cols, Eigen::OuterStride<>( lda ) );
	Eigen::Map<const Eigen::MatrixXf, 0, Eigen::OuterStride<>> Bm( B, b_rows, b_cols, Eigen::OuterStride<>( ldb ) );

	if (beta == 0.0f) {
		if (!transA && !transB)      Cm.noalias() = alpha * (Am * Bm);
		else if (transA && !transB)  Cm.noalias() = alpha * (Am.transpose() * Bm);
		else if (!transA && transB)  Cm.noalias() = alpha * (Am * Bm.transpose());
		else                         Cm.noalias() = alpha * (Am.transpose() * Bm.transpose());
	} else {
		if (beta != 1.0f)
			Cm *= beta;
		if (!transA && !transB)      Cm.noalias() += alpha * (Am * Bm);
		else if (transA && !transB)  Cm.noalias() += alpha * (Am.transpose() * Bm);
		else if (!transA && transB)  Cm.noalias() += alpha * (Am * Bm.transpose());
		else                         Cm.noalias() += alpha * (Am.transpose() * Bm.transpose());
	}
#endif
}


// IEEE-754 float -> bfloat16 (round-to-nearest-even) & optional cblas_sbgemm
static inline uint16_t fp32_to_bf16( float x ) noexcept {
	uint32_t u = 0;
	std::memcpy( &u, &x, sizeof(u) );
	if ((u & 0x7F800000u) == 0x7F800000u) {
		// Preserve Inf / NaN
		return (uint16_t)((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
	}
	const uint32_t lsb = (u >> 16) & 1u;
	u += 0x7FFFu + lsb;
	return (uint16_t)(u >> 16);
}


#if defined(CXF_FASTPOT_USE_CBLAS) && defined(CXF_FASTPOT_USE_BF16)
static inline void fp_gemm_bf16(
		const bool transA, const bool transB,
		const int M, const int N, const int K,
		const float alpha,
		const uint16_t * A, const int lda,
		const uint16_t * B, const int ldb,
		const float beta,
		float * C, const int ldc
	) {

	if ((M <= 0) || (N <= 0) || (K <= 0))
		return;

	cblas_sbgemm(
		CblasColMajor,
		transA ? CblasTrans : CblasNoTrans,
		transB ? CblasTrans : CblasNoTrans,
		M, N, K,
		alpha,
		(const bfloat16 *)A, lda,
		(const bfloat16 *)B, ldb,
		beta, C, ldc
	);
}
#endif


// -----------------------------------------------------------------------------
// 3. Assimilated Zero-Allocation Cutoff & Radial Basis Evaluators
//    (Matches cutoffs.cpp and radial.cpp identically)
// -----------------------------------------------------------------------------
enum class CutoffKind : uint8_t {
	Unknown         = 0,
	Quadratic       = 1,
	Hard            = 2,
	Cosine          = 3,
	Polynomial      = 4,
	Power           = 5,
	RationalHermite = 6
};


enum class RadialKind : uint8_t {
	Unknown                 = 0,
	Chebyshev               = 1,
	WeightedChebyshev       = 2,
	EquispacedGaussians     = 3,
	WeightedPositiveCheby   = 4,
	PositiveChebyshev       = 5,
	Bessel                  = 6,
	FourierQuarter          = 7,
	FourierHalf             = 8,
	Fourier                 = 9,
	ChebyshevAgnesi         = 10
};


static inline CutoffKind parse_cutoff_kind( const std::string & name ) {
	if (fp_str_ieq( name.c_str(), "quadratic" ))        return CutoffKind::Quadratic;
	if (fp_str_ieq( name.c_str(), "hard" ))             return CutoffKind::Hard;
	if (fp_str_ieq( name.c_str(), "cosine" ))           return CutoffKind::Cosine;
	if (fp_str_ieq( name.c_str(), "polynomial" ))       return CutoffKind::Polynomial;
	if (fp_str_ieq( name.c_str(), "power" ))            return CutoffKind::Power;
	if (fp_str_ieq( name.c_str(), "rational_hermite" )) return CutoffKind::RationalHermite;
	return CutoffKind::Unknown;
}


static inline RadialKind parse_radial_kind( const std::string & name, const bool agnesi_enabled ) {
	if (agnesi_enabled)
		return RadialKind::ChebyshevAgnesi;
	if (fp_str_ieq( name.c_str(), "chebyshev" ))                   return RadialKind::Chebyshev;
	if (fp_str_ieq( name.c_str(), "weighted_chebyshev" ))          return RadialKind::WeightedChebyshev;
	if (fp_str_ieq( name.c_str(), "equispaced_gaussians" ))        return RadialKind::EquispacedGaussians;
	if (fp_str_ieq( name.c_str(), "weighted_positive_chebyshev" )) return RadialKind::WeightedPositiveCheby;
	if (fp_str_ieq( name.c_str(), "positive_chebyshev" ))          return RadialKind::PositiveChebyshev;
	if (fp_str_ieq( name.c_str(), "bessel" ))                      return RadialKind::Bessel;
	if (fp_str_ieq( name.c_str(), "fourier_quarter" ))             return RadialKind::FourierQuarter;
	if (fp_str_ieq( name.c_str(), "fourier_half" ))                return RadialKind::FourierHalf;
	if (fp_str_ieq( name.c_str(), "fourier" ))                     return RadialKind::Fourier;
	if (fp_str_ieq( name.c_str(), "chebyshev_agnesi" ))            return RadialKind::ChebyshevAgnesi;
	return RadialKind::Unknown;
}


struct RadialPairParams {
	RadialKind radial_kind = RadialKind::Chebyshev;
	CutoffKind cutoff_kind = CutoffKind::Quadratic;
	double     rcut        = 0.0;
	int        N           = 0;

	// General radial & cutoff hyperparameters (fixed-size, zero heap allocation)
	double rad_hyps[ 6 ] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
	int    n_rad_hyps    = 0;
	double cut_hyps[ 2 ] = { 0.0, 0.0 };
	int    n_cut_hyps    = 0;

	bool operator == ( const RadialPairParams & o ) const {
		if ((radial_kind != o.radial_kind) || (cutoff_kind != o.cutoff_kind) ||
			(rcut != o.rcut) || (N != o.N) ||
			(n_rad_hyps != o.n_rad_hyps) || (n_cut_hyps != o.n_cut_hyps))
			return false;
		for (int i = 0; i < n_rad_hyps; i++)
			if (rad_hyps[ i ] != o.rad_hyps[ i ]) return false;
		for (int i = 0; i < n_cut_hyps; i++)
			if (cut_hyps[ i ] != o.cut_hyps[ i ]) return false;
		return true;
	}
};


static inline void eval_cutoff_analytic(
		const CutoffKind kind, const double r, const double rcut,
		const double * ch, double & f, double & df
	) noexcept {

	if (r > rcut) {
		f = 0.0;
		df = 0.0;
		return;
	}

	switch (kind) {
		case CutoffKind::Quadratic: {
			const double rd = r - rcut;
			f  = rd * rd;
			df = 2.0 * rd;
			break;
		}
		case CutoffKind::Hard: {
			f  = 1.0;
			df = 0.0;
			break;
		}
		case CutoffKind::Cosine: {
			const double arg = kFastPotPi * r / rcut;
			f  = 0.5 * (std::cos( arg ) + 1.0);
			df = -kFastPotPi * std::sin( arg ) / (2.0 * rcut);
			break;
		}
		case CutoffKind::Polynomial: {
			const int p = (int)ch[ 0 ];
			const double d = r / rcut;
			double d_pm1 = 1.0;
			double base  = d;
			int exp      = p - 1;
			while (exp > 0) {
				if (exp & 1) d_pm1 *= base;
				base *= base;
				exp >>= 1;
			}
			const double d_p = d_pm1 * d;
			const double c1  = 0.5 * (double)((p + 1) * (p + 2));
			const double c2  = (double)(p * (p + 2));
			const double c3  = 0.5 * (double)(p * (p + 1));
			const double c4  = c1 * (double)p / rcut;
			const double omd = 1.0 - d;
			f  = 1.0 - d_p * (c1 - d * (c2 - c3 * d));
			df = -c4 * d_pm1 * omd * omd;
			break;
		}
		case CutoffKind::Power: {
			const double pv = ch[ 0 ];
			const double rd = rcut - r;
			f  = std::pow( rd, pv );
			df = (rd > 0.0) ? (-pv * std::pow( rd, pv - 1.0 )) : 0.0;
			break;
		}
		case CutoffKind::RationalHermite: {
			if (r >= rcut) {
				f = 0.0;
				df = 0.0;
				return;
			}
			const double alpha  = ch[ 0 ];
			const double k      = ch[ 1 ];
			const double inv_rc = 1.0 / rcut;
			const double x      = r * inv_rc;
			const double inv_d  = 1.0 / (1.0 + (k - 1.0) * x);
			const double u      = k * x * inv_d;
			const double v      = (1.0 - x) * inv_d;
			const double v2     = v * v;
			const double u2     = u * u;
			const double poly   = 1.0 + alpha * u * (3.0 + 6.0 * u);
			f  = v2 * v * poly;
			const double dg_du  = -3.0 * v2 * ((1.0 - alpha) + 10.0 * alpha * u2);
			const double du_dx  = k * inv_d * inv_d;
			df = dg_du * du_dx * inv_rc;
			break;
		}
		default:
			f = 0.0;
			df = 0.0;
			break;
	}
}


static inline void eval_radial_basis_analytic(
		const RadialPairParams & p, const double r,
		double * __restrict g, double * __restrict dg
	) noexcept {

	const int N = p.N;
	for (int n = 0; n < N; n++) {
		g[ n ]  = 0.0;
		dg[ n ] = 0.0;
	}
	if (N <= 0)
		return;

	const double * rh = p.rad_hyps;

	switch (p.radial_kind) {

		case RadialKind::ChebyshevAgnesi: {
			const double r0       = rh[ 0 ];
			const double y_rc     = rh[ 1 ];
			const double inv_span = rh[ 2 ];
			const double ap       = rh[ 3 ];
			const double aq       = rh[ 4 ];
			const double aa       = rh[ 5 ];
			double x     = -1.0;
			double dx_dr = 0.0;
			if (r > 0.0) {
				const double u = r / r0;
				double y    = 1.0;
				double gp_u = 0.0;
				if ((ap == 2.0) && (aq == 4.0)) {
					const double u2 = u * u;
					const double u3 = u2 * u;
					const double u4 = u2 * u2;
					const double inv_den = 1.0 / (1.0 + u2);
					y    = 1.0 / (1.0 + aa * u4 * inv_den);
					gp_u = 2.0 * u3 * (2.0 + u2) * inv_den * inv_den;
				} else {
					const double d       = aq - ap;
					const double u_d     = std::pow( u, d );
					const double u_qm1   = std::pow( u, aq - 1.0 );
					const double u_q     = u_qm1 * u;
					const double inv_den = 1.0 / (1.0 + u_d);
					y    = 1.0 / (1.0 + aa * u_q * inv_den);
					gp_u = u_qm1 * (aq + ap * u_d) * inv_den * inv_den;
				}
				x     = 1.0 - inv_span * (y - y_rc);
				dx_dr = inv_span * (aa / r0) * (y * y) * gp_u;
			}
			g[ 0 ]  = 1.0;
			dg[ 0 ] = 0.0;
			if (N > 1) {
				g[ 1 ]  = x;
				dg[ 1 ] = 1.0;
			}
			for (int n = 2; n < N; n++) {
				g[ n ]  = 2.0 * x * g[ n - 1 ] - g[ n - 2 ];
				dg[ n ] = 2.0 * g[ n - 1 ] + 2.0 * x * dg[ n - 1 ] - dg[ n - 2 ];
			}
			for (int n = 1; n < N; n++)
				dg[ n ] *= dx_dr;
			break;
		}

		case RadialKind::Chebyshev: {
			const double r1 = rh[ 0 ];
			const double r2 = rh[ 1 ];
			if ((r < r1) || (r > r2)) return;
			const double c = 2.0 / (r2 - r1);
			const double x = (r - r1) * c - 1.0;
			g[ 0 ]  = 1.0;
			dg[ 0 ] = 0.0;
			if (N > 1) {
				g[ 1 ]  = x;
				dg[ 1 ] = c;
			}
			for (int n = 2; n < N; n++) {
				g[ n ]  = 2.0 * x * g[ n - 1 ] - g[ n - 2 ];
				dg[ n ] = 2.0 * g[ n - 1 ] * c + 2.0 * x * dg[ n - 1 ] - dg[ n - 2 ];
			}
			break;
		}

		case RadialKind::PositiveChebyshev: {
			const double r1 = rh[ 0 ];
			const double r2 = rh[ 1 ];
			if ((r < r1) || (r > r2)) return;
			const double c = 2.0 / (r2 - r1);
			const double x = (r - r1) * c - 1.0;
			double t_prev2 = 1.0, t_prev1 = x;
			double dt_prev2 = 0.0, dt_prev1 = c;
			g[ 0 ]  = 1.0;
			dg[ 0 ] = 0.0;
			if (N > 1) {
				g[ 1 ]  = 0.5 * (1.0 - x);
				dg[ 1 ] = -0.5 * c;
			}
			for (int n = 2; n < N; n++) {
				const double tn  = 2.0 * x * t_prev1 - t_prev2;
				const double dtn = 2.0 * t_prev1 * c + 2.0 * x * dt_prev1 - dt_prev2;
				g[ n ]   = 0.5 * (1.0 - tn);
				dg[ n ]  = -0.5 * dtn;
				t_prev2  = t_prev1;  t_prev1  = tn;
				dt_prev2 = dt_prev1; dt_prev1 = dtn;
			}
			break;
		}

		case RadialKind::WeightedChebyshev:
		case RadialKind::WeightedPositiveCheby: {
			const double r1 = rh[ 0 ];
			const double r2 = rh[ 1 ];
			if ((r < r1) || (r > r2)) return;
			const double lam = rh[ 2 ];
			const double c   = 1.0 / (r2 - r1);
			const double x   = (r - r1) * c;
			const double ec  = std::exp( -lam * (x - 1.0) );
			const double lc  = std::exp( lam ) - 1.0;
			const double xw  = 1.0 - 2.0 * (ec - 1.0) / lc;
			const double dx  = 2.0 * c * lam * ec / lc;
			const bool pos   = (p.radial_kind == RadialKind::WeightedPositiveCheby);
			double t_prev2 = 1.0, t_prev1 = xw;
			double dt_prev2 = 0.0, dt_prev1 = 1.0;
			g[ 0 ]  = 1.0;
			dg[ 0 ] = 0.0;
			if (N > 1) {
				g[ 1 ]  = pos ? (0.5 * (1.0 - xw)) : xw;
				dg[ 1 ] = pos ? (-0.5 * dx) : dx;
			}
			for (int n = 2; n < N; n++) {
				const double tn  = 2.0 * xw * t_prev1 - t_prev2;
				const double dtn = 2.0 * t_prev1 + 2.0 * xw * dt_prev1 - dt_prev2;
				g[ n ]   = pos ? (0.5 * (1.0 - tn)) : tn;
				dg[ n ]  = pos ? (-0.5 * dtn * dx) : (dtn * dx);
				t_prev2  = t_prev1;  t_prev1  = tn;
				dt_prev2 = dt_prev1; dt_prev1 = dtn;
			}
			break;
		}

		case RadialKind::Bessel: {
			const double r1 = rh[ 0 ];
			const double r2 = rh[ 1 ];
			if ((r < r1) || (r > r2)) return;
			const double c  = r2 - r1;
			const double c1 = std::sqrt( 2.0 / c );
			const double d  = r - r1;
			if (std::abs( d ) < 1.0e-12) {
				for (int n = 0; n < N; n++) {
					g[ n ]  = c1 * (kFastPotPi * (double)(n + 1) / c);
					dg[ n ] = 0.0;
				}
			} else {
				const double inv_d  = 1.0 / d;
				const double inv_c4 = 1.0 / (c * d * d);
				for (int n = 0; n < N; n++) {
					const double c2 = kFastPotPi * (double)(n + 1) * d;
					const double c3 = c2 / c;
					const double s  = std::sin( c3 );
					const double co = std::cos( c3 );
					g[ n ]  = c1 * s * inv_d;
					dg[ n ] = c1 * (c2 * co - c * s) * inv_c4;
				}
			}
			break;
		}

		case RadialKind::Fourier:
		case RadialKind::FourierQuarter:
		case RadialKind::FourierHalf: {
			const double r1 = rh[ 0 ];
			const double r2 = rh[ 1 ];
			if ((r < r1) || (r > r2)) return;
			const double c  = 1.0 / (r2 - r1);
			const double x  = (r - r1) * c;
			const double ff = (p.radial_kind == RadialKind::Fourier)
				? (kFastPotPi * rh[ 2 ])
				: ((p.radial_kind == RadialKind::FourierQuarter) ? (0.5 * kFastPotPi) : kFastPotPi);
			int cos_cnt = 1;
			int sin_cnt = 1;
			g[ 0 ]  = 1.0;
			dg[ 0 ] = 0.0;
			for (int n = 1; n < N; n++) {
				if ((n & 1) == 1) {
					const double c2 = ff * (double)(cos_cnt++);
					g[ n ]  =  std::cos( c2 * x );
					dg[ n ] = -std::sin( c2 * x ) * c2 * c;
				} else {
					const double c2 = ff * (double)(sin_cnt++);
					g[ n ]  = std::sin( c2 * x );
					dg[ n ] = std::cos( c2 * x ) * c2 * c;
				}
			}
			break;
		}

		case RadialKind::EquispacedGaussians: {
			const double sigma  = rh[ 0 ];
			const double first  = rh[ 1 ];
			const double last   = rh[ 2 ];
			const double sep    = (N > 1) ? ((last - first) / (double)(N - 1)) : 0.0;
			const double norm   = 1.0 / (sigma * std::sqrt( 2.0 * kFastPotPi ));
			const double sig2   = 1.0 / (sigma * sigma);
			const double hsig2  = 0.5 * sig2;
			for (int n = 0; n < N; n++) {
				const double diff = r - (first + (double)n * sep);
				const double val  = norm * std::exp( -hsig2 * diff * diff );
				g[ n ]  = val;
				dg[ n ] = -sig2 * val * diff;
			}
			break;
		}

		default:
			break;
	}
}


static inline void eval_radial_combined_analytic(
		const RadialPairParams & p, const double r,
		double * __restrict R, double * __restrict dR
	) noexcept {

	double f = 0.0, df = 0.0;
	eval_cutoff_analytic( p.cutoff_kind, r, p.rcut, p.cut_hyps, f, df );
	if ((f == 0.0) && (df == 0.0)) {
		for (int n = 0; n < p.N; n++) {
			R[ n ]  = 0.0;
			dR[ n ] = 0.0;
		}
		return;
	}
	double g[ kMaxRadN ], dg[ kMaxRadN ];
	eval_radial_basis_analytic( p, r, g, dg );
	for (int n = 0; n < p.N; n++) {
		R[ n ]  = g[ n ] * f;
		dR[ n ] = dg[ n ] * f + g[ n ] * df;
	}
}


// -----------------------------------------------------------------------------
// 4. Deduplicated Cubic Hermite Radial Spline Table
//    Stores SoA monomial coefficients [c0, c1, c2, c3] per (interval, n) so
//    evaluation is 3 AVX-512 FMAs with unit stride over n = 0..N-1.
// -----------------------------------------------------------------------------
struct RadialSplineTable {

	struct UniqueSpline {
		RadialPairParams    params;
		int                 n_intervals = 0; // 0 => analytic fallback
		double              inv_h       = 0.0;
		std::vector<double> coeffs; // [n_intervals * 4 * N], interval layout: c0[N], c1[N], c2[N], c3[N]
	};

	int nos = 0;
	std::vector<int>          pair_to_unique; // [nos * nos] -> index in unique_splines
	std::vector<UniqueSpline> unique_splines;

	void clear() {
		nos = 0;
		pair_to_unique.clear();
		unique_splines.clear();
	}

	size_t memory_bytes() const {
		size_t bytes = pair_to_unique.size() * sizeof(int);
		for (size_t u = 0; u < unique_splines.size(); u++)
			bytes += unique_splines[ u ].coeffs.size() * sizeof(double);
		return bytes;
	}

	void build( const int nos_, const std::vector<RadialPairParams> & pair_params, const int n_intervals ) {

		clear();
		nos = nos_;
		pair_to_unique.assign( (size_t)nos * (size_t)nos, -1 );

		for (int s1 = 0; s1 < nos; s1++) {
			for (int s2 = 0; s2 < nos; s2++) {
				const RadialPairParams & pp = pair_params[ (size_t)s1 * (size_t)nos + (size_t)s2 ];
				int found = -1;
				for (int u = 0; u < (int)unique_splines.size(); u++) {
					if (unique_splines[ u ].params == pp) {
						found = u;
						break;
					}
				}
				if (found >= 0) {
					pair_to_unique[ (size_t)s1 * (size_t)nos + (size_t)s2 ] = found;
					continue;
				}

				const int uid = (int)unique_splines.size();
				pair_to_unique[ (size_t)s1 * (size_t)nos + (size_t)s2 ] = uid;
				unique_splines.emplace_back();
				UniqueSpline & us = unique_splines.back();
				us.params = pp;

				if ((n_intervals <= 0) || (pp.N <= 0) || (pp.rcut <= 0.0)) {
					us.n_intervals = 0;
					continue;
				}

				us.n_intervals = n_intervals;
				const double h = pp.rcut / (double)n_intervals;
				us.inv_h       = 1.0 / h;
				const int N    = pp.N;
				us.coeffs.resize( (size_t)n_intervals * 4 * (size_t)N );

				double R0[ kMaxRadN ], dR0[ kMaxRadN ];
				double R1[ kMaxRadN ], dR1[ kMaxRadN ];

				eval_radial_combined_analytic( pp, 0.0, R0, dR0 );

				for (int k = 0; k < n_intervals; k++) {
					const double r_hi = (k + 1 == n_intervals) ? pp.rcut : ((double)(k + 1) * h);
					eval_radial_combined_analytic( pp, r_hi, R1, dR1 );

					double * __restrict c0 = us.coeffs.data() + ((size_t)k * 4 + 0) * (size_t)N;
					double * __restrict c1 = us.coeffs.data() + ((size_t)k * 4 + 1) * (size_t)N;
					double * __restrict c2 = us.coeffs.data() + ((size_t)k * 4 + 2) * (size_t)N;
					double * __restrict c3 = us.coeffs.data() + ((size_t)k * 4 + 3) * (size_t)N;

					for (int n = 0; n < N; n++) {
						const double f0 = R0[ n ];
						const double f1 = R1[ n ];
						const double m0 = h * dR0[ n ];
						const double m1 = h * dR1[ n ];
						c0[ n ] = f0;
						c1[ n ] = m0;
						c2[ n ] = 3.0 * (f1 - f0) - 2.0 * m0 - m1;
						c3[ n ] = 2.0 * (f0 - f1) + m0 + m1;
						R0[ n ]  = f1;
						dR0[ n ] = dR1[ n ];
					}
				}
			}
		}
	}

	inline void eval_vals(
			const int s_central, const int s_neigh, const double r,
			double * __restrict R_out
		) const noexcept {

		const UniqueSpline & us = unique_splines[ pair_to_unique[ (size_t)s_central * (size_t)nos + (size_t)s_neigh ] ];
		const int N = us.params.N;
		if (us.n_intervals <= 0) {
			double dR_tmp[ kMaxRadN ];
			eval_radial_combined_analytic( us.params, r, R_out, dR_tmp );
			return;
		}
		if (r >= us.params.rcut) {
			if ((r == us.params.rcut) && (us.params.cutoff_kind == CutoffKind::Hard)) {
				const int k = us.n_intervals - 1;
				const double * __restrict c0 = us.coeffs.data() + ((size_t)k * 4 + 0) * (size_t)N;
				const double * __restrict c1 = us.coeffs.data() + ((size_t)k * 4 + 1) * (size_t)N;
				const double * __restrict c2 = us.coeffs.data() + ((size_t)k * 4 + 2) * (size_t)N;
				const double * __restrict c3 = us.coeffs.data() + ((size_t)k * 4 + 3) * (size_t)N;
				for (int n = 0; n < N; n++)
					R_out[ n ] = c0[ n ] + c1[ n ] + c2[ n ] + c3[ n ];
				return;
			}
			for (int n = 0; n < N; n++)
				R_out[ n ] = 0.0;
			return;
		}
		const double x = r * us.inv_h;
		int k = (int)x;
		if (k < 0) k = 0;
		if (k >= us.n_intervals) k = us.n_intervals - 1;
		const double t = x - (double)k;
		const double * __restrict c0 = us.coeffs.data() + ((size_t)k * 4 + 0) * (size_t)N;
		const double * __restrict c1 = us.coeffs.data() + ((size_t)k * 4 + 1) * (size_t)N;
		const double * __restrict c2 = us.coeffs.data() + ((size_t)k * 4 + 2) * (size_t)N;
		const double * __restrict c3 = us.coeffs.data() + ((size_t)k * 4 + 3) * (size_t)N;
		for (int n = 0; n < N; n++)
			R_out[ n ] = c0[ n ] + t * (c1[ n ] + t * (c2[ n ] + t * c3[ n ]));
	}

	inline void eval_vals_derivs(
			const int s_central, const int s_neigh, const double r,
			double * __restrict R_out, double * __restrict dR_out
		) const noexcept {

		const UniqueSpline & us = unique_splines[ pair_to_unique[ (size_t)s_central * (size_t)nos + (size_t)s_neigh ] ];
		const int N = us.params.N;
		if (us.n_intervals <= 0) {
			eval_radial_combined_analytic( us.params, r, R_out, dR_out );
			return;
		}
		if (r >= us.params.rcut) {
			if ((r == us.params.rcut) && (us.params.cutoff_kind == CutoffKind::Hard)) {
				const int k = us.n_intervals - 1;
				const double ih = us.inv_h;
				const double * __restrict c0 = us.coeffs.data() + ((size_t)k * 4 + 0) * (size_t)N;
				const double * __restrict c1 = us.coeffs.data() + ((size_t)k * 4 + 1) * (size_t)N;
				const double * __restrict c2 = us.coeffs.data() + ((size_t)k * 4 + 2) * (size_t)N;
				const double * __restrict c3 = us.coeffs.data() + ((size_t)k * 4 + 3) * (size_t)N;
				for (int n = 0; n < N; n++) {
					R_out[ n ]  = c0[ n ] + c1[ n ] + c2[ n ] + c3[ n ];
					dR_out[ n ] = (c1[ n ] + 2.0 * c2[ n ] + 3.0 * c3[ n ]) * ih;
				}
				return;
			}
			for (int n = 0; n < N; n++) {
				R_out[ n ]  = 0.0;
				dR_out[ n ] = 0.0;
			}
			return;
		}
		const double x = r * us.inv_h;
		int k = (int)x;
		if (k < 0) k = 0;
		if (k >= us.n_intervals) k = us.n_intervals - 1;
		const double t  = x - (double)k;
		const double ih = us.inv_h;
		const double * __restrict c0 = us.coeffs.data() + ((size_t)k * 4 + 0) * (size_t)N;
		const double * __restrict c1 = us.coeffs.data() + ((size_t)k * 4 + 1) * (size_t)N;
		const double * __restrict c2 = us.coeffs.data() + ((size_t)k * 4 + 2) * (size_t)N;
		const double * __restrict c3 = us.coeffs.data() + ((size_t)k * 4 + 3) * (size_t)N;
		for (int n = 0; n < N; n++) {
			const double b2 = c2[ n ];
			const double b3 = c3[ n ];
			R_out[ n ]  = c0[ n ] + t * (c1[ n ] + t * (b2 + t * b3));
			dR_out[ n ] = (c1[ n ] + t * (2.0 * b2 + 3.0 * t * b3)) * ih;
		}
	}
};











// =============================================================================
// cxf_fast_potential.cpp — Part 2 of 4:
//   Fast Zero-Allocation Real Spherical Harmonics (Values & Gradients),
//   Self-Contained ScaledFloat16 Codec, and B2 Model / Workspace Structures
//   (Appends directly inside the anonymous namespace from Part 1)
// =============================================================================


// -----------------------------------------------------------------------------
// 5. Fast Real Spherical Harmonics (matches y_grad.cpp identically, zero alloc,
//    zero std::pow). Uses unit vector u = (x, y, z) / r and Euler's theorem:
//    grad_r(P_l(r) / r^l) = (1 / r) * (grad_u P_l(u) - l * u * Y_lm(u)).
// -----------------------------------------------------------------------------
constexpr int kMaxRealYL = 12;

struct RealYNormTable {
	double N[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ];

	RealYNormTable() {
		double fact[ 2 * kMaxRealYL + 1 ];
		fact[ 0 ] = 1.0;
		for (int i = 1; i <= 2 * kMaxRealYL; i++)
			fact[ i ] = fact[ i - 1 ] * (double)i;

		for (int l = 0; l <= kMaxRealYL; l++) {
			N[ l ][ 0 ] = std::sqrt( (double)(2 * l + 1) / (4.0 * kFastPotPi) );
			for (int m = 1; m <= l; m++)
				N[ l ][ m ] = std::sqrt( ((double)(2 * l + 1) / (2.0 * kFastPotPi)) * (fact[ l - m ] / fact[ l + m ]) );
		}
	}
};

static const RealYNormTable kRealYNorm;

// Precomputed constants for the fast unrolled l <= 3 path (matches y_grad.cpp)
static const double kY00   = 1.0 / (2.0 * std::sqrt( kFastPotPi ));
static const double kYc1_2 = 0.5  * std::sqrt(   3.0 / kFastPotPi );
static const double kYc2_2 = 0.5  * std::sqrt(  15.0 / kFastPotPi );
static const double kYc2_4 = 0.25 * std::sqrt(  15.0 / kFastPotPi );
static const double kYc4_4 = 0.25 * std::sqrt(   5.0 / kFastPotPi );
static const double kYc3_4 = 0.25 * std::sqrt(  35.0 / (2.0 * kFastPotPi) );
static const double kYc5_2 = 0.5  * std::sqrt( 105.0 / kFastPotPi );
static const double kYc5_4 = 0.25 * std::sqrt( 105.0 / kFastPotPi );
static const double kYc6_4 = 0.25 * std::sqrt(  21.0 / (2.0 * kFastPotPi) );
static const double kYc7_4 = 0.25 * std::sqrt(   7.0 / kFastPotPi );


// Pass 1: real spherical harmonic values only (skips all gradient math)
static inline void eval_real_Y_vals(
		const double x, const double y, const double z, const double inv_r,
		const int lmax, double * __restrict Y
	) noexcept {

	Y[ 0 ] = kY00;
	if (lmax == 0)
		return;

	const double ux = x * inv_r;
	const double uy = y * inv_r;
	const double uz = z * inv_r;

	// l = 1
	Y[ 1 ] = kYc1_2 * uy;
	Y[ 2 ] = kYc1_2 * uz;
	Y[ 3 ] = kYc1_2 * ux;
	if (lmax == 1)
		return;

	const double ux2 = ux * ux;
	const double uy2 = uy * uy;
	const double uz2 = uz * uz;
	const double xy  = ux * uy;
	const double x2my2 = ux2 - uy2;
	const double x2py2 = ux2 + uy2;

	// l = 2
	Y[ 4 ] = kYc2_2 * xy;
	Y[ 5 ] = kYc2_2 * uy * uz;
	Y[ 6 ] = kYc4_4 * (2.0 * uz2 - x2py2);
	Y[ 7 ] = kYc2_2 * ux * uz;
	Y[ 8 ] = kYc2_4 * x2my2;
	if (lmax == 2)
		return;

	// l = 3
	const double z4mxy = 4.0 * uz2 - x2py2;
	Y[  9 ] = kYc3_4 * uy * (3.0 * ux2 - uy2);
	Y[ 10 ] = kYc5_2 * xy * uz;
	Y[ 11 ] = kYc6_4 * uy * z4mxy;
	Y[ 12 ] = kYc7_4 * uz * (2.0 * uz2 - 3.0 * x2py2);
	Y[ 13 ] = kYc6_4 * ux * z4mxy;
	Y[ 14 ] = kYc5_4 * x2my2 * uz;
	Y[ 15 ] = kYc3_4 * ux * (ux2 - 3.0 * uy2);
	if (lmax == 3)
		return;

	// General solid-harmonic recurrence for l = 4..lmax (lmax <= kMaxRealYL)
	double C[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ];
	double S[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ];

	C[ 0 ][ 0 ] = 1.0;
	S[ 0 ][ 0 ] = 0.0;

	for (int m = 1; m <= lmax; m++) {
		const double f = (double)(2 * m - 1);
		C[ m ][ m ] = f * (ux * C[ m - 1 ][ m - 1 ] - uy * S[ m - 1 ][ m - 1 ]);
		S[ m ][ m ] = f * (uy * C[ m - 1 ][ m - 1 ] + ux * S[ m - 1 ][ m - 1 ]);
	}
	for (int m = 0; m < lmax; m++) {
		const double f = (double)(2 * m + 1) * uz;
		C[ m + 1 ][ m ] = f * C[ m ][ m ];
		S[ m + 1 ][ m ] = f * S[ m ][ m ];
	}
	for (int m = 0; m <= lmax - 2; m++) {
		for (int l = m + 2; l <= lmax; l++) {
			const double inv_lm = 1.0 / (double)(l - m);
			const double a = (double)(2 * l - 1) * uz * inv_lm;
			const double b = (double)(l + m - 1) * inv_lm;
			C[ l ][ m ] = a * C[ l - 1 ][ m ] - b * C[ l - 2 ][ m ];
			S[ l ][ m ] = a * S[ l - 1 ][ m ] - b * S[ l - 2 ][ m ];
		}
	}

	for (int l = 4; l <= lmax; l++) {
		const int base = l * l + l;
		Y[ base ] = kRealYNorm.N[ l ][ 0 ] * C[ l ][ 0 ];
		for (int m = 1; m <= l; m++) {
			const double nl = kRealYNorm.N[ l ][ m ];
			Y[ base - m ] = nl * S[ l ][ m ];
			Y[ base + m ] = nl * C[ l ][ m ];
		}
	}
}


// Pass 3: real spherical harmonic values AND Cartesian gradients (exact match to y_grad.cpp)
static inline void eval_real_Y_vals_derivs(
		const double x, const double y, const double z, const double inv_r,
		const int lmax,
		double * __restrict Y,
		double * __restrict Yx, double * __restrict Yy, double * __restrict Yz
	) noexcept {

	Y[ 0 ]  = kY00;
	Yx[ 0 ] = 0.0;
	Yy[ 0 ] = 0.0;
	Yz[ 0 ] = 0.0;
	if (lmax == 0)
		return;

	const double ux = x * inv_r;
	const double uy = y * inv_r;
	const double uz = z * inv_r;

	// l = 1: grad Y_1m = (1/r) * (grad_u P_1 - u * Y_1m)
	{
		const double y1 = kYc1_2 * uy;
		const double y2 = kYc1_2 * uz;
		const double y3 = kYc1_2 * ux;
		Y[ 1 ] = y1;
		Yx[ 1 ] = inv_r * (-ux * y1);
		Yy[ 1 ] = inv_r * (kYc1_2 - uy * y1);
		Yz[ 1 ] = inv_r * (-uz * y1);

		Y[ 2 ] = y2;
		Yx[ 2 ] = inv_r * (-ux * y2);
		Yy[ 2 ] = inv_r * (-uy * y2);
		Yz[ 2 ] = inv_r * (kYc1_2 - uz * y2);

		Y[ 3 ] = y3;
		Yx[ 3 ] = inv_r * (kYc1_2 - ux * y3);
		Yy[ 3 ] = inv_r * (-uy * y3);
		Yz[ 3 ] = inv_r * (-uz * y3);
	}
	if (lmax == 1)
		return;

	const double ux2   = ux * ux;
	const double uy2   = uy * uy;
	const double uz2   = uz * uz;
	const double xy    = ux * uy;
	const double x2my2 = ux2 - uy2;
	const double x2py2 = ux2 + uy2;
	const double two_ux = 2.0 * ux;
	const double two_uy = 2.0 * uy;
	const double two_uz = 2.0 * uz;

	// l = 2: grad Y_2m = (1/r) * (grad_u P_2 - 2 * u * Y_2m)
	{
		const double y4 = kYc2_2 * xy;
		Y[ 4 ]  = y4;
		Yx[ 4 ] = inv_r * (kYc2_2 * uy - two_ux * y4);
		Yy[ 4 ] = inv_r * (kYc2_2 * ux - two_uy * y4);
		Yz[ 4 ] = inv_r * (-two_uz * y4);

		const double y5 = kYc2_2 * uy * uz;
		Y[ 5 ]  = y5;
		Yx[ 5 ] = inv_r * (-two_ux * y5);
		Yy[ 5 ] = inv_r * (kYc2_2 * uz - two_uy * y5);
		Yz[ 5 ] = inv_r * (kYc2_2 * uy - two_uz * y5);

		const double y6 = kYc4_4 * (2.0 * uz2 - x2py2);
		const double f6 = 6.0 * kYc4_4;
		Y[ 6 ]  = y6;
		Yx[ 6 ] = inv_r * (-f6 * ux * uz2);
		Yy[ 6 ] = inv_r * (-f6 * uy * uz2);
		Yz[ 6 ] = inv_r * ( f6 * x2py2 * uz);

		const double y7 = kYc2_2 * ux * uz;
		Y[ 7 ]  = y7;
		Yx[ 7 ] = inv_r * (kYc2_2 * uz - two_ux * y7);
		Yy[ 7 ] = inv_r * (-two_uy * y7);
		Yz[ 7 ] = inv_r * (kYc2_2 * ux - two_uz * y7);

		const double y8 = kYc2_4 * x2my2;
		Y[ 8 ]  = y8;
		Yx[ 8 ] = inv_r * (kYc2_2 * ux - two_ux * y8);
		Yy[ 8 ] = inv_r * (-kYc2_2 * uy - two_uy * y8);
		Yz[ 8 ] = inv_r * (-two_uz * y8);
	}
	if (lmax == 2)
		return;

	// l = 3: grad Y_3m = (1/r) * (grad_u P_3 - 3 * u * Y_3m)
	{
		const double thr_ux = 3.0 * ux;
		const double thr_uy = 3.0 * uy;
		const double thr_uz = 3.0 * uz;
		const double z4mxy  = 4.0 * uz2 - x2py2;

		// m = -3: P_3 = kYc3_4 * (3 ux^2 uy - uy^3)
		const double y9 = kYc3_4 * uy * (3.0 * ux2 - uy2);
		Y[ 9 ]  = y9;
		Yx[ 9 ] = inv_r * (kYc3_4 * (6.0 * xy) - thr_ux * y9);
		Yy[ 9 ] = inv_r * (kYc3_4 * (3.0 * x2my2) - thr_uy * y9);
		Yz[ 9 ] = inv_r * (-thr_uz * y9);

		// m = -2: P_3 = kYc5_2 * ux uy uz
		const double y10 = kYc5_2 * xy * uz;
		Y[ 10 ]  = y10;
		Yx[ 10 ] = inv_r * (kYc5_2 * uy * uz - thr_ux * y10);
		Yy[ 10 ] = inv_r * (kYc5_2 * ux * uz - thr_uy * y10);
		Yz[ 10 ] = inv_r * (kYc5_2 * xy      - thr_uz * y10);

		// m = -1: P_3 = kYc6_4 * uy * (4 uz^2 - ux^2 - uy^2)
		const double y11 = kYc6_4 * uy * z4mxy;
		Y[ 11 ]  = y11;
		Yx[ 11 ] = inv_r * (kYc6_4 * (-2.0 * xy) - thr_ux * y11);
		Yy[ 11 ] = inv_r * (kYc6_4 * (z4mxy - 2.0 * uy2) - thr_uy * y11);
		Yz[ 11 ] = inv_r * (kYc6_4 * (8.0 * uy * uz) - thr_uz * y11);

		// m = 0: P_3 = kYc7_4 * uz * (2 uz^2 - 3 (ux^2 + uy^2))
		const double y12 = kYc7_4 * uz * (2.0 * uz2 - 3.0 * x2py2);
		const double f12 = 3.0 * kYc7_4 * (x2py2 - 4.0 * uz2);
		Y[ 12 ]  = y12;
		Yx[ 12 ] = inv_r * ( f12 * ux * uz);
		Yy[ 12 ] = inv_r * ( f12 * uy * uz);
		Yz[ 12 ] = inv_r * (-f12 * x2py2);

		// m = +1: P_3 = kYc6_4 * ux * (4 uz^2 - ux^2 - uy^2)
		const double y13 = kYc6_4 * ux * z4mxy;
		Y[ 13 ]  = y13;
		Yx[ 13 ] = inv_r * (kYc6_4 * (z4mxy - 2.0 * ux2) - thr_ux * y13);
		Yy[ 13 ] = inv_r * (kYc6_4 * (-2.0 * xy) - thr_uy * y13);
		Yz[ 13 ] = inv_r * (kYc6_4 * (8.0 * ux * uz) - thr_uz * y13);

		// m = +2: P_3 = kYc5_4 * (ux^2 - uy^2) * uz
		const double y14 = kYc5_4 * x2my2 * uz;
		Y[ 14 ]  = y14;
		Yx[ 14 ] = inv_r * ( kYc5_2 * ux * uz - thr_ux * y14);
		Yy[ 14 ] = inv_r * (-kYc5_2 * uy * uz - thr_uy * y14);
		Yz[ 14 ] = inv_r * ( kYc5_4 * x2my2   - thr_uz * y14);

		// m = +3: P_3 = kYc3_4 * (ux^3 - 3 ux uy^2)
		const double y15 = kYc3_4 * ux * (ux2 - 3.0 * uy2);
		Y[ 15 ]  = y15;
		Yx[ 15 ] = inv_r * (kYc3_4 * (3.0 * x2my2) - thr_ux * y15);
		Yy[ 15 ] = inv_r * (kYc3_4 * (-6.0 * xy)   - thr_uy * y15);
		Yz[ 15 ] = inv_r * (-thr_uz * y15);
	}
	if (lmax == 3)
		return;

	// General solid-harmonic + derivative recurrence for l = 4..lmax (lmax <= kMaxRealYL)
	double C[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ];
	double S[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ];
	double Cx[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ], Cy[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ], Cz[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ];
	double Sx[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ], Sy[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ], Sz[ kMaxRealYL + 1 ][ kMaxRealYL + 1 ];

	C[ 0 ][ 0 ]  = 1.0; S[ 0 ][ 0 ]  = 0.0;
	Cx[ 0 ][ 0 ] = 0.0; Cy[ 0 ][ 0 ] = 0.0; Cz[ 0 ][ 0 ] = 0.0;
	Sx[ 0 ][ 0 ] = 0.0; Sy[ 0 ][ 0 ] = 0.0; Sz[ 0 ][ 0 ] = 0.0;

	for (int m = 1; m <= lmax; m++) {
		const double f  = (double)(2 * m - 1);
		const double mf = (double)m * f;
		C[ m ][ m ]  = f * (ux * C[ m - 1 ][ m - 1 ] - uy * S[ m - 1 ][ m - 1 ]);
		S[ m ][ m ]  = f * (uy * C[ m - 1 ][ m - 1 ] + ux * S[ m - 1 ][ m - 1 ]);
		Cx[ m ][ m ] =  mf * C[ m - 1 ][ m - 1 ];
		Cy[ m ][ m ] = -mf * S[ m - 1 ][ m - 1 ];
		Cz[ m ][ m ] =  0.0;
		Sx[ m ][ m ] =  mf * S[ m - 1 ][ m - 1 ];
		Sy[ m ][ m ] =  mf * C[ m - 1 ][ m - 1 ];
		Sz[ m ][ m ] =  0.0;
	}
	for (int m = 0; m < lmax; m++) {
		const double f  = (double)(2 * m + 1);
		const double fz = f * uz;
		C[ m + 1 ][ m ]  = fz * C[ m ][ m ];
		S[ m + 1 ][ m ]  = fz * S[ m ][ m ];
		Cx[ m + 1 ][ m ] = fz * Cx[ m ][ m ];
		Cy[ m + 1 ][ m ] = fz * Cy[ m ][ m ];
		Cz[ m + 1 ][ m ] = f  * C[ m ][ m ];
		Sx[ m + 1 ][ m ] = fz * Sx[ m ][ m ];
		Sy[ m + 1 ][ m ] = fz * Sy[ m ][ m ];
		Sz[ m + 1 ][ m ] = f  * S[ m ][ m ];
	}
	for (int m = 0; m <= lmax - 2; m++) {
		for (int l = m + 2; l <= lmax; l++) {
			const double inv_lm = 1.0 / (double)(l - m);
			const double a0     = (double)(2 * l - 1) * inv_lm;
			const double az     = a0 * uz;
			const double b      = (double)(l + m - 1) * inv_lm;

			C[ l ][ m ]  = az * C[ l - 1 ][ m ] - b * C[ l - 2 ][ m ];
			Cx[ l ][ m ] = az * Cx[ l - 1 ][ m ] - b * (two_ux * C[ l - 2 ][ m ] + Cx[ l - 2 ][ m ]);
			Cy[ l ][ m ] = az * Cy[ l - 1 ][ m ] - b * (two_uy * C[ l - 2 ][ m ] + Cy[ l - 2 ][ m ]);
			Cz[ l ][ m ] = a0 * (C[ l - 1 ][ m ] + uz * Cz[ l - 1 ][ m ]) - b * (two_uz * C[ l - 2 ][ m ] + Cz[ l - 2 ][ m ]);

			if (m > 0) {
				S[ l ][ m ]  = az * S[ l - 1 ][ m ] - b * S[ l - 2 ][ m ];
				Sx[ l ][ m ] = az * Sx[ l - 1 ][ m ] - b * (two_ux * S[ l - 2 ][ m ] + Sx[ l - 2 ][ m ]);
				Sy[ l ][ m ] = az * Sy[ l - 1 ][ m ] - b * (two_uy * S[ l - 2 ][ m ] + Sy[ l - 2 ][ m ]);
				Sz[ l ][ m ] = a0 * (S[ l - 1 ][ m ] + uz * Sz[ l - 1 ][ m ]) - b * (two_uz * S[ l - 2 ][ m ] + Sz[ l - 2 ][ m ]);
			}
		}
	}

	for (int l = 4; l <= lmax; l++) {
		const int base   = l * l + l;
		const double dl  = (double)l;
		const double lux = dl * ux;
		const double luy = dl * uy;
		const double luz = dl * uz;

		{
			const double n0 = kRealYNorm.N[ l ][ 0 ];
			const double yv = n0 * C[ l ][ 0 ];
			Y[ base ]  = yv;
			Yx[ base ] = inv_r * (n0 * Cx[ l ][ 0 ] - lux * yv);
			Yy[ base ] = inv_r * (n0 * Cy[ l ][ 0 ] - luy * yv);
			Yz[ base ] = inv_r * (n0 * Cz[ l ][ 0 ] - luz * yv);
		}
		for (int m = 1; m <= l; m++) {
			const double nm = kRealYNorm.N[ l ][ m ];
			const double ys = nm * S[ l ][ m ];
			Y[ base - m ]  = ys;
			Yx[ base - m ] = inv_r * (nm * Sx[ l ][ m ] - lux * ys);
			Yy[ base - m ] = inv_r * (nm * Sy[ l ][ m ] - luy * ys);
			Yz[ base - m ] = inv_r * (nm * Sz[ l ][ m ] - luz * ys);

			const double yc = nm * C[ l ][ m ];
			Y[ base + m ]  = yc;
			Yx[ base + m ] = inv_r * (nm * Cx[ l ][ m ] - lux * yc);
			Yy[ base + m ] = inv_r * (nm * Cy[ l ][ m ] - luy * yc);
			Yz[ base + m ] = inv_r * (nm * Cz[ l ][ m ] - luz * yc);
		}
	}
}


// -----------------------------------------------------------------------------
// 6. Self-Contained ScaledFloat16 Codec (IEEE-754 binary16 + power-of-2 shift)
//    Format: 1 sign + 5 exponent (bias 15) + 10 mantissa bits, pre-multiplied
//    by 2^scale_exp before encoding and divided by 2^scale_exp on decoding.
// -----------------------------------------------------------------------------
static inline uint16_t encode_scaled_fp16( float val, const int scale_exp ) noexcept {
	if (val == 0.0f)
		return 0;

	val = std::ldexp( val, scale_exp );
	uint32_t u = 0;
	std::memcpy( &u, &val, sizeof(u) );

	const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
	int exp32 = (int)((u >> 23) & 0xFFu) - 127;
	uint32_t mant32 = u & 0x007FFFFFu;

	if (exp32 > 15) {
		// Clamp to max finite binary16 (65504.0) to avoid Inf on outliers
		return (uint16_t)(sign | 0x7BFFu);
	}
	if (exp32 < -24) {
		return sign; // Underflow to signed zero
	}
	if (exp32 < -14) {
		// Subnormal binary16
		const uint32_t full = 0x00800000u | mant32;
		const int shift = (-14 - exp32) + 13;
		const uint32_t half_ulp = 1u << (shift - 1);
		const uint32_t rem = full & ((1u << shift) - 1u);
		uint32_t sub = full >> shift;
		if ((rem > half_ulp) || ((rem == half_ulp) && (sub & 1u)))
			sub++;
		return (uint16_t)(sign | (uint16_t)sub);
	}

	// Normal binary16 with round-to-nearest-even
	const uint32_t rem = mant32 & 0x1FFFu;
	uint32_t m10 = mant32 >> 13;
	if ((rem > 0x1000u) || ((rem == 0x1000u) && (m10 & 1u))) {
		m10++;
		if (m10 == 0x0400u) {
			m10 = 0;
			exp32++;
			if (exp32 > 15)
				return (uint16_t)(sign | 0x7BFFu);
		}
	}
	const uint16_t e5 = (uint16_t)(exp32 + 15);
	return (uint16_t)(sign | (e5 << 10) | (uint16_t)m10);
}


static inline float decode_scaled_fp16( const uint16_t h, const int scale_exp ) noexcept {
	const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	const uint32_t e5   = (uint32_t)(h >> 10) & 0x1Fu;
	const uint32_t m10  = (uint32_t)(h & 0x03FFu);

	uint32_t u = 0;
	if (e5 == 0) {
		if (m10 == 0) {
			u = sign;
		} else {
			// Normalize subnormal
			int e = -14;
			uint32_t m = m10;
			while ((m & 0x0400u) == 0) {
				m <<= 1;
				e--;
			}
			m &= 0x03FFu;
			u = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
		}
	} else if (e5 == 31) {
		u = sign | 0x7F800000u | (m10 << 13);
	} else {
		u = sign | ((e5 + (127 - 15)) << 23) | (m10 << 13);
	}

	float val = 0.0f;
	std::memcpy( &val, &u, sizeof(val) );
	return (scale_exp != 0) ? std::ldexp( val, -scale_exp ) : val;
}


// Pick an optimal power-of-2 shift so max|x| * 2^scale_exp sits near 2^12 (zero overflow,
// maximum normal mantissa coverage for unit-norm eigenvectors whose entries are ~1/sqrt(D)).
static inline int choose_fp16_scale_exp( const float * data, const size_t n ) noexcept {
	float max_abs = 0.0f;
	for (size_t i = 0; i < n; i++) {
		const float a = std::fabs( data[ i ] );
		if (a > max_abs)
			max_abs = a;
	}
	if (max_abs <= 1.0e-30f)
		return 0;
	int e_max = 0;
	std::frexp( max_abs, &e_max );
	int shift = 13 - e_max;
	if (shift < -30) shift = -30;
	if (shift >  30) shift =  30;
	return shift;
}


// -----------------------------------------------------------------------------
// 7. Internal B2 Kernel, Workspace, and CXF_FastPotential::Impl Structures
// -----------------------------------------------------------------------------
static inline int fp_pair_block_id( const int s1, const int s2, const int nos ) noexcept {
	return s1 * nos - (s1 * (s1 - 1)) / 2 + (s2 - s1);
}


static inline size_t fp_b2_orig_col(
		const int n1, const int n2, const int l, const int n_radial, const int n_l
	) noexcept {
	const int pair_idx = n1 * n_radial - (n1 * (n1 - 1)) / 2 + (n2 - n1);
	return (size_t)pair_idx * (size_t)n_l + (size_t)l;
}


static inline int fp_padded_ld( const int n_cols ) noexcept {
	int ld = ((n_cols + 7) / 8) * 8;
	const int rem = ld & 511;
	if (rem <= 32)       ld += (40 - rem);
	else if (rem >= 480) ld += (512 - rem) + 40;
	return ld;
}


struct B2BlockMeta {
	int s1     = 0;
	int s2     = 0;
	int N1     = 0;
	int N2     = 0;
	int n_cols = 0; // (N1*(N1+1)/2)*n_l if s1==s2, else N1*N2*n_l
};


struct B2SpeciesModel {
	FastPotKernelRegime regime = FastPotKernelRegime::SpectralQ;

	int orig_rank       = 0;
	int kept_rank       = 0;
	int r64             = 0; // FP64 head modes (SpectralQ)
	int r32             = 0; // FP32/BF16 tail modes (SpectralQ)
	int n_total_blocks  = 0;
	int n_active_blocks = 0;

	bool   use_fp16_disk    = false;
	bool   use_bf16_compute = false;
	int8_t fp16_scale_exp   = 0;

	// Active pair block IDs in [0, n_blocks) (sorted ascending) and reverse lookup (-1 if dropped)
	std::vector<int> active_blocks;
	std::vector<int> blk_to_act; // [n_blocks]

	// --- Regime I: Exact two-sided block-sparse beta_s ---
	// Upper-triangular block pairs (bi <= bj) indexed by fp_pair_block_id(bi, bj, n_active_blocks).
	// Block (bi, bj) is column-major (n_cols(bi) x n_cols(bj)).
	bool beta_is_fp32 = false;
	std::vector<std::vector<double>> beta_d;
	std::vector<std::vector<float>>  beta_f;

	// --- Regime II: Orthonormal spectral factorization beta_s = Q64 L64 Q64^T + Q32 L32 Q32^T ---
	std::vector<double> lam64; // [r64]
	std::vector<double> lam32; // [r32]
	// Indexed by active block bi in [0, n_active_blocks):
	std::vector<std::vector<double>>   Q64; // (n_cols x r64), col-major FP64
	std::vector<std::vector<float>>    Q32; // (n_cols x r32), col-major FP32
	std::vector<std::vector<uint16_t>> Q16; // (n_cols x r32), col-major BF16 (when use_bf16_compute)

	// --- Regime III: Block-sparse dual E_sub_T (extensible to power >= 3 / ultra-sparse) ---
	int n_sparse = 0;
	std::vector<double> inv_ni;
	std::vector<double> sa;
	std::vector<std::vector<int>>    e_rows;  // [n_active_blocks]
	std::vector<std::vector<double>> E_sub_T; // [n_active_blocks], (n_cols x mb), col-major FP64

	size_t ram_bytes() const {
		size_t b = 0;
		for (size_t i = 0; i < beta_d.size(); i++) b += beta_d[ i ].size() * sizeof(double);
		for (size_t i = 0; i < beta_f.size(); i++) b += beta_f[ i ].size() * sizeof(float);
		b += lam64.size() * sizeof(double) + lam32.size() * sizeof(double);
		for (size_t i = 0; i < Q64.size(); i++) b += Q64[ i ].size() * sizeof(double);
		for (size_t i = 0; i < Q32.size(); i++) b += Q32[ i ].size() * sizeof(float);
		for (size_t i = 0; i < Q16.size(); i++) b += Q16[ i ].size() * sizeof(uint16_t);
		for (size_t i = 0; i < E_sub_T.size(); i++) b += E_sub_T[ i ].size() * sizeof(double);
		return b;
	}

	size_t est_file_bytes() const {
		size_t b = 128; // metadata overhead
		if (regime == FastPotKernelRegime::BlockBeta) {
			for (size_t i = 0; i < beta_d.size(); i++)
				b += beta_d[ i ].size() * (use_fp16_disk ? sizeof(uint16_t) : sizeof(double));
			for (size_t i = 0; i < beta_f.size(); i++)
				b += beta_f[ i ].size() * (use_fp16_disk ? sizeof(uint16_t) : sizeof(float));
		} else if (regime == FastPotKernelRegime::SpectralQ) {
			b += (lam64.size() + lam32.size()) * sizeof(double);
			for (size_t i = 0; i < Q64.size(); i++)
				b += Q64[ i ].size() * sizeof(double);
			const size_t tail_elem_sz = (use_fp16_disk || use_bf16_compute) ? sizeof(uint16_t) : sizeof(float);
			for (size_t i = 0; i < Q32.size(); i++)
				b += Q32[ i ].size() * tail_elem_sz;
			if (Q32.empty()) {
				for (size_t i = 0; i < Q16.size(); i++)
					b += Q16[ i ].size() * sizeof(uint16_t);
			}
		} else if (regime == FastPotKernelRegime::BlockSparseE) {
			b += (inv_ni.size() + sa.size()) * sizeof(double);
			for (size_t i = 0; i < E_sub_T.size(); i++)
				b += e_rows[ i ].size() * sizeof(int) + E_sub_T[ i ].size() * sizeof(double);
		}
		return b;
	}
};


struct FastPotKernel {
	FastPotDescKind desc_kind = FastPotDescKind::Unknown;
	int    power       = 2;
	double sigma       = 0.0;
	int    nos         = 0;
	int    lmax        = 0;
	int    n_l         = 0;
	int    n_harmonics = 0;
	int    n_radial    = 0;
	int    n_blocks    = 0;
	int    n_desc      = 0;
	double max_rcut    = 0.0;

	std::vector<int>    nbas_rad; // [nos]
	std::vector<int>    rad_off;  // [nos + 1]
	std::vector<int>    bond_off; // [nos + 1] = rad_off[sp] * n_harmonics
	std::vector<double> cutoffs;  // [nos * nos], row-major (s_central * nos + s_neigh)

	RadialSplineTable           spline;
	std::vector<B2BlockMeta>    b2_blocks;
	std::vector<B2SpeciesModel> b2_species;

	size_t ram_bytes() const {
		size_t b = spline.memory_bytes();
		for (size_t s = 0; s < b2_species.size(); s++)
			b += b2_species[ s ].ram_bytes();
		return b;
	}

	size_t est_file_bytes() const {
		size_t b = 256 + cutoffs.size() * sizeof(double) + nbas_rad.size() * sizeof(int);
		for (size_t s = 0; s < b2_species.size(); s++)
			b += b2_species[ s ].est_file_bytes();
		return b;
	}
};


struct FastPotWorkspace {
	// Persistent reusable buffers across MD steps (zero per-step heap allocs)
	AlignedBuffer<double>   sbv_buf;        // [n_atoms * n_bond], col-major per atom
	AlignedBuffer<double>   w_bond_buf;     // [n_atoms * n_bond], col-major per atom
	AlignedBuffer<double>   thr_forces_buf; // [use_threads * 3 * n_force_atoms]
	AlignedBuffer<double>   z64_buf;        // [total_z64]
	AlignedBuffer<float>    z32_buf;        // [total_z32]
	AlignedBuffer<double>   norm_sq_buf;    // [n_atoms]
	AlignedBuffer<double>   inv_norm_buf;   // [n_atoms]
	AlignedBuffer<double>   energy_buf;     // [n_atoms]
	AlignedBuffer<double>   c2_buf;         // [n_atoms]
	AlignedBuffer<uint64_t> sbv_mask_buf;   // [n_atoms]
	AlignedBuffer<double>   beta_s_buf;     // packed block S (Regime I)
	AlignedBuffer<double>   beta_v_buf;     // packed block V (Regime I)
	AlignedBuffer<float>    beta_sf_buf;    // packed block S FP32 (Regime I rough)
	AlignedBuffer<float>    beta_vf_buf;    // packed block V FP32 (Regime I rough)

	// Reusable internal neighbor list for predict_from_positions()
	std::vector<int>    nl_offsets;
	std::vector<int>    nl_indices;
	std::vector<int>    nl_species;
	std::vector<double> nl_r;
	std::vector<double> nl_x;
	std::vector<double> nl_y;
	std::vector<double> nl_z;
};


} // anonymous namespace


struct CXF_FastPotential::Impl {

#ifdef CXF_FASTPOT_WITH_FLARE
	CPKInstance & m_IN;
	explicit Impl( CPKInstance & inst ) : m_IN( inst ) {}
#else
	Impl() = default;
#endif

	bool loaded = false;
	int  nos    = 0;
	double max_cutoff_val = 0.0;

	std::vector<int>           species_Z;
	std::vector<FastPotKernel> kernels;
	FastPotWorkspace           ws;
	FastPotBuildReport         last_report;

	void clear() {
		loaded         = false;
		nos            = 0;
		max_cutoff_val = 0.0;
		kernels.clear();
		last_report    = FastPotBuildReport();
	}
};









// =============================================================================
// cxf_fast_potential.cpp — Part 3 of 4:
//   FLARE Integration Bridge — B2 Model Extraction, Spectral Factorization,
//   Data-Weighted force_tol Compression & Regime Selection
//   (Appends directly after CXF_FastPotential::Impl from Part 2)
// =============================================================================

#ifdef CXF_FASTPOT_WITH_FLARE

namespace {


struct B2SpeciesSpectrum {
	int s         = 0;
	int n_sparse  = 0;
	int n_valid   = 0;
	int d_act     = 0;
	int orig_rank = 0;

	std::vector<int> active_blocks; // original block IDs present in sparse set
	std::vector<int> blk_row_off;   // [active_blocks.size() + 1] inside d_act

	// If has_direct_beta is true (d_act <= n_valid, exact BlockBeta fast path),
	// beta_direct holds the exact (d_act x d_act) matrix directly without eigensolve.
	bool            has_direct_beta = false;
	Eigen::MatrixXd beta_direct;

	// Spectral representation: beta_act = (Q_basis * V_eig) * diag(lam) * (Q_basis * V_eig)^T
	// If has_v is false (d_act <= n_valid with eigensolve), Q_basis already holds Q_eig.
	bool                has_v = false;
	Eigen::MatrixXd     Q_basis; // (d_act x basis_cols)
	Eigen::MatrixXd     V_eig;   // (basis_cols x basis_cols) if has_v
	std::vector<double> lam;     // [orig_rank]
	std::vector<double> amp_sq;  // [orig_rank] mean_i (q_m^T d_hat_i)^2 over valid sparse envs
};


static void extract_b2_metadata_and_splines(
		CPKInstance & inst,
		const CXF_B2 * b2,
		const double sigma,
		const int power,
		const int spline_grid_points,
		FastPotKernel & kern
	) {

	const std::vector<int> & cfg = b2->m_descriptor_settings;
	if ((cfg.size() < 3) || ((int)b2->m_nbas_rad.size() != cfg[ 0 ])) {
		FP_ERR( inst, "\nCXF_FastPotential: Error: B2 descriptor requires settings (nos, N, lmax) and m_nbas_rad[nos].\n\n" );
		FP_ABORT();
	}

	const int nos  = cfg[ 0 ];
	const int lmax = cfg[ 2 ];
	if ((nos <= 0) || (nos > 64)) {
		FP_ERR( inst, "\nCXF_FastPotential: Error: B2 requires 1 <= nos <= 64 (found %d).\n\n", nos );
		FP_ABORT();
	}
	if ((lmax < 0) || (lmax > kMaxRealYL)) {
		FP_ERR( inst, "\nCXF_FastPotential: Error: B2 lmax=%d exceeds supported max %d.\n\n", lmax, kMaxRealYL );
		FP_ABORT();
	}

	kern.desc_kind   = FastPotDescKind::B2;
	kern.power       = power;
	kern.sigma       = sigma;
	kern.nos         = nos;
	kern.lmax        = lmax;
	kern.n_l         = lmax + 1;
	kern.n_harmonics = kern.n_l * kern.n_l;
	kern.n_blocks    = nos * (nos + 1) / 2;
	kern.nbas_rad    = b2->m_nbas_rad;

	kern.rad_off.assign( (size_t)nos + 1, 0 );
	kern.bond_off.assign( (size_t)nos + 1, 0 );
	for (int sp = 0; sp < nos; sp++) {
		if ((kern.nbas_rad[ sp ] < 0) || (kern.nbas_rad[ sp ] > kMaxRadN)) {
			FP_ERR( inst, "\nCXF_FastPotential: Error: m_nbas_rad[%d]=%d out of range [0, %d].\n\n",
				sp, kern.nbas_rad[ sp ], kMaxRadN );
			FP_ABORT();
		}
		kern.rad_off[ sp + 1 ]  = kern.rad_off[ sp ] + kern.nbas_rad[ sp ];
		kern.bond_off[ sp + 1 ] = kern.rad_off[ sp + 1 ] * kern.n_harmonics;
	}
	kern.n_radial = kern.rad_off[ nos ];
	kern.n_desc   = (kern.n_radial * (kern.n_radial + 1) / 2) * kern.n_l;

	// Build species-pair block metadata matching B2PredCache
	kern.b2_blocks.resize( (size_t)kern.n_blocks );
	for (int s1 = 0; s1 < nos; s1++) {
		const int N1 = kern.nbas_rad[ s1 ];
		for (int s2 = s1; s2 < nos; s2++) {
			const int N2 = kern.nbas_rad[ s2 ];
			const int b  = fp_pair_block_id( s1, s2, nos );
			B2BlockMeta & bm = kern.b2_blocks[ b ];
			bm.s1 = s1;
			bm.s2 = s2;
			bm.N1 = N1;
			bm.N2 = N2;
			if ((N1 == 0) || (N2 == 0))
				bm.n_cols = 0;
			else if (s1 == s2)
				bm.n_cols = (N1 * (N1 + 1) / 2) * kern.n_l;
			else
				bm.n_cols = N1 * N2 * kern.n_l;
		}
	}

	// Extract per-pair cutoffs, radial basis, and Agnesi parameters
	const CutoffKind ckind = parse_cutoff_kind( b2->m_cutoff_function );
	const RadialKind rkind = parse_radial_kind( b2->m_radial_basis, b2->m_agnesi_params.enabled );
	if (ckind == CutoffKind::Unknown) {
		FP_ERR( inst, "\nCXF_FastPotential: Error: Unknown cutoff function \"%s\".\n\n", b2->m_cutoff_function.c_str() );
		FP_ABORT();
	}
	if (rkind == RadialKind::Unknown) {
		FP_ERR( inst, "\nCXF_FastPotential: Error: Unknown radial basis \"%s\".\n\n", b2->m_radial_basis.c_str() );
		FP_ABORT();
	}

	kern.cutoffs.assign( (size_t)nos * (size_t)nos, 0.0 );
	kern.max_rcut = 0.0;
	std::vector<RadialPairParams> pair_params( (size_t)nos * (size_t)nos );

	for (int s_c = 0; s_c < nos; s_c++) {
		for (int s_n = 0; s_n < nos; s_n++) {
			const double rcut = b2->m_cutoffs( s_c, s_n );
			kern.cutoffs[ (size_t)s_c * (size_t)nos + (size_t)s_n ] = rcut;
			if (rcut > kern.max_rcut)
				kern.max_rcut = rcut;

			RadialPairParams & pp = pair_params[ (size_t)s_c * (size_t)nos + (size_t)s_n ];
			pp.radial_kind = rkind;
			pp.cutoff_kind = ckind;
			pp.rcut        = rcut;
			pp.N           = kern.nbas_rad[ s_n ];

			pp.n_cut_hyps = (int)std::min<size_t>( 2, b2->m_cutoff_hyps.size() );
			for (int k = 0; k < pp.n_cut_hyps; k++)
				pp.cut_hyps[ k ] = b2->m_cutoff_hyps[ k ];

			if (b2->m_agnesi_params.enabled) {
				pp.n_rad_hyps    = 6;
				pp.rad_hyps[ 0 ] = b2->m_agnesi_params.r0( s_c, s_n );
				pp.rad_hyps[ 1 ] = b2->m_agnesi_params.y_rc( s_c, s_n );
				pp.rad_hyps[ 2 ] = b2->m_agnesi_params.inv_span( s_c, s_n );
				pp.rad_hyps[ 3 ] = b2->m_agnesi_params.p;
				pp.rad_hyps[ 4 ] = b2->m_agnesi_params.q;
				pp.rad_hyps[ 5 ] = b2->m_agnesi_params.a;
			} else {
				pp.n_rad_hyps = (int)std::min<size_t>( 6, b2->m_radial_hyps.size() );
				for (int k = 0; k < pp.n_rad_hyps; k++)
					pp.rad_hyps[ k ] = b2->m_radial_hyps[ k ];
				// Matches single_bond_multiple_cutoffs(): radial_hyps[1] = rcut
				if (pp.n_rad_hyps >= 2)
					pp.rad_hyps[ 1 ] = rcut;
			}
		}
	}

	kern.spline.build( nos, pair_params, spline_grid_points );
}


static void compute_b2_species_spectrum(
		CPKInstance & inst,
		const CXF_ClusterDescriptor & envs,
		const FastPotKernel & kern,
		const double sig_sq,
		const double * alpha_k,
		const int s,
		const FastPotBuildOptions & opts,
		B2SpeciesSpectrum & spec
	) {

	#ifdef CXF_FASTPOT_PROFILE
		const double t0 = fp_wtime();
	#endif

	spec = B2SpeciesSpectrum();
	spec.s = s;

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & E = envs.m_descriptors[ s ];
		const CPKCustomFloat_DescVals * E_ptr = E.GetRawPointer_CM_Const();
	#else
		const CPKLAMatrixD & E = envs.m_descriptors[ s ];
		const double * E_ptr = E.GetRawPointer_CM_Const();
	#endif

	const int n_sp = E.GetRows();
	const int n_c  = E.GetCols();
	spec.n_sparse  = n_sp;

	if ((n_sp == 0) || (n_c == 0))
		return;

	if (n_c != kern.n_desc) {
		FP_ERR( inst, "\nCXF_FastPotential: Error: B2 sparse descriptor column count (%d) != expected (%d).\n\n",
			n_c, kern.n_desc );
		FP_ABORT();
	}

	// Collect valid sparse rows (norm >= kEmptyNorm) and GP weights a_i = sig_sq * alpha_i
	const int c_sparse = envs.m_cumulative_type_count[ s ];
	const double * en  = envs.m_descriptor_norms[ s ].GetRawPointer_Const();

	std::vector<int>    valid_rows;
	std::vector<double> inv_ni;
	std::vector<double> a_vec;
	valid_rows.reserve( (size_t)n_sp );
	inv_ni.reserve( (size_t)n_sp );
	a_vec.reserve( (size_t)n_sp );

	for (int i = 0; i < n_sp; i++) {
		if (en[ i ] >= kEmptyNorm) {
			valid_rows.push_back( i );
			inv_ni.push_back( 1.0 / en[ i ] );
			a_vec.push_back( sig_sq * alpha_k[ c_sparse + i ] );
		}
	}

	const int n_valid = (int)valid_rows.size();
	spec.n_valid      = n_valid;
	if (n_valid == 0)
		return;

	// Precompute original column indices for every species-pair block & detect active blocks
	const int nos      = kern.nos;
	const int n_blocks = kern.n_blocks;
	const int n_radial = kern.n_radial;
	const int n_l      = kern.n_l;
	const size_t ld_E  = (size_t)n_sp;

	std::vector<std::vector<int>> blk_orig_cols( (size_t)n_blocks );
	std::vector<uint8_t> blk_active( (size_t)n_blocks, 0 );

	FP_OMP( parallel for schedule(dynamic, 1) )
	for (int b = 0; b < n_blocks; b++) {
		const B2BlockMeta & bm = kern.b2_blocks[ b ];
		if (bm.n_cols == 0)
			continue;

		std::vector<int> & cols = blk_orig_cols[ b ];
		cols.reserve( (size_t)bm.n_cols );
		const int r1_off = kern.rad_off[ bm.s1 ];
		const int r2_off = kern.rad_off[ bm.s2 ];

		if (bm.s1 == bm.s2) {
			for (int n1_loc = 0; n1_loc < bm.N1; n1_loc++) {
				const int n1 = r1_off + n1_loc;
				for (int n2_loc = n1_loc; n2_loc < bm.N1; n2_loc++) {
					const int n2 = r2_off + n2_loc;
					for (int l = 0; l < n_l; l++)
						cols.push_back( (int)fp_b2_orig_col( n1, n2, l, n_radial, n_l ) );
				}
			}
		} else {
			for (int n1_loc = 0; n1_loc < bm.N1; n1_loc++) {
				const int n1 = r1_off + n1_loc;
				for (int n2_loc = 0; n2_loc < bm.N2; n2_loc++) {
					const int n2 = r2_off + n2_loc;
					for (int l = 0; l < n_l; l++)
						cols.push_back( (int)fp_b2_orig_col( n1, n2, l, n_radial, n_l ) );
				}
			}
		}

		bool any_nz = false;
		for (int c = 0; (c < bm.n_cols) && !any_nz; c++) {
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKCustomFloat_DescVals * src = E_ptr + (size_t)cols[ c ] * ld_E;
				for (int v = 0; v < n_valid; v++) {
					if ((double)src[ valid_rows[ v ] ] != 0.0) {
						any_nz = true;
						break;
					}
				}
			#else
				const double * src = E_ptr + (size_t)cols[ c ] * ld_E;
				for (int v = 0; v < n_valid; v++) {
					if (src[ valid_rows[ v ] ] != 0.0) {
						any_nz = true;
						break;
					}
				}
			#endif
		}
		if (any_nz)
			blk_active[ b ] = 1;
	}

	spec.blk_row_off.push_back( 0 );
	for (int b = 0; b < n_blocks; b++) {
		if (blk_active[ b ]) {
			spec.active_blocks.push_back( b );
			spec.blk_row_off.push_back( spec.blk_row_off.back() + kern.b2_blocks[ b ].n_cols );
		}
	}

	const int d_act = spec.blk_row_off.back();
	spec.d_act      = d_act;
	if (d_act == 0)
		return;

	// Assemble normalized compact sparse descriptor matrix E_hat (d_act x n_valid), col-major
	Eigen::MatrixXd E_hat( d_act, n_valid );
	const int n_act_blk = (int)spec.active_blocks.size();

	FP_OMP( parallel for schedule(dynamic, 1) )
	for (int bi = 0; bi < n_act_blk; bi++) {
		const int b      = spec.active_blocks[ bi ];
		const int row0   = spec.blk_row_off[ bi ];
		const int n_cols = kern.b2_blocks[ b ].n_cols;
		const std::vector<int> & cols = blk_orig_cols[ b ];

		for (int c = 0; c < n_cols; c++) {
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKCustomFloat_DescVals * src = E_ptr + (size_t)cols[ c ] * ld_E;
				for (int v = 0; v < n_valid; v++)
					E_hat( row0 + c, v ) = (double)src[ valid_rows[ v ] ] * inv_ni[ v ];
			#else
				const double * src = E_ptr + (size_t)cols[ c ] * ld_E;
				for (int v = 0; v < n_valid; v++)
					E_hat( row0 + c, v ) = src[ valid_rows[ v ] ] * inv_ni[ v ];
			#endif
		}
	}

	#ifdef CXF_FASTPOT_PROFILE
		const double t1 = fp_wtime();
	#endif

	// Direct beta_s fast path when d_act <= n_valid and no spectral pruning is requested
	const double active_frac  = (nos <= 2) ? 1.0 : 0.55;
	const size_t beta_bytes   = ((size_t)d_act * (size_t)(d_act + 1) / 2) * sizeof(double);
	const bool want_direct_beta =
		(opts.force_tol <= 0.0) &&
		(d_act <= n_valid) &&
		(opts.force_regime != FastPotKernelRegime::SpectralQ) &&
		((opts.force_regime == FastPotKernelRegime::BlockBeta) ||
		 (((double)d_act * active_frac < (double)n_valid) && (beta_bytes <= (size_t)128 * 1024 * 1024)));

	if (want_direct_beta) {
		Eigen::MatrixXd Ea( d_act, n_valid );
		FP_OMP( parallel for schedule(static) )
		for (int v = 0; v < n_valid; v++)
			Ea.col( v ) = E_hat.col( v ) * a_vec[ v ];

		spec.beta_direct.resize( d_act, d_act );
		fp_gemm_d(
			false, true, d_act, d_act, n_valid,
			1.0, Ea.data(), d_act, E_hat.data(), d_act,
			0.0, spec.beta_direct.data(), d_act
		);
		spec.beta_direct     = 0.5 * (spec.beta_direct + spec.beta_direct.transpose());
		spec.has_direct_beta = true;
		spec.orig_rank       = d_act;

		#ifdef CXF_FASTPOT_PROFILE
			const double t2 = fp_wtime();
			FP_PRINTF( inst, "  [FastPot Build sp=%d] direct Beta: d_act=%d M=%d | assemble=%.1f ms  gemm=%.1f ms\n",
				s, d_act, n_valid, (t1 - t0) * 1e3, (t2 - t1) * 1e3 );
		#endif
		return;
	}

	// Spectral factorization path
	if (d_act <= n_valid) {
		Eigen::MatrixXd Ea( d_act, n_valid );
		FP_OMP( parallel for schedule(static) )
		for (int v = 0; v < n_valid; v++)
			Ea.col( v ) = E_hat.col( v ) * a_vec[ v ];

		Eigen::MatrixXd B( d_act, d_act );
		fp_gemm_d(
			false, true, d_act, d_act, n_valid,
			1.0, Ea.data(), d_act, E_hat.data(), d_act,
			0.0, B.data(), d_act
		);
		B = 0.5 * (B + B.transpose());

		#ifdef CXF_FASTPOT_PROFILE
			const double t2 = fp_wtime();
		#endif

		spec.has_v     = false;
		spec.orig_rank = d_act;
		spec.lam.resize( (size_t)d_act );
		spec.amp_sq.assign( (size_t)d_act, 0.0 );

		#ifdef CXF_FASTPOT_USE_LAPACKE
			spec.Q_basis = B;
			const lapack_int info_ev = LAPACKE_dsyevd(
				LAPACK_COL_MAJOR, 'V', 'U',
				(lapack_int)d_act, spec.Q_basis.data(), (lapack_int)d_act,
				spec.lam.data()
			);
			if (info_ev != 0) {
				Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es( B );
				spec.Q_basis = es.eigenvectors();
				const Eigen::VectorXd & ev = es.eigenvalues();
				for (int m = 0; m < d_act; m++)
					spec.lam[ m ] = ev( m );
			}
		#else
			Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es( B );
			spec.Q_basis = es.eigenvectors();
			const Eigen::VectorXd & ev = es.eigenvalues();
			for (int m = 0; m < d_act; m++)
				spec.lam[ m ] = ev( m );
		#endif

		Eigen::MatrixXd Z_sp( d_act, n_valid );
		fp_gemm_d(
			true, false, d_act, n_valid, d_act,
			1.0, spec.Q_basis.data(), d_act, E_hat.data(), d_act,
			0.0, Z_sp.data(), d_act
		);

		const double inv_m = 1.0 / (double)n_valid;
		FP_OMP( parallel for schedule(static) )
		for (int m = 0; m < d_act; m++) {
			double sq = 0.0;
			for (int v = 0; v < n_valid; v++) {
				const double z = Z_sp( m, v );
				sq += z * z;
			}
			spec.amp_sq[ m ] = sq * inv_m;
		}

		#ifdef CXF_FASTPOT_PROFILE
			const double t3 = fp_wtime();
			FP_PRINTF( inst, "  [FastPot Build sp=%d] small-D eig: d_act=%d M=%d | assemble=%.1f  B=%.1f  eig+Z=%.1f ms\n",
				s, d_act, n_valid, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3 );
		#endif

	} else {
		// Standard large-D path: thin Householder QR (d_act x n_valid) -> M x M symmetric eig
		Eigen::MatrixXd R = Eigen::MatrixXd::Zero( n_valid, n_valid );

		#ifdef CXF_FASTPOT_USE_LAPACKE
			spec.Q_basis = std::move( E_hat );
			std::vector<double> tau( (size_t)n_valid, 0.0 );
			const lapack_int info_qr = LAPACKE_dgeqrf(
				LAPACK_COL_MAJOR,
				(lapack_int)d_act, (lapack_int)n_valid,
				spec.Q_basis.data(), (lapack_int)d_act,
				tau.data()
			);
			if (info_qr != 0) {
				FP_ERR( inst, "\nCXF_FastPotential: Error: LAPACKE_dgeqrf failed (info=%d).\n\n", (int)info_qr );
				FP_ABORT();
			}
			for (int c = 0; c < n_valid; c++) {
				std::memcpy(
					R.col( c ).data(),
					spec.Q_basis.col( c ).data(),
					(size_t)(c + 1) * sizeof(double)
				);
			}
			const lapack_int info_q = LAPACKE_dorgqr(
				LAPACK_COL_MAJOR,
				(lapack_int)d_act, (lapack_int)n_valid, (lapack_int)n_valid,
				spec.Q_basis.data(), (lapack_int)d_act,
				tau.data()
			);
			if (info_q != 0) {
				FP_ERR( inst, "\nCXF_FastPotential: Error: LAPACKE_dorgqr failed (info=%d).\n\n", (int)info_q );
				FP_ABORT();
			}
		#else
			Eigen::HouseholderQR<Eigen::MatrixXd> qr( E_hat );
			R.triangularView<Eigen::Upper>() = qr.matrixQR().topRows( n_valid ).triangularView<Eigen::Upper>();
			spec.Q_basis = qr.householderQ() * Eigen::MatrixXd::Identity( d_act, n_valid );
		#endif

		#ifdef CXF_FASTPOT_PROFILE
			const double t2 = fp_wtime();
		#endif

		Eigen::MatrixXd Ra( n_valid, n_valid );
		FP_OMP( parallel for schedule(static) )
		for (int v = 0; v < n_valid; v++)
			Ra.col( v ) = R.col( v ) * a_vec[ v ];

		Eigen::MatrixXd B( n_valid, n_valid );
		fp_gemm_d(
			false, true, n_valid, n_valid, n_valid,
			1.0, Ra.data(), n_valid, R.data(), n_valid,
			0.0, B.data(), n_valid
		);
		B = 0.5 * (B + B.transpose());

		spec.has_v     = true;
		spec.orig_rank = n_valid;
		spec.lam.resize( (size_t)n_valid );
		spec.amp_sq.assign( (size_t)n_valid, 0.0 );

		#ifdef CXF_FASTPOT_USE_LAPACKE
			spec.V_eig = B;
			const lapack_int info_ev = LAPACKE_dsyevd(
				LAPACK_COL_MAJOR, 'V', 'U',
				(lapack_int)n_valid, spec.V_eig.data(), (lapack_int)n_valid,
				spec.lam.data()
			);
			if (info_ev != 0) {
				Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es( B );
				spec.V_eig = es.eigenvectors();
				const Eigen::VectorXd & ev = es.eigenvalues();
				for (int m = 0; m < n_valid; m++)
					spec.lam[ m ] = ev( m );
			}
		#else
			Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es( B );
			spec.V_eig = es.eigenvectors();
			const Eigen::VectorXd & ev = es.eigenvalues();
			for (int m = 0; m < n_valid; m++)
				spec.lam[ m ] = ev( m );
		#endif

		Eigen::MatrixXd Z_sp( n_valid, n_valid );
		fp_gemm_d(
			true, false, n_valid, n_valid, n_valid,
			1.0, spec.V_eig.data(), n_valid, R.data(), n_valid,
			0.0, Z_sp.data(), n_valid
		);

		const double inv_m = 1.0 / (double)n_valid;
		FP_OMP( parallel for schedule(static) )
		for (int m = 0; m < n_valid; m++) {
			double sq = 0.0;
			for (int v = 0; v < n_valid; v++) {
				const double z = Z_sp( m, v );
				sq += z * z;
			}
			spec.amp_sq[ m ] = sq * inv_m;
		}

		#ifdef CXF_FASTPOT_PROFILE
			const double t3 = fp_wtime();
			FP_PRINTF( inst, "  [FastPot Build sp=%d] QR+eig: d_act=%d M=%d | assemble=%.1f  QR=%.1f  eig+Z=%.1f ms\n",
				s, d_act, n_valid, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3 );
		#endif
	}
}


static void pack_b2_species_model(
		CPKInstance & inst,
		const B2SpeciesSpectrum & spec,
		const FastPotKernel & kern,
		const FastPotBuildOptions & opts,
		const double kappa,
		B2SpeciesModel & out
	) {

	out = B2SpeciesModel();
	out.orig_rank      = spec.orig_rank;
	out.n_total_blocks = (int)spec.active_blocks.size();
	out.blk_to_act.assign( (size_t)kern.n_blocks, -1 );

	if ((spec.d_act == 0) || (spec.orig_rank == 0))
		return;

	const int n_orig_blk = (int)spec.active_blocks.size();

	// Fast path: direct exact BlockBeta (already assembled in spec.beta_direct)
	if (spec.has_direct_beta) {
		out.regime          = FastPotKernelRegime::BlockBeta;
		out.kept_rank       = spec.orig_rank;
		out.n_active_blocks = n_orig_blk;
		out.active_blocks   = spec.active_blocks;
		for (int bi = 0; bi < n_orig_blk; bi++)
			out.blk_to_act[ out.active_blocks[ bi ] ] = bi;

		const int n_pairs = n_orig_blk * (n_orig_blk + 1) / 2;
		out.beta_is_fp32  = false;
		out.beta_d.resize( (size_t)n_pairs );

		for (int bi = 0; bi < n_orig_blk; bi++) {
			const int row0 = spec.blk_row_off[ bi ];
			const int nr   = spec.blk_row_off[ bi + 1 ] - row0;
			for (int bj = bi; bj < n_orig_blk; bj++) {
				const int col0 = spec.blk_row_off[ bj ];
				const int nc   = spec.blk_row_off[ bj + 1 ] - col0;
				const int pid  = fp_pair_block_id( bi, bj, n_orig_blk );
				std::vector<double> & dst = out.beta_d[ pid ];
				dst.resize( (size_t)nr * (size_t)nc );
				for (int c = 0; c < nc; c++) {
					std::memcpy(
						dst.data() + (size_t)c * (size_t)nr,
						spec.beta_direct.col( col0 + c ).data() + row0,
						(size_t)nr * sizeof(double)
					);
				}
			}
		}
		return;
	}

	// 1. Score & select eigenmodes
	const int orig_rank    = spec.orig_rank;
	const bool rough_mode  = (opts.force_tol > 0.0);
	constexpr double eps_ood = 1.0e-3;

	struct ModeEntry {
		int    idx;
		double lam;
		double abs_lam;
		double score; // data-weighted RMS adjoint impact s_m
	};

	std::vector<ModeEntry> modes( (size_t)orig_rank );
	for (int m = 0; m < orig_rank; m++) {
		const double lm  = spec.lam[ m ];
		const double alm = std::fabs( lm );
		const double sm  = 2.0 * alm * std::sqrt( spec.amp_sq[ m ] + eps_ood * eps_ood );
		modes[ m ] = { m, lm, alm, sm };
	}

	std::vector<ModeEntry> kept_modes;
	kept_modes.reserve( (size_t)orig_rank );

	if (!rough_mode) {
		// High-accuracy mode: sort by descending |lambda|, keep |lambda| >= eig_abs_tol
		std::sort( modes.begin(), modes.end(), []( const ModeEntry & a, const ModeEntry & b ) {
			return a.abs_lam > b.abs_lam;
		} );
		for (int m = 0; m < orig_rank; m++) {
			if (modes[ m ].abs_lam >= opts.eig_abs_tol)
				kept_modes.push_back( modes[ m ] );
		}
	} else {
		// Adaptive rough mode: sort by descending data-weighted impact s_m
		std::sort( modes.begin(), modes.end(), []( const ModeEntry & a, const ModeEntry & b ) {
			return a.score > b.score;
		} );
		const double rank_budget = 0.85 * opts.force_tol;
		const double budget_sq   = (rank_budget / std::max( kappa, 1.0e-6 ))
								 * (rank_budget / std::max( kappa, 1.0e-6 ));
		double dropped_sq = 0.0;
		int keep_count = orig_rank;
		for (int m = orig_rank - 1; m >= 1; m--) {
			const double s2 = modes[ m ].score * modes[ m ].score;
			if (dropped_sq + s2 <= budget_sq) {
				dropped_sq += s2;
				keep_count = m;
			} else {
				break;
			}
		}
		for (int m = 0; m < keep_count; m++)
			kept_modes.push_back( modes[ m ] );
	}

	if (kept_modes.empty())
		kept_modes.push_back( modes[ 0 ] );

	const int r_kept = (int)kept_modes.size();

	// 2. Form kept eigenvectors Q_kept (d_act x r_kept) in FP64
	Eigen::MatrixXd Q_kept( spec.d_act, r_kept );
	if (spec.has_v) {
		Eigen::MatrixXd V_kept( orig_rank, r_kept );
		for (int k = 0; k < r_kept; k++)
			V_kept.col( k ) = spec.V_eig.col( kept_modes[ k ].idx );

		fp_gemm_d(
			false, false, spec.d_act, r_kept, orig_rank,
			1.0, spec.Q_basis.data(), spec.d_act, V_kept.data(), orig_rank,
			0.0, Q_kept.data(), spec.d_act
		);
	} else {
		for (int k = 0; k < r_kept; k++)
			Q_kept.col( k ) = spec.Q_basis.col( kept_modes[ k ].idx );
	}

	// 3. Optional weak species-pair block pruning (rough mode only; preserves symmetry)
	std::vector<int> kept_blk_pos;
	kept_blk_pos.reserve( (size_t)n_orig_blk );

	if (rough_mode && (n_orig_blk > 1)) {
		struct BlkImpact {
			int    bi;
			double impact_sq;
		};
		std::vector<BlkImpact> bimp( (size_t)n_orig_blk );

		FP_OMP( parallel for schedule(dynamic, 1) )
		for (int bi = 0; bi < n_orig_blk; bi++) {
			const int row0 = spec.blk_row_off[ bi ];
			const int nr   = spec.blk_row_off[ bi + 1 ] - row0;
			double imp = 0.0;
			for (int k = 0; k < r_kept; k++) {
				const double * qcol = Q_kept.col( k ).data() + row0;
				double nsq = 0.0;
				for (int r = 0; r < nr; r++)
					nsq += qcol[ r ] * qcol[ r ];
				const double sk = kept_modes[ k ].score;
				imp += 4.0 * sk * sk * nsq;
			}
			bimp[ bi ] = { bi, imp };
		}

		std::sort( bimp.begin(), bimp.end(), []( const BlkImpact & a, const BlkImpact & b ) {
			return a.impact_sq < b.impact_sq;
		} );

		const double blk_budget = 0.35 * opts.force_tol;
		const double blk_bud_sq = (blk_budget / std::max( kappa, 1.0e-6 ))
								* (blk_budget / std::max( kappa, 1.0e-6 ));
		std::vector<uint8_t> keep_bi( (size_t)n_orig_blk, 1 );
		double dropped_blk_sq = 0.0;
		int kept_cnt = n_orig_blk;

		for (int i = 0; (i < n_orig_blk) && (kept_cnt > 1); i++) {
			if (dropped_blk_sq + bimp[ i ].impact_sq <= blk_bud_sq) {
				dropped_blk_sq += bimp[ i ].impact_sq;
				keep_bi[ bimp[ i ].bi ] = 0;
				kept_cnt--;
			} else {
				break;
			}
		}

		for (int bi = 0; bi < n_orig_blk; bi++)
			if (keep_bi[ bi ])
				kept_blk_pos.push_back( bi );
	} else {
		for (int bi = 0; bi < n_orig_blk; bi++)
			kept_blk_pos.push_back( bi );
	}

	const int n_kept_blk = (int)kept_blk_pos.size();
	int d_kept = 0;
	out.active_blocks.resize( (size_t)n_kept_blk );
	for (int kbi = 0; kbi < n_kept_blk; kbi++) {
		const int orig_bi = kept_blk_pos[ kbi ];
		const int b       = spec.active_blocks[ orig_bi ];
		out.active_blocks[ kbi ] = b;
		out.blk_to_act[ b ]      = kbi;
		d_kept += kern.b2_blocks[ b ].n_cols;
	}
	out.n_active_blocks = n_kept_blk;
	out.kept_rank       = r_kept;

	// 4. Automatic Regime I (BlockBeta) vs. Regime II (SpectralQ) selection
	const double active_frac = (kern.nos <= 2) ? 1.0 : 0.55;
	const size_t beta_elems  = (size_t)d_kept * (size_t)(d_kept + 1) / 2;
	const size_t beta_bytes  = beta_elems * (rough_mode ? sizeof(float) : sizeof(double));
	const bool beta_faster   = rough_mode
		? ((double)d_kept * active_frac < 2.0 * (double)r_kept)
		: ((double)d_kept * active_frac < (double)r_kept);

	bool choose_beta = false;
	if (opts.force_regime == FastPotKernelRegime::BlockBeta)
		choose_beta = true;
	else if (opts.force_regime == FastPotKernelRegime::SpectralQ)
		choose_beta = false;
	else
		choose_beta = beta_faster && (beta_bytes <= (size_t)128 * 1024 * 1024);

	if (choose_beta) {
		out.regime       = FastPotKernelRegime::BlockBeta;
		out.beta_is_fp32 = rough_mode;
		const int n_pairs = n_kept_blk * (n_kept_blk + 1) / 2;

		if (!out.beta_is_fp32)
			out.beta_d.resize( (size_t)n_pairs );
		else
			out.beta_f.resize( (size_t)n_pairs );

		// Pre-scale Q_lam = Q_kept * diag(lam)
		Eigen::MatrixXd Q_lam( spec.d_act, r_kept );
		FP_OMP( parallel for schedule(static) )
		for (int k = 0; k < r_kept; k++)
			Q_lam.col( k ) = Q_kept.col( k ) * kept_modes[ k ].lam;

		double beta_frob_sq = 0.0;
		for (int kbi = 0; kbi < n_kept_blk; kbi++) {
			const int obi = kept_blk_pos[ kbi ];
			const int r0i = spec.blk_row_off[ obi ];
			const int nri = spec.blk_row_off[ obi + 1 ] - r0i;

			for (int kbj = kbi; kbj < n_kept_blk; kbj++) {
				const int obj = kept_blk_pos[ kbj ];
				const int r0j = spec.blk_row_off[ obj ];
				const int nrj = spec.blk_row_off[ obj + 1 ] - r0j;
				const int pid = fp_pair_block_id( kbi, kbj, n_kept_blk );

				Eigen::MatrixXd blk_d( nri, nrj );
				fp_gemm_d(
					false, true, nri, nrj, r_kept,
					1.0,
					Q_lam.data() + r0i, spec.d_act,
					Q_kept.data() + r0j, spec.d_act,
					0.0, blk_d.data(), nri
				);
				if (kbi == kbj)
					blk_d = 0.5 * (blk_d + blk_d.transpose());

				const double sym_mult = (kbi == kbj) ? 1.0 : 2.0;
				beta_frob_sq += sym_mult * blk_d.squaredNorm();

				if (!out.beta_is_fp32) {
					out.beta_d[ pid ].assign( blk_d.data(), blk_d.data() + (size_t)nri * (size_t)nrj );
				} else {
					std::vector<float> & dst = out.beta_f[ pid ];
					const size_t sz = (size_t)nri * (size_t)nrj;
					dst.resize( sz );
					for (size_t p = 0; p < sz; p++)
						dst[ p ] = (float)blk_d.data()[ p ];
				}
			}
		}

		// Optional ScaledFloat16 quantization check for rough BlockBeta
		if (out.beta_is_fp32 && opts.enable_scaled_fp16_disk) {
			constexpr double eps_fp16 = 1.0e-3;
			const double quant_err = 2.0 * kappa * eps_fp16 * std::sqrt( beta_frob_sq );
			if (quant_err <= 0.30 * opts.force_tol) {
				out.use_fp16_disk = true;
				float max_abs = 0.0f;
				for (int p = 0; p < n_pairs; p++) {
					const std::vector<float> & bf = out.beta_f[ p ];
					for (size_t i = 0; i < bf.size(); i++) {
						const float a = std::fabs( bf[ i ] );
						if (a > max_abs) max_abs = a;
					}
				}
				const int shift = choose_fp16_scale_exp( &max_abs, 1 );
				out.fp16_scale_exp = (int8_t)shift;
				for (int p = 0; p < n_pairs; p++) {
					std::vector<float> & bf = out.beta_f[ p ];
					for (size_t i = 0; i < bf.size(); i++)
						bf[ i ] = decode_scaled_fp16( encode_scaled_fp16( bf[ i ], shift ), shift );
				}
			}
		}
		return;
	}

	// 5. Pack Regime II: SpectralQ (FP64 head + FP32 / optional BF16 tail)
	out.regime = FastPotKernelRegime::SpectralQ;

	const bool allow_bf16 =
		#if defined(CXF_FASTPOT_USE_CBLAS) && defined(CXF_FASTPOT_USE_BF16)
			(rough_mode && opts.enable_bf16_compute);
		#else
			false;
		#endif

	// Decide tail storage/compute precision and split modes into FP64 head vs tail
	const double quant_budget = rough_mode ? (0.30 * opts.force_tol) : 0.0;
	const double eps_fp16     = 1.0e-3;
	const double eps_bf16     = 8.0e-3;

	bool use_bf16_tail = false;
	bool use_fp16_tail = false;
	if (rough_mode) {
		// Check whether rough tolerance is large enough for BF16 or ScaledFloat16
		if (allow_bf16 && (opts.force_tol >= 0.8))
			use_bf16_tail = true;
		else if (opts.enable_scaled_fp16_disk && (opts.force_tol >= 0.05))
			use_fp16_tail = true;
	}

	const double eps_tail = use_bf16_tail ? eps_bf16 : (use_fp16_tail ? eps_fp16 : 1.2e-7);

	std::vector<int> head_pos;
	std::vector<int> tail_pos;
	head_pos.reserve( (size_t)std::max( 1, opts.max_fp64_head ) );
	tail_pos.reserve( (size_t)r_kept );

	const double per_mode_qthresh = (r_kept > 0)
		? (quant_budget / (std::max( kappa, 1.0e-6 ) * std::sqrt( (double)r_kept )))
		: 0.0;

	for (int k = 0; k < r_kept; k++) {
		bool put_in_head = false;
		if ((int)head_pos.size() < opts.max_fp64_head) {
			if (!rough_mode) {
				put_in_head = (kept_modes[ k ].abs_lam > opts.fp64_head_thresh);
			} else if (use_bf16_tail || use_fp16_tail) {
				// Protect the few huge modes whose 16-bit rounding would exceed budget
				put_in_head = (kept_modes[ k ].score * eps_tail > 0.5 * per_mode_qthresh);
			}
		}
		if (put_in_head)
			head_pos.push_back( k );
		else
			tail_pos.push_back( k );
	}

	const int r64 = (int)head_pos.size();
	const int r32 = (int)tail_pos.size();
	out.r64       = r64;
	out.r32       = r32;
	out.use_bf16_compute = (use_bf16_tail && (r32 > 0));
	out.use_fp16_disk    = (use_fp16_tail && !out.use_bf16_compute && (r32 > 0));

	out.lam64.resize( (size_t)r64 );
	for (int j = 0; j < r64; j++)
		out.lam64[ j ] = kept_modes[ head_pos[ j ] ].lam;

	out.lam32.resize( (size_t)r32 );
	for (int j = 0; j < r32; j++)
		out.lam32[ j ] = kept_modes[ tail_pos[ j ] ].lam;

	if (r64 > 0) {
		out.Q64.resize( (size_t)n_kept_blk );
		for (int kbi = 0; kbi < n_kept_blk; kbi++) {
			const int obi = kept_blk_pos[ kbi ];
			const int r0  = spec.blk_row_off[ obi ];
			const int nr  = spec.blk_row_off[ obi + 1 ] - r0;
			std::vector<double> & qd = out.Q64[ kbi ];
			qd.resize( (size_t)nr * (size_t)r64 );
			for (int j = 0; j < r64; j++) {
				std::memcpy(
					qd.data() + (size_t)j * (size_t)nr,
					Q_kept.col( head_pos[ j ] ).data() + r0,
					(size_t)nr * sizeof(double)
				);
			}
		}
	}

	if (r32 > 0) {
		if (out.use_bf16_compute) {
			out.Q16.resize( (size_t)n_kept_blk );
			for (int kbi = 0; kbi < n_kept_blk; kbi++) {
				const int obi = kept_blk_pos[ kbi ];
				const int r0  = spec.blk_row_off[ obi ];
				const int nr  = spec.blk_row_off[ obi + 1 ] - r0;
				std::vector<uint16_t> & qb = out.Q16[ kbi ];
				qb.resize( (size_t)nr * (size_t)r32 );
				for (int j = 0; j < r32; j++) {
					const double * src = Q_kept.col( tail_pos[ j ] ).data() + r0;
					uint16_t * dst     = qb.data() + (size_t)j * (size_t)nr;
					for (int r = 0; r < nr; r++)
						dst[ r ] = fp32_to_bf16( (float)src[ r ] );
				}
			}
		} else {
			out.Q32.resize( (size_t)n_kept_blk );
			float max_abs = 0.0f;
			for (int kbi = 0; kbi < n_kept_blk; kbi++) {
				const int obi = kept_blk_pos[ kbi ];
				const int r0  = spec.blk_row_off[ obi ];
				const int nr  = spec.blk_row_off[ obi + 1 ] - r0;
				std::vector<float> & qf = out.Q32[ kbi ];
				qf.resize( (size_t)nr * (size_t)r32 );
				for (int j = 0; j < r32; j++) {
					const double * src = Q_kept.col( tail_pos[ j ] ).data() + r0;
					float * dst        = qf.data() + (size_t)j * (size_t)nr;
					for (int r = 0; r < nr; r++) {
						const float v = (float)src[ r ];
						dst[ r ] = v;
						const float av = std::fabs( v );
						if (av > max_abs)
							max_abs = av;
					}
				}
			}

			// Round-trip through ScaledFloat16 when enabled so in-memory predictions
			// and calibration RMSE match saved/reloaded binary files identically.
			if (out.use_fp16_disk) {
				const int shift = choose_fp16_scale_exp( &max_abs, 1 );
				out.fp16_scale_exp = (int8_t)shift;
				for (int kbi = 0; kbi < n_kept_blk; kbi++) {
					std::vector<float> & qf = out.Q32[ kbi ];
					for (size_t i = 0; i < qf.size(); i++)
						qf[ i ] = decode_scaled_fp16( encode_scaled_fp16( qf[ i ], shift ), shift );
				}
			}
		}
	}

	if (opts.verbose) {
		FP_PRINTF( inst, "  [FastPot B2 sp=%d] regime=%s | rank=%d/%d (r64=%d r32=%d) | blks=%d/%d | %s | RAM=%.2f MB\n",
			spec.s,
			(out.regime == FastPotKernelRegime::BlockBeta) ? "BlockBeta" : "SpectralQ",
			out.kept_rank, out.orig_rank, out.r64, out.r32,
			out.n_active_blocks, out.n_total_blocks,
			out.use_bf16_compute ? "BF16" : (out.use_fp16_disk ? "FP16-disk/FP32-ram" : "FP32"),
			(double)out.ram_bytes() / (1024.0 * 1024.0) );
	}
}


static void fill_b2_kernel_report(
		const int k_idx,
		const FastPotKernel & kern,
		FastPotKernelReport & rep
	) {

	rep = FastPotKernelReport();
	rep.kernel_index = k_idx;
	rep.desc_kind    = kern.desc_kind;
	rep.power        = kern.power;
	rep.n_desc_total = kern.n_desc;
	rep.ram_bytes      = kern.ram_bytes();
	rep.est_file_bytes = kern.est_file_bytes();

	const int n_types = (int)kern.b2_species.size();
	rep.regime_by_species.resize( (size_t)n_types );
	rep.orig_rank_by_species.resize( (size_t)n_types );
	rep.kept_rank_by_species.resize( (size_t)n_types );
	rep.total_blocks_by_species.resize( (size_t)n_types );
	rep.kept_blocks_by_species.resize( (size_t)n_types );

	for (int s = 0; s < n_types; s++) {
		const B2SpeciesModel & sm = kern.b2_species[ s ];
		rep.regime_by_species[ s ]       = sm.regime;
		rep.orig_rank_by_species[ s ]    = sm.orig_rank;
		rep.kept_rank_by_species[ s ]    = sm.kept_rank;
		rep.total_blocks_by_species[ s ] = sm.n_total_blocks;
		rep.kept_blocks_by_species[ s ]  = sm.n_active_blocks;
		if (sm.use_fp16_disk)    rep.uses_fp16_disk    = true;
		if (sm.use_bf16_compute) rep.uses_bf16_compute = true;
	}
}


static void build_b2_kernel_from_flare(
		CPKInstance & inst,
		const int k_idx,
		const CXF_B2 * b2,
		const CXF_ClusterDescriptor & envs,
		const double sigma,
		const int power,
		const double * alpha_k,
		const FastPotBuildOptions & opts,
		const double kappa,
		FastPotKernel & kern,
		FastPotKernelReport & rep,
		std::vector<B2SpeciesSpectrum> * keep_specs
	) {

	extract_b2_metadata_and_splines( inst, b2, sigma, power, opts.spline_grid_points, kern );

	const int n_types = envs.m_n_types;
	kern.b2_species.resize( (size_t)n_types );
	if (keep_specs != nullptr)
		keep_specs->resize( (size_t)n_types );

	const double sig_sq = sigma * sigma;

	#ifndef CXF_FASTPOT_USE_LAPACKE
		std::vector<int> sp_order( (size_t)n_types );
		for (int s = 0; s < n_types; s++)
			sp_order[ s ] = s;
		std::sort( sp_order.begin(), sp_order.end(), [&]( const int a, const int b ) {
			return envs.m_n_clusters_by_type[ a ] > envs.m_n_clusters_by_type[ b ];
		} );

		FP_OMP( parallel for schedule(dynamic, 1) )
		for (int idx = 0; idx < n_types; idx++) {
			const int s = sp_order[ idx ];
			if (keep_specs != nullptr) {
				compute_b2_species_spectrum( inst, envs, kern, sig_sq, alpha_k, s, opts, (*keep_specs)[ s ] );
				pack_b2_species_model( inst, (*keep_specs)[ s ], kern, opts, kappa, kern.b2_species[ s ] );
			} else {
				B2SpeciesSpectrum spec;
				compute_b2_species_spectrum( inst, envs, kern, sig_sq, alpha_k, s, opts, spec );
				pack_b2_species_model( inst, spec, kern, opts, kappa, kern.b2_species[ s ] );
			}
		}
	#else
		for (int s = 0; s < n_types; s++) {
			if (keep_specs != nullptr) {
				compute_b2_species_spectrum( inst, envs, kern, sig_sq, alpha_k, s, opts, (*keep_specs)[ s ] );
				pack_b2_species_model( inst, (*keep_specs)[ s ], kern, opts, kappa, kern.b2_species[ s ] );
			} else {
				B2SpeciesSpectrum spec;
				compute_b2_species_spectrum( inst, envs, kern, sig_sq, alpha_k, s, opts, spec );
				pack_b2_species_model( inst, spec, kern, opts, kappa, kern.b2_species[ s ] );
			}
		}
	#endif

	fill_b2_kernel_report( k_idx, kern, rep );
}


} // anonymous namespace

#endif // CXF_FASTPOT_WITH_FLARE









// =============================================================================
// cxf_fast_potential.cpp — Part 4 of 4:
//   Fused 3-Pass B2 Predictor (BlockBeta & SpectralQ + On-the-Fly Stress/Forces),
//   Standalone Linked-Cell Neighbor Builder, and CXF_FastPotential Public API
//   (Appends directly after Part 3)
// =============================================================================

namespace {


// Exact O(n_radial) Gram-matrix identity for ||d_j||^2:
//   sum_{n1<=n2} (a_n1 . a_n2)^2 = 0.5 * (||G^(l)||_F^2 + sum_n ||a_n||_2^4),
// where G^(l) = sum_n a_n^(l) (a_n^(l))^T is symmetric (2l+1) x (2l+1).
static inline double compute_atom_b2_norm_sq(
		const FastPotKernel & kern,
		const double * __restrict sbv_atom,
		const uint64_t bmask
	) noexcept {

	const int nos    = kern.nos;
	const int n_l    = kern.n_l;
	const int n_harm = kern.n_harmonics;
	double total_sq  = 0.0;
	double G[ (2 * kMaxRealYL + 1) * (2 * kMaxRealYL + 1) ];

	for (int l = 0; l < n_l; l++) {
		const int h0 = l * l;
		const int nm = 2 * l + 1;

		if (l == 0) {
			double g0   = 0.0;
			double s_a4 = 0.0;
			for (int sp = 0; sp < nos; sp++) {
				if (!(bmask & (uint64_t{ 1 } << sp)))
					continue;
				const int N_sp = kern.nbas_rad[ sp ];
				const double * __restrict sb = sbv_atom + (size_t)kern.bond_off[ sp ];
				for (int n = 0; n < N_sp; n++) {
					const double a  = sb[ (size_t)n * (size_t)n_harm ];
					const double a2 = a * a;
					g0   += a2;
					s_a4 += a2 * a2;
				}
			}
			total_sq += 0.5 * (g0 * g0 + s_a4);
		} else {
			std::memset( G, 0, (size_t)(nm * nm) * sizeof(double) );
			double s_a4 = 0.0;

			for (int sp = 0; sp < nos; sp++) {
				if (!(bmask & (uint64_t{ 1 } << sp)))
					continue;
				const int N_sp = kern.nbas_rad[ sp ];
				const double * __restrict sb = sbv_atom + (size_t)kern.bond_off[ sp ] + h0;
				for (int n = 0; n < N_sp; n++) {
					const double * __restrict a = sb + (size_t)n * (size_t)n_harm;
					double n2 = 0.0;
					for (int m1 = 0; m1 < nm; m1++) {
						const double am1 = a[ m1 ];
						n2 += am1 * am1;
						double * __restrict grow = G + m1 * nm;
						for (int m2 = m1; m2 < nm; m2++)
							grow[ m2 ] += am1 * a[ m2 ];
					}
					s_a4 += n2 * n2;
				}
			}

			double g_frob2 = 0.0;
			for (int m1 = 0; m1 < nm; m1++) {
				const double * __restrict grow = G + m1 * nm;
				const double d = grow[ m1 ];
				g_frob2 += d * d;
				double off2 = 0.0;
				for (int m2 = m1 + 1; m2 < nm; m2++)
					off2 += grow[ m2 ] * grow[ m2 ];
				g_frob2 += 2.0 * off2;
			}
			total_sq += 0.5 * (g_frob2 + s_a4);
		}
	}

	return total_sq;
}


// Exact O(n_radial) Gram-matrix identity for folding (-c2 * d_j) into w_bond[atom]:
//   dw_n^(l) = neg_c2 * (G^(l) * a_n^(l) + ||a_n^(l)||_2^2 * a_n^(l)).
static inline void fold_atom_b2_norm_deriv(
		const FastPotKernel & kern,
		const double * __restrict sbv_atom,
		const uint64_t bmask,
		const double neg_c2,
		double * __restrict wb_atom
	) noexcept {

	const int nos    = kern.nos;
	const int n_l    = kern.n_l;
	const int n_harm = kern.n_harmonics;
	double G[ (2 * kMaxRealYL + 1) * (2 * kMaxRealYL + 1) ];

	for (int l = 0; l < n_l; l++) {
		const int h0 = l * l;
		const int nm = 2 * l + 1;

		if (l == 0) {
			double g0 = 0.0;
			for (int sp = 0; sp < nos; sp++) {
				if (!(bmask & (uint64_t{ 1 } << sp)))
					continue;
				const int N_sp = kern.nbas_rad[ sp ];
				const double * __restrict sb = sbv_atom + (size_t)kern.bond_off[ sp ];
				for (int n = 0; n < N_sp; n++) {
					const double a = sb[ (size_t)n * (size_t)n_harm ];
					g0 += a * a;
				}
			}
			for (int sp = 0; sp < nos; sp++) {
				if (!(bmask & (uint64_t{ 1 } << sp)))
					continue;
				const int N_sp = kern.nbas_rad[ sp ];
				const double * __restrict sb = sbv_atom + (size_t)kern.bond_off[ sp ];
				double * __restrict wb       = wb_atom  + (size_t)kern.bond_off[ sp ];
				for (int n = 0; n < N_sp; n++) {
					const size_t idx = (size_t)n * (size_t)n_harm;
					const double a   = sb[ idx ];
					wb[ idx ] += neg_c2 * (g0 + a * a) * a;
				}
			}
		} else {
			std::memset( G, 0, (size_t)(nm * nm) * sizeof(double) );

			for (int sp = 0; sp < nos; sp++) {
				if (!(bmask & (uint64_t{ 1 } << sp)))
					continue;
				const int N_sp = kern.nbas_rad[ sp ];
				const double * __restrict sb = sbv_atom + (size_t)kern.bond_off[ sp ] + h0;
				for (int n = 0; n < N_sp; n++) {
					const double * __restrict a = sb + (size_t)n * (size_t)n_harm;
					for (int m1 = 0; m1 < nm; m1++) {
						const double am1 = a[ m1 ];
						double * __restrict grow = G + m1 * nm;
						for (int m2 = m1; m2 < nm; m2++)
							grow[ m2 ] += am1 * a[ m2 ];
					}
				}
			}

			for (int m1 = 0; m1 < nm; m1++) {
				for (int m2 = m1 + 1; m2 < nm; m2++)
					G[ m2 * nm + m1 ] = G[ m1 * nm + m2 ];
			}

			for (int sp = 0; sp < nos; sp++) {
				if (!(bmask & (uint64_t{ 1 } << sp)))
					continue;
				const int N_sp = kern.nbas_rad[ sp ];
				const double * __restrict sb = sbv_atom + (size_t)kern.bond_off[ sp ] + h0;
				double * __restrict wb       = wb_atom  + (size_t)kern.bond_off[ sp ] + h0;
				for (int n = 0; n < N_sp; n++) {
					const double * __restrict a = sb + (size_t)n * (size_t)n_harm;
					double * __restrict w       = wb + (size_t)n * (size_t)n_harm;
					double a_norm2 = 0.0;
					for (int m = 0; m < nm; m++)
						a_norm2 += a[ m ] * a[ m ];
					for (int m1 = 0; m1 < nm; m1++) {
						const double * __restrict grow = G + m1 * nm;
						double ga = 0.0;
						for (int m2 = 0; m2 < nm; m2++)
							ga += grow[ m2 ] * a[ m2 ];
						w[ m1 ] += neg_c2 * (ga + a_norm2 * a[ m1 ]);
					}
				}
			}
		}
	}
}


// Unrolled lmax == 3 (n_l == 4) fast path + general fallback for L2 S_hat tile build
static inline void build_b2_block_s_tile(
		const FastPotKernel & kern,
		const B2BlockMeta & bm,
		const double * __restrict sbv_all,
		const size_t n_bond,
		const double * __restrict inv_norm,
		const int * __restrict atom_ids,
		const int nc,
		double * __restrict dst,
		const size_t ld_p
	) noexcept {

	const int n_l    = kern.n_l;
	const int n_harm = kern.n_harmonics;
	const int N1     = bm.N1;
	const int N2     = bm.N2;
	const size_t bo1 = (size_t)kern.bond_off[ bm.s1 ];
	const size_t bo2 = (size_t)kern.bond_off[ bm.s2 ];
	const bool diag  = (bm.s1 == bm.s2);

	if (n_l == 4) {
		for (int cc = 0; cc < nc; cc++) {
			const int atom    = atom_ids[ cc ];
			const double inrm = inv_norm[ atom ];
			const double * __restrict sb1 = sbv_all + (size_t)atom * n_bond + bo1;
			const double * __restrict sb2 = sbv_all + (size_t)atom * n_bond + bo2;
			double * __restrict out = dst + (size_t)cc * ld_p;
			int ci = 0;

			for (int n1 = 0; n1 < N1; n1++) {
				const double * __restrict a1 = sb1 + (size_t)n1 * 16;
				const double a1_0  = a1[  0 ] * inrm, a1_1  = a1[  1 ] * inrm;
				const double a1_2  = a1[  2 ] * inrm, a1_3  = a1[  3 ] * inrm;
				const double a1_4  = a1[  4 ] * inrm, a1_5  = a1[  5 ] * inrm;
				const double a1_6  = a1[  6 ] * inrm, a1_7  = a1[  7 ] * inrm;
				const double a1_8  = a1[  8 ] * inrm, a1_9  = a1[  9 ] * inrm;
				const double a1_10 = a1[ 10 ] * inrm, a1_11 = a1[ 11 ] * inrm;
				const double a1_12 = a1[ 12 ] * inrm, a1_13 = a1[ 13 ] * inrm;
				const double a1_14 = a1[ 14 ] * inrm, a1_15 = a1[ 15 ] * inrm;
				const int n2_start = diag ? n1 : 0;

				for (int n2 = n2_start; n2 < N2; n2++) {
					const double * __restrict a2 = sb2 + (size_t)n2 * 16;
					out[ ci + 0 ] = a1_0 * a2[ 0 ];
					out[ ci + 1 ] = a1_1 * a2[ 1 ] + a1_2 * a2[ 2 ] + a1_3 * a2[ 3 ];
					out[ ci + 2 ] = a1_4 * a2[ 4 ] + a1_5 * a2[ 5 ] + a1_6 * a2[ 6 ]
					              + a1_7 * a2[ 7 ] + a1_8 * a2[ 8 ];
					out[ ci + 3 ] = a1_9  * a2[  9 ] + a1_10 * a2[ 10 ] + a1_11 * a2[ 11 ]
					              + a1_12 * a2[ 12 ] + a1_13 * a2[ 13 ] + a1_14 * a2[ 14 ]
					              + a1_15 * a2[ 15 ];
					ci += 4;
				}
			}
		}
		return;
	}

	for (int cc = 0; cc < nc; cc++) {
		const int atom    = atom_ids[ cc ];
		const double inrm = inv_norm[ atom ];
		const double * sb1 = sbv_all + (size_t)atom * n_bond + bo1;
		const double * sb2 = sbv_all + (size_t)atom * n_bond + bo2;
		double * __restrict out = dst + (size_t)cc * ld_p;
		int ci = 0;

		for (int n1 = 0; n1 < N1; n1++) {
			const double * a1 = sb1 + (size_t)n1 * (size_t)n_harm;
			const int n2_start = diag ? n1 : 0;
			for (int n2 = n2_start; n2 < N2; n2++) {
				const double * a2 = sb2 + (size_t)n2 * (size_t)n_harm;
				for (int l = 0; l < n_l; l++) {
					const int h0 = l * l;
					const int nm = 2 * l + 1;
					double dval = 0.0;
					for (int m = 0; m < nm; m++)
						dval += a1[ h0 + m ] * a2[ h0 + m ];
					out[ ci++ ] = dval * inrm;
				}
			}
		}
	}
}


// Unrolled 16-wide (2x AVX-512) lmax == 3 fast path + general fallback for V -> w_bond
static inline void contract_b2_block_v_to_wbond(
		const FastPotKernel & kern,
		const B2BlockMeta & bm,
		const double * __restrict vcol,
		const double scale,
		const double * __restrict sbv_atom,
		double * __restrict w1_loc,
		double * __restrict w2_loc,
		double * __restrict wb_atom,
		PaddedSpinLock & atom_lock
	) noexcept {

	const int n_l    = kern.n_l;
	const int n_harm = kern.n_harmonics;
	const int N1     = bm.N1;
	const int N2     = bm.N2;
	const int nbv1   = N1 * n_harm;
	const int nbv2   = N2 * n_harm;
	const size_t bo1 = (size_t)kern.bond_off[ bm.s1 ];
	const size_t bo2 = (size_t)kern.bond_off[ bm.s2 ];
	const double * __restrict sb1 = sbv_atom + bo1;
	const double * __restrict sb2 = sbv_atom + bo2;

	std::memset( w1_loc, 0, (size_t)nbv1 * sizeof(double) );
	int ci = 0;

	if (n_l == 4) {
		if (bm.s1 == bm.s2) {
			const double s2 = 2.0 * scale;
			for (int n1 = 0; n1 < N1; n1++) {
				const double * __restrict a1 = sb1 + (size_t)n1 * 16;
				double * __restrict w1       = w1_loc + (size_t)n1 * 16;

				// Diagonal pair (n2 == n1)
				{
					const double v0 = s2 * vcol[ ci + 0 ];
					const double v1 = s2 * vcol[ ci + 1 ];
					const double v2 = s2 * vcol[ ci + 2 ];
					const double v3 = s2 * vcol[ ci + 3 ];
					ci += 4;
					const double ve[ 16 ] = {
						v0, v1, v1, v1, v2, v2, v2, v2, v2, v3, v3, v3, v3, v3, v3, v3
					};
					for (int h = 0; h < 16; h++)
						w1[ h ] += ve[ h ] * a1[ h ];
				}

				// Off-diagonal pairs (n2 > n1)
				for (int n2 = n1 + 1; n2 < N1; n2++) {
					const double * __restrict a2 = sb1 + (size_t)n2 * 16;
					double * __restrict w2       = w1_loc + (size_t)n2 * 16;
					const double v0 = scale * vcol[ ci + 0 ];
					const double v1 = scale * vcol[ ci + 1 ];
					const double v2 = scale * vcol[ ci + 2 ];
					const double v3 = scale * vcol[ ci + 3 ];
					ci += 4;
					const double ve[ 16 ] = {
						v0, v1, v1, v1, v2, v2, v2, v2, v2, v3, v3, v3, v3, v3, v3, v3
					};
					for (int h = 0; h < 16; h++) {
						const double vh = ve[ h ];
						w1[ h ] += vh * a2[ h ];
						w2[ h ] += vh * a1[ h ];
					}
				}
			}

			atom_lock.lock();
			double * __restrict dst1 = wb_atom + bo1;
			for (int p = 0; p < nbv1; p++)
				dst1[ p ] += w1_loc[ p ];
			atom_lock.unlock();
		} else {
			std::memset( w2_loc, 0, (size_t)nbv2 * sizeof(double) );
			for (int n1 = 0; n1 < N1; n1++) {
				const double * __restrict a1 = sb1 + (size_t)n1 * 16;
				double * __restrict w1       = w1_loc + (size_t)n1 * 16;
				for (int n2 = 0; n2 < N2; n2++) {
					const double * __restrict a2 = sb2 + (size_t)n2 * 16;
					double * __restrict w2       = w2_loc + (size_t)n2 * 16;
					const double v0 = scale * vcol[ ci + 0 ];
					const double v1 = scale * vcol[ ci + 1 ];
					const double v2 = scale * vcol[ ci + 2 ];
					const double v3 = scale * vcol[ ci + 3 ];
					ci += 4;
					const double ve[ 16 ] = {
						v0, v1, v1, v1, v2, v2, v2, v2, v2, v3, v3, v3, v3, v3, v3, v3
					};
					for (int h = 0; h < 16; h++) {
						const double vh = ve[ h ];
						w1[ h ] += vh * a2[ h ];
						w2[ h ] += vh * a1[ h ];
					}
				}
			}

			atom_lock.lock();
			double * __restrict dst1 = wb_atom + bo1;
			double * __restrict dst2 = wb_atom + bo2;
			for (int p = 0; p < nbv1; p++)
				dst1[ p ] += w1_loc[ p ];
			for (int p = 0; p < nbv2; p++)
				dst2[ p ] += w2_loc[ p ];
			atom_lock.unlock();
		}
		return;
	}

	if (bm.s1 == bm.s2) {
		for (int n1 = 0; n1 < N1; n1++) {
			const double * a1 = sb1 + (size_t)n1 * (size_t)n_harm;
			double * w1       = w1_loc + (size_t)n1 * (size_t)n_harm;
			for (int n2 = n1; n2 < N1; n2++) {
				const double * a2 = sb1 + (size_t)n2 * (size_t)n_harm;
				double * w2       = w1_loc + (size_t)n2 * (size_t)n_harm;
				for (int l = 0; l < n_l; l++) {
					const double v = scale * vcol[ ci++ ];
					const int h0   = l * l;
					const int nm   = 2 * l + 1;
					if (n1 == n2) {
						const double v2 = 2.0 * v;
						for (int m = 0; m < nm; m++)
							w1[ h0 + m ] += v2 * a1[ h0 + m ];
					} else {
						for (int m = 0; m < nm; m++) {
							w1[ h0 + m ] += v * a2[ h0 + m ];
							w2[ h0 + m ] += v * a1[ h0 + m ];
						}
					}
				}
			}
		}

		atom_lock.lock();
		double * dst1 = wb_atom + bo1;
		for (int p = 0; p < nbv1; p++)
			dst1[ p ] += w1_loc[ p ];
		atom_lock.unlock();
	} else {
		std::memset( w2_loc, 0, (size_t)nbv2 * sizeof(double) );
		for (int n1 = 0; n1 < N1; n1++) {
			const double * a1 = sb1 + (size_t)n1 * (size_t)n_harm;
			double * w1       = w1_loc + (size_t)n1 * (size_t)n_harm;
			for (int n2 = 0; n2 < N2; n2++) {
				const double * a2 = sb2 + (size_t)n2 * (size_t)n_harm;
				double * w2       = w2_loc + (size_t)n2 * (size_t)n_harm;
				for (int l = 0; l < n_l; l++) {
					const double v = scale * vcol[ ci++ ];
					const int h0   = l * l;
					const int nm   = 2 * l + 1;
					for (int m = 0; m < nm; m++) {
						w1[ h0 + m ] += v * a2[ h0 + m ];
						w2[ h0 + m ] += v * a1[ h0 + m ];
					}
				}
			}
		}

		atom_lock.lock();
		double * dst1 = wb_atom + bo1;
		double * dst2 = wb_atom + bo2;
		for (int p = 0; p < nbv1; p++)
			dst1[ p ] += w1_loc[ p ];
		for (int p = 0; p < nbv2; p++)
			dst2[ p ] += w2_loc[ p ];
		atom_lock.unlock();
	}
}


// -----------------------------------------------------------------------------
// Fused 3-Pass B2 Mean Predictor (Energy, Forces & Optional Stress)
// -----------------------------------------------------------------------------
static void predict_b2_kernel(
		FP_INST_PARAM
		const int kernel_idx,
		const FastPotKernel & kern,
		const FastPotNeighborView & nlist,
		FastPotWorkspace & ws,
		double & energy_acc,
		double * forces_acc,
		double * stress_acc
	) {

	#ifdef CXF_FASTPOT_PROFILE
		const double t_total0 = fp_wtime();
	#endif

	const int n_atoms       = nlist.n_atoms;
	const int n_force_atoms = (nlist.n_force_atoms > 0) ? nlist.n_force_atoms : n_atoms;
	if ((n_atoms <= 0) || (kern.n_desc <= 0))
		return;

	const int nos       = kern.nos;
	const int lmax      = kern.lmax;
	const int n_harm    = kern.n_harmonics;
	const int n_radial  = kern.n_radial;
	const size_t n_bond = (size_t)n_radial * (size_t)n_harm;
	const int n_types   = (int)kern.b2_species.size();
	const int max_thr   = fp_max_threads();

	const int * species       = nlist.species;
	const int * neigh_off     = nlist.neigh_offsets;
	const int * neigh_idx     = nlist.neigh_indices;
	const int * neigh_sp_arr  = nlist.neigh_species;
	const double * rel_r      = nlist.rel_r;
	const double * rel_x      = nlist.rel_x;
	const double * rel_y      = nlist.rel_y;
	const double * rel_z      = nlist.rel_z;
	const std::ptrdiff_t rstr = nlist.rel_stride;

	// Ensure persistent scratch buffers
	double *   sbv_all   = ws.sbv_buf.ensure( (size_t)n_atoms * n_bond );
	double *   wb_all    = ws.w_bond_buf.ensure( (size_t)n_atoms * n_bond );
	double *   inv_norm  = ws.inv_norm_buf.ensure( (size_t)n_atoms );
	double *   energy_at = ws.energy_buf.ensure( (size_t)n_atoms );
	double *   c2_at     = ws.c2_buf.ensure( (size_t)n_atoms );
	uint64_t * sbv_mask  = ws.sbv_mask_buf.ensure( (size_t)n_atoms );

	// -------------------------------------------------------------------------
	// PASS 1: Single-bond values only (splined radial + value-only Y_lm) +
	//         L1-hot ||d_j||^2 norm + zero w_bond_all
	// -------------------------------------------------------------------------
	#ifdef CXF_FASTPOT_PROFILE
		const double t_p1_0 = fp_wtime();
		std::vector<double> prof_p1( (size_t)max_thr, 0.0 );
	#endif

	const double empty_sq = kEmptyNorm * kEmptyNorm;

	FP_OMP( parallel num_threads(max_thr) )
	{
		#ifdef CXF_FASTPOT_PROFILE
			const int tid = fp_thread_id();
			const double tp1_s = fp_wtime();
		#endif

		double R_loc[ kMaxRadN ];
		double Y_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

		FP_OMP( for schedule(dynamic, 4) )
		for (int i = 0; i < n_atoms; i++) {
			double * sbv_i = sbv_all + (size_t)i * n_bond;
			double * wb_i  = wb_all  + (size_t)i * n_bond;
			std::memset( sbv_i, 0, n_bond * sizeof(double) );
			std::memset( wb_i,  0, n_bond * sizeof(double) );
			energy_at[ i ] = 0.0;
			c2_at[ i ]     = 0.0;

			const int s_i  = species[ i ];
			const int beg  = neigh_off[ i ];
			const int end  = neigh_off[ i + 1 ];
			uint64_t bmask = 0;

			for (int k = beg; k < end; k++) {
				const int s_n = (neigh_sp_arr != nullptr) ? neigh_sp_arr[ k ] : species[ neigh_idx[ k ] ];
				const double rcut = kern.cutoffs[ (size_t)s_i * (size_t)nos + (size_t)s_n ];
				const double r    = rel_r[ (std::ptrdiff_t)k * rstr ];
				if (r > rcut)
					continue;

				const int N_sn = kern.nbas_rad[ s_n ];
				if (N_sn == 0)
					continue;

				const double x = rel_x[ (std::ptrdiff_t)k * rstr ];
				const double y = rel_y[ (std::ptrdiff_t)k * rstr ];
				const double z = rel_z[ (std::ptrdiff_t)k * rstr ];
				const double inv_r = (r > 0.0) ? (1.0 / r) : 0.0;

				kern.spline.eval_vals( s_i, s_n, r, R_loc );
				eval_real_Y_vals( x, y, z, inv_r, lmax, Y_loc );

				double * dst_sp = sbv_i + (size_t)kern.bond_off[ s_n ];
				for (int n = 0; n < N_sn; n++) {
					const double rv = R_loc[ n ];
					double * dst_n  = dst_sp + (size_t)n * (size_t)n_harm;
					for (int h = 0; h < n_harm; h++)
						dst_n[ h ] += rv * Y_loc[ h ];
				}
				bmask |= (uint64_t{ 1 } << s_n);
			}

			sbv_mask[ i ] = bmask;
			if (bmask == 0) {
				inv_norm[ i ] = 0.0;
			} else {
				const double nsq = compute_atom_b2_norm_sq( kern, sbv_i, bmask );
				inv_norm[ i ] = (nsq >= empty_sq) ? (1.0 / std::sqrt( nsq )) : 0.0;
			}
		}

		#ifdef CXF_FASTPOT_PROFILE
			prof_p1[ tid ] = fp_wtime() - tp1_s;
		#endif
	}

	#ifdef CXF_FASTPOT_PROFILE
		const double t_p1_1 = fp_wtime();
	#endif

	// -------------------------------------------------------------------------
	// PASS 2 SETUP: Group valid atoms by species & build task lists
	// -------------------------------------------------------------------------
	std::vector<std::vector<int>> sp_atoms( (size_t)n_types );
	for (int i = 0; i < n_atoms; i++) {
		if (inv_norm[ i ] == 0.0)
			continue;
		const int s = species[ i ];
		if ((s >= 0) && (s < n_types))
			sp_atoms[ s ].push_back( i );
	}

	// SpectralQ task metadata & projection offsets
	struct SpecBlockRef {
		int     s;
		int     kbi;
		int64_t weight;
	};
	struct SpecTask {
		int s;
		int kbi;
		int c0;
		int nc;
	};

	std::vector<std::vector<std::vector<int>>> spec_blk_atoms( (size_t)n_types );
	std::vector<SpecBlockRef> spec_blocks;
	std::vector<size_t> z64_sp_off( (size_t)n_types, 0 );
	std::vector<size_t> z32_sp_off( (size_t)n_types, 0 );
	std::vector<int> atom_pos_in_sp( (size_t)n_atoms, -1 );
	size_t total_z64 = 0;
	size_t total_z32 = 0;

	// BlockBeta metadata (Regime I)
	struct BetaPairTask {
		int     s;
		int     kbi;
		int     kbj;
		int64_t weight;
	};
	std::vector<std::vector<std::vector<int>>> beta_blk_atoms( (size_t)n_types );
	std::vector<std::vector<int>>    beta_atom_pos( (size_t)n_types ); // [kbi * n_sp_atoms + pos]
	std::vector<std::vector<size_t>> beta_sv_off( (size_t)n_types );
	std::vector<BetaPairTask>        beta_pair_tasks;
	size_t total_beta_d = 0;
	size_t total_beta_f = 0;

	for (int s = 0; s < n_types; s++) {
		const int n_st = (int)sp_atoms[ s ].size();
		const B2SpeciesModel & sm = kern.b2_species[ s ];
		if ((n_st == 0) || (sm.n_active_blocks == 0))
			continue;

		for (int j = 0; j < n_st; j++)
			atom_pos_in_sp[ sp_atoms[ s ][ j ] ] = j;

		if (sm.regime == FastPotKernelRegime::SpectralQ) {
			if (sm.r64 > 0) {
				z64_sp_off[ s ] = total_z64;
				total_z64 += (size_t)sm.r64 * (size_t)n_st;
			}
			if (sm.r32 > 0) {
				z32_sp_off[ s ] = total_z32;
				total_z32 += (size_t)sm.r32 * (size_t)n_st;
			}

			spec_blk_atoms[ s ].resize( (size_t)sm.n_active_blocks );
			for (int kbi = 0; kbi < sm.n_active_blocks; kbi++) {
				const int b = sm.active_blocks[ kbi ];
				const B2BlockMeta & bm = kern.b2_blocks[ b ];
				const uint64_t bit1 = uint64_t{ 1 } << bm.s1;
				const uint64_t bit2 = uint64_t{ 1 } << bm.s2;
				std::vector<int> & ba = spec_blk_atoms[ s ][ kbi ];
				ba.reserve( (size_t)n_st );
				for (int j = 0; j < n_st; j++) {
					const int atom = sp_atoms[ s ][ j ];
					const uint64_t m = sbv_mask[ atom ];
					if ((m & bit1) && (m & bit2))
						ba.push_back( atom );
				}
				if (!ba.empty()) {
					const int64_t w = (int64_t)bm.n_cols * (int64_t)(2 * sm.r64 + sm.r32) * (int64_t)ba.size();
					spec_blocks.push_back( { s, kbi, w } );
				}
			}
		} else if (sm.regime == FastPotKernelRegime::BlockBeta) {
			const int nb = sm.n_active_blocks;
			beta_blk_atoms[ s ].resize( (size_t)nb );
			beta_sv_off[ s ].assign( (size_t)nb, 0 );
			beta_atom_pos[ s ].assign( (size_t)nb * (size_t)n_st, -1 );

			for (int kbi = 0; kbi < nb; kbi++) {
				const int b = sm.active_blocks[ kbi ];
				const B2BlockMeta & bm = kern.b2_blocks[ b ];
				const uint64_t bit1 = uint64_t{ 1 } << bm.s1;
				const uint64_t bit2 = uint64_t{ 1 } << bm.s2;
				std::vector<int> & ba = beta_blk_atoms[ s ][ kbi ];
				ba.reserve( (size_t)n_st );
				for (int j = 0; j < n_st; j++) {
					const int atom = sp_atoms[ s ][ j ];
					const uint64_t m = sbv_mask[ atom ];
					if ((m & bit1) && (m & bit2)) {
						beta_atom_pos[ s ][ (size_t)kbi * (size_t)n_st + (size_t)j ] = (int)ba.size();
						ba.push_back( atom );
					}
				}
				if (!ba.empty()) {
					const size_t elems = (size_t)bm.n_cols * (size_t)ba.size();
					if (!sm.beta_is_fp32) {
						beta_sv_off[ s ][ kbi ] = total_beta_d;
						total_beta_d += elems;
					} else {
						beta_sv_off[ s ][ kbi ] = total_beta_f;
						total_beta_f += elems;
					}
				}
			}

			for (int kbi = 0; kbi < nb; kbi++) {
				const int ni = (int)beta_blk_atoms[ s ][ kbi ].size();
				if (ni == 0) continue;
				const int nci = kern.b2_blocks[ sm.active_blocks[ kbi ] ].n_cols;
				for (int kbj = kbi; kbj < nb; kbj++) {
					const int nj = (int)beta_blk_atoms[ s ][ kbj ].size();
					if (nj == 0) continue;
					const int ncj = kern.b2_blocks[ sm.active_blocks[ kbj ] ].n_cols;
					const int64_t w = (int64_t)nci * (int64_t)ncj * (int64_t)std::min( ni, nj );
					beta_pair_tasks.push_back( { s, kbi, kbj, w } );
				}
			}
		}
	}

	// Build L2-tiled SpectralQ tasks (heaviest blocks first, sibling tiles consecutive)
	std::sort( spec_blocks.begin(), spec_blocks.end(), []( const SpecBlockRef & a, const SpecBlockRef & b ) {
		return a.weight > b.weight;
	} );

	int jb_target = 48;
	if (!spec_blocks.empty()) {
		const int choices[ 3 ] = { 48, 24, 16 };
		for (int c = 0; c < 3; c++) {
			jb_target = choices[ c ];
			int cnt = 0;
			for (size_t i = 0; i < spec_blocks.size(); i++) {
				const int ns = (int)spec_blk_atoms[ spec_blocks[ i ].s ][ spec_blocks[ i ].kbi ].size();
				cnt += std::max( 1, (ns + jb_target - 1) / jb_target );
			}
			if (cnt >= 2 * max_thr)
				break;
		}
	}

	std::vector<SpecTask> spec_tasks;
	spec_tasks.reserve( spec_blocks.size() * 4 );
	for (size_t i = 0; i < spec_blocks.size(); i++) {
		const SpecBlockRef & sb = spec_blocks[ i ];
		const int b      = kern.b2_species[ sb.s ].active_blocks[ sb.kbi ];
		const int n_cols = kern.b2_blocks[ b ].n_cols;
		const int ns     = (int)spec_blk_atoms[ sb.s ][ sb.kbi ].size();
		const int ld_p   = fp_padded_ld( n_cols );
		const int jb_lim = std::max( 16, std::min( jb_target, (48 * 1024) / std::max( 1, ld_p ) ) );
		const int n_st_t = std::max( 1, (ns + jb_lim - 1) / jb_lim );
		int c0 = 0;
		for (int js = 0; js < n_st_t; js++) {
			const int rem    = ns - c0;
			const int rem_js = n_st_t - js;
			const int nc = (rem_js == 1)
				? rem
				: std::min( rem, (((rem + rem_js - 1) / rem_js + 7) / 8) * 8 );
			if (nc <= 0)
				break;
			spec_tasks.push_back( { sb.s, sb.kbi, c0, nc } );
			c0 += nc;
		}
	}

	std::unique_ptr<PaddedSpinLock[]> atom_locks( new PaddedSpinLock[ (size_t)n_atoms ] );

	#ifdef CXF_FASTPOT_PROFILE
		const double t_p2_setup = fp_wtime();
		double t_p2a_end = t_p2_setup;
		double t_p2b_end = t_p2_setup;
		double t_p2c_end = t_p2_setup;
		double t_beta_end = t_p2_setup;
		std::vector<double> prof_2a_s( (size_t)max_thr, 0.0 ), prof_2a_g( (size_t)max_thr, 0.0 ), prof_2a_l( (size_t)max_thr, 0.0 );
		std::vector<double> prof_2c_g( (size_t)max_thr, 0.0 ), prof_2c_c( (size_t)max_thr, 0.0 );
		std::vector<double> prof_fl_2a( (size_t)max_thr, 0.0 ), prof_fl_2c( (size_t)max_thr, 0.0 );
		std::vector<double> prof_fl_beta( (size_t)max_thr, 0.0 ), prof_beta_g( (size_t)max_thr, 0.0 );
	#endif

	// -------------------------------------------------------------------------
	// PASS 2 (Regime II: SpectralQ) — Forward Z = Q^T * S_hat, Energy, Adjoint V -> w_bond
	// -------------------------------------------------------------------------
	const int n_spec_tasks = (int)spec_tasks.size();
	if (n_spec_tasks > 0) {
		double * z64_ptr = (total_z64 > 0) ? ws.z64_buf.ensure( total_z64 ) : nullptr;
		float *  z32_ptr = (total_z32 > 0) ? ws.z32_buf.ensure( total_z32 ) : nullptr;

		const int use_thr = std::min( max_thr, std::max( 1, n_spec_tasks ) );

		FP_OMP( parallel num_threads(use_thr) )
		{
			#ifdef CXF_FASTPOT_PROFILE
				const int tid = fp_thread_id();
				double my_2as = 0.0, my_2ag = 0.0, my_2al = 0.0;
				double my_2cg = 0.0, my_2cc = 0.0;
				double my_fl2a = 0.0, my_fl2c = 0.0;
			#endif

			thread_local std::vector<double>   s_tile_d;
			thread_local std::vector<float>    s_tile_f;
			thread_local std::vector<uint16_t> s_tile_b16;
			thread_local std::vector<double>   tmp_d;
			thread_local std::vector<float>    tmp_f;
			thread_local std::vector<double>   z64_tile;
			thread_local std::vector<float>    z32_tile;
			thread_local std::vector<uint16_t> z16_tile;
			thread_local std::vector<double>   v_tile_d;
			thread_local std::vector<float>    v_tile_f;
			double w1_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
			double w2_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

			// Zero z64 & z32 in parallel
			if (total_z64 > 0) {
				FP_OMP( for schedule(static) nowait )
				for (size_t i = 0; i < total_z64; i++)
					z64_ptr[ i ] = 0.0;
			}
			if (total_z32 > 0) {
				FP_OMP( for schedule(static) )
				for (size_t i = 0; i < total_z32; i++)
					z32_ptr[ i ] = 0.0f;
			}
			FP_OMP( barrier )

			// Pass 2a: Forward projection Z = Q^T * S_hat
			FP_OMP( for schedule(dynamic, 1) )
			for (int t = 0; t < n_spec_tasks; t++) {
				const SpecTask & tk       = spec_tasks[ t ];
				const B2SpeciesModel & sm = kern.b2_species[ tk.s ];
				const int b               = sm.active_blocks[ tk.kbi ];
				const B2BlockMeta & bm    = kern.b2_blocks[ b ];
				const int n_cols          = bm.n_cols;
				const int ld_p            = fp_padded_ld( n_cols );
				const int * atoms         = spec_blk_atoms[ tk.s ][ tk.kbi ].data() + tk.c0;
				const size_t need_s       = (size_t)ld_p * (size_t)tk.nc;

				if (s_tile_d.size() < need_s)
					s_tile_d.resize( need_s );

				#ifdef CXF_FASTPOT_PROFILE
					const double ta0 = fp_wtime();
				#endif

				build_b2_block_s_tile( kern, bm, sbv_all, n_bond, inv_norm, atoms, tk.nc, s_tile_d.data(), (size_t)ld_p );

				#ifdef CXF_FASTPOT_PROFILE
					const double ta1 = fp_wtime();
					my_2as += (ta1 - ta0);
				#endif

				// FP64 head projection
				if (sm.r64 > 0) {
					const size_t need_t = (size_t)sm.r64 * (size_t)tk.nc;
					if (tmp_d.size() < need_t)
						tmp_d.resize( need_t );

					fp_gemm_d(
						true, false, sm.r64, tk.nc, n_cols,
						1.0, sm.Q64[ tk.kbi ].data(), n_cols,
						s_tile_d.data(), ld_p,
						0.0, tmp_d.data(), sm.r64
					);

					#ifdef CXF_FASTPOT_PROFILE
						const double ta_g = fp_wtime();
						my_2ag  += (ta_g - ta1);
						my_fl2a += 2.0 * (double)sm.r64 * (double)tk.nc * (double)n_cols;
					#endif

					double * z_sp_base = z64_ptr + z64_sp_off[ tk.s ];
					const int cc_off = (tk.nc > 1) ? ((b * 7) % tk.nc) : 0;
					for (int ci = 0; ci < tk.nc; ci++) {
						int cc = ci + cc_off;
						if (cc >= tk.nc) cc -= tk.nc;
						const int atom = atoms[ cc ];
						const int pos  = atom_pos_in_sp[ atom ];
						double * dst   = z_sp_base + (size_t)pos * (size_t)sm.r64;
						const double * src = tmp_d.data() + (size_t)cc * (size_t)sm.r64;
						atom_locks[ atom ].lock();
						for (int r = 0; r < sm.r64; r++)
							dst[ r ] += src[ r ];
						atom_locks[ atom ].unlock();
					}

					#ifdef CXF_FASTPOT_PROFILE
						my_2al += (fp_wtime() - ta_g);
					#endif
				}

				// FP32 / BF16 tail projection
				if (sm.r32 > 0) {
					#ifdef CXF_FASTPOT_PROFILE
						const double tb0 = fp_wtime();
					#endif

					const size_t need_t = (size_t)sm.r32 * (size_t)tk.nc;
					if (tmp_f.size() < need_t)
						tmp_f.resize( need_t );

					#if defined(CXF_FASTPOT_USE_CBLAS) && defined(CXF_FASTPOT_USE_BF16)
					if (sm.use_bf16_compute) {
						if (s_tile_b16.size() < need_s)
							s_tile_b16.resize( need_s );
						for (int cc = 0; cc < tk.nc; cc++) {
							const double * src = s_tile_d.data() + (size_t)cc * (size_t)ld_p;
							uint16_t * dst     = s_tile_b16.data() + (size_t)cc * (size_t)ld_p;
							for (int p = 0; p < n_cols; p++)
								dst[ p ] = fp32_to_bf16( (float)src[ p ] );
						}
						fp_gemm_bf16(
							true, false, sm.r32, tk.nc, n_cols,
							1.0f, sm.Q16[ tk.kbi ].data(), n_cols,
							s_tile_b16.data(), ld_p,
							0.0f, tmp_f.data(), sm.r32
						);
					} else
					#endif
					{
						if (s_tile_f.size() < need_s)
							s_tile_f.resize( need_s );
						for (int cc = 0; cc < tk.nc; cc++) {
							const double * src = s_tile_d.data() + (size_t)cc * (size_t)ld_p;
							float * dst        = s_tile_f.data() + (size_t)cc * (size_t)ld_p;
							for (int p = 0; p < n_cols; p++)
								dst[ p ] = (float)src[ p ];
						}
						fp_gemm_s(
							true, false, sm.r32, tk.nc, n_cols,
							1.0f, sm.Q32[ tk.kbi ].data(), n_cols,
							s_tile_f.data(), ld_p,
							0.0f, tmp_f.data(), sm.r32
						);
					}

					#ifdef CXF_FASTPOT_PROFILE
						const double tb_g = fp_wtime();
						my_2ag  += (tb_g - tb0);
						my_fl2a += 2.0 * (double)sm.r32 * (double)tk.nc * (double)n_cols;
					#endif

					float * z_sp_base = z32_ptr + z32_sp_off[ tk.s ];
					const int cc_off = (tk.nc > 1) ? ((b * 13 + 3) % tk.nc) : 0;
					for (int ci = 0; ci < tk.nc; ci++) {
						int cc = ci + cc_off;
						if (cc >= tk.nc) cc -= tk.nc;
						const int atom = atoms[ cc ];
						const int pos  = atom_pos_in_sp[ atom ];
						float * dst    = z_sp_base + (size_t)pos * (size_t)sm.r32;
						const float * src = tmp_f.data() + (size_t)cc * (size_t)sm.r32;
						atom_locks[ atom ].lock();
						for (int r = 0; r < sm.r32; r++)
							dst[ r ] += src[ r ];
						atom_locks[ atom ].unlock();
					}

					#ifdef CXF_FASTPOT_PROFILE
						my_2al += (fp_wtime() - tb_g);
					#endif
				}
			} // implicit barrier: z64 & z32 complete

			#ifdef CXF_FASTPOT_PROFILE
				FP_OMP_PRIMARY { t_p2a_end = fp_wtime(); }
			#endif

			// Pass 2b: Energy, c2, and scaled adjoint mode coefficients
			FP_OMP( for schedule(static) )
			for (int i = 0; i < n_atoms; i++) {
				if (inv_norm[ i ] == 0.0)
					continue;
				const int s = species[ i ];
				const B2SpeciesModel & sm = kern.b2_species[ s ];
				if (sm.regime != FastPotKernelRegime::SpectralQ)
					continue;

				const int pos    = atom_pos_in_sp[ i ];
				const double inr = inv_norm[ i ];
				const double two_inr = 2.0 * inr;
				double e_loc = 0.0;

				if (sm.r64 > 0) {
					double * z64 = z64_ptr + z64_sp_off[ s ] + (size_t)pos * (size_t)sm.r64;
					for (int r = 0; r < sm.r64; r++) {
						const double zr = z64[ r ];
						const double lz = sm.lam64[ r ] * zr;
						e_loc   += lz * zr;
						z64[ r ] = two_inr * lz;
					}
				}
				if (sm.r32 > 0) {
					float * z32 = z32_ptr + z32_sp_off[ s ] + (size_t)pos * (size_t)sm.r32;
					for (int r = 0; r < sm.r32; r++) {
						const double zr = (double)z32[ r ];
						const double lz = sm.lam32[ r ] * zr;
						e_loc   += lz * zr;
						z32[ r ] = (float)(two_inr * lz);
					}
				}
				energy_at[ i ] = e_loc;
				c2_at[ i ]     = (two_inr * inr) * e_loc;
			} // implicit barrier: scaled z64 & z32 ready

			#ifdef CXF_FASTPOT_PROFILE
				FP_OMP_PRIMARY { t_p2b_end = fp_wtime(); }
			#endif

			// Pass 2c: Adjoint GEMM V_tile = Q * z_scaled + immediate V_tile -> w_bond contraction
			FP_OMP( for schedule(dynamic, 1) )
			for (int t = 0; t < n_spec_tasks; t++) {
				const SpecTask & tk       = spec_tasks[ t ];
				const B2SpeciesModel & sm = kern.b2_species[ tk.s ];
				const int b               = sm.active_blocks[ tk.kbi ];
				const B2BlockMeta & bm    = kern.b2_blocks[ b ];
				const int n_cols          = bm.n_cols;
				const int * atoms         = spec_blk_atoms[ tk.s ][ tk.kbi ].data() + tk.c0;
				const size_t need_v       = (size_t)n_cols * (size_t)tk.nc;

				if (v_tile_d.size() < need_v)
					v_tile_d.resize( need_v );

				#ifdef CXF_FASTPOT_PROFILE
					const double tc0 = fp_wtime();
				#endif

				bool has_vd = false;
				if (sm.r64 > 0) {
					const size_t need_z = (size_t)sm.r64 * (size_t)tk.nc;
					if (z64_tile.size() < need_z)
						z64_tile.resize( need_z );
					const double * z_base = z64_ptr + z64_sp_off[ tk.s ];
					for (int cc = 0; cc < tk.nc; cc++) {
						const int pos = atom_pos_in_sp[ atoms[ cc ] ];
						std::memcpy(
							z64_tile.data() + (size_t)cc * (size_t)sm.r64,
							z_base + (size_t)pos * (size_t)sm.r64,
							(size_t)sm.r64 * sizeof(double)
						);
					}
					fp_gemm_d(
						false, false, n_cols, tk.nc, sm.r64,
						1.0, sm.Q64[ tk.kbi ].data(), n_cols,
						z64_tile.data(), sm.r64,
						0.0, v_tile_d.data(), n_cols
					);
					has_vd = true;
					#ifdef CXF_FASTPOT_PROFILE
						my_fl2c += 2.0 * (double)n_cols * (double)tk.nc * (double)sm.r64;
					#endif
				}

				if (sm.r32 > 0) {
					if (v_tile_f.size() < need_v)
						v_tile_f.resize( need_v );
					const float * z_base = z32_ptr + z32_sp_off[ tk.s ];

					#if defined(CXF_FASTPOT_USE_CBLAS) && defined(CXF_FASTPOT_USE_BF16)
					if (sm.use_bf16_compute) {
						const size_t need_z = (size_t)sm.r32 * (size_t)tk.nc;
						if (z16_tile.size() < need_z)
							z16_tile.resize( need_z );
						for (int cc = 0; cc < tk.nc; cc++) {
							const int pos = atom_pos_in_sp[ atoms[ cc ] ];
							const float * src = z_base + (size_t)pos * (size_t)sm.r32;
							uint16_t * dst    = z16_tile.data() + (size_t)cc * (size_t)sm.r32;
							for (int r = 0; r < sm.r32; r++)
								dst[ r ] = fp32_to_bf16( src[ r ] );
						}
						fp_gemm_bf16(
							false, false, n_cols, tk.nc, sm.r32,
							1.0f, sm.Q16[ tk.kbi ].data(), n_cols,
							z16_tile.data(), sm.r32,
							0.0f, v_tile_f.data(), n_cols
						);
					} else
					#endif
					{
						const size_t need_z = (size_t)sm.r32 * (size_t)tk.nc;
						if (z32_tile.size() < need_z)
							z32_tile.resize( need_z );
						for (int cc = 0; cc < tk.nc; cc++) {
							const int pos = atom_pos_in_sp[ atoms[ cc ] ];
							std::memcpy(
								z32_tile.data() + (size_t)cc * (size_t)sm.r32,
								z_base + (size_t)pos * (size_t)sm.r32,
								(size_t)sm.r32 * sizeof(float)
							);
						}
						fp_gemm_s(
							false, false, n_cols, tk.nc, sm.r32,
							1.0f, sm.Q32[ tk.kbi ].data(), n_cols,
							z32_tile.data(), sm.r32,
							0.0f, v_tile_f.data(), n_cols
						);
					}

					#ifdef CXF_FASTPOT_PROFILE
						my_fl2c += 2.0 * (double)n_cols * (double)tk.nc * (double)sm.r32;
					#endif

					if (has_vd) {
						for (size_t p = 0; p < need_v; p++)
							v_tile_d[ p ] += (double)v_tile_f[ p ];
					} else {
						for (size_t p = 0; p < need_v; p++)
							v_tile_d[ p ] = (double)v_tile_f[ p ];
						has_vd = true;
					}
				}

				#ifdef CXF_FASTPOT_PROFILE
					const double tc1 = fp_wtime();
					my_2cg += (tc1 - tc0);
				#endif

				if (has_vd) {
					const int cc_off = (tk.nc > 1) ? ((b * 11 + 5) % tk.nc) : 0;
					for (int ci = 0; ci < tk.nc; ci++) {
						int cc = ci + cc_off;
						if (cc >= tk.nc) cc -= tk.nc;
						const int atom = atoms[ cc ];
						contract_b2_block_v_to_wbond(
							kern, bm,
							v_tile_d.data() + (size_t)cc * (size_t)n_cols,
							1.0,
							sbv_all + (size_t)atom * n_bond,
							w1_loc, w2_loc,
							wb_all + (size_t)atom * n_bond,
							atom_locks[ atom ]
						);
					}
				}

				#ifdef CXF_FASTPOT_PROFILE
					my_2cc += (fp_wtime() - tc1);
				#endif
			}

			#ifdef CXF_FASTPOT_PROFILE
				prof_2a_s[ tid ]  = my_2as;
				prof_2a_g[ tid ]  = my_2ag;
				prof_2a_l[ tid ]  = my_2al;
				prof_2c_g[ tid ]  = my_2cg;
				prof_2c_c[ tid ]  = my_2cc;
				prof_fl_2a[ tid ] = my_fl2a;
				prof_fl_2c[ tid ] = my_fl2c;
			#endif
		}

		#ifdef CXF_FASTPOT_PROFILE
			t_p2c_end = fp_wtime();
		#endif
	}

	// -------------------------------------------------------------------------
	// PASS 2 (Regime I: BlockBeta) — Exact Two-Sided Block-Sparse beta_s * S_hat
	// -------------------------------------------------------------------------
	if (!beta_pair_tasks.empty()) {
		std::sort( beta_pair_tasks.begin(), beta_pair_tasks.end(), []( const BetaPairTask & a, const BetaPairTask & b ) {
			return a.weight > b.weight;
		} );

		double * beta_s_d = (total_beta_d > 0) ? ws.beta_s_buf.ensure( total_beta_d ) : nullptr;
		double * beta_v_d = (total_beta_d > 0) ? ws.beta_v_buf.ensure( total_beta_d ) : nullptr;
		float *  beta_s_f = (total_beta_f > 0) ? ws.beta_sf_buf.ensure( total_beta_f ) : nullptr;
		float *  beta_v_f = (total_beta_f > 0) ? ws.beta_vf_buf.ensure( total_beta_f ) : nullptr;

		struct BetaBlkSlot { int s; int kbi; };
		std::vector<BetaBlkSlot> beta_blk_slots;
		for (int s = 0; s < n_types; s++) {
			const B2SpeciesModel & sm = kern.b2_species[ s ];
			if (sm.regime != FastPotKernelRegime::BlockBeta) continue;
			for (int kbi = 0; kbi < sm.n_active_blocks; kbi++)
				if (!beta_blk_atoms[ s ][ kbi ].empty())
					beta_blk_slots.push_back( { s, kbi } );
		}

		const int n_bblk  = (int)beta_blk_slots.size();
		const int n_bpair = (int)beta_pair_tasks.size();
		const int use_thr = std::min( max_thr, std::max( { 1, n_bblk, n_bpair } ) );
		std::unique_ptr<PaddedSpinLock[]> bblk_locks( new PaddedSpinLock[ (size_t)n_types * (size_t)kern.n_blocks ] );

		FP_OMP( parallel num_threads(use_thr) )
		{
			#ifdef CXF_FASTPOT_PROFILE
				const int tid = fp_thread_id();
				double my_bg = 0.0, my_bfl = 0.0;
			#endif

			thread_local std::vector<int>    common_pos_i, common_pos_j;
			thread_local std::vector<double> sub_si_d, sub_sj_d, sub_vi_d, sub_vj_d;
			thread_local std::vector<float>  sub_si_f, sub_sj_f, sub_vi_f, sub_vj_f;
			double w1_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
			double w2_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

			// 1. Build S_hat per active block & zero V per active block
			FP_OMP( for schedule(dynamic, 1) )
			for (int idx = 0; idx < n_bblk; idx++) {
				const int s   = beta_blk_slots[ idx ].s;
				const int kbi = beta_blk_slots[ idx ].kbi;
				const B2SpeciesModel & sm = kern.b2_species[ s ];
				const B2BlockMeta & bm    = kern.b2_blocks[ sm.active_blocks[ kbi ] ];
				const std::vector<int> & ba = beta_blk_atoms[ s ][ kbi ];
				const int nv = (int)ba.size();
				const size_t elems = (size_t)bm.n_cols * (size_t)nv;

				if (!sm.beta_is_fp32) {
					double * sp = beta_s_d + beta_sv_off[ s ][ kbi ];
					double * vp = beta_v_d + beta_sv_off[ s ][ kbi ];
					build_b2_block_s_tile( kern, bm, sbv_all, n_bond, inv_norm, ba.data(), nv, sp, (size_t)bm.n_cols );
					std::memset( vp, 0, elems * sizeof(double) );
				} else {
					if (sub_si_d.size() < elems)
						sub_si_d.resize( elems );
					build_b2_block_s_tile( kern, bm, sbv_all, n_bond, inv_norm, ba.data(), nv, sub_si_d.data(), (size_t)bm.n_cols );
					float * sp = beta_s_f + beta_sv_off[ s ][ kbi ];
					float * vp = beta_v_f + beta_sv_off[ s ][ kbi ];
					for (size_t p = 0; p < elems; p++)
						sp[ p ] = (float)sub_si_d[ p ];
					std::memset( vp, 0, elems * sizeof(float) );
				}
			}

			// 2. Two-sided block-sparse symmetric GEMMs: V_i += beta_ij * S_j, V_j += beta_ij^T * S_i
			FP_OMP( for schedule(dynamic, 1) )
			for (int t = 0; t < n_bpair; t++) {
				const BetaPairTask & pt   = beta_pair_tasks[ t ];
				const int s               = pt.s;
				const int kbi             = pt.kbi;
				const int kbj             = pt.kbj;
				const B2SpeciesModel & sm = kern.b2_species[ s ];
				const int nci             = kern.b2_blocks[ sm.active_blocks[ kbi ] ].n_cols;
				const int ncj             = kern.b2_blocks[ sm.active_blocks[ kbj ] ].n_cols;
				const int pid             = fp_pair_block_id( kbi, kbj, sm.n_active_blocks );

				#ifdef CXF_FASTPOT_PROFILE
					const double tbg0 = fp_wtime();
				#endif

				if (kbi == kbj) {
					const int nv = (int)beta_blk_atoms[ s ][ kbi ].size();
					const size_t lock_id = (size_t)s * (size_t)kern.n_blocks + (size_t)kbi;
					if (!sm.beta_is_fp32) {
						const double * sp = beta_s_d + beta_sv_off[ s ][ kbi ];
						double * vp       = beta_v_d + beta_sv_off[ s ][ kbi ];
						const size_t elems = (size_t)nci * (size_t)nv;
						if (sub_vi_d.size() < elems) sub_vi_d.resize( elems );
						fp_gemm_d( false, false, nci, nv, nci, 1.0, sm.beta_d[ pid ].data(), nci, sp, nci, 0.0, sub_vi_d.data(), nci );
						bblk_locks[ lock_id ].lock();
						for (size_t p = 0; p < elems; p++) vp[ p ] += sub_vi_d[ p ];
						bblk_locks[ lock_id ].unlock();
					} else {
						const float * sp = beta_s_f + beta_sv_off[ s ][ kbi ];
						float * vp       = beta_v_f + beta_sv_off[ s ][ kbi ];
						const size_t elems = (size_t)nci * (size_t)nv;
						if (sub_vi_f.size() < elems) sub_vi_f.resize( elems );
						fp_gemm_s( false, false, nci, nv, nci, 1.0f, sm.beta_f[ pid ].data(), nci, sp, nci, 0.0f, sub_vi_f.data(), nci );
						bblk_locks[ lock_id ].lock();
						for (size_t p = 0; p < elems; p++) vp[ p ] += sub_vi_f[ p ];
						bblk_locks[ lock_id ].unlock();
					}
					#ifdef CXF_FASTPOT_PROFILE
						my_bfl += 2.0 * (double)nci * (double)nci * (double)nv;
					#endif
				} else {
					const int n_st = (int)sp_atoms[ s ].size();
					const int * posi_map = beta_atom_pos[ s ].data() + (size_t)kbi * (size_t)n_st;
					const int * posj_map = beta_atom_pos[ s ].data() + (size_t)kbj * (size_t)n_st;
					common_pos_i.clear();
					common_pos_j.clear();
					for (int j = 0; j < n_st; j++) {
						if ((posi_map[ j ] >= 0) && (posj_map[ j ] >= 0)) {
							common_pos_i.push_back( posi_map[ j ] );
							common_pos_j.push_back( posj_map[ j ] );
						}
					}
					const int nc = (int)common_pos_i.size();
					if (nc == 0) continue;

					const size_t lock_i = (size_t)s * (size_t)kern.n_blocks + (size_t)kbi;
					const size_t lock_j = (size_t)s * (size_t)kern.n_blocks + (size_t)kbj;

					if (!sm.beta_is_fp32) {
						const double * si_all = beta_s_d + beta_sv_off[ s ][ kbi ];
						const double * sj_all = beta_s_d + beta_sv_off[ s ][ kbj ];
						double * vi_all       = beta_v_d + beta_sv_off[ s ][ kbi ];
						double * vj_all       = beta_v_d + beta_sv_off[ s ][ kbj ];
						const size_t ei = (size_t)nci * (size_t)nc;
						const size_t ej = (size_t)ncj * (size_t)nc;
						if (sub_si_d.size() < ei) sub_si_d.resize( ei );
						if (sub_sj_d.size() < ej) sub_sj_d.resize( ej );
						if (sub_vi_d.size() < ei) sub_vi_d.resize( ei );
						if (sub_vj_d.size() < ej) sub_vj_d.resize( ej );

						for (int c = 0; c < nc; c++) {
							std::memcpy( sub_si_d.data() + (size_t)c * (size_t)nci, si_all + (size_t)common_pos_i[ c ] * (size_t)nci, (size_t)nci * sizeof(double) );
							std::memcpy( sub_sj_d.data() + (size_t)c * (size_t)ncj, sj_all + (size_t)common_pos_j[ c ] * (size_t)ncj, (size_t)ncj * sizeof(double) );
						}
						fp_gemm_d( false, false, nci, nc, ncj, 1.0, sm.beta_d[ pid ].data(), nci, sub_sj_d.data(), ncj, 0.0, sub_vi_d.data(), nci );
						fp_gemm_d( true,  false, ncj, nc, nci, 1.0, sm.beta_d[ pid ].data(), nci, sub_si_d.data(), nci, 0.0, sub_vj_d.data(), ncj );

						bblk_locks[ lock_i ].lock();
						for (int c = 0; c < nc; c++) {
							double * dst = vi_all + (size_t)common_pos_i[ c ] * (size_t)nci;
							const double * src = sub_vi_d.data() + (size_t)c * (size_t)nci;
							for (int r = 0; r < nci; r++) dst[ r ] += src[ r ];
						}
						bblk_locks[ lock_i ].unlock();

						bblk_locks[ lock_j ].lock();
						for (int c = 0; c < nc; c++) {
							double * dst = vj_all + (size_t)common_pos_j[ c ] * (size_t)ncj;
							const double * src = sub_vj_d.data() + (size_t)c * (size_t)ncj;
							for (int r = 0; r < ncj; r++) dst[ r ] += src[ r ];
						}
						bblk_locks[ lock_j ].unlock();
					} else {
						const float * si_all = beta_s_f + beta_sv_off[ s ][ kbi ];
						const float * sj_all = beta_s_f + beta_sv_off[ s ][ kbj ];
						float * vi_all       = beta_v_f + beta_sv_off[ s ][ kbi ];
						float * vj_all       = beta_v_f + beta_sv_off[ s ][ kbj ];
						const size_t ei = (size_t)nci * (size_t)nc;
						const size_t ej = (size_t)ncj * (size_t)nc;
						if (sub_si_f.size() < ei) sub_si_f.resize( ei );
						if (sub_sj_f.size() < ej) sub_sj_f.resize( ej );
						if (sub_vi_f.size() < ei) sub_vi_f.resize( ei );
						if (sub_vj_f.size() < ej) sub_vj_f.resize( ej );

						for (int c = 0; c < nc; c++) {
							std::memcpy( sub_si_f.data() + (size_t)c * (size_t)nci, si_all + (size_t)common_pos_i[ c ] * (size_t)nci, (size_t)nci * sizeof(float) );
							std::memcpy( sub_sj_f.data() + (size_t)c * (size_t)ncj, sj_all + (size_t)common_pos_j[ c ] * (size_t)ncj, (size_t)ncj * sizeof(float) );
						}
						fp_gemm_s( false, false, nci, nc, ncj, 1.0f, sm.beta_f[ pid ].data(), nci, sub_sj_f.data(), ncj, 0.0f, sub_vi_f.data(), nci );
						fp_gemm_s( true,  false, ncj, nc, nci, 1.0f, sm.beta_f[ pid ].data(), nci, sub_si_f.data(), nci, 0.0f, sub_vj_f.data(), ncj );

						bblk_locks[ lock_i ].lock();
						for (int c = 0; c < nc; c++) {
							float * dst = vi_all + (size_t)common_pos_i[ c ] * (size_t)nci;
							const float * src = sub_vi_f.data() + (size_t)c * (size_t)nci;
							for (int r = 0; r < nci; r++) dst[ r ] += src[ r ];
						}
						bblk_locks[ lock_i ].unlock();

						bblk_locks[ lock_j ].lock();
						for (int c = 0; c < nc; c++) {
							float * dst = vj_all + (size_t)common_pos_j[ c ] * (size_t)ncj;
							const float * src = sub_vj_f.data() + (size_t)c * (size_t)ncj;
							for (int r = 0; r < ncj; r++) dst[ r ] += src[ r ];
						}
						bblk_locks[ lock_j ].unlock();
					}
					#ifdef CXF_FASTPOT_PROFILE
						my_bfl += 4.0 * (double)nci * (double)ncj * (double)nc;
					#endif
				}

				#ifdef CXF_FASTPOT_PROFILE
					my_bg += (fp_wtime() - tbg0);
				#endif
			} // implicit barrier: beta_v complete

			// 3. Accumulate energy = S_hat^T * V and contract (2 * inv_norm * V) -> w_bond
			FP_OMP( for schedule(dynamic, 1) )
			for (int idx = 0; idx < n_bblk; idx++) {
				const int s   = beta_blk_slots[ idx ].s;
				const int kbi = beta_blk_slots[ idx ].kbi;
				const B2SpeciesModel & sm = kern.b2_species[ s ];
				const B2BlockMeta & bm    = kern.b2_blocks[ sm.active_blocks[ kbi ] ];
				const std::vector<int> & ba = beta_blk_atoms[ s ][ kbi ];
				const int nv = (int)ba.size();
				const int nc = bm.n_cols;

				if (sm.beta_is_fp32 && ((int)sub_vi_d.size() < nc))
					sub_vi_d.resize( (size_t)nc );

				for (int j = 0; j < nv; j++) {
					const int atom = ba[ j ];
					double dot_sv = 0.0;
					const double * vcol_ptr = nullptr;

					if (!sm.beta_is_fp32) {
						const double * scol = beta_s_d + beta_sv_off[ s ][ kbi ] + (size_t)j * (size_t)nc;
						const double * vcol = beta_v_d + beta_sv_off[ s ][ kbi ] + (size_t)j * (size_t)nc;
						for (int r = 0; r < nc; r++)
							dot_sv += scol[ r ] * vcol[ r ];
						vcol_ptr = vcol;
					} else {
						const float * scol = beta_s_f + beta_sv_off[ s ][ kbi ] + (size_t)j * (size_t)nc;
						const float * vcol = beta_v_f + beta_sv_off[ s ][ kbi ] + (size_t)j * (size_t)nc;
						for (int r = 0; r < nc; r++) {
							const double vr = (double)vcol[ r ];
							dot_sv += (double)scol[ r ] * vr;
							sub_vi_d[ r ] = vr;
						}
						vcol_ptr = sub_vi_d.data();
					}

					atom_locks[ atom ].lock();
					energy_at[ atom ] += dot_sv;
					atom_locks[ atom ].unlock();

					contract_b2_block_v_to_wbond(
						kern, bm, vcol_ptr, 2.0 * inv_norm[ atom ],
						sbv_all + (size_t)atom * n_bond,
						w1_loc, w2_loc,
						wb_all + (size_t)atom * n_bond,
						atom_locks[ atom ]
					);
				}
			}

			// 4. Finalize c2 for BlockBeta species
			FP_OMP( for schedule(static) )
			for (int i = 0; i < n_atoms; i++) {
				if (inv_norm[ i ] == 0.0) continue;
				const int s = species[ i ];
				if (kern.b2_species[ s ].regime == FastPotKernelRegime::BlockBeta)
					c2_at[ i ] = 2.0 * (inv_norm[ i ] * inv_norm[ i ]) * energy_at[ i ];
			}

			#ifdef CXF_FASTPOT_PROFILE
				prof_beta_g[ tid ]  = my_bg;
				prof_fl_beta[ tid ] = my_bfl;
			#endif
		}

		#ifdef CXF_FASTPOT_PROFILE
			t_beta_end = fp_wtime();
		#endif
	}

	// -------------------------------------------------------------------------
	// PASS 3: Fold -c2*d into w_bond + On-the-Fly Spline/Y_lm Derivatives ->
	//         Forces & Optional Stress + Parallel Lock-Free Reduction
	// -------------------------------------------------------------------------
	#ifdef CXF_FASTPOT_PROFILE
		const double t_p3_0 = fp_wtime();
		double t_p3_red = t_p3_0;
		std::vector<double> prof_p3( (size_t)max_thr, 0.0 );
	#endif

	const int p3_thr = std::min( max_thr, std::max( 1, n_atoms ) );
	const size_t f_len = (size_t)n_force_atoms * 3;
	double * thr_f_all = ws.thr_forces_buf.ensure( (size_t)p3_thr * f_len );

	double energy_kern = 0.0;
	double s_acc0 = 0.0, s_acc1 = 0.0, s_acc2 = 0.0, s_acc3 = 0.0, s_acc4 = 0.0, s_acc5 = 0.0;
	const bool do_stress = (stress_acc != nullptr);

	FP_OMP( parallel num_threads(p3_thr) reduction(+:energy_kern,s_acc0,s_acc1,s_acc2,s_acc3,s_acc4,s_acc5) )
	{
		const int tid = fp_thread_id();
		#ifdef CXF_FASTPOT_PROFILE
			const double tp3_s = fp_wtime();
		#endif

		double * my_f = thr_f_all + (size_t)tid * f_len;
		std::memset( my_f, 0, f_len * sizeof(double) );

		double R_loc[ kMaxRadN ], dR_loc[ kMaxRadN ];
		double Y_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double Yx_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double Yy_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double Yz_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double rw_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

		FP_OMP( for schedule(dynamic, 4) )
		for (int i = 0; i < n_atoms; i++) {
			if (inv_norm[ i ] == 0.0)
				continue;

			energy_kern += energy_at[ i ];

			const double * sbv_i = sbv_all + (size_t)i * n_bond;
			double * wb_i        = wb_all  + (size_t)i * n_bond;
			const uint64_t bmask = sbv_mask[ i ];
			const double c2_i    = c2_at[ i ];

			if (c2_i != 0.0)
				fold_atom_b2_norm_deriv( kern, sbv_i, bmask, -c2_i, wb_i );

			const int s_i   = species[ i ];
			const int beg   = neigh_off[ i ];
			const int end   = neigh_off[ i + 1 ];
			const size_t i3 = (size_t)i * 3;
			double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;

			for (int k = beg; k < end; k++) {
				const int j_atom = neigh_idx[ k ];
				const int s_n    = (neigh_sp_arr != nullptr) ? neigh_sp_arr[ k ] : species[ j_atom ];
				const double rcut = kern.cutoffs[ (size_t)s_i * (size_t)nos + (size_t)s_n ];
				const double r    = rel_r[ (std::ptrdiff_t)k * rstr ];
				if (r > rcut)
					continue;

				const int N_sn = kern.nbas_rad[ s_n ];
				if (N_sn == 0)
					continue;

				const double x     = rel_x[ (std::ptrdiff_t)k * rstr ];
				const double y     = rel_y[ (std::ptrdiff_t)k * rstr ];
				const double z     = rel_z[ (std::ptrdiff_t)k * rstr ];
				const double inv_r = (r > 0.0) ? (1.0 / r) : 0.0;
				const double xrel  = x * inv_r;
				const double yrel  = y * inv_r;
				const double zrel  = z * inv_r;

				kern.spline.eval_vals_derivs( s_i, s_n, r, R_loc, dR_loc );
				eval_real_Y_vals_derivs( x, y, z, inv_r, lmax, Y_loc, Yx_loc, Yy_loc, Yz_loc );

				const double * wb_sp = wb_i + (size_t)kern.bond_off[ s_n ];
				for (int h = 0; h < n_harm; h++)
					rw_loc[ h ] = 0.0;

				double fv_rad = 0.0;
				for (int n = 0; n < N_sn; n++) {
					const double rv  = R_loc[ n ];
					const double drv = dR_loc[ n ];
					const double * wn = wb_sp + (size_t)n * (size_t)n_harm;
					double dot_y = 0.0;
					for (int h = 0; h < n_harm; h++) {
						const double w = wn[ h ];
						dot_y       += w * Y_loc[ h ];
						rw_loc[ h ] += rv * w;
					}
					fv_rad += drv * dot_y;
				}

				double gx = 0.0, gy = 0.0, gz = 0.0;
				for (int h = 0; h < n_harm; h++) {
					const double rw = rw_loc[ h ];
					gx += rw * Yx_loc[ h ];
					gy += rw * Yy_loc[ h ];
					gz += rw * Yz_loc[ h ];
				}

				const double fv0 = fv_rad * xrel + gx;
				const double fv1 = fv_rad * yrel + gy;
				const double fv2 = fv_rad * zrel + gz;

				fi0 += fv0;
				fi1 += fv1;
				fi2 += fv2;

				const size_t j3 = (size_t)j_atom * 3;
				my_f[ j3 + 0 ] -= fv0;
				my_f[ j3 + 1 ] -= fv1;
				my_f[ j3 + 2 ] -= fv2;

				if (do_stress) {
					s_acc0 += fv0 * x;
					s_acc1 += fv0 * y;
					s_acc2 += fv0 * z;
					s_acc3 += fv1 * y;
					s_acc4 += fv1 * z;
					s_acc5 += fv2 * z;
				}
			}

			my_f[ i3 + 0 ] += fi0;
			my_f[ i3 + 1 ] += fi1;
			my_f[ i3 + 2 ] += fi2;
		} // implicit barrier

		#ifdef CXF_FASTPOT_PROFILE
			prof_p3[ tid ] = fp_wtime() - tp3_s;
			FP_OMP_PRIMARY { t_p3_red = fp_wtime(); }
		#endif

		// Lock-free parallel force reduction into forces_acc
		FP_OMP( for schedule(static) )
		for (size_t p = 0; p < f_len; p++) {
			double sum = 0.0;
			for (int t = 0; t < p3_thr; t++)
				sum += thr_f_all[ (size_t)t * f_len + p ];
			forces_acc[ p ] += sum;
		}
	}

	energy_acc += energy_kern;
	if (do_stress) {
		stress_acc[ 0 ] += s_acc0;
		stress_acc[ 1 ] += s_acc1;
		stress_acc[ 2 ] += s_acc2;
		stress_acc[ 3 ] += s_acc3;
		stress_acc[ 4 ] += s_acc4;
		stress_acc[ 5 ] += s_acc5;
	}

	#ifdef CXF_FASTPOT_PROFILE
		const double t_total1 = fp_wtime();
		double p1_min = 1e30, p1_max = 0.0, p3_min = 1e30, p3_max = 0.0;
		for (int t = 0; t < max_thr; t++) {
			if (prof_p1[ t ] < p1_min) p1_min = prof_p1[ t ];
			if (prof_p1[ t ] > p1_max) p1_max = prof_p1[ t ];
		}
		for (int t = 0; t < p3_thr; t++) {
			if (prof_p3[ t ] < p3_min) p3_min = prof_p3[ t ];
			if (prof_p3[ t ] > p3_max) p3_max = prof_p3[ t ];
		}
		FP_PRINTF( inst,
			"FastPot[B2 k=%d]: total=%.2f ms | P1(sbv+norm)=%.2f [thr %.2f..%.2f]  P2_setup=%.2f  P3(deriv+F)=%.2f [thr %.2f..%.2f]  red=%.2f\n",
			kernel_idx,
			(t_total1 - t_total0) * 1e3,
			(t_p1_1 - t_p1_0) * 1e3, p1_min * 1e3, p1_max * 1e3,
			(t_p2_setup - t_p1_1) * 1e3,
			(t_p3_red - t_p3_0) * 1e3, p3_min * 1e3, p3_max * 1e3,
			(t_total1 - t_p3_red) * 1e3 );

		if (n_spec_tasks > 0) {
			const int sthr = std::min( max_thr, std::max( 1, n_spec_tasks ) );
			double s2as = 0.0, s2ag = 0.0, s2al = 0.0, s2cg = 0.0, s2cc = 0.0;
			double fl2a = 0.0, fl2c = 0.0;
			double min2a = 1e30, max2a = 0.0, min2c = 1e30, max2c = 0.0;
			for (int t = 0; t < sthr; t++) {
				s2as += prof_2a_s[ t ]; s2ag += prof_2a_g[ t ]; s2al += prof_2a_l[ t ];
				s2cg += prof_2c_g[ t ]; s2cc += prof_2c_c[ t ];
				fl2a += prof_fl_2a[ t ]; fl2c += prof_fl_2c[ t ];
				const double t2a = prof_2a_s[ t ] + prof_2a_g[ t ] + prof_2a_l[ t ];
				const double t2c = prof_2c_g[ t ] + prof_2c_c[ t ];
				if (t2a < min2a) min2a = t2a; if (t2a > max2a) max2a = t2a;
				if (t2c < min2c) min2c = t2c; if (t2c > max2c) max2c = t2c;
			}
			const double avg2ag = s2ag / (double)sthr;
			const double avg2cg = s2cg / (double)sthr;
			const double tf2a   = (avg2ag > 0.0) ? (fl2a / avg2ag * 1e-12) : 0.0;
			const double tf2c   = (avg2cg > 0.0) ? (fl2c / avg2cg * 1e-12) : 0.0;
			FP_PRINTF( inst,
				"  SpectralQ(tasks=%d, thr=%d): 2a=%.2f [tile=%.2f gemm=%.2f(%.2f TF/s, %.1f GF) lock=%.2f | thr %.2f..%.2f]  2b=%.2f  2c=%.2f [gemm=%.2f(%.2f TF/s, %.1f GF) wb=%.2f | thr %.2f..%.2f] ms\n",
				n_spec_tasks, sthr,
				(t_p2a_end - t_p2_setup) * 1e3, (s2as / sthr) * 1e3, avg2ag * 1e3, tf2a, fl2a * 1e-9, (s2al / sthr) * 1e3, min2a * 1e3, max2a * 1e3,
				(t_p2b_end - t_p2a_end) * 1e3,
				(t_p2c_end - t_p2b_end) * 1e3, avg2cg * 1e3, tf2c, fl2c * 1e-9, (s2cc / sthr) * 1e3, min2c * 1e3, max2c * 1e3 );
		}
		if (!beta_pair_tasks.empty()) {
			const int bthr = std::min( max_thr, std::max( 1, (int)beta_pair_tasks.size() ) );
			double sbg = 0.0, flb = 0.0, minb = 1e30, maxb = 0.0;
			for (int t = 0; t < bthr; t++) {
				sbg += prof_beta_g[ t ]; flb += prof_fl_beta[ t ];
				if (prof_beta_g[ t ] < minb) minb = prof_beta_g[ t ];
				if (prof_beta_g[ t ] > maxb) maxb = prof_beta_g[ t ];
			}
			const double avgbg = sbg / (double)bthr;
			const double tfb   = (avgbg > 0.0) ? (flb / avgbg * 1e-12) : 0.0;
			FP_PRINTF( inst,
				"  BlockBeta(pairs=%d, thr=%d): wall=%.2f ms | avg_gemm=%.2f ms (%.2f TF/s, %.1f GF) [thr %.2f..%.2f]\n",
				(int)beta_pair_tasks.size(), bthr,
				(t_beta_end - t_p2c_end) * 1e3, avgbg * 1e3, tfb, flb * 1e-9, minb * 1e3, maxb * 1e3 );
		}
	#else
		(void)inst;
		(void)kernel_idx;
	#endif
}


// -----------------------------------------------------------------------------
// Standalone Linked-Cell / Periodic-Sweep Neighbor List Builder
// Supports general 3x3 triclinic periodic cells and non-periodic clusters.
// -----------------------------------------------------------------------------
static double build_internal_neighbor_list(
		const double * cell_cols_3x3,
		const bool periodic,
		const int n_atoms,
		const int * species,
		const double * pos_xyz,
		const double rcut,
		FastPotWorkspace & ws,
		FastPotNeighborView & view
	) {

	view = FastPotNeighborView();
	view.n_atoms       = n_atoms;
	view.n_force_atoms = n_atoms;
	view.species       = species;
	view.rel_stride    = 1;

	ws.nl_offsets.assign( (size_t)n_atoms + 1, 0 );
	ws.nl_indices.clear();
	ws.nl_species.clear();
	ws.nl_r.clear();
	ws.nl_x.clear();
	ws.nl_y.clear();
	ws.nl_z.clear();

	if ((n_atoms <= 0) || (rcut <= 0.0)) {
		view.neigh_offsets = ws.nl_offsets.data();
		return 0.0;
	}

	const double rcut2 = rcut * rcut;
	double volume      = 0.0;

	// Column vectors a = c0, b = c1, c = c2
	double C[ 9 ] = { 0.0 };
	double Cinv[ 9 ] = { 0.0 };
	int sweep[ 3 ] = { 0, 0, 0 };

	std::vector<double> wrap_pos( (size_t)n_atoms * 3 );
	if (periodic && (cell_cols_3x3 != nullptr)) {
		for (int i = 0; i < 9; i++)
			C[ i ] = cell_cols_3x3[ i ];

		// Cross products for volume & inverse
		const double cx0 = C[ 4 ] * C[ 8 ] - C[ 5 ] * C[ 7 ];
		const double cy0 = C[ 5 ] * C[ 6 ] - C[ 3 ] * C[ 8 ];
		const double cz0 = C[ 3 ] * C[ 7 ] - C[ 4 ] * C[ 6 ];
		const double det = C[ 0 ] * cx0 + C[ 1 ] * cy0 + C[ 2 ] * cz0;
		volume = std::fabs( det );

		const double inv_det = (std::fabs( det ) > 1.0e-15) ? (1.0 / det) : 0.0;
		// Inverse stored row-major: row 0 = (c1 x c2)/det, row 1 = (c2 x c0)/det, row 2 = (c0 x c1)/det
		Cinv[ 0 ] = cx0 * inv_det;
		Cinv[ 1 ] = cy0 * inv_det;
		Cinv[ 2 ] = cz0 * inv_det;
		Cinv[ 3 ] = (C[ 7 ] * C[ 2 ] - C[ 8 ] * C[ 1 ]) * inv_det;
		Cinv[ 4 ] = (C[ 8 ] * C[ 0 ] - C[ 6 ] * C[ 2 ]) * inv_det;
		Cinv[ 5 ] = (C[ 6 ] * C[ 1 ] - C[ 7 ] * C[ 0 ]) * inv_det;
		Cinv[ 6 ] = (C[ 1 ] * C[ 5 ] - C[ 2 ] * C[ 4 ]) * inv_det;
		Cinv[ 7 ] = (C[ 2 ] * C[ 3 ] - C[ 0 ] * C[ 5 ]) * inv_det;
		Cinv[ 8 ] = (C[ 0 ] * C[ 4 ] - C[ 1 ] * C[ 3 ]) * inv_det;

		// Perpendicular heights h_k = 1 / ||row_k(Cinv)||
		for (int k = 0; k < 3; k++) {
			const double nrm = std::sqrt(
				Cinv[ 3 * k + 0 ] * Cinv[ 3 * k + 0 ] +
				Cinv[ 3 * k + 1 ] * Cinv[ 3 * k + 1 ] +
				Cinv[ 3 * k + 2 ] * Cinv[ 3 * k + 2 ]
			);
			sweep[ k ] = (int)std::ceil( rcut * nrm );
			if (sweep[ k ] < 1) sweep[ k ] = 1;
		}

		// Wrap positions into fractional [0, 1)^3
		for (int i = 0; i < n_atoms; i++) {
			const double px = pos_xyz[ 3 * i + 0 ];
			const double py = pos_xyz[ 3 * i + 1 ];
			const double pz = pos_xyz[ 3 * i + 2 ];
			double fa = Cinv[ 0 ] * px + Cinv[ 1 ] * py + Cinv[ 2 ] * pz;
			double fb = Cinv[ 3 ] * px + Cinv[ 4 ] * py + Cinv[ 5 ] * pz;
			double fc = Cinv[ 6 ] * px + Cinv[ 7 ] * py + Cinv[ 8 ] * pz;
			fa -= std::floor( fa );
			fb -= std::floor( fb );
			fc -= std::floor( fc );
			wrap_pos[ 3 * i + 0 ] = fa * C[ 0 ] + fb * C[ 3 ] + fc * C[ 6 ];
			wrap_pos[ 3 * i + 1 ] = fa * C[ 1 ] + fb * C[ 4 ] + fc * C[ 7 ];
			wrap_pos[ 3 * i + 2 ] = fa * C[ 2 ] + fb * C[ 5 ] + fc * C[ 8 ];
		}
	} else {
		std::memcpy( wrap_pos.data(), pos_xyz, (size_t)n_atoms * 3 * sizeof(double) );
	}

	// Per-atom temporary neighbor lists (parallel across atoms)
	struct NeighRec { int j; int sp; double r, x, y, z; };
	std::vector<std::vector<NeighRec>> per_atom( (size_t)n_atoms );

	// Use fractional linked cells when periodic and box >= 3 * rcut in all directions
	bool use_cells = false;
	int ncell[ 3 ] = { 1, 1, 1 };
	if (periodic && (volume > 1.0e-12) && (n_atoms > 64)) {
		use_cells = true;
		for (int k = 0; k < 3; k++) {
			const double nrm = std::sqrt(
				Cinv[ 3 * k + 0 ] * Cinv[ 3 * k + 0 ] +
				Cinv[ 3 * k + 1 ] * Cinv[ 3 * k + 1 ] +
				Cinv[ 3 * k + 2 ] * Cinv[ 3 * k + 2 ]
			);
			const int nc = (int)std::floor( 1.0 / std::max( rcut * nrm, 1.0e-12 ) );
			if (nc < 3) {
				use_cells = false;
				break;
			}
			ncell[ k ] = std::min( nc, 32 );
		}
	}

	if (use_cells) {
		const int nx = ncell[ 0 ], ny = ncell[ 1 ], nz = ncell[ 2 ];
		const int n_cells = nx * ny * nz;
		std::vector<int> head( (size_t)n_cells, -1 );
		std::vector<int> next( (size_t)n_atoms, -1 );
		std::vector<int> atom_cell( (size_t)n_atoms * 3 );

		for (int i = 0; i < n_atoms; i++) {
			const double px = wrap_pos[ 3 * i + 0 ];
			const double py = wrap_pos[ 3 * i + 1 ];
			const double pz = wrap_pos[ 3 * i + 2 ];
			double fa = Cinv[ 0 ] * px + Cinv[ 1 ] * py + Cinv[ 2 ] * pz;
			double fb = Cinv[ 3 ] * px + Cinv[ 4 ] * py + Cinv[ 5 ] * pz;
			double fc = Cinv[ 6 ] * px + Cinv[ 7 ] * py + Cinv[ 8 ] * pz;
			int ix = (int)(fa * (double)nx); if (ix < 0) ix = 0; if (ix >= nx) ix = nx - 1;
			int iy = (int)(fb * (double)ny); if (iy < 0) iy = 0; if (iy >= ny) iy = ny - 1;
			int iz = (int)(fc * (double)nz); if (iz < 0) iz = 0; if (iz >= nz) iz = nz - 1;
			atom_cell[ 3 * i + 0 ] = ix;
			atom_cell[ 3 * i + 1 ] = iy;
			atom_cell[ 3 * i + 2 ] = iz;
			const int cid = (ix * ny + iy) * nz + iz;
			next[ i ] = head[ cid ];
			head[ cid ] = i;
		}

		FP_OMP( parallel for schedule(dynamic, 8) )
		for (int i = 0; i < n_atoms; i++) {
			const int ix0 = atom_cell[ 3 * i + 0 ];
			const int iy0 = atom_cell[ 3 * i + 1 ];
			const int iz0 = atom_cell[ 3 * i + 2 ];
			const double xi = wrap_pos[ 3 * i + 0 ];
			const double yi = wrap_pos[ 3 * i + 1 ];
			const double zi = wrap_pos[ 3 * i + 2 ];
			std::vector<NeighRec> & list = per_atom[ i ];
			list.reserve( 32 );

			for (int dx = -1; dx <= 1; dx++) {
				int ix = ix0 + dx;
				double sa = 0.0;
				if (ix < 0)       { ix += nx; sa = -1.0; }
				else if (ix >= nx){ ix -= nx; sa =  1.0; }
				for (int dy = -1; dy <= 1; dy++) {
					int iy = iy0 + dy;
					double sb = 0.0;
					if (iy < 0)       { iy += ny; sb = -1.0; }
					else if (iy >= ny){ iy -= ny; sb =  1.0; }
					for (int dz = -1; dz <= 1; dz++) {
						int iz = iz0 + dz;
						double sc = 0.0;
						if (iz < 0)       { iz += nz; sc = -1.0; }
						else if (iz >= nz){ iz -= nz; sc =  1.0; }

						const double shx = sa * C[ 0 ] + sb * C[ 3 ] + sc * C[ 6 ];
						const double shy = sa * C[ 1 ] + sb * C[ 4 ] + sc * C[ 7 ];
						const double shz = sa * C[ 2 ] + sb * C[ 5 ] + sc * C[ 8 ];
						const int cid = (ix * ny + iy) * nz + iz;

						for (int j = head[ cid ]; j >= 0; j = next[ j ]) {
							if ((j == i) && (sa == 0.0) && (sb == 0.0) && (sc == 0.0))
								continue;
							const double rx = (wrap_pos[ 3 * j + 0 ] + shx) - xi;
							const double ry = (wrap_pos[ 3 * j + 1 ] + shy) - yi;
							const double rz = (wrap_pos[ 3 * j + 2 ] + shz) - zi;
							const double d2 = rx * rx + ry * ry + rz * rz;
							if (d2 <= rcut2)
								list.push_back( { j, species[ j ], std::sqrt( d2 ), rx, ry, rz } );
						}
					}
				}
			}
		}
	} else {
		const int sx = periodic ? sweep[ 0 ] : 0;
		const int sy = periodic ? sweep[ 1 ] : 0;
		const int sz = periodic ? sweep[ 2 ] : 0;

		FP_OMP( parallel for schedule(dynamic, 4) )
		for (int i = 0; i < n_atoms; i++) {
			const double xi = wrap_pos[ 3 * i + 0 ];
			const double yi = wrap_pos[ 3 * i + 1 ];
			const double zi = wrap_pos[ 3 * i + 2 ];
			std::vector<NeighRec> & list = per_atom[ i ];
			list.reserve( 32 );

			for (int sa = -sx; sa <= sx; sa++) {
				for (int sb = -sy; sb <= sy; sb++) {
					for (int sc = -sz; sc <= sz; sc++) {
						const double shx = (double)sa * C[ 0 ] + (double)sb * C[ 3 ] + (double)sc * C[ 6 ];
						const double shy = (double)sa * C[ 1 ] + (double)sb * C[ 4 ] + (double)sc * C[ 7 ];
						const double shz = (double)sa * C[ 2 ] + (double)sb * C[ 5 ] + (double)sc * C[ 8 ];
						const bool zero_sh = ((sa == 0) && (sb == 0) && (sc == 0));

						for (int j = 0; j < n_atoms; j++) {
							if (zero_sh && (j == i))
								continue;
							const double rx = (wrap_pos[ 3 * j + 0 ] + shx) - xi;
							const double ry = (wrap_pos[ 3 * j + 1 ] + shy) - yi;
							const double rz = (wrap_pos[ 3 * j + 2 ] + shz) - zi;
							const double d2 = rx * rx + ry * ry + rz * rz;
							if (d2 <= rcut2)
								list.push_back( { j, species[ j ], std::sqrt( d2 ), rx, ry, rz } );
						}
					}
				}
			}
		}
	}

	int total_n = 0;
	for (int i = 0; i < n_atoms; i++) {
		ws.nl_offsets[ i ] = total_n;
		total_n += (int)per_atom[ i ].size();
	}
	ws.nl_offsets[ n_atoms ] = total_n;

	ws.nl_indices.resize( (size_t)total_n );
	ws.nl_species.resize( (size_t)total_n );
	ws.nl_r.resize( (size_t)total_n );
	ws.nl_x.resize( (size_t)total_n );
	ws.nl_y.resize( (size_t)total_n );
	ws.nl_z.resize( (size_t)total_n );

	for (int i = 0; i < n_atoms; i++) {
		const int base = ws.nl_offsets[ i ];
		const std::vector<NeighRec> & list = per_atom[ i ];
		for (size_t k = 0; k < list.size(); k++) {
			const int p = base + (int)k;
			ws.nl_indices[ p ] = list[ k ].j;
			ws.nl_species[ p ] = list[ k ].sp;
			ws.nl_r[ p ]       = list[ k ].r;
			ws.nl_x[ p ]       = list[ k ].x;
			ws.nl_y[ p ]       = list[ k ].y;
			ws.nl_z[ p ]       = list[ k ].z;
		}
	}

	view.volume        = volume;
	view.neigh_offsets = ws.nl_offsets.data();
	view.neigh_indices = ws.nl_indices.data();
	view.neigh_species = ws.nl_species.data();
	view.rel_r         = ws.nl_r.data();
	view.rel_x         = ws.nl_x.data();
	view.rel_y         = ws.nl_y.data();
	view.rel_z         = ws.nl_z.data();
	return volume;
}


#ifdef CXF_FASTPOT_WITH_FLARE
static FastPotNeighborView make_flare_neighbor_view( const CXF_Structure & struc ) {
	FastPotNeighborView view;
	view.n_atoms       = struc.m_noa;
	view.n_force_atoms = struc.m_noa;
	view.volume        = struc.m_volume;
	view.species       = struc.m_species.empty() ? nullptr : struc.m_species.data();
	view.neigh_offsets = struc.m_cumulative_neighbor_count.empty() ? nullptr : struc.m_cumulative_neighbor_count.data();
	view.neigh_indices = struc.m_structure_indices.empty() ? nullptr : struc.m_structure_indices.data();
	view.neigh_species = struc.m_neighbor_species.empty() ? nullptr : struc.m_neighbor_species.data();
	view.rel_stride    = 1;

	const size_t ld_rp = (size_t)struc.m_relative_positions.GetRows();
	if (ld_rp > 0) {
		const double * rp = struc.m_relative_positions.GetRawPointer_CM_Const();
		view.rel_r = rp;
		view.rel_x = rp + ld_rp;
		view.rel_y = rp + 2 * ld_rp;
		view.rel_z = rp + 3 * ld_rp;
	}
	return view;
}
#endif


} // anonymous namespace


// =============================================================================
// CXF_FastPotential Public Methods
// =============================================================================

#ifdef CXF_FASTPOT_WITH_FLARE

CXF_FastPotential::CXF_FastPotential( CPKInstance & inst )
		: m_IN( inst ), m_impl( std::make_unique<Impl>( inst ) ) {
}

CXF_FastPotential::CXF_FastPotential( CXF_FastPotential && other ) noexcept
		: m_IN( other.m_IN ), m_impl( std::move( other.m_impl ) ) {
}

#else

CXF_FastPotential::CXF_FastPotential()
		: m_impl( std::make_unique<Impl>() ) {
}

CXF_FastPotential::CXF_FastPotential( CXF_FastPotential && other ) noexcept = default;
CXF_FastPotential & CXF_FastPotential::operator = ( CXF_FastPotential && other ) noexcept = default;

#endif


CXF_FastPotential::~CXF_FastPotential() = default;


void CXF_FastPotential::clear() {
	if (m_impl)
		m_impl->clear();
}


bool CXF_FastPotential::is_loaded() const {
	return m_impl && m_impl->loaded;
}


int CXF_FastPotential::n_kernels() const {
	return m_impl ? (int)m_impl->kernels.size() : 0;
}


int CXF_FastPotential::n_species() const {
	return m_impl ? m_impl->nos : 0;
}


double CXF_FastPotential::max_cutoff() const {
	return m_impl ? m_impl->max_cutoff_val : 0.0;
}


size_t CXF_FastPotential::estimated_ram_bytes() const {
	if (!m_impl) return 0;
	size_t tot = 0;
	for (size_t k = 0; k < m_impl->kernels.size(); k++)
		tot += m_impl->kernels[ k ].ram_bytes();
	return tot;
}


size_t CXF_FastPotential::estimated_file_bytes() const {
	if (!m_impl) return 0;
	size_t tot = 128;
	for (size_t k = 0; k < m_impl->kernels.size(); k++)
		tot += m_impl->kernels[ k ].est_file_bytes();
	return tot;
}


void CXF_FastPotential::set_species_atomic_numbers( const std::vector<int> & atomic_numbers ) {
	if (m_impl)
		m_impl->species_Z = atomic_numbers;
}


const std::vector<int> & CXF_FastPotential::species_atomic_numbers() const {
	static const std::vector<int> kEmptyZ;
	return m_impl ? m_impl->species_Z : kEmptyZ;
}


std::string CXF_FastPotential::summary_string() const {
	if (!m_impl || !m_impl->loaded)
		return "CXF_FastPotential: empty (not loaded)";

	std::ostringstream oss;
	oss << "CXF_FastPotential: kernels=" << m_impl->kernels.size()
		<< " nos=" << m_impl->nos
		<< " max_rcut=" << m_impl->max_cutoff_val
		<< " RAM=" << ((double)estimated_ram_bytes() / (1024.0 * 1024.0)) << " MB"
		<< " est_file=" << ((double)estimated_file_bytes() / (1024.0 * 1024.0)) << " MB\n";

	for (size_t k = 0; k < m_impl->kernels.size(); k++) {
		const FastPotKernel & kn = m_impl->kernels[ k ];
		const char * dname = (kn.desc_kind == FastPotDescKind::B1) ? "B1"
			: ((kn.desc_kind == FastPotDescKind::B2) ? "B2" : "B3");
		oss << "  Kernel[" << k << "] " << dname << " (power=" << kn.power
			<< ", D=" << kn.n_desc << ", lmax=" << kn.lmax
			<< ", spline_uniq=" << kn.spline.unique_splines.size() << "):\n";
		for (size_t s = 0; s < kn.b2_species.size(); s++) {
			const B2SpeciesModel & sm = kn.b2_species[ s ];
			const char * rname = (sm.regime == FastPotKernelRegime::BlockBeta) ? "BlockBeta"
				: ((sm.regime == FastPotKernelRegime::SpectralQ) ? "SpectralQ" : "BlockSparseE");
			oss << "    sp=" << s << ": " << rname
				<< " rank=" << sm.kept_rank << "/" << sm.orig_rank
				<< " (r64=" << sm.r64 << ", r32=" << sm.r32 << ")"
				<< " blks=" << sm.n_active_blocks << "/" << sm.n_total_blocks
				<< " RAM=" << ((double)sm.ram_bytes() / (1024.0 * 1024.0)) << " MB\n";
		}
	}
	return oss.str();
}


void CXF_FastPotential::predict_from_neighbors(
		const FastPotNeighborView & nlist,
		double & out_energy,
		double * out_forces,
		double * out_stress
	) {

	out_energy = 0.0;
	const int n_force_atoms = (nlist.n_force_atoms > 0) ? nlist.n_force_atoms : nlist.n_atoms;
	if ((out_forces != nullptr) && (n_force_atoms > 0))
		std::memset( out_forces, 0, (size_t)n_force_atoms * 3 * sizeof(double) );
	if (out_stress != nullptr)
		std::memset( out_stress, 0, 6 * sizeof(double) );

	if (!m_impl || !m_impl->loaded || (nlist.n_atoms <= 0))
		return;

	double virial[ 6 ] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
	double * vir_ptr   = (out_stress != nullptr) ? virial : nullptr;

	const int nk = (int)m_impl->kernels.size();
	for (int k = 0; k < nk; k++) {
		const FastPotKernel & kern = m_impl->kernels[ k ];
		if (kern.desc_kind == FastPotDescKind::B2) {
			predict_b2_kernel(
				FP_INST_MEMBER_ARG
				k, kern, nlist, m_impl->ws,
				out_energy, out_forces, vir_ptr
			);
		} else {
			FP_ERR( m_IN, "\nCXF_FastPotential::predict_from_neighbors(): Error: Descriptor kind %d not yet implemented.\n\n",
				(int)kern.desc_kind );
			FP_ABORT();
		}
	}

	if ((out_stress != nullptr) && (nlist.volume > 0.0)) {
		const double neg_inv_vol = -1.0 / nlist.volume;
		for (int c = 0; c < 6; c++)
			out_stress[ c ] = virial[ c ] * neg_inv_vol;
	}
}


void CXF_FastPotential::predict_from_positions(
		const double * cell_cols_3x3,
		const bool periodic,
		const int n_atoms,
		const int * species,
		const double * positions_xyz,
		double & out_energy,
		double * out_forces,
		double * out_stress
	) {

	if (!m_impl || !m_impl->loaded || (n_atoms <= 0)) {
		out_energy = 0.0;
		if ((out_forces != nullptr) && (n_atoms > 0))
			std::memset( out_forces, 0, (size_t)n_atoms * 3 * sizeof(double) );
		if (out_stress != nullptr)
			std::memset( out_stress, 0, 6 * sizeof(double) );
		return;
	}

	FastPotNeighborView view;
	build_internal_neighbor_list(
		cell_cols_3x3, periodic, n_atoms, species, positions_xyz,
		m_impl->max_cutoff_val, m_impl->ws, view
	);
	predict_from_neighbors( view, out_energy, out_forces, out_stress );
}


bool CXF_FastPotential::save_binary( const std::string & path, std::string * err_msg ) const {
	(void)path;
	if (err_msg != nullptr)
		*err_msg = "CXF_FastPotential::save_binary() will be finalized once B2/B1/B3 layout is validated.";
	return false;
}


bool CXF_FastPotential::load_binary( const std::string & path, std::string * err_msg ) {
	(void)path;
	if (err_msg != nullptr)
		*err_msg = "CXF_FastPotential::load_binary() will be finalized once B2/B1/B3 layout is validated.";
	return false;
}


#ifdef CXF_FASTPOT_WITH_FLARE

FastPotBuildReport CXF_FastPotential::build_from_sparse_gp(
		const CXF_SparseGP & gp,
		const FastPotBuildOptions & opts,
		const CXF_Structure * calib_struc
	) {

	const double t_build0 = fp_wtime();
	FastPotBuildReport report;

	if (!m_impl)
		m_impl = std::make_unique<Impl>( m_IN );
	m_impl->clear();

	const int n_kernels = gp.m_n_kernels;
	if ((n_kernels <= 0) ||
		((int)gp.m_kernels.size() < n_kernels) ||
		((int)gp.m_oaDescriptors.size() < n_kernels) ||
		((int)gp.m_sparse_descriptors.size() < n_kernels)) {
		report.message = "Invalid or empty CXF_SparseGP.";
		return report;
	}

	const double * alpha_ptr = gp.m_alpha.GetRawPointer_Const();
	const int alpha_len      = gp.m_alpha.GetDim();

	// Validate kernels first
	int total_sparse = 0;
	for (int k = 0; k < n_kernels; k++) {
		if ((gp.m_kernels[ k ] == nullptr) ||
			!fp_str_ieq( gp.m_kernels[ k ]->m_kernel_name.c_str(), "NormalizedDotProduct" )) {
			report.message = "CXF_FastPotential currently supports only NormalizedDotProduct kernels.";
			return report;
		}
		const CXF_NormalizedDotProduct * ndp = (const CXF_NormalizedDotProduct *)gp.m_kernels[ k ];
		if (ndp->m_power != 2) {
			report.message = "CXF_FastPotential currently requires NormalizedDotProduct power == 2.";
			return report;
		}
		if (ndp->m_kernel_hyperparameters.empty()) {
			report.message = "NormalizedDotProduct kernel has empty hyperparameters.";
			return report;
		}
		if ((gp.m_oaDescriptors[ k ] == nullptr) ||
			!fp_str_ieq( gp.m_oaDescriptors[ k ]->m_descriptor_name.c_str(), "B2" )) {
			report.message = "CXF_FastPotential (v1) currently supports B2 descriptors; B1/B3 will be added next.";
			return report;
		}
		total_sparse += gp.m_sparse_descriptors[ k ].m_n_clusters;
	}

	if (total_sparse > alpha_len) {
		report.message = "gp.m_alpha is smaller than total sparse environment count.";
		return report;
	}

	m_impl->kernels.resize( (size_t)n_kernels );
	report.kernels.resize( (size_t)n_kernels );

	// Keep spectra temporarily if calibrating a rough model against calib_struc
	const bool do_calib      = (calib_struc != nullptr) && (calib_struc->m_noa > 0);
	const bool rough_calib   = do_calib && (opts.force_tol > 0.0);
	std::vector<std::vector<B2SpeciesSpectrum>> saved_specs;
	if (rough_calib)
		saved_specs.resize( (size_t)n_kernels );

	FastPotBuildOptions pack_opts = opts;
	if (rough_calib)
		pack_opts.verbose = false; // Suppress intermediate calibration prints; printed once at end

	double kappa = (opts.force_tol > 0.0) ? 0.8 : 2.5;
	int alpha_offset = 0;

	for (int k = 0; k < n_kernels; k++) {
		const CXF_NormalizedDotProduct * ndp = (const CXF_NormalizedDotProduct *)gp.m_kernels[ k ];
		const CXF_B2 * b2                    = (const CXF_B2 *)gp.m_oaDescriptors[ k ];
		const CXF_ClusterDescriptor & envs   = gp.m_sparse_descriptors[ k ];

		build_b2_kernel_from_flare(
			m_IN, k, b2, envs,
			ndp->m_kernel_hyperparameters[ 0 ], ndp->m_power,
			alpha_ptr + alpha_offset,
			pack_opts, kappa,
			m_impl->kernels[ k ], report.kernels[ k ],
			rough_calib ? &saved_specs[ k ] : nullptr
		);

		alpha_offset += envs.m_n_clusters;
		if (m_impl->nos == 0)
			m_impl->nos = m_impl->kernels[ k ].nos;
		if (m_impl->kernels[ k ].max_rcut > m_impl->max_cutoff_val)
			m_impl->max_cutoff_val = m_impl->kernels[ k ].max_rcut;
	}

	m_impl->loaded = true;

	// Optional empirical calibration & error verification on calib_struc
	if (do_calib) {
		const FastPotNeighborView cview = make_flare_neighbor_view( *calib_struc );
		const int na = calib_struc->m_noa;
		double ref_energy = 0.0;
		std::vector<double> ref_forces( (size_t)na * 3, 0.0 );
		bool have_ref = false;

		// Reuse calib_struc->m_mean_efs if already populated
		if (calib_struc->m_mean_efs.GetDim() >= 1 + 3 * na) {
			const double * mefs = calib_struc->m_mean_efs.GetRawPointer_Const();
			double f_norm2 = 0.0;
			for (int p = 0; p < 3 * na; p++)
				f_norm2 += mefs[ 1 + p ] * mefs[ 1 + p ];
			if ((mefs[ 0 ] != 0.0) || (f_norm2 > 0.0)) {
				ref_energy = mefs[ 0 ];
				std::memcpy( ref_forces.data(), mefs + 1, (size_t)na * 3 * sizeof(double) );
				have_ref = true;
			}
		}

		// If not pre-populated and rough_calib is active, build an exact temporary reference from saved_specs
		if (!have_ref && rough_calib) {
			FastPotBuildOptions ref_opts;
			ref_opts.force_tol          = 0.0;
			ref_opts.eig_abs_tol        = 0.0;
			ref_opts.fp64_head_thresh   = 0.0;
			ref_opts.max_fp64_head      = 100000;
			ref_opts.spline_grid_points = opts.spline_grid_points;

			std::vector<FastPotKernel> ref_kernels = m_impl->kernels;
			for (int k = 0; k < n_kernels; k++) {
				for (size_t s = 0; s < saved_specs[ k ].size(); s++) {
					pack_b2_species_model(
						m_IN, saved_specs[ k ][ s ], ref_kernels[ k ], ref_opts, 1.0,
						ref_kernels[ k ].b2_species[ s ]
					);
				}
			}
			for (int k = 0; k < n_kernels; k++) {
				predict_b2_kernel(
					m_IN, k, ref_kernels[ k ], cview, m_impl->ws,
					ref_energy, ref_forces.data(), nullptr
				);
			}
			have_ref = true;
		}

		if (have_ref) {
			std::vector<double> test_forces( (size_t)na * 3, 0.0 );
			double test_energy = 0.0;

			auto measure_err = [&]( double & e_err_pa, double & f_rmse, double & f_max ) {
				test_energy = 0.0;
				std::fill( test_forces.begin(), test_forces.end(), 0.0 );
				predict_from_neighbors( cview, test_energy, test_forces.data(), nullptr );
				e_err_pa = std::fabs( test_energy - ref_energy ) / (double)na;
				double sum_sq = 0.0;
				f_max = 0.0;
				for (int p = 0; p < 3 * na; p++) {
					const double d = std::fabs( test_forces[ p ] - ref_forces[ p ] );
					sum_sq += d * d;
					if (d > f_max) f_max = d;
				}
				f_rmse = std::sqrt( sum_sq / (double)(3 * na) );
			};

			double e_pa = 0.0, f_rmse = 0.0, f_max = 0.0;
			measure_err( e_pa, f_rmse, f_max );

			// Multi-step bracketed calibration so empirical F_RMSE converges close to force_tol
			if (rough_calib) {
				double k_lo = 0.0; // lower bound on kappa (where f_rmse > force_tol)
				double k_hi = 0.0; // upper bound on kappa (where f_rmse < force_tol)

				for (int iter = 0; iter < 4; iter++) {
					if ((f_rmse >= 0.75 * opts.force_tol) && (f_rmse <= 1.15 * opts.force_tol))
						break;

					if (f_rmse > opts.force_tol) {
						if ((k_lo == 0.0) || (kappa > k_lo))
							k_lo = kappa;
					} else {
						if ((k_hi == 0.0) || (kappa < k_hi))
							k_hi = kappa;
					}

					double next_kappa = kappa;
					if ((k_lo > 0.0) && (k_hi > 0.0) && (k_lo < k_hi)) {
						next_kappa = std::sqrt( k_lo * k_hi );
					} else {
						const double ratio = std::max( 1.0e-4, f_rmse / opts.force_tol );
						const double step  = std::max( 0.15, std::min( 6.0, std::pow( ratio, 0.85 ) ) );
						next_kappa = std::max( 0.01, std::min( 50.0, kappa * step ) );
					}

					if (std::fabs( next_kappa - kappa ) <= 1.0e-3 * kappa)
						break;

					kappa = next_kappa;
					for (int k = 0; k < n_kernels; k++) {
						for (size_t s = 0; s < saved_specs[ k ].size(); s++) {
							pack_b2_species_model(
								m_IN, saved_specs[ k ][ s ], m_impl->kernels[ k ], pack_opts, kappa,
								m_impl->kernels[ k ].b2_species[ s ]
							);
						}
						fill_b2_kernel_report( k, m_impl->kernels[ k ], report.kernels[ k ] );
					}
					measure_err( e_pa, f_rmse, f_max );
				}

				if (opts.verbose) {
					for (int k = 0; k < n_kernels; k++) {
						const FastPotKernel & kn = m_impl->kernels[ k ];
						for (size_t s = 0; s < kn.b2_species.size(); s++) {
							const B2SpeciesModel & sm = kn.b2_species[ s ];
							FP_PRINTF( m_IN, "  [FastPot B2 sp=%d] regime=%s | rank=%d/%d (r64=%d r32=%d) | blks=%d/%d | %s | RAM=%.2f MB\n",
								(int)s,
								(sm.regime == FastPotKernelRegime::BlockBeta) ? "BlockBeta" : "SpectralQ",
								sm.kept_rank, sm.orig_rank, sm.r64, sm.r32,
								sm.n_active_blocks, sm.n_total_blocks,
								sm.use_bf16_compute ? "BF16" : (sm.use_fp16_disk ? "FP16-disk/FP32-ram" : "FP32"),
								(double)sm.ram_bytes() / (1024.0 * 1024.0) );
						}
					}
				}
			}

			report.calibrated                = true;
			report.calib_energy_err_per_atom = e_pa;
			report.calib_force_rmse          = f_rmse;
			report.calib_force_max_err       = f_max;
		}
	}

	report.total_ram_bytes      = estimated_ram_bytes();
	report.total_est_file_bytes = estimated_file_bytes();
	report.build_time_ms        = (fp_wtime() - t_build0) * 1e3;
	report.success              = true;
	report.message              = "OK";
	m_impl->last_report         = report;

	if (opts.verbose) {
		FP_PRINTF( m_IN,
			"\nCXF_FastPotential::build_from_sparse_gp(): done in %.1f ms | force_tol=%.4g | RAM=%.2f MB | est_file=%.2f MB\n",
			report.build_time_ms, opts.force_tol,
			(double)report.total_ram_bytes / (1024.0 * 1024.0),
			(double)report.total_est_file_bytes / (1024.0 * 1024.0) );
		if (report.calibrated) {
			FP_PRINTF( m_IN,
				"  Calibration: |dE|/atom=%.4e kJ/mol | F_RMSE=%.4e | F_max=%.4e kJ/(mol*A) (kappa=%.2f)\n",
				report.calib_energy_err_per_atom, report.calib_force_rmse, report.calib_force_max_err, kappa );
		}
	}

	return report;
}


void CXF_FastPotential::predict( CXF_Structure & structure, const bool compute_stress ) {
	const int n_atoms   = structure.m_noa;
	const int pred_size = 1 + 3 * n_atoms + 6;
	structure.m_mean_efs = CPKLAVectorD::Zero( m_IN, pred_size );

	if (!m_impl || !m_impl->loaded || (n_atoms <= 0))
		return;

	double * efs = structure.m_mean_efs.GetRawPointer_RW();
	const FastPotNeighborView view = make_flare_neighbor_view( structure );

	predict_from_neighbors(
		view,
		efs[ 0 ],
		efs + 1,
		compute_stress ? (efs + 1 + 3 * n_atoms) : nullptr
	);
}

#endif // CXF_FASTPOT_WITH_FLARE









#endif




#endif






