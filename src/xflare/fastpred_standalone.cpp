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
#include <random>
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
	#ifdef __GNUC__
		// Silence a -Wundef warning in cblas.h on __STDC_VERSION__
		#pragma GCC diagnostic push
		#pragma GCC diagnostic ignored "-Wundef"
	#endif
	#ifdef CXF_FASTPOT_CBLAS_HEADER
		#include CXF_FASTPOT_CBLAS_HEADER
	#else
		#include <cblas.h>
	#endif
	#ifdef __GNUC__
		#pragma GCC diagnostic pop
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


static inline double fp_ipow( const double u, const int p ) noexcept {
	if (p == 0) return 1.0;
	if (p == 1) return u;
	if (p == 2) return u * u;
	if (p == 3) return (u * u) * u;
	if (p == 4) {
		const double u2 = u * u;
		return u2 * u2;
	}
	double res  = 1.0;
	double base = u;
	int e       = p;
	while (e > 0) {
		if ((e & 1) != 0)
			res *= base;
		base *= base;
		e >>= 1;
	}
	return res;
}


static inline const char * fp_regime_name( const FastPotKernelRegime r ) noexcept {
	switch (r) {
		case FastPotKernelRegime::BlockBeta:    return "BlockBeta";
		case FastPotKernelRegime::SpectralQ:    return "SpectralQ";
		case FastPotKernelRegime::BlockSparseE: return "BlockSparseE";
		case FastPotKernelRegime::LinearW:      return "LinearW";
		case FastPotKernelRegime::SubspaceDual: return "SubspaceDual";
		default:                                return "Auto";
	}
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
	int r64             = 0; // FP64 head modes (SpectralQ / SubspaceDual)
	int r32             = 0; // FP32/BF16 tail modes (SpectralQ / SubspaceDual)
	int n_total_blocks  = 0;
	int n_active_blocks = 0;

	bool   use_fp16_disk    = false;
	bool   use_bf16_compute = false;
	int8_t fp16_scale_exp   = 0;

	// Active pair block IDs in [0, n_blocks) (sorted ascending) and reverse lookup (-1 if dropped)
	std::vector<int> active_blocks;
	std::vector<int> blk_to_act; // [n_blocks]

	// --- Regime I: Exact two-sided block-sparse beta_s (power == 2) ---
	// Upper-triangular block pairs (bi <= bj) indexed by fp_pair_block_id(bi, bj, n_active_blocks).
	// Block (bi, bj) is column-major (n_cols(bi) x n_cols(bj)).
	bool beta_is_fp32 = false;
	std::vector<std::vector<double>> beta_d;
	std::vector<std::vector<float>>  beta_f;

	// --- Regime II (SpectralQ, power == 2) & Regime V (SubspaceDual, power >= 3) ---
	// Q64/Q32/Q16 hold the orthonormal spatial basis (eigenvectors Q_s for SpectralQ;
	// Active-Subspace basis U_s for SubspaceDual), indexed by active block bi.
	std::vector<double> lam64; // [r64] (SpectralQ only)
	std::vector<double> lam32; // [r32] (SpectralQ only)
	std::vector<std::vector<double>>   Q64; // (n_cols x r64), col-major FP64
	std::vector<std::vector<float>>    Q32; // (n_cols x r32), col-major FP32
	std::vector<std::vector<uint16_t>> Q16; // (n_cols x r32), col-major BF16 (when use_bf16_compute)

	// --- Regime III (BlockSparseE) & Regime V (SubspaceDual) dual weights ---
	int n_sparse = 0;                  // Number of valid sparse environments M
	std::vector<double> sa;            // [n_sparse], sig_sq * alpha_i
	std::vector<double> C_T;           // SubspaceDual: col-major (n_sparse x kept_rank), [head64 | tail32]
	std::vector<std::vector<int>>    e_rows;  // BlockSparseE: [n_active_blocks], indices in [0, n_sparse)
	std::vector<std::vector<double>> E_sub_T; // BlockSparseE: [n_active_blocks], pre-normalized (n_cols x mb)

	// --- Regime IV: Exact single-vector collapse (LinearW, power == 1) ---
	std::vector<std::vector<double>> W_lin;   // [n_active_blocks], length n_cols

	size_t ram_bytes() const {
		size_t b = 0;
		for (size_t i = 0; i < beta_d.size(); i++) b += beta_d[ i ].size() * sizeof(double);
		for (size_t i = 0; i < beta_f.size(); i++) b += beta_f[ i ].size() * sizeof(float);
		b += (lam64.size() + lam32.size() + sa.size() + C_T.size()) * sizeof(double);
		for (size_t i = 0; i < Q64.size(); i++) b += Q64[ i ].size() * sizeof(double);
		for (size_t i = 0; i < Q32.size(); i++) b += Q32[ i ].size() * sizeof(float);
		for (size_t i = 0; i < Q16.size(); i++) b += Q16[ i ].size() * sizeof(uint16_t);
		for (size_t i = 0; i < e_rows.size(); i++) b += e_rows[ i ].size() * sizeof(int);
		for (size_t i = 0; i < E_sub_T.size(); i++) b += E_sub_T[ i ].size() * sizeof(double);
		for (size_t i = 0; i < W_lin.size(); i++) b += W_lin[ i ].size() * sizeof(double);
		return b;
	}

	size_t est_file_bytes() const {
		size_t b = 128;
		if (regime == FastPotKernelRegime::BlockBeta) {
			for (size_t i = 0; i < beta_d.size(); i++)
				b += beta_d[ i ].size() * (use_fp16_disk ? sizeof(uint16_t) : sizeof(double));
			for (size_t i = 0; i < beta_f.size(); i++)
				b += beta_f[ i ].size() * (use_fp16_disk ? sizeof(uint16_t) : sizeof(float));
		} else if ((regime == FastPotKernelRegime::SpectralQ) ||
				   (regime == FastPotKernelRegime::SubspaceDual)) {
			b += (lam64.size() + lam32.size() + sa.size() + C_T.size()) * sizeof(double);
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
			b += sa.size() * sizeof(double);
			for (size_t i = 0; i < E_sub_T.size(); i++)
				b += e_rows[ i ].size() * sizeof(int) + E_sub_T[ i ].size() * sizeof(double);
		} else if (regime == FastPotKernelRegime::LinearW) {
			for (size_t i = 0; i < W_lin.size(); i++)
				b += W_lin[ i ].size() * sizeof(double);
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



// -----------------------------------------------------------------------------
// 8. Self-Contained Short-Range ZBL Repulsion (Distance-Cutoff Matrix Mode)
//    Matches CPKZBLPotential (MACE smooth polynomial envelope + r_min safeguard)
//    with zero FLARE dependencies and L1-resident cutoff rejection.
// -----------------------------------------------------------------------------
constexpr double kZblCoulomb     = 1389.35457644; // e^2 N_A / (4 pi eps_0) [kJ mol^-1 A]
constexpr double kZblAu          = 0.46850;       // [A]
constexpr double kZblZExp        = 0.23;
constexpr double kZblC[ 4 ]      = { 0.18175, 0.50986, 0.28022, 0.02817 };
constexpr double kZblD[ 4 ]      = { 3.19980, 0.94229, 0.40290, 0.20162 };
constexpr double kZblHardMinDist = 1.0e-10;       // [A]
constexpr int    kZblBisectIters = 80;
constexpr int    kZblMaxCells    = 500000;


struct ZblPairParams {
	double kCoulomb = 0.0;  // k_e * Z_A * Z_B [kJ mol^-1 A]
	double invA     = 0.0;  // 1.0 / a_AB      [A^-1]
	double rCut     = -1.0; // < 0 when inactive so (r >= rCut) rejects in one branch
	double rCutSq   = -1.0; // < 0 when inactive
	double invRCut  = 0.0;
	double rMin     = 0.0;
	double rMinSq   = 0.0;
	double eMin     = 0.0;
	double dVdrMin  = 0.0;
	bool   active   = false;
};


struct FastPotZblModel {
	bool   enabled         = false;
	int    nos             = 0;
	int    poly_order      = 5;
	double max_pair_energy = 1.0e6;
	double max_rcut        = 0.0;
	int    n_active_pairs  = 0;

	// Precomputed MACE polynomial envelope constants for order p
	double poly_c0          = 0.0; // (p + 1)(p + 2) / 2
	double poly_c1          = 0.0; // p(p + 2)
	double poly_c2          = 0.0; // p(p + 1) / 2
	double poly_deriv_coeff = 0.0; // p(p + 1)(p + 2) / 2

	std::vector<int>           species_Z;   // [nos]
	std::vector<double>        rcut_matrix; // [nos * nos], <= 0 if inactive (for serialization)
	std::vector<double>        rcut_fast;   // [nos * nos], -1.0 if inactive (L1 rejection table)
	std::vector<double>        rcut_sq_fast;// [nos * nos], -1.0 if inactive (L1 rejection table)
	std::vector<ZblPairParams> pair_table;  // [nos * nos]

	void clear() {
		enabled         = false;
		nos             = 0;
		poly_order      = 5;
		max_pair_energy = 1.0e6;
		max_rcut        = 0.0;
		n_active_pairs  = 0;
		species_Z.clear();
		rcut_matrix.clear();
		rcut_fast.clear();
		rcut_sq_fast.clear();
		pair_table.clear();
	}

	size_t ram_bytes() const {
		if (!enabled)
			return 0;
		return species_Z.size() * sizeof(int)
			+ (rcut_matrix.size() + rcut_fast.size() + rcut_sq_fast.size()) * sizeof(double)
			+ pair_table.size() * sizeof(ZblPairParams);
	}

	size_t est_file_bytes() const {
		if (!enabled)
			return 0;
		return 64 + species_Z.size() * sizeof(int) + rcut_matrix.size() * sizeof(double);
	}

	static inline double int_pow( const double base, const int exp ) noexcept {
		if (exp == 4) {
			const double b2 = base * base;
			return b2 * b2;
		}
		if (exp == 5) {
			const double b2 = base * base;
			return b2 * b2 * base;
		}
		double res = 1.0;
		double b   = base;
		int e      = exp;
		while (e > 0) {
			if ((e & 1) != 0)
				res *= b;
			b *= b;
			e >>= 1;
		}
		return res;
	}

	static inline double eval_bare_energy( const double kCoulomb, const double invA, const double r ) noexcept {
		const double x = r * invA;
		const double phi =
			kZblC[ 0 ] * std::exp( -kZblD[ 0 ] * x ) +
			kZblC[ 1 ] * std::exp( -kZblD[ 1 ] * x ) +
			kZblC[ 2 ] * std::exp( -kZblD[ 2 ] * x ) +
			kZblC[ 3 ] * std::exp( -kZblD[ 3 ] * x );
		return (kCoulomb / r) * phi;
	}

	inline double eval_smooth_energy(
			const double kCoulomb, const double invA, const double rCut, const double r
		) const noexcept {
		if (r >= rCut)
			return 0.0;
		const double u     = r / rCut;
		const double uPowP = int_pow( u, poly_order );
		const double fEnv  = 1.0 - uPowP * (poly_c0 - u * (poly_c1 - u * poly_c2));
		return eval_bare_energy( kCoulomb, invA, r ) * fEnv;
	}

	double solve_min_distance( const double kCoulomb, const double invA, const double rCut ) const noexcept {
		if (max_pair_energy <= 0.0)
			return kZblHardMinDist;

		double rHi = rCut;
		double rLo = std::min( 1.0e-6, 0.5 * rCut );

		while ((eval_smooth_energy( kCoulomb, invA, rCut, rLo ) < max_pair_energy) && (rLo > kZblHardMinDist))
			rLo *= 0.5;

		if (eval_smooth_energy( kCoulomb, invA, rCut, rLo ) < max_pair_energy)
			return kZblHardMinDist;

		for (int iter = 0; iter < kZblBisectIters; iter++) {
			const double rMid = 0.5 * (rLo + rHi);
			if (eval_smooth_energy( kCoulomb, invA, rCut, rMid ) > max_pair_energy)
				rLo = rMid;
			else
				rHi = rMid;
		}
		return std::max( 0.5 * (rLo + rHi), kZblHardMinDist );
	}

	// Evaluates smoothed ZBL energy and forceScalar = -(dV/dr)/r for r < params.rCut.
	inline void eval_pair_kernel(
			const ZblPairParams & params,
			const double r,
			double & pair_energy,
			double & force_scalar,
			bool & was_capped
		) const noexcept {

		if (r < params.rMin) {
			was_capped = true;
			if (r < kZblHardMinDist) {
				pair_energy  = 0.0;
				force_scalar = 0.0;
				return;
			}
			pair_energy  = params.eMin + (r - params.rMin) * params.dVdrMin;
			force_scalar = -params.dVdrMin / r;
			return;
		}

		was_capped = false;
		const double invR = 1.0 / r;
		const double x    = r * params.invA;

		const double t0 = kZblC[ 0 ] * std::exp( -kZblD[ 0 ] * x );
		const double t1 = kZblC[ 1 ] * std::exp( -kZblD[ 1 ] * x );
		const double t2 = kZblC[ 2 ] * std::exp( -kZblD[ 2 ] * x );
		const double t3 = kZblC[ 3 ] * std::exp( -kZblD[ 3 ] * x );
		const double phi    = t0 + t1 + t2 + t3;
		const double dPhiDx = -(kZblD[ 0 ] * t0 + kZblD[ 1 ] * t1 + kZblD[ 2 ] * t2 + kZblD[ 3 ] * t3);

		const double kOverR   = params.kCoulomb * invR;
		const double vBare    = kOverR * phi;
		const double dVBareDr = kOverR * (-phi * invR + dPhiDx * params.invA);

		const double u         = r * params.invRCut;
		const double uPowPm1   = int_pow( u, poly_order - 1 );
		const double uPowP     = uPowPm1 * u;
		const double oneMinusU = 1.0 - u;

		const double fEnv    = 1.0 - uPowP * (poly_c0 - u * (poly_c1 - u * poly_c2));
		const double dFEnvDr = -poly_deriv_coeff * uPowPm1 * oneMinusU * oneMinusU * params.invRCut;

		pair_energy       = vBare * fEnv;
		const double dVDr = dVBareDr * fEnv + vBare * dFEnvDr;
		force_scalar      = -dVDr * invR;
	}

	bool build(
			FP_INST_PARAM
			const std::vector<int> & z_vec,
			const double *           rcut_mat,
			const int                n_sp,
			const double             max_pair_e,
			const int                p_order
		) {

		clear();
		if ((n_sp <= 0) || ((int)z_vec.size() != n_sp) || (rcut_mat == nullptr)) {
			FP_ERR( inst, "\nCXF_FastPotential::set_zbl(): Error: Invalid n_species (%d), species_Z size (%d), or null cutoff matrix.\n\n",
				n_sp, (int)z_vec.size() );
			FP_ABORT();
		}
		if (p_order < 1) {
			FP_ERR( inst, "\nCXF_FastPotential::set_zbl(): Error: poly_order (%d) must be >= 1.\n\n", p_order );
			FP_ABORT();
		}

		nos             = n_sp;
		poly_order      = p_order;
		max_pair_energy = max_pair_e;
		species_Z       = z_vec;

		const double p   = (double)poly_order;
		poly_c0          = 0.5 * (p + 1.0) * (p + 2.0);
		poly_c1          = p * (p + 2.0);
		poly_c2          = 0.5 * p * (p + 1.0);
		poly_deriv_coeff = 0.5 * p * (p + 1.0) * (p + 2.0);

		const size_t n2 = (size_t)nos * (size_t)nos;
		rcut_matrix.assign( n2, 0.0 );
		rcut_fast.assign( n2, -1.0 );
		rcut_sq_fast.assign( n2, -1.0 );
		pair_table.assign( n2, ZblPairParams() );

		for (int sA = 0; sA < nos; sA++) {
			const int zA = species_Z[ sA ];
			for (int sB = sA; sB < nos; sB++) {
				const int zB = species_Z[ sB ];
				const double rc = rcut_mat[ (size_t)sA * (size_t)nos + (size_t)sB ];

				ZblPairParams pp;
				if ((zA > 0) && (zB > 0) && (rc > 0.0)) {
					if (rc <= kZblHardMinDist) {
						FP_ERR( inst, "\nCXF_FastPotential::set_zbl(): Error: Pair (%d, %d) cutoff %.3e is too small.\n\n",
							sA, sB, rc );
						FP_ABORT();
					}
					pp.active   = true;
					pp.kCoulomb = kZblCoulomb * (double)zA * (double)zB;
					const double a = kZblAu / (std::pow( (double)zA, kZblZExp ) + std::pow( (double)zB, kZblZExp ));
					pp.invA     = 1.0 / a;
					pp.rCut     = rc;
					pp.rCutSq   = rc * rc;
					pp.invRCut  = 1.0 / rc;
					pp.rMin     = solve_min_distance( pp.kCoulomb, pp.invA, pp.rCut );
					pp.rMinSq   = pp.rMin * pp.rMin;

					double fs_min = 0.0;
					bool dummy_cap = false;
					eval_pair_kernel( pp, pp.rMin, pp.eMin, fs_min, dummy_cap );
					pp.dVdrMin = -fs_min * pp.rMin;

					if (pp.rCut > max_rcut)
						max_rcut = pp.rCut;
					n_active_pairs++;
				}

				const size_t idxAB = (size_t)sA * (size_t)nos + (size_t)sB;
				const size_t idxBA = (size_t)sB * (size_t)nos + (size_t)sA;
				pair_table[ idxAB ]   = pp;
				pair_table[ idxBA ]   = pp;
				rcut_matrix[ idxAB ]  = pp.active ? pp.rCut : 0.0;
				rcut_matrix[ idxBA ]  = pp.active ? pp.rCut : 0.0;
				rcut_fast[ idxAB ]    = pp.rCut;
				rcut_fast[ idxBA ]    = pp.rCut;
				rcut_sq_fast[ idxAB ] = pp.rCutSq;
				rcut_sq_fast[ idxBA ] = pp.rCutSq;
			}
		}

		enabled = (max_rcut > 0.0);
		return enabled;
	}
};


static inline bool zbl_is_pos_offset( const int d0, const int d1, const int d2 ) noexcept {
	return (d0 > 0) || ((d0 == 0) && (d1 > 0)) || ((d0 == 0) && (d1 == 0) && (d2 > 0));
}


static inline void zbl_floor_div_mod( const int a, const int n, int & q, int & r ) noexcept {
	q = a / n;
	r = a % n;
	if (r < 0) {
		r += n;
		q--;
	}
}


// Fast neighbor-list ZBL evaluator (reuses rel_r; zero sqrt, zero cell list).
// Accumulates into energy_acc, forces_acc (optional), and virial_acc (optional,
// FLARE pre-division sign: virial_ab = sum fv_a * r_ij,b = -W_ab).
static void evaluate_zbl_from_neighbors(
		const FastPotZblModel &     zbl,
		const FastPotNeighborView & nlist,
		AlignedBuffer<double> &     thr_forces_buf,
		double &                    energy_acc,
		double *                    forces_acc,
		double *                    virial_acc,
		FastPotZBLStats &           stats
	) {

	stats = FastPotZBLStats();
	const int n_atoms = nlist.n_atoms;
	if (!zbl.enabled || (n_atoms <= 0))
		return;

	const int n_force_atoms   = (nlist.n_force_atoms > 0) ? nlist.n_force_atoms : n_atoms;
	const bool has_ghosts     = (n_force_atoms > n_atoms);
	const bool do_forces      = (forces_acc != nullptr);
	const bool do_virial      = (virial_acc != nullptr);
	const int nos             = zbl.nos;
	const double max_rcut     = zbl.max_rcut;
	const double * rcut_fast  = zbl.rcut_fast.data();
	const ZblPairParams * ptab = zbl.pair_table.data();

	const int * species       = nlist.species;
	const int * neigh_off     = nlist.neigh_offsets;
	const int * neigh_idx     = nlist.neigh_indices;
	const int * neigh_sp_arr  = nlist.neigh_species;
	const double * rel_r      = nlist.rel_r;
	const double * rel_x      = nlist.rel_x;
	const double * rel_y      = nlist.rel_y;
	const double * rel_z      = nlist.rel_z;
	const std::ptrdiff_t rstr = nlist.rel_stride;

	double z_energy = 0.0;
	double z_max_pe = 0.0;
	int    z_cap_x2 = 0;
	double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

	if (!has_ghosts) {

		// Direct per-atom accumulation: zero locks, zero thread-local force buffer, zero reduction.
		// Run serially for small systems (< 2048 atoms) to avoid OpenMP barrier overhead (~15-25 us).

		#if defined(_OPENMP) && !defined(CXF_FASTPOT_NO_OMP)
			//const int max_thr = (n_atoms >= 2048) ? fp_max_threads() : 1;
			const int max_thr = (n_atoms >= 512) ? fp_max_threads() : 1; // (and use_thr for has_ghosts)
		#endif

		FP_OMP( parallel num_threads(max_thr) if(max_thr > 1) reduction(+:z_energy,z_cap_x2,v0,v1,v2,v3,v4,v5) )
		{
			double my_max_pe = 0.0;

			FP_OMP( for schedule(dynamic, 8) )
			for (int i = 0; i < n_atoms; i++) {
				const int s_i = species[ i ];
				const double * rc_row       = rcut_fast + (size_t)s_i * (size_t)nos;
				const ZblPairParams * p_row = ptab      + (size_t)s_i * (size_t)nos;
				const int beg = neigh_off[ i ];
				const int end = neigh_off[ i + 1 ];
				double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;

				for (int k = beg; k < end; k++) {
					const double r = rel_r[ (std::ptrdiff_t)k * rstr ];
					if (r >= max_rcut)
						continue;

					const int s_n = (neigh_sp_arr != nullptr) ? neigh_sp_arr[ k ] : species[ neigh_idx[ k ] ];
					if (r >= rc_row[ s_n ])
						continue;

					double pe = 0.0, fs = 0.0;
					bool capped = false;
					zbl.eval_pair_kernel( p_row[ s_n ], r, pe, fs, capped );

					z_energy += 0.5 * pe;
					if (pe > my_max_pe)
						my_max_pe = pe;
					if (capped)
						z_cap_x2++;

					if (do_forces || do_virial) {
						const double x = rel_x[ (std::ptrdiff_t)k * rstr ];
						const double y = rel_y[ (std::ptrdiff_t)k * rstr ];
						const double z = rel_z[ (std::ptrdiff_t)k * rstr ];
						if (do_forces) {
							fi0 -= fs * x;
							fi1 -= fs * y;
							fi2 -= fs * z;
						}
						if (do_virial) {
							const double hfs = -0.5 * fs;
							const double hfx = hfs * x;
							const double hfy = hfs * y;
							const double hfz = hfs * z;
							v0 += hfx * x;
							v1 += hfx * y;
							v2 += hfx * z;
							v3 += hfy * y;
							v4 += hfy * z;
							v5 += hfz * z;
						}
					}
				}

				if (do_forces && ((fi0 != 0.0) || (fi1 != 0.0) || (fi2 != 0.0))) {
					const size_t i3 = (size_t)i * 3;
					forces_acc[ i3 + 0 ] += fi0;
					forces_acc[ i3 + 1 ] += fi1;
					forces_acc[ i3 + 2 ] += fi2;
				}
			}

			if (my_max_pe > 0.0) {
				FP_OMP( critical )
				{
					if (my_max_pe > z_max_pe)
						z_max_pe = my_max_pe;
				}
			}
		}
	} else {
		// Ghost-atom layout (LAMMPS): half-split (+0.5 on i, -0.5 on j) matching B2 Pass 3.
		//const int use_thr  = (n_atoms >= 2048) ? fp_max_threads() : 1;
		const int use_thr = (n_atoms >= 512) ? fp_max_threads() : 1; // (and use_thr for has_ghosts)
		const size_t f_len = (size_t)n_force_atoms * 3;
		double * thr_f_all = (do_forces && (use_thr > 1)) ? thr_forces_buf.ensure( (size_t)use_thr * f_len ) : nullptr;

		FP_OMP( parallel num_threads(use_thr) if(use_thr > 1) reduction(+:z_energy,z_cap_x2,v0,v1,v2,v3,v4,v5) )
		{
			const int tid = (use_thr > 1) ? fp_thread_id() : 0;
			double * my_f = (use_thr > 1) ? (thr_f_all + (size_t)tid * f_len) : forces_acc;
			if (do_forces && (use_thr > 1))
				std::memset( my_f, 0, f_len * sizeof(double) );

			double my_max_pe = 0.0;

			FP_OMP( for schedule(dynamic, 8) )
			for (int i = 0; i < n_atoms; i++) {
				const int s_i = species[ i ];
				const double * rc_row       = rcut_fast + (size_t)s_i * (size_t)nos;
				const ZblPairParams * p_row = ptab      + (size_t)s_i * (size_t)nos;
				const int beg = neigh_off[ i ];
				const int end = neigh_off[ i + 1 ];
				double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;

				for (int k = beg; k < end; k++) {
					const double r = rel_r[ (std::ptrdiff_t)k * rstr ];
					if (r >= max_rcut)
						continue;

					const int j_atom = neigh_idx[ k ];
					const int s_n    = (neigh_sp_arr != nullptr) ? neigh_sp_arr[ k ] : species[ j_atom ];
					if (r >= rc_row[ s_n ])
						continue;

					double pe = 0.0, fs = 0.0;
					bool capped = false;
					zbl.eval_pair_kernel( p_row[ s_n ], r, pe, fs, capped );

					z_energy += 0.5 * pe;
					if (pe > my_max_pe)
						my_max_pe = pe;
					if (capped)
						z_cap_x2 += (j_atom < n_atoms) ? 1 : 2;

					if (do_forces || do_virial) {
						const double x   = rel_x[ (std::ptrdiff_t)k * rstr ];
						const double y   = rel_y[ (std::ptrdiff_t)k * rstr ];
						const double z   = rel_z[ (std::ptrdiff_t)k * rstr ];
						const double hfs = -0.5 * fs;
						const double fv0 = hfs * x;
						const double fv1 = hfs * y;
						const double fv2 = hfs * z;

						if (do_forces) {
							fi0 += fv0;
							fi1 += fv1;
							fi2 += fv2;
							const size_t j3 = (size_t)j_atom * 3;
							my_f[ j3 + 0 ] -= fv0;
							my_f[ j3 + 1 ] -= fv1;
							my_f[ j3 + 2 ] -= fv2;
						}
						if (do_virial) {
							v0 += fv0 * x;
							v1 += fv0 * y;
							v2 += fv0 * z;
							v3 += fv1 * y;
							v4 += fv1 * z;
							v5 += fv2 * z;
						}
					}
				}

				if (do_forces && ((fi0 != 0.0) || (fi1 != 0.0) || (fi2 != 0.0))) {
					const size_t i3 = (size_t)i * 3;
					my_f[ i3 + 0 ] += fi0;
					my_f[ i3 + 1 ] += fi1;
					my_f[ i3 + 2 ] += fi2;
				}
			}

			if (do_forces && (use_thr > 1)) {
				FP_OMP( for schedule(static) )
				for (size_t p = 0; p < f_len; p++) {
					double sum = 0.0;
					for (int t = 0; t < use_thr; t++)
						sum += thr_f_all[ (size_t)t * f_len + p ];
					forces_acc[ p ] += sum;
				}
			}

			if (my_max_pe > 0.0) {
				FP_OMP( critical )
				{
					if (my_max_pe > z_max_pe)
						z_max_pe = my_max_pe;
				}
			}
		}
	}

	energy_acc += z_energy;
	if (do_virial) {
		virial_acc[ 0 ] += v0;
		virial_acc[ 1 ] += v1;
		virial_acc[ 2 ] += v2;
		virial_acc[ 3 ] += v3;
		virial_acc[ 4 ] += v4;
		virial_acc[ 5 ] += v5;
	}
	stats.total_energy     = z_energy;
	stats.max_pair_energy  = z_max_pe;
	stats.num_capped_pairs = z_cap_x2 / 2;
}


// Self-contained position-based ZBL fallback evaluator (periodic triclinic & non-periodic).
// Used when a caller's neighbor list cutoff is smaller than zbl.max_rcut, or for ZBL-only calls.
// cell_cols_3x3: col-major [a_x,a_y,a_z, b_x,b_y,b_z, c_x,c_y,c_z].
// inv_cell_rows_3x3: row-major inverse of cell (optional; computed if nullptr).
static void evaluate_zbl_from_positions(
		const FastPotZblModel & zbl,
		const double *          cell_cols_3x3,
		const double *          inv_cell_rows_3x3,
		const bool              periodic,
		const int               n_atoms,
		const int *             species,
		const double *          pos_xyz,
		AlignedBuffer<double> & thr_forces_buf,
		std::vector<double> &   wrap_pos_buf,
		std::vector<double> &   frac_pos_buf,
		std::vector<int> &      cell_head_buf,
		std::vector<int> &      next_atom_buf,
		double &                energy_acc,
		double *                forces_acc,
		double *                virial_acc,
		FastPotZBLStats &       stats
	) {

	stats = FastPotZBLStats();
	if (!zbl.enabled || (n_atoms <= 0) || (!periodic && (n_atoms < 2)))
		return;

	const bool do_forces         = (forces_acc != nullptr);
	const bool do_virial         = (virial_acc != nullptr);
	const int nos                = zbl.nos;
	const double * rcut_sq_fast  = zbl.rcut_sq_fast.data();
	const ZblPairParams * ptab   = zbl.pair_table.data();

	int numBins[ 3 ]     = { 1, 1, 1 };
	int searchRange[ 3 ] = { 1, 1, 1 };
	double C[ 9 ]        = { 0.0 };
	double Cinv[ 9 ]     = { 0.0 };
	const double * work_pos = pos_xyz;

	if (periodic && (cell_cols_3x3 != nullptr)) {
		for (int i = 0; i < 9; i++)
			C[ i ] = cell_cols_3x3[ i ];

		if (inv_cell_rows_3x3 != nullptr) {
			for (int i = 0; i < 9; i++)
				Cinv[ i ] = inv_cell_rows_3x3[ i ];
		} else {
			const double cx0 = C[ 4 ] * C[ 8 ] - C[ 5 ] * C[ 7 ];
			const double cy0 = C[ 5 ] * C[ 6 ] - C[ 3 ] * C[ 8 ];
			const double cz0 = C[ 3 ] * C[ 7 ] - C[ 4 ] * C[ 6 ];
			const double det = C[ 0 ] * cx0 + C[ 1 ] * cy0 + C[ 2 ] * cz0;
			if (std::fabs( det ) <= 1.0e-15)
				return;
			const double inv_det = 1.0 / det;
			Cinv[ 0 ] = cx0 * inv_det;
			Cinv[ 1 ] = cy0 * inv_det;
			Cinv[ 2 ] = cz0 * inv_det;
			Cinv[ 3 ] = (C[ 7 ] * C[ 2 ] - C[ 8 ] * C[ 1 ]) * inv_det;
			Cinv[ 4 ] = (C[ 8 ] * C[ 0 ] - C[ 6 ] * C[ 2 ]) * inv_det;
			Cinv[ 5 ] = (C[ 6 ] * C[ 1 ] - C[ 7 ] * C[ 0 ]) * inv_det;
			Cinv[ 6 ] = (C[ 1 ] * C[ 5 ] - C[ 2 ] * C[ 4 ]) * inv_det;
			Cinv[ 7 ] = (C[ 2 ] * C[ 3 ] - C[ 0 ] * C[ 5 ]) * inv_det;
			Cinv[ 8 ] = (C[ 0 ] * C[ 4 ] - C[ 1 ] * C[ 3 ]) * inv_det;
		}

		double heights[ 3 ];
		for (int d = 0; d < 3; d++) {
			const double g0 = Cinv[ 3 * d + 0 ];
			const double g1 = Cinv[ 3 * d + 1 ];
			const double g2 = Cinv[ 3 * d + 2 ];
			const double nrm = std::sqrt( g0 * g0 + g1 * g1 + g2 * g2 );
			if (nrm <= 0.0)
				return;
			heights[ d ] = 1.0 / nrm;
			numBins[ d ] = std::max( 1, (int)std::floor( heights[ d ] / zbl.max_rcut ) );
		}

		while (((long long)numBins[ 0 ] * (long long)numBins[ 1 ] * (long long)numBins[ 2 ]) > (long long)kZblMaxCells) {
			int md = 0;
			if (numBins[ 1 ] > numBins[ md ]) md = 1;
			if (numBins[ 2 ] > numBins[ md ]) md = 2;
			numBins[ md ] = std::max( 1, numBins[ md ] / 2 );
		}

		for (int d = 0; d < 3; d++) {
			if (heights[ d ] >= (double)numBins[ d ] * zbl.max_rcut)
				searchRange[ d ] = 1;
			else
				searchRange[ d ] = (int)std::ceil( (double)numBins[ d ] * zbl.max_rcut / heights[ d ] + 1.0e-12 );
		}

		wrap_pos_buf.resize( (size_t)n_atoms * 3 );
		frac_pos_buf.resize( (size_t)n_atoms * 3 );
		for (int i = 0; i < n_atoms; i++) {
			const double px = pos_xyz[ 3 * i + 0 ];
			const double py = pos_xyz[ 3 * i + 1 ];
			const double pz = pos_xyz[ 3 * i + 2 ];
			double fa = Cinv[ 0 ] * px + Cinv[ 1 ] * py + Cinv[ 2 ] * pz;
			double fb = Cinv[ 3 ] * px + Cinv[ 4 ] * py + Cinv[ 5 ] * pz;
			double fc = Cinv[ 6 ] * px + Cinv[ 7 ] * py + Cinv[ 8 ] * pz;
			fa -= std::floor( fa ); if ((fa < 0.0) || (fa >= 1.0)) fa = 0.0;
			fb -= std::floor( fb ); if ((fb < 0.0) || (fb >= 1.0)) fb = 0.0;
			fc -= std::floor( fc ); if ((fc < 0.0) || (fc >= 1.0)) fc = 0.0;
			frac_pos_buf[ 3 * i + 0 ] = fa;
			frac_pos_buf[ 3 * i + 1 ] = fb;
			frac_pos_buf[ 3 * i + 2 ] = fc;
			wrap_pos_buf[ 3 * i + 0 ] = fa * C[ 0 ] + fb * C[ 3 ] + fc * C[ 6 ];
			wrap_pos_buf[ 3 * i + 1 ] = fa * C[ 1 ] + fb * C[ 4 ] + fc * C[ 7 ];
			wrap_pos_buf[ 3 * i + 2 ] = fa * C[ 2 ] + fb * C[ 5 ] + fc * C[ 8 ];
		}
		work_pos = wrap_pos_buf.data();

		const int numCells = numBins[ 0 ] * numBins[ 1 ] * numBins[ 2 ];
		cell_head_buf.assign( (size_t)numCells, -1 );
		next_atom_buf.assign( (size_t)n_atoms, -1 );
		for (int i = 0; i < n_atoms; i++) {
			int c0 = (int)(frac_pos_buf[ 3 * i + 0 ] * (double)numBins[ 0 ]);
			int c1 = (int)(frac_pos_buf[ 3 * i + 1 ] * (double)numBins[ 1 ]);
			int c2 = (int)(frac_pos_buf[ 3 * i + 2 ] * (double)numBins[ 2 ]);
			if (c0 < 0) c0 = 0; else if (c0 >= numBins[ 0 ]) c0 = numBins[ 0 ] - 1;
			if (c1 < 0) c1 = 0; else if (c1 >= numBins[ 1 ]) c1 = numBins[ 1 ] - 1;
			if (c2 < 0) c2 = 0; else if (c2 >= numBins[ 2 ]) c2 = numBins[ 2 ] - 1;
			const int cid = (c0 * numBins[ 1 ] + c1) * numBins[ 2 ] + c2;
			next_atom_buf[ i ] = cell_head_buf[ cid ];
			cell_head_buf[ cid ] = i;
		}
	} else {
		double minP[ 3 ] = { pos_xyz[ 0 ], pos_xyz[ 1 ], pos_xyz[ 2 ] };
		double maxP[ 3 ] = { pos_xyz[ 0 ], pos_xyz[ 1 ], pos_xyz[ 2 ] };
		for (int i = 1; i < n_atoms; i++) {
			for (int d = 0; d < 3; d++) {
				const double v = pos_xyz[ 3 * i + d ];
				if (v < minP[ d ]) minP[ d ] = v;
				if (v > maxP[ d ]) maxP[ d ] = v;
			}
		}

		double binSize = zbl.max_rcut;
		while (true) {
			double tot = 1.0;
			for (int d = 0; d < 3; d++)
				tot *= (std::floor( (maxP[ d ] - minP[ d ]) / binSize ) + 1.0);
			if (tot <= (double)kZblMaxCells) {
				for (int d = 0; d < 3; d++)
					numBins[ d ] = std::max( 1, (int)(std::floor( (maxP[ d ] - minP[ d ]) / binSize ) + 1.0) );
				break;
			}
			binSize *= 1.25;
		}

		const int numCells    = numBins[ 0 ] * numBins[ 1 ] * numBins[ 2 ];
		const double invBinSz = 1.0 / binSize;
		cell_head_buf.assign( (size_t)numCells, -1 );
		next_atom_buf.assign( (size_t)n_atoms, -1 );
		for (int i = 0; i < n_atoms; i++) {
			int c0 = (int)((pos_xyz[ 3 * i + 0 ] - minP[ 0 ]) * invBinSz);
			int c1 = (int)((pos_xyz[ 3 * i + 1 ] - minP[ 1 ]) * invBinSz);
			int c2 = (int)((pos_xyz[ 3 * i + 2 ] - minP[ 2 ]) * invBinSz);
			if (c0 < 0) c0 = 0; else if (c0 >= numBins[ 0 ]) c0 = numBins[ 0 ] - 1;
			if (c1 < 0) c1 = 0; else if (c1 >= numBins[ 1 ]) c1 = numBins[ 1 ] - 1;
			if (c2 < 0) c2 = 0; else if (c2 >= numBins[ 2 ]) c2 = numBins[ 2 ] - 1;
			const int cid = (c0 * numBins[ 1 ] + c1) * numBins[ 2 ] + c2;
			next_atom_buf[ i ] = cell_head_buf[ cid ];
			cell_head_buf[ cid ] = i;
		}
	}

	const int numCells = numBins[ 0 ] * numBins[ 1 ] * numBins[ 2 ];
	//const int use_thr  = ((n_atoms >= 512) && (numCells >= 8)) ? std::min( fp_max_threads(), numCells ) : 1;
	const int use_thr = ((n_atoms >= 512) && (numCells >= 8)) ? fp_max_threads() : 1;
	const size_t f_len = (size_t)n_atoms * 3;
	double * thr_f_all = (do_forces && (use_thr > 1)) ? thr_forces_buf.ensure( (size_t)use_thr * f_len ) : nullptr;

	double z_energy = 0.0;
	double z_max_pe = 0.0;
	int    z_capped = 0;
	double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

	FP_OMP( parallel num_threads(use_thr) if(use_thr > 1) reduction(+:z_energy,z_capped,v0,v1,v2,v3,v4,v5) )
	{
		const int tid = (use_thr > 1) ? fp_thread_id() : 0;
		double * my_f = (use_thr > 1) ? (thr_f_all + (size_t)tid * f_len) : forces_acc;
		if (do_forces && (use_thr > 1))
			std::memset( my_f, 0, f_len * sizeof(double) );

		double my_max_pe = 0.0;

		auto eval_pair_dr = [&]( const int i, const int j, const ZblPairParams & pp,
				const double drx, const double dry, const double drz, const double rSq ) {
			const double r = std::sqrt( rSq );
			double pe = 0.0, fs = 0.0;
			bool capped = false;
			zbl.eval_pair_kernel( pp, r, pe, fs, capped );

			z_energy += pe;
			if (pe > my_max_pe)
				my_max_pe = pe;
			if (capped)
				z_capped++;

			const double fx = fs * drx;
			const double fy = fs * dry;
			const double fz = fs * drz;
			if (do_forces && (i != j)) {
				const size_t i3 = (size_t)i * 3;
				const size_t j3 = (size_t)j * 3;
				my_f[ i3 + 0 ] += fx;
				my_f[ i3 + 1 ] += fy;
				my_f[ i3 + 2 ] += fz;
				my_f[ j3 + 0 ] -= fx;
				my_f[ j3 + 1 ] -= fy;
				my_f[ j3 + 2 ] -= fz;
			}
			if (do_virial) {
				v0 -= drx * fx;
				v1 -= drx * fy;
				v2 -= drx * fz;
				v3 -= dry * fy;
				v4 -= dry * fz;
				v5 -= drz * fz;
			}
		};

		FP_OMP( for schedule(dynamic, 16) )
		for (int cellIdx = 0; cellIdx < numCells; cellIdx++) {
			if (cell_head_buf[ cellIdx ] == -1)
				continue;

			// 1. Same-cell pairs (zero shift)
			for (int i = cell_head_buf[ cellIdx ]; i != -1; i = next_atom_buf[ i ]) {
				const size_t sp_row = (size_t)species[ i ] * (size_t)nos;
				const double xi = work_pos[ 3 * i + 0 ];
				const double yi = work_pos[ 3 * i + 1 ];
				const double zi = work_pos[ 3 * i + 2 ];
				for (int j = next_atom_buf[ i ]; j != -1; j = next_atom_buf[ j ]) {
					const size_t pidx = sp_row + (size_t)species[ j ];
					const double rc2  = rcut_sq_fast[ pidx ];
					if (rc2 <= 0.0)
						continue;
					const double drx = xi - work_pos[ 3 * j + 0 ];
					const double dry = yi - work_pos[ 3 * j + 1 ];
					const double drz = zi - work_pos[ 3 * j + 2 ];
					const double rSq = drx * drx + dry * dry + drz * drz;
					if (rSq >= rc2)
						continue;
					eval_pair_dr( i, j, ptab[ pidx ], drx, dry, drz, rSq );
				}
			}

			// 2. Positive-offset neighbor cells (half-shell)
			const int c2  = cellIdx % numBins[ 2 ];
			const int tmp = cellIdx / numBins[ 2 ];
			const int c1  = tmp % numBins[ 1 ];
			const int c0  = tmp / numBins[ 1 ];

			if (periodic && (cell_cols_3x3 != nullptr)) {
				for (int d0 = -searchRange[ 0 ]; d0 <= searchRange[ 0 ]; d0++) {
					int k0 = 0, n0 = 0;
					zbl_floor_div_mod( c0 + d0, numBins[ 0 ], k0, n0 );
					for (int d1 = -searchRange[ 1 ]; d1 <= searchRange[ 1 ]; d1++) {
						int k1 = 0, n1 = 0;
						zbl_floor_div_mod( c1 + d1, numBins[ 1 ], k1, n1 );
						for (int d2 = -searchRange[ 2 ]; d2 <= searchRange[ 2 ]; d2++) {
							if (!zbl_is_pos_offset( d0, d1, d2 ))
								continue;
							int k2 = 0, n2 = 0;
							zbl_floor_div_mod( c2 + d2, numBins[ 2 ], k2, n2 );
							const int nIdx = (n0 * numBins[ 1 ] + n1) * numBins[ 2 ] + n2;
							if (cell_head_buf[ nIdx ] == -1)
								continue;

							const double shx = (double)k0 * C[ 0 ] + (double)k1 * C[ 3 ] + (double)k2 * C[ 6 ];
							const double shy = (double)k0 * C[ 1 ] + (double)k1 * C[ 4 ] + (double)k2 * C[ 7 ];
							const double shz = (double)k0 * C[ 2 ] + (double)k1 * C[ 5 ] + (double)k2 * C[ 8 ];

							for (int i = cell_head_buf[ cellIdx ]; i != -1; i = next_atom_buf[ i ]) {
								const size_t sp_row = (size_t)species[ i ] * (size_t)nos;
								const double xi = work_pos[ 3 * i + 0 ] - shx;
								const double yi = work_pos[ 3 * i + 1 ] - shy;
								const double zi = work_pos[ 3 * i + 2 ] - shz;
								for (int j = cell_head_buf[ nIdx ]; j != -1; j = next_atom_buf[ j ]) {
									const size_t pidx = sp_row + (size_t)species[ j ];
									const double rc2  = rcut_sq_fast[ pidx ];
									if (rc2 <= 0.0)
										continue;
									const double drx = xi - work_pos[ 3 * j + 0 ];
									const double dry = yi - work_pos[ 3 * j + 1 ];
									const double drz = zi - work_pos[ 3 * j + 2 ];
									const double rSq = drx * drx + dry * dry + drz * drz;
									if (rSq >= rc2)
										continue;
									eval_pair_dr( i, j, ptab[ pidx ], drx, dry, drz, rSq );
								}
							}
						}
					}
				}
			} else {
				for (int d0 = -1; d0 <= 1; d0++) {
					const int n0 = c0 + d0;
					if ((n0 < 0) || (n0 >= numBins[ 0 ])) continue;
					for (int d1 = -1; d1 <= 1; d1++) {
						const int n1 = c1 + d1;
						if ((n1 < 0) || (n1 >= numBins[ 1 ])) continue;
						for (int d2 = -1; d2 <= 1; d2++) {
							if (!zbl_is_pos_offset( d0, d1, d2 )) continue;
							const int n2 = c2 + d2;
							if ((n2 < 0) || (n2 >= numBins[ 2 ])) continue;
							const int nIdx = (n0 * numBins[ 1 ] + n1) * numBins[ 2 ] + n2;
							if (cell_head_buf[ nIdx ] == -1)
								continue;

							for (int i = cell_head_buf[ cellIdx ]; i != -1; i = next_atom_buf[ i ]) {
								const size_t sp_row = (size_t)species[ i ] * (size_t)nos;
								const double xi = work_pos[ 3 * i + 0 ];
								const double yi = work_pos[ 3 * i + 1 ];
								const double zi = work_pos[ 3 * i + 2 ];
								for (int j = cell_head_buf[ nIdx ]; j != -1; j = next_atom_buf[ j ]) {
									const size_t pidx = sp_row + (size_t)species[ j ];
									const double rc2  = rcut_sq_fast[ pidx ];
									if (rc2 <= 0.0)
										continue;
									const double drx = xi - work_pos[ 3 * j + 0 ];
									const double dry = yi - work_pos[ 3 * j + 1 ];
									const double drz = zi - work_pos[ 3 * j + 2 ];
									const double rSq = drx * drx + dry * dry + drz * drz;
									if (rSq >= rc2)
										continue;
									eval_pair_dr( i, j, ptab[ pidx ], drx, dry, drz, rSq );
								}
							}
						}
					}
				}
			}
		}

		if (do_forces && (use_thr > 1)) {
			FP_OMP( for schedule(static) )
			for (size_t p = 0; p < f_len; p++) {
				double sum = 0.0;
				for (int t = 0; t < use_thr; t++)
					sum += thr_f_all[ (size_t)t * f_len + p ];
				forces_acc[ p ] += sum;
			}
		}

		if (my_max_pe > 0.0) {
			FP_OMP( critical )
			{
				if (my_max_pe > z_max_pe)
					z_max_pe = my_max_pe;
			}
		}
	}

	energy_acc += z_energy;
	if (do_virial) {
		virial_acc[ 0 ] += v0;
		virial_acc[ 1 ] += v1;
		virial_acc[ 2 ] += v2;
		virial_acc[ 3 ] += v3;
		virial_acc[ 4 ] += v4;
		virial_acc[ 5 ] += v5;
	}
	stats.total_energy     = z_energy;
	stats.max_pair_energy  = z_max_pe;
	stats.num_capped_pairs = z_capped;
}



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
	AlignedBuffer<double>   bse_dot_buf;    // BlockSparseE dot/W scratch (overwritten in-place in P2b)

	// Reusable internal neighbor list for predict_from_positions()
	std::vector<int>    nl_offsets;
	std::vector<int>    nl_indices;
	std::vector<int>    nl_species;
	std::vector<double> nl_r;
	std::vector<double> nl_x;
	std::vector<double> nl_y;
	std::vector<double> nl_z;

	// Reusable scratch for position-based ZBL fallback
	std::vector<double> zbl_pos_buf;
	std::vector<double> zbl_wrap_buf;
	std::vector<double> zbl_frac_buf;
	std::vector<int>    zbl_head_buf;
	std::vector<int>    zbl_next_buf;

	// Persistent spinlocks & B2 Pass 2 setup scratch (zero per-step / per-batch allocs)
	std::unique_ptr<PaddedSpinLock[]> atom_locks;
	size_t atom_locks_cap = 0;
	std::unique_ptr<PaddedSpinLock[]> bblk_locks;
	size_t bblk_locks_cap = 0;

	std::vector<std::vector<int>>              b2_sp_atoms;
	std::vector<std::vector<std::vector<int>>> b2_spec_blk_atoms;
	std::vector<std::vector<std::vector<int>>> b2_beta_blk_atoms;
	std::vector<std::vector<int>>              b2_beta_atom_pos;
	std::vector<std::vector<size_t>>           b2_beta_sv_off;
	std::vector<size_t>                        b2_z64_sp_off;
	std::vector<size_t>                        b2_z32_sp_off;
	std::vector<int>                           b2_atom_pos_in_sp;
	std::vector<std::vector<std::vector<int>>> b2_bse_blk_atoms;
	std::vector<size_t>                        b2_bse_dot_sp_off;

	PaddedSpinLock * ensure_atom_locks( const size_t needed ) {
		if (needed > atom_locks_cap) {
			atom_locks.reset( new PaddedSpinLock[ needed ] );
			atom_locks_cap = needed;
		}
		return atom_locks.get();
	}

	PaddedSpinLock * ensure_bblk_locks( const size_t needed ) {
		if (needed > bblk_locks_cap) {
			bblk_locks.reset( new PaddedSpinLock[ needed ] );
			bblk_locks_cap = needed;
		}
		return bblk_locks.get();
	}

	// Persistent thread-local neighbor pools (zero per-step heap allocations)
	struct ThreadNlPool {
		std::vector<int>     j;
		std::vector<int>     sp;
		std::vector<double>  r;
		std::vector<double>  x;
		std::vector<double>  y;
		std::vector<double>  z;
		std::vector<int16_t> sa;
		std::vector<int16_t> sb;
		std::vector<int16_t> sc;

		void clear() {
			j.clear(); sp.clear();
			r.clear(); x.clear(); y.clear(); z.clear();
			sa.clear(); sb.clear(); sc.clear();
		}
	};

	std::vector<ThreadNlPool> nl_pools;
	std::vector<int>          nl_atom_tid;
	std::vector<int>          nl_atom_beg;
	std::vector<int>          nl_atom_cnt;
	std::vector<int>          nl_atom_vl_cnt;

	// Counting-sort cell-packing scratch (SoA for L1 sequential & SIMD access)
	std::vector<double> nl_wrap_x, nl_wrap_y, nl_wrap_z;
	std::vector<double> nl_frac_x, nl_frac_y, nl_frac_z;
	std::vector<int>    nl_atom_ix, nl_atom_iy, nl_atom_iz;
	std::vector<int>    nl_cell_off;
	std::vector<int>    nl_cell_cur;
	std::vector<double> nl_sort_x, nl_sort_y, nl_sort_z;
	std::vector<int>    nl_sort_id, nl_sort_sp;

	// Optional MD Verlet skin cache (active only when verlet_skin > 0.0)
	bool   vl_valid    = false;
	bool   vl_periodic = false;
	int    vl_n_atoms  = 0;
	double vl_rcut     = 0.0;
	double vl_skin     = 0.0;
	double vl_C0[ 9 ]  = { 0.0 };
	std::vector<int>     vl_species_ref;
	std::vector<double>  vl_ref_x, vl_ref_y, vl_ref_z; // f0 (periodic) or r0 (non-periodic)
	std::vector<double>  vl_hat_x, vl_hat_y, vl_hat_z; // current continuous coords
	std::vector<int>     vl_offsets;
	std::vector<int>     vl_indices;
	std::vector<int>     vl_species;
	std::vector<int16_t> vl_sa, vl_sb, vl_sc;
	size_t vl_rebuild_count = 0;
	size_t vl_reuse_count   = 0;

	void reset_verlet_cache() {
		vl_valid   = false;
		vl_n_atoms = 0;
		vl_rcut    = 0.0;
		vl_skin    = 0.0;
		vl_offsets.clear();
		vl_indices.clear();
		vl_species.clear();
		vl_sa.clear();
		vl_sb.clear();
		vl_sc.clear();
		vl_species_ref.clear();
	}
};


} // anonymous namespace



struct CXF_FastPotential::Impl {

#ifdef CXF_FASTPOT_WITH_FLARE
	CPKInstance & m_IN;
	explicit Impl( CPKInstance & inst ) : m_IN( inst ) {}
#else
	Impl() = default;
#endif

	bool   loaded         = false; // True when ML kernels are loaded
	int    nos            = 0;
	double ml_max_cutoff  = 0.0;
	double max_cutoff_val = 0.0;
	double verlet_skin    = 0.0;

	std::vector<int>           species_Z;
	std::vector<FastPotKernel> kernels;
	FastPotZblModel            zbl;
	FastPotZBLStats            last_zbl_stats;
	FastPotWorkspace           ws;
	FastPotBuildReport         last_report;

	void update_max_cutoff() {
		max_cutoff_val = ml_max_cutoff;
		if (zbl.enabled && (zbl.max_rcut > max_cutoff_val))
			max_cutoff_val = zbl.max_rcut;
	}

	void clear_ml() {
		loaded        = false;
		ml_max_cutoff = 0.0;
		kernels.clear();
		last_report   = FastPotBuildReport();
		if (!zbl.enabled)
			nos = 0;
		update_max_cutoff();
	}

	void clear() {
		loaded         = false;
		nos            = 0;
		ml_max_cutoff  = 0.0;
		max_cutoff_val = 0.0;
		kernels.clear();
		zbl.clear();
		ws.reset_verlet_cache();
		ws.vl_rebuild_count = 0;
		ws.vl_reuse_count = 0;
		last_zbl_stats = FastPotZBLStats();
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


static void fp_sym_eig_d(
		const Eigen::MatrixXd & M_in,
		Eigen::MatrixXd & vecs,
		std::vector<double> & evals
	) {

	const int n = (int)M_in.rows();
	evals.assign( (size_t)n, 0.0 );
	vecs = M_in;
	if (n <= 0)
		return;

	#ifdef CXF_FASTPOT_USE_LAPACKE
		const lapack_int info = LAPACKE_dsyevd(
			LAPACK_COL_MAJOR, 'V', 'U',
			(lapack_int)n, vecs.data(), (lapack_int)n, evals.data()
		);
		if (info == 0)
			return;
	#endif

	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es( M_in );
	vecs = es.eigenvectors();
	const Eigen::VectorXd & ev = es.eigenvalues();
	for (int i = 0; i < n; i++)
		evals[ i ] = ev( i );
}


struct B2SpeciesSpectrum {
	int s         = 0;
	int power     = 2;
	int n_sparse  = 0;
	int n_valid   = 0;
	int d_act     = 0;
	int orig_rank = 0;

	std::vector<int> active_blocks; // original block IDs present in sparse set
	std::vector<int> blk_row_off;   // [active_blocks.size() + 1] inside d_act

	// power == 1: exact single-vector collapse
	bool            has_linear_w = false;
	Eigen::VectorXd w_linear;

	// power >= 1: direct FP64 block-sparse E_sub_T (zero QR/eig)
	bool                             has_block_sparse_e = false;
	std::vector<double>              sa;          // [n_valid]
	std::vector<std::vector<int>>    blk_e_rows;  // [active_blocks.size()]
	std::vector<std::vector<double>> blk_E_sub_T; // [active_blocks.size()]

	// power == 2: exact direct BlockBeta (d_act <= n_valid, force_tol <= 0)
	bool            has_direct_beta = false;
	Eigen::MatrixXd beta_direct;

	// power == 2 (SpectralQ) or power >= 3 (SubspaceDual Active Subspace)
	bool                has_subspace_dual = false;
	bool                has_v             = false;
	Eigen::MatrixXd     Q_basis;  // (d_act x basis_cols)
	Eigen::MatrixXd     V_eig;    // (basis_cols x basis_cols) if has_v
	Eigen::MatrixXd     CT_full;  // (n_valid x orig_rank), SubspaceDual only
	std::vector<double> lam;      // [orig_rank], power == 2 only
	std::vector<double> amp_sq;   // [orig_rank], power == 2 only
	std::vector<double> as_score; // [orig_rank], descending s_m, SubspaceDual only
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

	spec       = B2SpeciesSpectrum();
	spec.s     = s;
	spec.power = kern.power;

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

	const int nos      = kern.nos;
	const int n_blocks = kern.n_blocks;
	const int n_radial = kern.n_radial;
	const int n_l      = kern.n_l;
	const int power    = kern.power;
	const size_t ld_E  = (size_t)n_sp;

	const bool want_block_sparse_e =
		(opts.force_regime == FastPotKernelRegime::BlockSparseE) ||
		((power >= 3) && (opts.force_tol <= 0.0) && (opts.force_regime != FastPotKernelRegime::SubspaceDual));
	const bool want_linear_w =
		(power == 1) && !want_block_sparse_e;

	// Precompute original column indices & detect active blocks (+ nonzero row lists when needed)
	std::vector<std::vector<int>> blk_orig_cols( (size_t)n_blocks );
	std::vector<std::vector<int>> blk_rows_all( (size_t)n_blocks );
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
			for (int n1 = 0; n1 < bm.N1; n1++)
				for (int n2 = n1; n2 < bm.N1; n2++)
					for (int l = 0; l < n_l; l++)
						cols.push_back( (int)fp_b2_orig_col( r1_off + n1, r2_off + n2, l, n_radial, n_l ) );
		} else {
			for (int n1 = 0; n1 < bm.N1; n1++)
				for (int n2 = 0; n2 < bm.N2; n2++)
					for (int l = 0; l < n_l; l++)
						cols.push_back( (int)fp_b2_orig_col( r1_off + n1, r2_off + n2, l, n_radial, n_l ) );
		}

		if (want_block_sparse_e) {
			std::vector<uint8_t> rnz( (size_t)n_valid, 0 );
			for (int c = 0; c < bm.n_cols; c++) {
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKCustomFloat_DescVals * src = E_ptr + (size_t)cols[ c ] * ld_E;
					for (int v = 0; v < n_valid; v++)
						if ((double)src[ valid_rows[ v ] ] != 0.0) rnz[ v ] = 1;
				#else
					const double * src = E_ptr + (size_t)cols[ c ] * ld_E;
					for (int v = 0; v < n_valid; v++)
						if (src[ valid_rows[ v ] ] != 0.0) rnz[ v ] = 1;
				#endif
			}
			std::vector<int> & er = blk_rows_all[ b ];
			er.reserve( (size_t)n_valid );
			for (int v = 0; v < n_valid; v++)
				if (rnz[ v ]) er.push_back( v );
			if (!er.empty())
				blk_active[ b ] = 1;
		} else {
			bool any_nz = false;
			for (int c = 0; (c < bm.n_cols) && !any_nz; c++) {
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKCustomFloat_DescVals * src = E_ptr + (size_t)cols[ c ] * ld_E;
					for (int v = 0; v < n_valid; v++) {
						if ((double)src[ valid_rows[ v ] ] != 0.0) { any_nz = true; break; }
					}
				#else
					const double * src = E_ptr + (size_t)cols[ c ] * ld_E;
					for (int v = 0; v < n_valid; v++) {
						if (src[ valid_rows[ v ] ] != 0.0) { any_nz = true; break; }
					}
				#endif
			}
			if (any_nz)
				blk_active[ b ] = 1;
		}
	}

	spec.blk_row_off.push_back( 0 );
	for (int b = 0; b < n_blocks; b++) {
		if (blk_active[ b ]) {
			spec.active_blocks.push_back( b );
			spec.blk_row_off.push_back( spec.blk_row_off.back() + kern.b2_blocks[ b ].n_cols );
		}
	}

	const int d_act     = spec.blk_row_off.back();
	const int n_act_blk = (int)spec.active_blocks.size();
	spec.d_act          = d_act;
	if (d_act == 0)
		return;

	// --- Fast path A: power == 1 (LinearW exact single-vector collapse) ---
	if (want_linear_w) {
		spec.has_linear_w = true;
		spec.orig_rank    = 1;
		spec.w_linear.setZero( d_act );

		std::vector<double> w_scale( (size_t)n_valid );
		for (int v = 0; v < n_valid; v++)
			w_scale[ v ] = inv_ni[ v ] * a_vec[ v ];

		FP_OMP( parallel for schedule(dynamic, 1) )
		for (int bi = 0; bi < n_act_blk; bi++) {
			const int b      = spec.active_blocks[ bi ];
			const int row0   = spec.blk_row_off[ bi ];
			const int n_cols = kern.b2_blocks[ b ].n_cols;
			const std::vector<int> & cols = blk_orig_cols[ b ];

			for (int c = 0; c < n_cols; c++) {
				double acc = 0.0;
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKCustomFloat_DescVals * src = E_ptr + (size_t)cols[ c ] * ld_E;
					for (int v = 0; v < n_valid; v++)
						acc += (double)src[ valid_rows[ v ] ] * w_scale[ v ];
				#else
					const double * src = E_ptr + (size_t)cols[ c ] * ld_E;
					for (int v = 0; v < n_valid; v++)
						acc += src[ valid_rows[ v ] ] * w_scale[ v ];
				#endif
				spec.w_linear( row0 + c ) = acc;
			}
		}

		#ifdef CXF_FASTPOT_PROFILE
			FP_PRINTF( inst, "  [FastPot Build sp=%d] LinearW (p=1): d_act=%d M=%d | %.1f ms\n",
				s, d_act, n_valid, (fp_wtime() - t0) * 1e3 );
		#endif
		return;
	}

	// --- Fast path B: Direct FP64 BlockSparseE (zero QR/eig) ---
	if (want_block_sparse_e) {
		spec.has_block_sparse_e = true;
		spec.orig_rank          = n_valid;
		spec.sa                 = std::move( a_vec );
		spec.blk_e_rows.resize( (size_t)n_act_blk );
		spec.blk_E_sub_T.resize( (size_t)n_act_blk );

		FP_OMP( parallel for schedule(dynamic, 1) )
		for (int bi = 0; bi < n_act_blk; bi++) {
			const int b      = spec.active_blocks[ bi ];
			const int n_cols = kern.b2_blocks[ b ].n_cols;
			const std::vector<int> & cols = blk_orig_cols[ b ];
			spec.blk_e_rows[ bi ]         = std::move( blk_rows_all[ b ] );
			const std::vector<int> & er   = spec.blk_e_rows[ bi ];
			const int mb                  = (int)er.size();

			std::vector<double> & dst = spec.blk_E_sub_T[ bi ];
			dst.resize( (size_t)n_cols * (size_t)mb );
			double * dst_base = dst.data();

			for (int r0 = 0; r0 < mb; r0 += 64) {
				const int rb = std::min( 64, mb - r0 );
				for (int c = 0; c < n_cols; c++) {
					#ifdef PK_XFLARE_LOWPREC_DESC_VALS
						const CPKCustomFloat_DescVals * src = E_ptr + (size_t)cols[ c ] * ld_E;
						for (int r = 0; r < rb; r++) {
							const int v = er[ r0 + r ];
							dst_base[ (size_t)(r0 + r) * (size_t)n_cols + (size_t)c ] =
								(double)src[ valid_rows[ v ] ] * inv_ni[ v ];
						}
					#else
						const double * src = E_ptr + (size_t)cols[ c ] * ld_E;
						for (int r = 0; r < rb; r++) {
							const int v = er[ r0 + r ];
							dst_base[ (size_t)(r0 + r) * (size_t)n_cols + (size_t)c ] =
								src[ valid_rows[ v ] ] * inv_ni[ v ];
						}
					#endif
				}
			}
		}

		#ifdef CXF_FASTPOT_PROFILE
			FP_PRINTF( inst, "  [FastPot Build sp=%d] BlockSparseE (p=%d): d_act=%d M=%d | %.1f ms\n",
				s, power, d_act, n_valid, (fp_wtime() - t0) * 1e3 );
		#endif
		return;
	}

	// Assemble normalized compact sparse descriptor matrix E_hat (d_act x n_valid), col-major
	Eigen::MatrixXd E_hat( d_act, n_valid );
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

	// --- Path C: power >= 3 Active-Subspace factorization (SubspaceDual) ---
	if (power >= 3) {
		const bool use_qr = (d_act > n_valid);
		const int r       = use_qr ? n_valid : d_act;
		Eigen::MatrixXd R;

		if (!use_qr) {
			R = std::move( E_hat );
		} else {
			R = Eigen::MatrixXd::Zero( n_valid, n_valid );
			#ifdef CXF_FASTPOT_USE_LAPACKE
				spec.Q_basis = std::move( E_hat );
				std::vector<double> tau( (size_t)n_valid, 0.0 );
				const lapack_int info_qr = LAPACKE_dgeqrf(
					LAPACK_COL_MAJOR, (lapack_int)d_act, (lapack_int)n_valid,
					spec.Q_basis.data(), (lapack_int)d_act, tau.data()
				);
				if (info_qr != 0) {
					FP_ERR( inst, "\nCXF_FastPotential: Error: LAPACKE_dgeqrf failed (info=%d).\n\n", (int)info_qr );
					FP_ABORT();
				}
				for (int c = 0; c < n_valid; c++)
					std::memcpy( R.col( c ).data(), spec.Q_basis.col( c ).data(), (size_t)(c + 1) * sizeof(double) );
				const lapack_int info_q = LAPACKE_dorgqr(
					LAPACK_COL_MAJOR, (lapack_int)d_act, (lapack_int)n_valid, (lapack_int)n_valid,
					spec.Q_basis.data(), (lapack_int)d_act, tau.data()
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
		}

		#ifdef CXF_FASTPOT_PROFILE
			const double t2 = fp_wtime();
		#endif

		// G = R^T * R, K = G^{o(power-1)} (PSD by Schur product theorem)
		Eigen::MatrixXd G( n_valid, n_valid );
		fp_gemm_d( true, false, n_valid, n_valid, r, 1.0, R.data(), r, R.data(), r, 0.0, G.data(), n_valid );
		G = 0.5 * (G + G.transpose());

		Eigen::MatrixXd K( n_valid, n_valid );
		for (int j = 0; j < n_valid; j++) {
			const double * gc = G.col( j ).data();
			double * kc       = K.col( j ).data();
			for (int i = 0; i < n_valid; i++)
				kc[ i ] = fp_ipow( gc[ i ], power - 1 );
		}

		Eigen::MatrixXd W_k;
		std::vector<double> mu_k;
		fp_sym_eig_d( K, W_k, mu_k );
		for (int j = 0; j < n_valid; j++) {
			const double sc = (mu_k[ j ] > 0.0) ? std::sqrt( mu_k[ j ] ) : 0.0;
			W_k.col( j ) *= sc;
		}

		// Linear-cancellation OOD factor A = (R * diag(a)) * F
		Eigen::MatrixXd Ra = R;
		FP_OMP( parallel for schedule(static) )
		for (int i = 0; i < n_valid; i++)
			Ra.col( i ) *= a_vec[ i ];

		Eigen::MatrixXd A( r, n_valid );
		fp_gemm_d( false, false, r, n_valid, n_valid, 1.0, Ra.data(), r, W_k.data(), n_valid, 0.0, A.data(), r );

		// Active-Subspace gradients H = R * W_grad, W_grad(i,j) = power * a_i * G(i,j)^(power-1)
		const double dp = (double)power;
		for (int j = 0; j < n_valid; j++) {
			const double * gc = G.col( j ).data();
			double * kc       = K.col( j ).data();
			for (int i = 0; i < n_valid; i++)
				kc[ i ] = (dp * a_vec[ i ]) * fp_ipow( gc[ i ], power - 1 );
		}

		Eigen::MatrixXd H( r, n_valid );
		fp_gemm_d( false, false, r, n_valid, n_valid, 1.0, R.data(), r, K.data(), n_valid, 0.0, H.data(), r );

		constexpr double eps_ood = 1.0e-3;
		const double ood_w       = (eps_ood * dp) * (eps_ood * dp);
		Eigen::MatrixXd S_as( r, r );
		fp_gemm_d( false, true, r, r, n_valid, 1.0 / (double)n_valid, H.data(), r, H.data(), r, 0.0, S_as.data(), r );
		fp_gemm_d( false, true, r, r, n_valid, ood_w, A.data(), r, A.data(), r, 1.0, S_as.data(), r );
		S_as = 0.5 * (S_as + S_as.transpose());

		Eigen::MatrixXd Vas_raw;
		std::vector<double> evas_raw;
		fp_sym_eig_d( S_as, Vas_raw, evas_raw );

		Eigen::MatrixXd V_desc( r, r );
		spec.as_score.resize( (size_t)r );
		for (int m = 0; m < r; m++) {
			const int src      = r - 1 - m;
			spec.as_score[ m ] = (evas_raw[ src ] > 0.0) ? std::sqrt( evas_raw[ src ] ) : 0.0;
			V_desc.col( m )    = Vas_raw.col( src );
		}

		// Precompute full compressed coordinate matrix CT_full = R^T * V_desc (n_valid x r)
		spec.CT_full.resize( n_valid, r );
		fp_gemm_d( true, false, n_valid, r, r, 1.0, R.data(), r, V_desc.data(), r, 0.0, spec.CT_full.data(), n_valid );

		spec.has_subspace_dual = true;
		spec.orig_rank         = r;
		spec.sa                = std::move( a_vec );
		if (use_qr) {
			spec.has_v = true;
			spec.V_eig = std::move( V_desc );
		} else {
			spec.has_v   = false;
			spec.Q_basis = std::move( V_desc );
		}

		#ifdef CXF_FASTPOT_PROFILE
			const double t3 = fp_wtime();
			FP_PRINTF( inst, "  [FastPot Build sp=%d] SubspaceDual (p=%d): d_act=%d M=%d | assemble=%.1f  QR=%.1f  ActSub=%.1f ms\n",
				s, power, d_act, n_valid, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3 );
		#endif
		return;
	}

	// --- Path D: power == 2 (Direct BlockBeta or SpectralQ) ---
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
		spec.amp_sq.assign( (size_t)d_act, 0.0 );
		fp_sym_eig_d( B, spec.Q_basis, spec.lam );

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
		Eigen::MatrixXd R = Eigen::MatrixXd::Zero( n_valid, n_valid );

		#ifdef CXF_FASTPOT_USE_LAPACKE
			spec.Q_basis = std::move( E_hat );
			std::vector<double> tau( (size_t)n_valid, 0.0 );
			const lapack_int info_qr = LAPACKE_dgeqrf(
				LAPACK_COL_MAJOR, (lapack_int)d_act, (lapack_int)n_valid,
				spec.Q_basis.data(), (lapack_int)d_act, tau.data()
			);
			if (info_qr != 0) {
				FP_ERR( inst, "\nCXF_FastPotential: Error: LAPACKE_dgeqrf failed (info=%d).\n\n", (int)info_qr );
				FP_ABORT();
			}
			for (int c = 0; c < n_valid; c++)
				std::memcpy( R.col( c ).data(), spec.Q_basis.col( c ).data(), (size_t)(c + 1) * sizeof(double) );
			const lapack_int info_q = LAPACKE_dorgqr(
				LAPACK_COL_MAJOR, (lapack_int)d_act, (lapack_int)n_valid, (lapack_int)n_valid,
				spec.Q_basis.data(), (lapack_int)d_act, tau.data()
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
		spec.amp_sq.assign( (size_t)n_valid, 0.0 );
		fp_sym_eig_d( B, spec.V_eig, spec.lam );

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

	// Fast path A: LinearW (power == 1)
	if (spec.has_linear_w) {
		out.regime          = FastPotKernelRegime::LinearW;
		out.kept_rank       = 1;
		out.n_active_blocks = n_orig_blk;
		out.active_blocks   = spec.active_blocks;
		out.W_lin.resize( (size_t)n_orig_blk );
		for (int bi = 0; bi < n_orig_blk; bi++) {
			out.blk_to_act[ out.active_blocks[ bi ] ] = bi;
			const int row0 = spec.blk_row_off[ bi ];
			const int nr   = spec.blk_row_off[ bi + 1 ] - row0;
			out.W_lin[ bi ].assign( spec.w_linear.data() + row0, spec.w_linear.data() + row0 + nr );
		}
		if (opts.verbose) {
			FP_PRINTF( inst, "  [FastPot B2 sp=%d] regime=LinearW | blks=%d/%d | FP64 | RAM=%.2f KB\n",
				spec.s, out.n_active_blocks, out.n_total_blocks, (double)out.ram_bytes() / 1024.0 );
		}
		return;
	}

	// Fast path B: Direct FP64 BlockSparseE
	if (spec.has_block_sparse_e) {
		out.regime          = FastPotKernelRegime::BlockSparseE;
		out.kept_rank       = spec.n_valid;
		out.n_sparse        = spec.n_valid;
		out.n_active_blocks = n_orig_blk;
		out.active_blocks   = spec.active_blocks;
		out.sa              = spec.sa;
		out.e_rows          = spec.blk_e_rows;
		out.E_sub_T         = spec.blk_E_sub_T;
		for (int bi = 0; bi < n_orig_blk; bi++)
			out.blk_to_act[ out.active_blocks[ bi ] ] = bi;
		if (opts.verbose) {
			FP_PRINTF( inst, "  [FastPot B2 sp=%d] regime=BlockSparseE | M=%d | blks=%d/%d | FP64 | RAM=%.2f MB\n",
				spec.s, out.n_sparse, out.n_active_blocks, out.n_total_blocks,
				(double)out.ram_bytes() / (1024.0 * 1024.0) );
		}
		return;
	}

	// Fast path C: Direct exact BlockBeta (power == 2)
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

	// 1. Score & select modes (shared between SpectralQ [p=2] and SubspaceDual [p>=3])
	const int orig_rank    = spec.orig_rank;
	const bool is_subdual  = spec.has_subspace_dual;
	const bool rough_mode  = (opts.force_tol > 0.0);
	constexpr double eps_ood = 1.0e-3;

	struct ModeEntry {
		int    idx;
		double lam;
		double abs_lam;
		double score;
	};

	std::vector<ModeEntry> modes( (size_t)orig_rank );
	if (is_subdual) {
		for (int m = 0; m < orig_rank; m++) {
			const double sm = spec.as_score[ m ];
			modes[ m ] = { m, 0.0, sm, sm };
		}
	} else {
		for (int m = 0; m < orig_rank; m++) {
			const double lm  = spec.lam[ m ];
			const double alm = std::fabs( lm );
			const double sm  = 2.0 * alm * std::sqrt( spec.amp_sq[ m ] + eps_ood * eps_ood );
			modes[ m ] = { m, lm, alm, sm };
		}
	}

	std::vector<ModeEntry> kept_modes;
	kept_modes.reserve( (size_t)orig_rank );

	if (!rough_mode) {
		if (!is_subdual) {
			std::sort( modes.begin(), modes.end(), []( const ModeEntry & a, const ModeEntry & b ) {
				return a.abs_lam > b.abs_lam;
			} );
		}
		for (int m = 0; m < orig_rank; m++) {
			if ((opts.eig_abs_tol <= 0.0) || (modes[ m ].abs_lam >= opts.eig_abs_tol))
				kept_modes.push_back( modes[ m ] );
		}
	} else {
		if (!is_subdual) {
			std::sort( modes.begin(), modes.end(), []( const ModeEntry & a, const ModeEntry & b ) {
				return a.score > b.score;
			} );
		}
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

	// 2. Form kept spatial basis Q_kept (d_act x r_kept) in FP64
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

	// 3. Optional weak species-pair block pruning (rough mode only; strictly energy-conserving)
	std::vector<int> kept_blk_pos;
	kept_blk_pos.reserve( (size_t)n_orig_blk );

	if (rough_mode && (n_orig_blk > 1)) {
		struct BlkImpact {
			int    bi;
			double impact_sq;
		};
		std::vector<BlkImpact> bimp( (size_t)n_orig_blk );
		const double blk_mult = is_subdual ? 1.0 : 4.0;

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
				imp += blk_mult * sk * sk * nsq;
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

	// 4. Automatic Regime I (BlockBeta) vs. Regime II (SpectralQ) selection (power == 2 only)
	bool choose_beta = false;
	if (!is_subdual) {
		const double active_frac = (kern.nos <= 2) ? 1.0 : 0.55;
		const size_t beta_elems  = (size_t)d_kept * (size_t)(d_kept + 1) / 2;
		const size_t beta_bytes  = beta_elems * (rough_mode ? sizeof(float) : sizeof(double));
		const bool beta_faster   = rough_mode
			? ((double)d_kept * active_frac < 2.0 * (double)r_kept)
			: ((double)d_kept * active_frac < (double)r_kept);

		if (opts.force_regime == FastPotKernelRegime::BlockBeta)
			choose_beta = true;
		else if (opts.force_regime == FastPotKernelRegime::SpectralQ)
			choose_beta = false;
		else
			choose_beta = beta_faster && (beta_bytes <= (size_t)128 * 1024 * 1024);
	}

	if (choose_beta) {
		out.regime        = FastPotKernelRegime::BlockBeta;
		out.beta_is_fp32  = rough_mode;
		const int n_pairs = n_kept_blk * (n_kept_blk + 1) / 2;

		if (!out.beta_is_fp32) out.beta_d.resize( (size_t)n_pairs );
		else                   out.beta_f.resize( (size_t)n_pairs );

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
					false, true, nri, nrj, r_kept, 1.0,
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

	// 5. Pack Regime II (SpectralQ) or Regime V (SubspaceDual): FP64 head + FP32/BF16 tail
	out.regime = is_subdual ? FastPotKernelRegime::SubspaceDual : FastPotKernelRegime::SpectralQ;

	const bool allow_bf16 =
		#if defined(CXF_FASTPOT_USE_CBLAS) && defined(CXF_FASTPOT_USE_BF16)
			(rough_mode && opts.enable_bf16_compute);
		#else
			false;
		#endif

	const double quant_budget = rough_mode ? (0.30 * opts.force_tol) : 0.0;
	const double eps_fp16     = 1.0e-3;
	const double eps_bf16     = 8.0e-3;

	bool use_bf16_tail = false;
	bool use_fp16_tail = false;
	if (rough_mode) {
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
				put_in_head = (opts.fp64_head_thresh <= 0.0) || (kept_modes[ k ].abs_lam > opts.fp64_head_thresh);
			} else {
				put_in_head = (kept_modes[ k ].score * eps_tail > 0.5 * per_mode_qthresh);
			}
		}
		if (put_in_head) head_pos.push_back( k );
		else             tail_pos.push_back( k );
	}

	const int r64        = (int)head_pos.size();
	const int r32        = (int)tail_pos.size();
	out.r64              = r64;
	out.r32              = r32;
	out.use_bf16_compute = (use_bf16_tail && (r32 > 0));
	out.use_fp16_disk    = (use_fp16_tail && !out.use_bf16_compute && (r32 > 0));

	if (!is_subdual) {
		out.lam64.resize( (size_t)r64 );
		for (int j = 0; j < r64; j++)
			out.lam64[ j ] = kept_modes[ head_pos[ j ] ].lam;
		out.lam32.resize( (size_t)r32 );
		for (int j = 0; j < r32; j++)
			out.lam32[ j ] = kept_modes[ tail_pos[ j ] ].lam;
	} else {
		// Pack C_T (n_valid x kept_rank) ordered [head64 | tail32] in FP64
		out.n_sparse = spec.n_valid;
		out.sa       = spec.sa;
		out.C_T.resize( (size_t)spec.n_valid * (size_t)r_kept );
		for (int j = 0; j < r64; j++) {
			const int m_orig = kept_modes[ head_pos[ j ] ].idx;
			std::memcpy(
				out.C_T.data() + (size_t)j * (size_t)spec.n_valid,
				spec.CT_full.col( m_orig ).data(),
				(size_t)spec.n_valid * sizeof(double)
			);
		}
		for (int j = 0; j < r32; j++) {
			const int m_orig = kept_modes[ tail_pos[ j ] ].idx;
			std::memcpy(
				out.C_T.data() + (size_t)(r64 + j) * (size_t)spec.n_valid,
				spec.CT_full.col( m_orig ).data(),
				(size_t)spec.n_valid * sizeof(double)
			);
		}
	}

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
						if (av > max_abs) max_abs = av;
					}
				}
			}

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
			spec.s, fp_regime_name( out.regime ),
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




static void validate_positions_input(
		FP_INST_PARAM
		const char *   caller,
		const int      nos,
		const bool     periodic,
		const double * cell_cols_3x3,
		const int      n_atoms,
		const int *    species,
		const double * positions_xyz
	) {

	if (nos <= 0) {
		FP_ERR( inst, "\n%s: Error: Model has invalid species count nos=%d.\n\n", caller, nos );
		FP_ABORT();
	}
	if (species == nullptr) {
		FP_ERR( inst, "\n%s: Error: species pointer is null (n_atoms=%d).\n\n", caller, n_atoms );
		FP_ABORT();
	}
	if (positions_xyz == nullptr) {
		FP_ERR( inst, "\n%s: Error: positions_xyz pointer is null (n_atoms=%d).\n\n", caller, n_atoms );
		FP_ABORT();
	}
	if (periodic && (cell_cols_3x3 == nullptr)) {
		FP_ERR( inst, "\n%s: Error: periodic=true but cell_cols_3x3 pointer is null.\n\n", caller );
		FP_ABORT();
	}
	for (int i = 0; i < n_atoms; i++) {
		const int sp = species[ i ];
		if ((sp < 0) || (sp >= nos)) {
			FP_ERR( inst,
				"\n%s: Error: species[%d] = %d out of range [0, %d). "
				"(Expected 0-based species index, not atomic number Z.)\n\n",
				caller, i, sp, nos );
			FP_ABORT();
		}
	}
}


static void validate_neighbor_view(
		FP_INST_PARAM
		const char *                caller,
		const int                   nos,
		const FastPotNeighborView & nlist
	) {

	const int n_atoms       = nlist.n_atoms;
	const int n_force_atoms = (nlist.n_force_atoms > 0) ? nlist.n_force_atoms : n_atoms;

	if (nos <= 0) {
		FP_ERR( inst, "\n%s: Error: Model has invalid species count nos=%d.\n\n", caller, nos );
		FP_ABORT();
	}
	if (n_force_atoms < n_atoms) {
		FP_ERR( inst, "\n%s: Error: n_force_atoms (%d) < n_atoms (%d).\n\n",
			caller, n_force_atoms, n_atoms );
		FP_ABORT();
	}
	if (nlist.species == nullptr) {
		FP_ERR( inst, "\n%s: Error: nlist.species is null (n_atoms=%d).\n\n", caller, n_atoms );
		FP_ABORT();
	}
	if (nlist.neigh_offsets == nullptr) {
		FP_ERR( inst, "\n%s: Error: nlist.neigh_offsets is null (n_atoms=%d). "
			"(Did you call structure.compute_neighbors()?)\n\n", caller, n_atoms );
		FP_ABORT();
	}

	for (int i = 0; i < n_atoms; i++) {
		const int sp = nlist.species[ i ];
		if ((sp < 0) || (sp >= nos)) {
			FP_ERR( inst,
				"\n%s: Error: nlist.species[%d] = %d out of range [0, %d). "
				"(Expected 0-based species index, not atomic number Z.)\n\n",
				caller, i, sp, nos );
			FP_ABORT();
		}
	}

	if (nlist.neigh_offsets[ 0 ] != 0) {
		FP_ERR( inst, "\n%s: Error: nlist.neigh_offsets[0] = %d (expected 0).\n\n",
			caller, nlist.neigh_offsets[ 0 ] );
		FP_ABORT();
	}
	for (int i = 0; i < n_atoms; i++) {
		if (nlist.neigh_offsets[ i + 1 ] < nlist.neigh_offsets[ i ]) {
			FP_ERR( inst, "\n%s: Error: nlist.neigh_offsets not monotonic at atom %d (%d -> %d).\n\n",
				caller, i, nlist.neigh_offsets[ i ], nlist.neigh_offsets[ i + 1 ] );
			FP_ABORT();
		}
	}

	const int total_neigh = nlist.neigh_offsets[ n_atoms ];
	if (total_neigh == 0)
		return;

	if ((nlist.neigh_indices == nullptr) || (nlist.rel_r == nullptr) ||
		(nlist.rel_x == nullptr) || (nlist.rel_y == nullptr) || (nlist.rel_z == nullptr)) {
		FP_ERR( inst, "\n%s: Error: Null neighbor array pointer with total_neighbors=%d.\n\n",
			caller, total_neigh );
		FP_ABORT();
	}
	if (nlist.rel_stride <= 0) {
		FP_ERR( inst, "\n%s: Error: Invalid rel_stride=%lld (must be >= 1).\n\n",
			caller, (long long)nlist.rel_stride );
		FP_ABORT();
	}

	if (nlist.neigh_species != nullptr) {
		for (int k = 0; k < total_neigh; k++) {
			const int j = nlist.neigh_indices[ k ];
			if ((j < 0) || (j >= n_force_atoms)) {
				FP_ERR( inst, "\n%s: Error: nlist.neigh_indices[%d] = %d out of range [0, %d).\n\n",
					caller, k, j, n_force_atoms );
				FP_ABORT();
			}
			const int sn = nlist.neigh_species[ k ];
			if ((sn < 0) || (sn >= nos)) {
				FP_ERR( inst,
					"\n%s: Error: nlist.neigh_species[%d] = %d out of range [0, %d). "
					"(Expected 0-based species index, not atomic number Z.)\n\n",
					caller, k, sn, nos );
				FP_ABORT();
			}
		}
	} else {
		for (int k = 0; k < total_neigh; k++) {
			const int j = nlist.neigh_indices[ k ];
			if ((j < 0) || (j >= n_force_atoms)) {
				FP_ERR( inst, "\n%s: Error: nlist.neigh_indices[%d] = %d out of range [0, %d).\n\n",
					caller, k, j, n_force_atoms );
				FP_ABORT();
			}
			const int sn = nlist.species[ j ];
			if ((sn < 0) || (sn >= nos)) {
				FP_ERR( inst,
					"\n%s: Error: nlist.species[neigh_indices[%d]=%d] = %d out of range [0, %d).\n\n",
					caller, k, j, sn, nos );
				FP_ABORT();
			}
		}
	}
}


static void validate_b2_kernel_tables(
		FP_INST_PARAM
		const int             kernel_idx,
		const FastPotKernel & kern
	) {

	const int nos   = kern.nos;
	const size_t n2 = (size_t)nos * (size_t)nos;
	if ((nos <= 0) || (nos > 64)) {
		FP_ERR( inst, "\nCXF_FastPotential[B2 k=%d]: Error: Invalid kernel nos=%d.\n\n", kernel_idx, nos );
		FP_ABORT();
	}
	if ((kern.spline.nos != nos) || (kern.spline.pair_to_unique.size() != n2)) {
		FP_ERR( inst,
			"\nCXF_FastPotential[B2 k=%d]: Error: RadialSplineTable not initialized "
			"(spline.nos=%d, pair_to_unique=%llu, expected=%llu).\n\n",
			kernel_idx, kern.spline.nos,
			(unsigned long long)kern.spline.pair_to_unique.size(), (unsigned long long)n2 );
		FP_ABORT();
	}
	const int n_uniq = (int)kern.spline.unique_splines.size();
	for (size_t p = 0; p < n2; p++) {
		const int uid = kern.spline.pair_to_unique[ p ];
		if ((uid < 0) || (uid >= n_uniq)) {
			FP_ERR( inst,
				"\nCXF_FastPotential[B2 k=%d]: Error: Invalid spline index pair_to_unique[%llu]=%d (n_unique=%d).\n\n",
				kernel_idx, (unsigned long long)p, uid, n_uniq );
			FP_ABORT();
		}
	}
	if ((kern.cutoffs.size() != n2) || ((int)kern.nbas_rad.size() != nos) || ((int)kern.b2_species.size() != nos)) {
		FP_ERR( inst,
			"\nCXF_FastPotential[B2 k=%d]: Error: Corrupted kernel tables "
			"(cutoffs=%llu, nbas_rad=%llu, b2_species=%llu, nos=%d).\n\n",
			kernel_idx, (unsigned long long)kern.cutoffs.size(),
			(unsigned long long)kern.nbas_rad.size(), (unsigned long long)kern.b2_species.size(), nos );
		FP_ABORT();
	}
}




// Descriptor-agnostic in-place NDP dual weight evaluator (reused by SubspaceDual,
// BlockSparseE, and upcoming B1/B3 kernels):
//   input  u_to_w[i] = d_hat_i . d_hat_j
//   output u_to_w[i] = (power * inv_norm) * sa[i] * u^(power - 1)
static inline void eval_ndp_dual_weights_inplace(
		const double * __restrict sa,
		const int M,
		const double inv_norm,
		const int power,
		double * __restrict u_to_w,
		double & energy_out,
		double & c2_out
	) noexcept {

	const double dp     = (double)power;
	const double dp_inr = dp * inv_norm;
	double es = 0.0;

	if (power == 3) {
		for (int i = 0; i < M; i++) {
			const double u   = u_to_w[ i ];
			const double au2 = sa[ i ] * (u * u);
			es         += au2 * u;
			u_to_w[ i ] = dp_inr * au2;
		}
	} else if (power == 4) {
		for (int i = 0; i < M; i++) {
			const double u   = u_to_w[ i ];
			const double u2  = u * u;
			const double au3 = sa[ i ] * (u2 * u);
			es         += au3 * u;
			u_to_w[ i ] = dp_inr * au3;
		}
	} else if (power == 2) {
		for (int i = 0; i < M; i++) {
			const double u  = u_to_w[ i ];
			const double au = sa[ i ] * u;
			es         += au * u;
			u_to_w[ i ] = dp_inr * au;
		}
	} else if (power == 1) {
		for (int i = 0; i < M; i++) {
			const double a = sa[ i ];
			es         += a * u_to_w[ i ];
			u_to_w[ i ] = dp_inr * a;
		}
	} else {
		for (int i = 0; i < M; i++) {
			const double u    = u_to_w[ i ];
			const double upm1 = fp_ipow( u, power - 1 );
			const double au   = sa[ i ] * upm1;
			es         += au * u;
			u_to_w[ i ] = dp_inr * au;
		}
	}

	energy_out = es;
	c2_out     = (dp_inr * inv_norm) * es;
}


struct B2BseTask {
	int s;
	int kbi;
	int c0;
	int nc;
};


static void run_b2_pass2_linear_w(
		const FastPotKernel & kern,
		const int * species,
		const int atom_beg,
		const int b_len,
		const int par_thr,
		const double * sbv_all,
		const size_t n_bond,
		const double * inv_norm,
		const uint64_t * sbv_mask,
		double * energy_at,
		double * c2_at,
		double * wb_all
	) {

	UNUSED(par_thr);

	FP_OMP( parallel num_threads(par_thr) if(par_thr > 1) )
	{
		PaddedSpinLock dummy_lock;
		thread_local std::vector<double> s_loc;
		double w1_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double w2_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

		FP_OMP( for schedule(static) )
		for (int bi = 0; bi < b_len; bi++) {
			const double inr = inv_norm[ bi ];
			if (inr == 0.0)
				continue;
			const int s = species[ atom_beg + bi ];
			const B2SpeciesModel & sm = kern.b2_species[ s ];
			if (sm.regime != FastPotKernelRegime::LinearW)
				continue;

			const uint64_t bmask = sbv_mask[ bi ];
			const double * sbv_i = sbv_all + (size_t)bi * n_bond;
			double * wb_i        = wb_all  + (size_t)bi * n_bond;
			double e_loc         = 0.0;

			for (int kbi = 0; kbi < sm.n_active_blocks; kbi++) {
				const int b            = sm.active_blocks[ kbi ];
				const B2BlockMeta & bm = kern.b2_blocks[ b ];
				const uint64_t bit1    = uint64_t{ 1 } << bm.s1;
				const uint64_t bit2    = uint64_t{ 1 } << bm.s2;
				if (!((bmask & bit1) && (bmask & bit2)))
					continue;

				const int nc = bm.n_cols;
				if ((int)s_loc.size() < nc)
					s_loc.resize( (size_t)nc );
				build_b2_block_s_tile( kern, bm, sbv_all, n_bond, inv_norm, &bi, 1, s_loc.data(), (size_t)nc );

				const double * wcol = sm.W_lin[ kbi ].data();
				double dot = 0.0;
				for (int p = 0; p < nc; p++)
					dot += wcol[ p ] * s_loc[ p ];
				e_loc += dot;

				contract_b2_block_v_to_wbond( kern, bm, wcol, inr, sbv_i, w1_loc, w2_loc, wb_i, dummy_lock );
			}

			energy_at[ bi ] = e_loc;
			c2_at[ bi ]     = (inr * inr) * e_loc;
		}
	}
}


static void run_b2_pass2_block_sparse_e(
		const FastPotKernel & kern,
		const int * species,
		const int atom_beg,
		const int b_len,
		const int par_thr,
		const double * sbv_all,
		const size_t n_bond,
		const double * inv_norm,
		const std::vector<std::vector<std::vector<int>>> & bse_blk_atoms,
		const std::vector<size_t> & bse_dot_sp_off,
		const std::vector<int> & atom_pos_in_sp,
		const std::vector<B2BseTask> & bse_tasks,
		double * bse_dot_ptr,
		const size_t total_bse_dot,
		double * energy_at,
		double * c2_at,
		double * wb_all,
		PaddedSpinLock * atom_locks
		#ifdef CXF_FASTPOT_PROFILE
			, double & tot_2a_wall, double & tot_2b_wall, double & tot_2c_wall,
			double & tot_fl_2a, double & tot_fl_2c
		#endif
	) {

	const int n_tasks = (int)bse_tasks.size();
	if ((n_tasks <= 0) || (total_bse_dot == 0))
		return;

	#ifdef CXF_FASTPOT_PROFILE
		const double t0 = fp_wtime();
		double t_2a_end = t0, t_2b_end = t0;
		std::vector<double> fl2a_thr( (size_t)par_thr, 0.0 );
		std::vector<double> fl2c_thr( (size_t)par_thr, 0.0 );
	#endif

	FP_OMP( parallel num_threads(par_thr) if(par_thr > 1) )
	{
		#ifdef CXF_FASTPOT_PROFILE
			const int tid = (par_thr > 1) ? fp_thread_id() : 0;
			double my_fl2a = 0.0, my_fl2c = 0.0;
		#endif

		thread_local std::vector<double> s_tile_d;
		thread_local std::vector<double> tmp_d;
		thread_local std::vector<double> w_tile_d;
		thread_local std::vector<double> v_tile_d;
		double w1_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double w2_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

		FP_OMP( for schedule(static) )
		for (size_t i = 0; i < total_bse_dot; i++)
			bse_dot_ptr[ i ] = 0.0;

		// Pass 2a: FP64 TN DGEMM (E_sub_T^T * S_hat_tile) + staggered scatter
		FP_OMP( for schedule(dynamic, 1) )
		for (int t = 0; t < n_tasks; t++) {
			const B2BseTask & tk      = bse_tasks[ t ];
			const B2SpeciesModel & sm = kern.b2_species[ tk.s ];
			const int b               = sm.active_blocks[ tk.kbi ];
			const B2BlockMeta & bm    = kern.b2_blocks[ b ];
			const int n_cols          = bm.n_cols;
			const int ld_p            = fp_padded_ld( n_cols );
			const int * atoms         = bse_blk_atoms[ tk.s ][ tk.kbi ].data() + tk.c0;
			const int mb              = (int)sm.e_rows[ tk.kbi ].size();
			const int n_sp            = sm.n_sparse;
			const bool dense_r        = (mb == n_sp);
			const int * erows         = sm.e_rows[ tk.kbi ].data();
			const size_t need_s       = (size_t)ld_p * (size_t)tk.nc;

			if (s_tile_d.size() < need_s)
				s_tile_d.resize( need_s );
			build_b2_block_s_tile( kern, bm, sbv_all, n_bond, inv_norm, atoms, tk.nc, s_tile_d.data(), (size_t)ld_p );

			double * dot_sp_base = bse_dot_ptr + bse_dot_sp_off[ tk.s ];
			const int mr_cap  = std::max( 256, 65536 / std::max( 1, tk.nc ) );
			const int n_rsub  = std::max( 1, (mb + mr_cap - 1) / mr_cap );
			const int mr_step = (n_rsub == 1)
				? mb
				: ((((mb + n_rsub - 1) / n_rsub) + 7) / 8) * 8;

			for (int r_cur = 0; r_cur < mb; r_cur += mr_step) {
				const int mr        = std::min( mr_step, mb - r_cur );
				const size_t need_t = (size_t)mr * (size_t)tk.nc;
				if (tmp_d.size() < need_t)
					tmp_d.resize( need_t );

				fp_gemm_d(
					true, false, mr, tk.nc, n_cols,
					1.0, sm.E_sub_T[ tk.kbi ].data() + (size_t)r_cur * (size_t)n_cols, n_cols,
					s_tile_d.data(), ld_p,
					0.0, tmp_d.data(), mr
				);

				#ifdef CXF_FASTPOT_PROFILE
					my_fl2a += 2.0 * (double)mr * (double)tk.nc * (double)n_cols;
				#endif

				const int cc_off = (tk.nc > 1) ? ((b * 7 + (r_cur >> 8) * 13) % tk.nc) : 0;
				for (int ci = 0; ci < tk.nc; ci++) {
					int cc = ci + cc_off;
					if (cc >= tk.nc) cc -= tk.nc;
					const int bi       = atoms[ cc ];
					const int pos      = atom_pos_in_sp[ bi ];
					double * dst       = dot_sp_base + (size_t)pos * (size_t)n_sp;
					const double * src = tmp_d.data() + (size_t)cc * (size_t)mr;
					atom_locks[ bi ].lock();
					if (dense_r) {
						double * dsub = dst + r_cur;
						for (int rr = 0; rr < mr; rr++)
							dsub[ rr ] += src[ rr ];
					} else {
						const int * er_sub = erows + r_cur;
						for (int rr = 0; rr < mr; rr++)
							dst[ er_sub[ rr ] ] += src[ rr ];
					}
					atom_locks[ bi ].unlock();
				}
			}
		}

		#ifdef CXF_FASTPOT_PROFILE
			FP_OMP_PRIMARY { t_2a_end = fp_wtime(); }
		#endif

		// Pass 2b: In-place dot -> dual adjoint weights W, energy_at, c2_at
		FP_OMP( for schedule(static) )
		for (int bi = 0; bi < b_len; bi++) {
			const double inr = inv_norm[ bi ];
			if (inr == 0.0)
				continue;
			const int s = species[ atom_beg + bi ];
			const B2SpeciesModel & sm = kern.b2_species[ s ];
			if (sm.regime != FastPotKernelRegime::BlockSparseE)
				continue;

			const int pos = atom_pos_in_sp[ bi ];
			double * col  = bse_dot_ptr + bse_dot_sp_off[ s ] + (size_t)pos * (size_t)sm.n_sparse;
			eval_ndp_dual_weights_inplace(
				sm.sa.data(), sm.n_sparse, inr, kern.power, col, energy_at[ bi ], c2_at[ bi ]
			);
		}

		#ifdef CXF_FASTPOT_PROFILE
			FP_OMP_PRIMARY { t_2b_end = fp_wtime(); }
		#endif

		// Pass 2c: FP64 NN DGEMM (E_sub_T * W_tile) + V_tile -> w_bond
		FP_OMP( for schedule(dynamic, 1) )
		for (int t = 0; t < n_tasks; t++) {
			const B2BseTask & tk      = bse_tasks[ t ];
			const B2SpeciesModel & sm = kern.b2_species[ tk.s ];
			const int b               = sm.active_blocks[ tk.kbi ];
			const B2BlockMeta & bm    = kern.b2_blocks[ b ];
			const int n_cols          = bm.n_cols;
			const int * atoms         = bse_blk_atoms[ tk.s ][ tk.kbi ].data() + tk.c0;
			const int mb              = (int)sm.e_rows[ tk.kbi ].size();
			const int n_sp            = sm.n_sparse;
			const bool dense_r        = (mb == n_sp);
			const int * erows         = sm.e_rows[ tk.kbi ].data();
			const size_t need_w       = (size_t)mb * (size_t)tk.nc;
			const size_t need_v       = (size_t)n_cols * (size_t)tk.nc;

			if (w_tile_d.size() < need_w) w_tile_d.resize( need_w );
			if (v_tile_d.size() < need_v) v_tile_d.resize( need_v );

			const double * w_sp_base = bse_dot_ptr + bse_dot_sp_off[ tk.s ];
			for (int cc = 0; cc < tk.nc; cc++) {
				const int pos      = atom_pos_in_sp[ atoms[ cc ] ];
				const double * src = w_sp_base + (size_t)pos * (size_t)n_sp;
				double * dst       = w_tile_d.data() + (size_t)cc * (size_t)mb;
				if (dense_r) {
					std::memcpy( dst, src, (size_t)mb * sizeof(double) );
				} else {
					for (int rr = 0; rr < mb; rr++)
						dst[ rr ] = src[ erows[ rr ] ];
				}
			}

			fp_gemm_d(
				false, false, n_cols, tk.nc, mb,
				1.0, sm.E_sub_T[ tk.kbi ].data(), n_cols,
				w_tile_d.data(), mb,
				0.0, v_tile_d.data(), n_cols
			);

			#ifdef CXF_FASTPOT_PROFILE
				my_fl2c += 2.0 * (double)n_cols * (double)tk.nc * (double)mb;
			#endif

			const int cc_off = (tk.nc > 1) ? ((b * 11 + 5) % tk.nc) : 0;
			for (int ci = 0; ci < tk.nc; ci++) {
				int cc = ci + cc_off;
				if (cc >= tk.nc) cc -= tk.nc;
				const int bi = atoms[ cc ];
				contract_b2_block_v_to_wbond(
					kern, bm, v_tile_d.data() + (size_t)cc * (size_t)n_cols, 1.0,
					sbv_all + (size_t)bi * n_bond, w1_loc, w2_loc,
					wb_all + (size_t)bi * n_bond, atom_locks[ bi ]
				);
			}
		}

		#ifdef CXF_FASTPOT_PROFILE
			fl2a_thr[ tid ] = my_fl2a;
			fl2c_thr[ tid ] = my_fl2c;
		#endif
	}

	#ifdef CXF_FASTPOT_PROFILE
		const double t_end = fp_wtime();
		tot_2a_wall += (t_2a_end - t0);
		tot_2b_wall += (t_2b_end - t_2a_end);
		tot_2c_wall += (t_end - t_2b_end);
		for (int t = 0; t < par_thr; t++) {
			tot_fl_2a += fl2a_thr[ t ];
			tot_fl_2c += fl2c_thr[ t ];
		}
	#endif
}




// -----------------------------------------------------------------------------
// Fused 3-Pass B2 Mean Predictor (Energy, Forces & Optional Stress)
// Uses outer atom macro-batching (<= 2048 atoms/batch for N > 2560) so
// sbv_buf + w_bond_buf stay L3-resident (~44 MB cap) at arbitrary N, with
// schedule(static) CCD pinning and a single force reduction at the end.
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

	validate_b2_kernel_tables( FP_INST_ARG kernel_idx, kern );

	const int nos       = kern.nos;
	const int lmax      = kern.lmax;
	const int n_harm    = kern.n_harmonics;
	const int n_radial  = kern.n_radial;
	const size_t n_bond = (size_t)n_radial * (size_t)n_harm;
	const int n_types   = (int)kern.b2_species.size();
	const int max_thr   = fp_max_threads();
	// Never shrink an active OpenMP team below max_thr (avoids libgomp pool resize)
	const int par_thr   = (n_atoms >= 64) ? max_thr : 1;

	const int * species       = nlist.species;
	const int * neigh_off     = nlist.neigh_offsets;
	const int * neigh_idx     = nlist.neigh_indices;
	const int * neigh_sp_arr  = nlist.neigh_species;
	const double * rel_r      = nlist.rel_r;
	const double * rel_x      = nlist.rel_x;
	const double * rel_y      = nlist.rel_y;
	const double * rel_z      = nlist.rel_z;
	const std::ptrdiff_t rstr = nlist.rel_stride;

	// Weight-aware macro-batching:
	//   - Compact models (<= 64 MB): <= 2048 atoms/batch (~44 MB sbv+w_bond, stays L3-resident with Q).
	//   - Large exact models (> 64 MB): <= 8192 atoms/batch (minimizes DRAM re-streaming of Q while
	//     still capping sbv+w_bond at ~176 MB for N = 20k..100k+).
	const bool large_weights = (kern.ram_bytes() > (size_t)64 * 1024 * 1024);
	const int max_atom_batch = large_weights ? 8192 : 2048;
	const int batch_thresh   = large_weights ? 10240 : 2560;
	const int n_batches      = (n_atoms <= batch_thresh)
		? 1
		: ((n_atoms + max_atom_batch - 1) / max_atom_batch);
	const int max_b_len = (n_atoms + n_batches - 1) / n_batches;

	// Persistent scratch buffers capped at max_b_len (~44 MB max for sbv + w_bond)
	double *   sbv_all   = ws.sbv_buf.ensure( (size_t)max_b_len * n_bond );
	double *   wb_all    = ws.w_bond_buf.ensure( (size_t)max_b_len * n_bond );
	double *   inv_norm  = ws.inv_norm_buf.ensure( (size_t)max_b_len );
	double *   energy_at = ws.energy_buf.ensure( (size_t)max_b_len );
	double *   c2_at     = ws.c2_buf.ensure( (size_t)max_b_len );
	uint64_t * sbv_mask  = ws.sbv_mask_buf.ensure( (size_t)max_b_len );
	PaddedSpinLock * atom_locks = ws.ensure_atom_locks( (size_t)max_b_len );

	// Ensure reusable Pass 2 setup containers
	if ((int)ws.b2_sp_atoms.size() != n_types)
		ws.b2_sp_atoms.resize( (size_t)n_types );
	if ((int)ws.b2_spec_blk_atoms.size() != n_types)
		ws.b2_spec_blk_atoms.resize( (size_t)n_types );
	if ((int)ws.b2_beta_blk_atoms.size() != n_types)
		ws.b2_beta_blk_atoms.resize( (size_t)n_types );
	if ((int)ws.b2_beta_atom_pos.size() != n_types)
		ws.b2_beta_atom_pos.resize( (size_t)n_types );
	if ((int)ws.b2_beta_sv_off.size() != n_types)
		ws.b2_beta_sv_off.resize( (size_t)n_types );
	ws.b2_z64_sp_off.resize( (size_t)n_types );
	ws.b2_z32_sp_off.resize( (size_t)n_types );
	ws.b2_atom_pos_in_sp.resize( (size_t)max_b_len );
	if ((int)ws.b2_bse_blk_atoms.size() != n_types)
		ws.b2_bse_blk_atoms.resize( (size_t)n_types );
	ws.b2_bse_dot_sp_off.resize( (size_t)n_types );

	// Zero thread-local force buffer ONCE before the macro-batch loop
	const bool do_forces = (forces_acc != nullptr);
	const bool do_stress = (stress_acc != nullptr);
	const size_t f_len   = (size_t)n_force_atoms * 3;
	double * thr_f_all   = do_forces ? ws.thr_forces_buf.ensure( (size_t)par_thr * f_len ) : nullptr;

	#ifdef CXF_FASTPOT_PROFILE
		double tot_p1_wall       = 0.0;
		double tot_p2_setup_wall = 0.0;
		double tot_p2a_wall      = 0.0;
		double tot_p2b_wall      = 0.0;
		double tot_p2c_wall      = 0.0;
		double tot_beta_wall     = 0.0;
		double tot_p3_wall       = 0.0;
		double tot_red_wall      = 0.0;
		int    tot_spec_tasks    = 0;
		int    tot_beta_pairs    = 0;
		double tot_lin_wall   = 0.0;
		double tot_bse2a_wall = 0.0, tot_bse2b_wall = 0.0, tot_bse2c_wall = 0.0;
		double tot_bse_fl2a   = 0.0, tot_bse_fl2c   = 0.0;
		int    tot_bse_tasks  = 0;
		int    tot_sd_tasks   = 0;
		bool   ran_linear_w   = false;
		std::vector<double> prof_p1( (size_t)par_thr, 0.0 );
		std::vector<double> prof_p3( (size_t)par_thr, 0.0 );
		std::vector<double> prof_2a_s( (size_t)par_thr, 0.0 ), prof_2a_g( (size_t)par_thr, 0.0 ), prof_2a_l( (size_t)par_thr, 0.0 );
		std::vector<double> prof_2c_g( (size_t)par_thr, 0.0 ), prof_2c_c( (size_t)par_thr, 0.0 );
		std::vector<double> prof_fl_2a( (size_t)par_thr, 0.0 ), prof_fl_2c( (size_t)par_thr, 0.0 );
		std::vector<double> prof_fl_beta( (size_t)par_thr, 0.0 ), prof_beta_g( (size_t)par_thr, 0.0 );
		const double t_fzero0 = fp_wtime();
	#endif

	if (do_forces) {
		FP_OMP( parallel num_threads(par_thr) if(par_thr > 1) )
		{
			const int tid = (par_thr > 1) ? fp_thread_id() : 0;
			std::memset( thr_f_all + (size_t)tid * f_len, 0, f_len * sizeof(double) );
		}
	}

	#ifdef CXF_FASTPOT_PROFILE
		tot_red_wall += (fp_wtime() - t_fzero0);
	#endif

	double energy_kern = 0.0;
	double s_acc0 = 0.0, s_acc1 = 0.0, s_acc2 = 0.0, s_acc3 = 0.0, s_acc4 = 0.0, s_acc5 = 0.0;
	const double empty_sq = kEmptyNorm * kEmptyNorm;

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
	struct BetaPairTask {
		int     s;
		int     kbi;
		int     kbj;
		int64_t weight;
	};
	struct BetaBlkSlot {
		int s;
		int kbi;
	};

	std::vector<SpecBlockRef> spec_blocks;
	std::vector<SpecTask>     spec_tasks;
	std::vector<BetaPairTask> beta_pair_tasks;
	std::vector<BetaBlkSlot>  beta_blk_slots;

	struct SubDualTask {
		int     s;
		int     j0;
		int     jb;
		int64_t weight;
	};

	std::vector<SubDualTask>  subdual_tasks;
	std::vector<SpecBlockRef> bse_blocks;
	std::vector<B2BseTask>    bse_tasks;

	// =========================================================================
	// OUTER ATOM MACRO-BATCH LOOP
	// =========================================================================
	for (int batch = 0; batch < n_batches; batch++) {

		const int atom_beg = (int)(((int64_t)batch * (int64_t)n_atoms) / (int64_t)n_batches);
		const int atom_end = (int)(((int64_t)(batch + 1) * (int64_t)n_atoms) / (int64_t)n_batches);
		const int b_len    = atom_end - atom_beg;
		if (b_len <= 0)
			continue;

		// ---------------------------------------------------------------------
		// PASS 1: Single-bond values + L1-hot ||d_j||^2 norm + zero w_bond
		//         (schedule(static) pins local slice bi to the same CCD as P3)
		// ---------------------------------------------------------------------
		#ifdef CXF_FASTPOT_PROFILE
			const double t_p1_0 = fp_wtime();
		#endif

		FP_OMP( parallel num_threads(par_thr) if(par_thr > 1) )
		{
			#ifdef CXF_FASTPOT_PROFILE
				const int tid = (par_thr > 1) ? fp_thread_id() : 0;
				const double tp1_s = fp_wtime();
			#endif

			double R_loc[ kMaxRadN ];
			double Y_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

			FP_OMP( for schedule(static) )
			for (int bi = 0; bi < b_len; bi++) {
				const int g_i  = atom_beg + bi;
				double * sbv_i = sbv_all + (size_t)bi * n_bond;
				double * wb_i  = wb_all  + (size_t)bi * n_bond;
				std::memset( sbv_i, 0, n_bond * sizeof(double) );
				std::memset( wb_i,  0, n_bond * sizeof(double) );
				energy_at[ bi ] = 0.0;
				c2_at[ bi ]     = 0.0;

				const int s_i  = species[ g_i ];
				const int beg  = neigh_off[ g_i ];
				const int end  = neigh_off[ g_i + 1 ];
				uint64_t bmask = 0;

				for (int k = beg; k < end; k++) {
					const int s_n     = (neigh_sp_arr != nullptr) ? neigh_sp_arr[ k ] : species[ neigh_idx[ k ] ];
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

				sbv_mask[ bi ] = bmask;
				if (bmask == 0) {
					inv_norm[ bi ] = 0.0;
				} else {
					const double nsq = compute_atom_b2_norm_sq( kern, sbv_i, bmask );
					inv_norm[ bi ] = (nsq >= empty_sq) ? (1.0 / std::sqrt( nsq )) : 0.0;
				}
			}

			#ifdef CXF_FASTPOT_PROFILE
				prof_p1[ tid ] += (fp_wtime() - tp1_s);
			#endif
		}

		#ifdef CXF_FASTPOT_PROFILE
			const double t_p1_1 = fp_wtime();
			tot_p1_wall += (t_p1_1 - t_p1_0);
		#endif

		// ---------------------------------------------------------------------
		// PASS 2 SETUP: Group valid batch atoms by species & build task lists
		// ---------------------------------------------------------------------
		std::vector<std::vector<int>> & sp_atoms = ws.b2_sp_atoms;
		for (int s = 0; s < n_types; s++)
			sp_atoms[ s ].clear();

		for (int bi = 0; bi < b_len; bi++) {
			if (inv_norm[ bi ] == 0.0)
				continue;
			const int s = species[ atom_beg + bi ];
			if ((s >= 0) && (s < n_types))
				sp_atoms[ s ].push_back( bi );
		}

		std::vector<std::vector<std::vector<int>>> & spec_blk_atoms = ws.b2_spec_blk_atoms;
		std::vector<std::vector<std::vector<int>>> & beta_blk_atoms = ws.b2_beta_blk_atoms;
		std::vector<std::vector<int>>    & beta_atom_pos  = ws.b2_beta_atom_pos;
		std::vector<std::vector<size_t>> & beta_sv_off    = ws.b2_beta_sv_off;
		std::vector<size_t>              & z64_sp_off     = ws.b2_z64_sp_off;
		std::vector<size_t>              & z32_sp_off     = ws.b2_z32_sp_off;
		std::vector<int>                 & atom_pos_in_sp = ws.b2_atom_pos_in_sp;
		std::vector<std::vector<std::vector<int>>> & bse_blk_atoms = ws.b2_bse_blk_atoms;
		std::vector<size_t> & bse_dot_sp_off                       = ws.b2_bse_dot_sp_off;
		std::fill( bse_dot_sp_off.begin(), bse_dot_sp_off.end(), (size_t)0 );
		subdual_tasks.clear();
		bse_blocks.clear();
		bse_tasks.clear();
		size_t total_bse_dot = 0;
		bool has_linear_w    = false;
		bool has_spectral_q  = false;
		bool has_subdual     = false;

		std::fill( z64_sp_off.begin(), z64_sp_off.end(), (size_t)0 );
		std::fill( z32_sp_off.begin(), z32_sp_off.end(), (size_t)0 );
		std::fill( atom_pos_in_sp.begin(), atom_pos_in_sp.begin() + b_len, -1 );

		spec_blocks.clear();
		spec_tasks.clear();
		beta_pair_tasks.clear();
		beta_blk_slots.clear();

		size_t total_z64    = 0;
		size_t total_z32    = 0;
		size_t total_beta_d = 0;
		size_t total_beta_f = 0;

		for (int s = 0; s < n_types; s++) {
			const int n_st = (int)sp_atoms[ s ].size();
			const B2SpeciesModel & sm = kern.b2_species[ s ];
			if ((n_st == 0) || (sm.n_active_blocks == 0))
				continue;

			for (int j = 0; j < n_st; j++)
				atom_pos_in_sp[ sp_atoms[ s ][ j ] ] = j;

			if ((sm.regime == FastPotKernelRegime::SpectralQ) ||
				(sm.regime == FastPotKernelRegime::SubspaceDual)) {

				if (sm.regime == FastPotKernelRegime::SpectralQ) has_spectral_q = true;
				else                                             has_subdual    = true;

				if (sm.r64 > 0) {
					z64_sp_off[ s ] = total_z64;
					total_z64 += (size_t)sm.r64 * (size_t)n_st;
				}

				if (sm.r32 > 0) {
					z32_sp_off[ s ] = total_z32;
					total_z32 += (size_t)sm.r32 * (size_t)n_st;
				}

				if ((int)spec_blk_atoms[ s ].size() != sm.n_active_blocks)
					spec_blk_atoms[ s ].resize( (size_t)sm.n_active_blocks );

				for (int kbi = 0; kbi < sm.n_active_blocks; kbi++) {
					const int b = sm.active_blocks[ kbi ];
					const B2BlockMeta & bm = kern.b2_blocks[ b ];
					const uint64_t bit1 = uint64_t{ 1 } << bm.s1;
					const uint64_t bit2 = uint64_t{ 1 } << bm.s2;
					std::vector<int> & ba = spec_blk_atoms[ s ][ kbi ];
					ba.clear();
					if ((int)ba.capacity() < n_st)
						ba.reserve( (size_t)n_st );
					for (int j = 0; j < n_st; j++) {
						const int bi = sp_atoms[ s ][ j ];
						const uint64_t m = sbv_mask[ bi ];
						if ((m & bit1) && (m & bit2))
							ba.push_back( bi );
					}
					if (!ba.empty()) {
						const int64_t w = (int64_t)bm.n_cols * (int64_t)(2 * sm.r64 + sm.r32) * (int64_t)ba.size();
						spec_blocks.push_back( { s, kbi, w } );
					}
				}
			} else if (sm.regime == FastPotKernelRegime::BlockBeta) {
				const int nb = sm.n_active_blocks;
				if ((int)beta_blk_atoms[ s ].size() != nb)
					beta_blk_atoms[ s ].resize( (size_t)nb );
				beta_sv_off[ s ].assign( (size_t)nb, 0 );
				beta_atom_pos[ s ].assign( (size_t)nb * (size_t)n_st, -1 );

				for (int kbi = 0; kbi < nb; kbi++) {
					const int b = sm.active_blocks[ kbi ];
					const B2BlockMeta & bm = kern.b2_blocks[ b ];
					const uint64_t bit1 = uint64_t{ 1 } << bm.s1;
					const uint64_t bit2 = uint64_t{ 1 } << bm.s2;
					std::vector<int> & ba = beta_blk_atoms[ s ][ kbi ];
					ba.clear();
					if ((int)ba.capacity() < n_st)
						ba.reserve( (size_t)n_st );
					for (int j = 0; j < n_st; j++) {
						const int bi = sp_atoms[ s ][ j ];
						const uint64_t m = sbv_mask[ bi ];
						if ((m & bit1) && (m & bit2)) {
							beta_atom_pos[ s ][ (size_t)kbi * (size_t)n_st + (size_t)j ] = (int)ba.size();
							ba.push_back( bi );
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
			} else if (sm.regime == FastPotKernelRegime::LinearW) {
				has_linear_w = true;
			} else if (sm.regime == FastPotKernelRegime::BlockSparseE) {
				if (sm.n_sparse <= 0)
					continue;
				bse_dot_sp_off[ s ] = total_bse_dot;
				total_bse_dot += (size_t)sm.n_sparse * (size_t)n_st;

				if ((int)bse_blk_atoms[ s ].size() != sm.n_active_blocks)
					bse_blk_atoms[ s ].resize( (size_t)sm.n_active_blocks );

				for (int kbi = 0; kbi < sm.n_active_blocks; kbi++) {
					const int mb = (int)sm.e_rows[ kbi ].size();
					if (mb == 0)
						continue;
					const int b = sm.active_blocks[ kbi ];
					const B2BlockMeta & bm = kern.b2_blocks[ b ];
					const uint64_t bit1 = uint64_t{ 1 } << bm.s1;
					const uint64_t bit2 = uint64_t{ 1 } << bm.s2;
					std::vector<int> & ba = bse_blk_atoms[ s ][ kbi ];
					ba.clear();
					if ((int)ba.capacity() < n_st)
						ba.reserve( (size_t)n_st );
					for (int j = 0; j < n_st; j++) {
						const int bi = sp_atoms[ s ][ j ];
						const uint64_t m = sbv_mask[ bi ];
						if ((m & bit1) && (m & bit2))
							ba.push_back( bi );
					}
					if (!ba.empty()) {
						const int64_t w = (int64_t)bm.n_cols * (int64_t)mb * (int64_t)ba.size();
						bse_blocks.push_back( { s, kbi, w } );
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
				if (cnt >= 2 * par_thr)
					break;
			}
		}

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

		if (has_subdual) {
			double tot_w = 0.0;
			for (int s = 0; s < n_types; s++) {
				const B2SpeciesModel & sm = kern.b2_species[ s ];
				if (sm.regime != FastPotKernelRegime::SubspaceDual) continue;
				const int n_st = (int)sp_atoms[ s ].size();
				if ((n_st <= 0) || (sm.kept_rank <= 0) || (sm.n_sparse <= 0)) continue;
				tot_w += (double)sm.n_sparse * (double)sm.kept_rank * (double)n_st;
			}
			for (int s = 0; s < n_types; s++) {
				const B2SpeciesModel & sm = kern.b2_species[ s ];
				if (sm.regime != FastPotKernelRegime::SubspaceDual) continue;
				const int n_st = (int)sp_atoms[ s ].size();
				if ((n_st <= 0) || (sm.kept_rank <= 0) || (sm.n_sparse <= 0)) continue;
				const int jb_max = std::max( 8, std::min( 48, 65536 / std::max( 1, sm.n_sparse ) ) );
				const int min_t  = std::max( 1, (n_st + jb_max - 1) / jb_max );
				const double ws_frac = ((double)sm.n_sparse * (double)sm.kept_rank * (double)n_st)
					/ std::max( 1.0, tot_w );
				//const int want_t = (int)std::llround( (double)par_thr * ws_frac );
				//const int max_t  = std::max( 1, (n_st + 7) / 8 );
				const int want_t = (int)std::llround( (double)(2 * par_thr) * ws_frac );
				const int max_t  = std::max( 1, (n_st + 3) / 4 );
				const int n_st_t = std::max( min_t, std::min( max_t, want_t ) );
				int j0 = 0;
				for (int js = 0; js < n_st_t; js++) {
					const int rem    = n_st - j0;
					const int rem_js = n_st_t - js;
					const int jb     = (rem_js == 1) ? rem : std::min( rem, (rem + rem_js - 1) / rem_js );
					if (jb <= 0) break;
					subdual_tasks.push_back( {
						s, j0, jb,
						(int64_t)sm.n_sparse * (int64_t)sm.kept_rank * (int64_t)jb
					} );
					j0 += jb;
				}
			}
			std::sort( subdual_tasks.begin(), subdual_tasks.end(),
				[]( const SubDualTask & a, const SubDualTask & b ) { return a.weight > b.weight; } );
		}

		if (!bse_blocks.empty()) {
			std::sort( bse_blocks.begin(), bse_blocks.end(), []( const SpecBlockRef & a, const SpecBlockRef & b ) {
				return a.weight > b.weight;
			} );
			int bse_jb = 48;
			const int bse_choices[ 3 ] = { 48, 24, 16 };
			for (int c = 0; c < 3; c++) {
				bse_jb = bse_choices[ c ];
				int cnt = 0;
				for (size_t i = 0; i < bse_blocks.size(); i++) {
					const int ns = (int)bse_blk_atoms[ bse_blocks[ i ].s ][ bse_blocks[ i ].kbi ].size();
					cnt += std::max( 1, (ns + bse_jb - 1) / bse_jb );
				}
				if (cnt >= 2 * par_thr)
					break;
			}
			bse_tasks.reserve( bse_blocks.size() * 4 );
			for (size_t i = 0; i < bse_blocks.size(); i++) {
				const SpecBlockRef & sb = bse_blocks[ i ];
				const int b      = kern.b2_species[ sb.s ].active_blocks[ sb.kbi ];
				const int n_cols = kern.b2_blocks[ b ].n_cols;
				const int ns     = (int)bse_blk_atoms[ sb.s ][ sb.kbi ].size();
				const int ld_p   = fp_padded_ld( n_cols );
				const int jb_lim = std::max( 16, std::min( bse_jb, (48 * 1024) / std::max( 1, ld_p ) ) );
				const int n_st_t = std::max( 1, (ns + jb_lim - 1) / jb_lim );
				int c0 = 0;
				for (int js = 0; js < n_st_t; js++) {
					const int rem    = ns - c0;
					const int rem_js = n_st_t - js;
					const int nc = (rem_js == 1)
						? rem
						: std::min( rem, (((rem + rem_js - 1) / rem_js + 7) / 8) * 8 );
					if (nc <= 0) break;
					bse_tasks.push_back( { sb.s, sb.kbi, c0, nc } );
					c0 += nc;
				}
			}
		}

		#ifdef CXF_FASTPOT_PROFILE
			const double t_p2_setup = fp_wtime();
			tot_p2_setup_wall += (t_p2_setup - t_p1_1);
			double t_p2a_end  = t_p2_setup;
			double t_p2b_end  = t_p2_setup;
			double t_p2c_end  = t_p2_setup;
			double t_beta_end = t_p2_setup;
		#endif

		// ---------------------------------------------------------------------
		// PASS 2 (Regime II: SpectralQ) — Forward Z = Q^T * S_hat, Energy, Adjoint V -> w_bond
		// ---------------------------------------------------------------------
		const int n_spec_tasks = (int)spec_tasks.size();
		const int n_subdual_tasks = (int)subdual_tasks.size();
		#ifdef CXF_FASTPOT_PROFILE
			tot_sd_tasks += n_subdual_tasks;
		#endif
		if (n_spec_tasks > 0) {
			#ifdef CXF_FASTPOT_PROFILE
				tot_spec_tasks += n_spec_tasks;
			#endif
			double * z64_ptr = (total_z64 > 0) ? ws.z64_buf.ensure( total_z64 ) : nullptr;
			float *  z32_ptr = (total_z32 > 0) ? ws.z32_buf.ensure( total_z32 ) : nullptr;

			FP_OMP( parallel num_threads(par_thr) if(par_thr > 1) )
			{
				#ifdef CXF_FASTPOT_PROFILE
					const int tid = (par_thr > 1) ? fp_thread_id() : 0;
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
				thread_local std::vector<double>   sd_z_tile;
				thread_local std::vector<double>   sd_u_tile;
				thread_local std::vector<double>   sd_z_adj;
				double w1_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
				double w2_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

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
							const int bi  = atoms[ cc ];
							const int pos = atom_pos_in_sp[ bi ];
							double * dst  = z_sp_base + (size_t)pos * (size_t)sm.r64;
							const double * src = tmp_d.data() + (size_t)cc * (size_t)sm.r64;
							atom_locks[ bi ].lock();
							for (int r = 0; r < sm.r64; r++)
								dst[ r ] += src[ r ];
							atom_locks[ bi ].unlock();
						}

						#ifdef CXF_FASTPOT_PROFILE
							my_2al += (fp_wtime() - ta_g);
						#endif
					}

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
							const int bi  = atoms[ cc ];
							const int pos = atom_pos_in_sp[ bi ];
							float * dst   = z_sp_base + (size_t)pos * (size_t)sm.r32;
							const float * src = tmp_f.data() + (size_t)cc * (size_t)sm.r32;
							atom_locks[ bi ].lock();
							for (int r = 0; r < sm.r32; r++)
								dst[ r ] += src[ r ];
							atom_locks[ bi ].unlock();
						}

						#ifdef CXF_FASTPOT_PROFILE
							my_2al += (fp_wtime() - tb_g);
						#endif
					}
				} // implicit barrier

				#ifdef CXF_FASTPOT_PROFILE
					FP_OMP_PRIMARY { t_p2a_end = fp_wtime(); }
				#endif

				// Pass 2b: Energy, c2, and scaled adjoint mode coefficients
				if (has_spectral_q) {
					FP_OMP( for schedule(static) )
					for (int bi = 0; bi < b_len; bi++) {
						if (inv_norm[ bi ] == 0.0)
							continue;
						const int s = species[ atom_beg + bi ];
						const B2SpeciesModel & sm = kern.b2_species[ s ];
						if (sm.regime != FastPotKernelRegime::SpectralQ)
							continue;

						const int pos        = atom_pos_in_sp[ bi ];
						const double inr     = inv_norm[ bi ];
						const double two_inr = 2.0 * inr;
						double e_loc         = 0.0;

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
						energy_at[ bi ] = e_loc;
						c2_at[ bi ]     = (two_inr * inr) * e_loc;
					}
				} // implicit barrier

				if (n_subdual_tasks > 0) {
					FP_OMP( for schedule(dynamic, 1) )
					for (int t = 0; t < n_subdual_tasks; t++) {
						const SubDualTask & st    = subdual_tasks[ t ];
						const B2SpeciesModel & sm = kern.b2_species[ st.s ];
						const int M   = sm.n_sparse;
						const int r64 = sm.r64;
						const int r32 = sm.r32;
						const int k   = r64 + r32;
						const int jb  = st.jb;
						const int * atoms_s = sp_atoms[ st.s ].data() + st.j0;

						// Keep m_step * k * jb <= 700k (below OpenBLAS USE_OPENMP dispatch
						// threshold and L2-resident for C_T_sub reuse between the two DGEMMs)
						//const int m_raw  = 700000 / std::max( 1, k * jb );
						//const int m_step = std::max( 16, (m_raw / 8) * 8 );
						//const int m_blk  = std::min( M, m_step );
						const int k_blk  = std::min( k, 160 );
						const int m_raw  = 700000 / std::max( 1, k_blk * jb );
						const int m_step = std::max( 16, (m_raw / 8) * 8 );
						const int m_blk  = std::min( M, m_step );

						const size_t need_z = (size_t)k * (size_t)jb;
						const size_t need_u = (size_t)m_blk * (size_t)jb;
						if (sd_z_tile.size() < need_z) sd_z_tile.resize( need_z );
						if (sd_z_adj.size()  < need_z) sd_z_adj.resize( need_z );
						if (sd_u_tile.size() < need_u) sd_u_tile.resize( need_u );

						double * z64_base = (r64 > 0) ? (z64_ptr + z64_sp_off[ st.s ] + (size_t)st.j0 * (size_t)r64) : nullptr;
						float *  z32_base = (r32 > 0) ? (z32_ptr + z32_sp_off[ st.s ] + (size_t)st.j0 * (size_t)r32) : nullptr;

						double e_loc[ 64 ];
						for (int jj = 0; jj < jb; jj++) {
							e_loc[ jj ] = 0.0;
							double * zc = sd_z_tile.data() + (size_t)jj * (size_t)k;
							if (r64 > 0)
								std::memcpy( zc, z64_base + (size_t)jj * (size_t)r64, (size_t)r64 * sizeof(double) );
							if (r32 > 0) {
								const float * z32c = z32_base + (size_t)jj * (size_t)r32;
								for (int m = 0; m < r32; m++)
									zc[ r64 + m ] = (double)z32c[ m ];
							}
						}

						for (int m0 = 0; m0 < M; m0 += m_blk) {
							const int m_len = std::min( m_blk, M - m0 );

							for (int k0 = 0; k0 < k; k0 += k_blk) {
								const int k_len = std::min( k_blk, k - k0 );
								const double * c_sub = sm.C_T.data() + (size_t)k0 * (size_t)M + m0;
								const double * z_sub = sd_z_tile.data() + k0;
								fp_gemm_d(
									false, false, m_len, jb, k_len, 1.0,
									c_sub, M, z_sub, k, (k0 == 0) ? 0.0 : 1.0,
									sd_u_tile.data(), m_len
								);
							}

							for (int jj = 0; jj < jb; jj++) {
								const int bi = atoms_s[ jj ];
								double e_part = 0.0, c2_dummy = 0.0;
								eval_ndp_dual_weights_inplace(
									sm.sa.data() + m0, m_len, inv_norm[ bi ], kern.power,
									sd_u_tile.data() + (size_t)jj * (size_t)m_len,
									e_part, c2_dummy
								);
								e_loc[ jj ] += e_part;
							}

							for (int k0 = 0; k0 < k; k0 += k_blk) {
								const int k_len = std::min( k_blk, k - k0 );
								const double * c_sub = sm.C_T.data() + (size_t)k0 * (size_t)M + m0;
								double * zadj_sub    = sd_z_adj.data() + k0;
								fp_gemm_d(
									true, false, k_len, jb, m_len, 1.0,
									c_sub, M, sd_u_tile.data(), m_len, (m0 == 0) ? 0.0 : 1.0,
									zadj_sub, k
								);
							}
						}

						const double dp = (double)kern.power;
						for (int jj = 0; jj < jb; jj++) {
							const int bi     = atoms_s[ jj ];
							const double inr = inv_norm[ bi ];
							energy_at[ bi ]  = e_loc[ jj ];
							c2_at[ bi ]      = (dp * inr * inr) * e_loc[ jj ];

							const double * zc = sd_z_adj.data() + (size_t)jj * (size_t)k;
							if (r64 > 0)
								std::memcpy( z64_base + (size_t)jj * (size_t)r64, zc, (size_t)r64 * sizeof(double) );
							if (r32 > 0) {
								float * z32c = z32_base + (size_t)jj * (size_t)r32;
								for (int m = 0; m < r32; m++)
									z32c[ m ] = (float)zc[ r64 + m ];
							}
						}
					}
				}

				#ifdef CXF_FASTPOT_PROFILE
					FP_OMP_PRIMARY { t_p2b_end = fp_wtime(); }
				#endif

				// Pass 2c: Adjoint GEMM V_tile = Q * z_scaled + V_tile -> w_bond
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
							const int bi = atoms[ cc ];
							contract_b2_block_v_to_wbond(
								kern, bm,
								v_tile_d.data() + (size_t)cc * (size_t)n_cols,
								1.0,
								sbv_all + (size_t)bi * n_bond,
								w1_loc, w2_loc,
								wb_all + (size_t)bi * n_bond,
								atom_locks[ bi ]
							);
						}
					}

					#ifdef CXF_FASTPOT_PROFILE
						my_2cc += (fp_wtime() - tc1);
					#endif
				}

				#ifdef CXF_FASTPOT_PROFILE
					prof_2a_s[ tid ]  += my_2as;
					prof_2a_g[ tid ]  += my_2ag;
					prof_2a_l[ tid ]  += my_2al;
					prof_2c_g[ tid ]  += my_2cg;
					prof_2c_c[ tid ]  += my_2cc;
					prof_fl_2a[ tid ] += my_fl2a;
					prof_fl_2c[ tid ] += my_fl2c;
				#endif
			}

			#ifdef CXF_FASTPOT_PROFILE
				t_p2c_end = fp_wtime();
				tot_p2a_wall += (t_p2a_end - t_p2_setup);
				tot_p2b_wall += (t_p2b_end - t_p2a_end);
				tot_p2c_wall += (t_p2c_end - t_p2b_end);
			#endif
		}

		// ---------------------------------------------------------------------
		// PASS 2 (Regime I: BlockBeta) — Exact Two-Sided Block-Sparse beta_s * S_hat
		// ---------------------------------------------------------------------
		if (!beta_pair_tasks.empty()) {
			#ifdef CXF_FASTPOT_PROFILE
				tot_beta_pairs += (int)beta_pair_tasks.size();
			#endif
			std::sort( beta_pair_tasks.begin(), beta_pair_tasks.end(), []( const BetaPairTask & a, const BetaPairTask & b ) {
				return a.weight > b.weight;
			} );

			double * beta_s_d = (total_beta_d > 0) ? ws.beta_s_buf.ensure( total_beta_d ) : nullptr;
			double * beta_v_d = (total_beta_d > 0) ? ws.beta_v_buf.ensure( total_beta_d ) : nullptr;
			float *  beta_s_f = (total_beta_f > 0) ? ws.beta_sf_buf.ensure( total_beta_f ) : nullptr;
			float *  beta_v_f = (total_beta_f > 0) ? ws.beta_vf_buf.ensure( total_beta_f ) : nullptr;

			beta_blk_slots.clear();
			for (int s = 0; s < n_types; s++) {
				const B2SpeciesModel & sm = kern.b2_species[ s ];
				if (sm.regime != FastPotKernelRegime::BlockBeta) continue;
				for (int kbi = 0; kbi < sm.n_active_blocks; kbi++)
					if (!beta_blk_atoms[ s ][ kbi ].empty())
						beta_blk_slots.push_back( { s, kbi } );
			}

			const int n_bblk  = (int)beta_blk_slots.size();
			const int n_bpair = (int)beta_pair_tasks.size();
			PaddedSpinLock * bblk_locks = ws.ensure_bblk_locks( (size_t)n_types * (size_t)kern.n_blocks );

			FP_OMP( parallel num_threads(par_thr) if(par_thr > 1) )
			{
				#ifdef CXF_FASTPOT_PROFILE
					const int tid = (par_thr > 1) ? fp_thread_id() : 0;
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
				} // implicit barrier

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
						const int bi = ba[ j ];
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

						atom_locks[ bi ].lock();
						energy_at[ bi ] += dot_sv;
						atom_locks[ bi ].unlock();

						contract_b2_block_v_to_wbond(
							kern, bm, vcol_ptr, 2.0 * inv_norm[ bi ],
							sbv_all + (size_t)bi * n_bond,
							w1_loc, w2_loc,
							wb_all + (size_t)bi * n_bond,
							atom_locks[ bi ]
						);
					}
				}

				// 4. Finalize c2 for BlockBeta species
				FP_OMP( for schedule(static) )
				for (int bi = 0; bi < b_len; bi++) {
					if (inv_norm[ bi ] == 0.0) continue;
					const int s = species[ atom_beg + bi ];
					if (kern.b2_species[ s ].regime == FastPotKernelRegime::BlockBeta)
						c2_at[ bi ] = 2.0 * (inv_norm[ bi ] * inv_norm[ bi ]) * energy_at[ bi ];
				}

				#ifdef CXF_FASTPOT_PROFILE
					prof_beta_g[ tid ]  += my_bg;
					prof_fl_beta[ tid ] += my_bfl;
				#endif
			}

			#ifdef CXF_FASTPOT_PROFILE
				t_beta_end = fp_wtime();
				tot_beta_wall += (t_beta_end - t_p2c_end);
			#endif
		}

		// PASS 2 (Regime IV: LinearW, power == 1)
		if (has_linear_w) {
			#ifdef CXF_FASTPOT_PROFILE
				const double t_lin0 = fp_wtime();
				ran_linear_w = true;
			#endif
			run_b2_pass2_linear_w(
				kern, species, atom_beg, b_len, par_thr,
				sbv_all, n_bond, inv_norm, sbv_mask,
				energy_at, c2_at, wb_all
			);
			#ifdef CXF_FASTPOT_PROFILE
				tot_lin_wall += (fp_wtime() - t_lin0);
			#endif
		}

		// PASS 2 (Regime III: BlockSparseE, exact FP64 dual)
		if (!bse_tasks.empty()) {
			#ifdef CXF_FASTPOT_PROFILE
				tot_bse_tasks += (int)bse_tasks.size();
			#endif
			double * bse_dot_ptr = ws.bse_dot_buf.ensure( total_bse_dot );
			run_b2_pass2_block_sparse_e(
				kern, species, atom_beg, b_len, par_thr,
				sbv_all, n_bond, inv_norm,
				bse_blk_atoms, bse_dot_sp_off, atom_pos_in_sp, bse_tasks,
				bse_dot_ptr, total_bse_dot,
				energy_at, c2_at, wb_all, atom_locks
				#ifdef CXF_FASTPOT_PROFILE
					, tot_bse2a_wall, tot_bse2b_wall, tot_bse2c_wall, tot_bse_fl2a, tot_bse_fl2c
				#endif
			);
		}

		// ---------------------------------------------------------------------
		// PASS 3: Fold -c2*d into w_bond + On-the-Fly Spline/Y_lm Derivatives ->
		//         Thread-Local Forces & Optional Stress (schedule(static) matches P1)
		// ---------------------------------------------------------------------
		#ifdef CXF_FASTPOT_PROFILE
			const double t_p3_0 = fp_wtime();
		#endif

		if (!do_forces && !do_stress) {
			for (int bi = 0; bi < b_len; bi++) {
				if (inv_norm[ bi ] != 0.0)
					energy_kern += energy_at[ bi ];
			}
		} else {
			FP_OMP( parallel num_threads(par_thr) if(par_thr > 1) reduction(+:energy_kern,s_acc0,s_acc1,s_acc2,s_acc3,s_acc4,s_acc5) )
			{
				const int tid = (par_thr > 1) ? fp_thread_id() : 0;
				#ifdef CXF_FASTPOT_PROFILE
					const double tp3_s = fp_wtime();
				#endif

				double * my_f = do_forces ? (thr_f_all + (size_t)tid * f_len) : nullptr;

				double R_loc[ kMaxRadN ], dR_loc[ kMaxRadN ];
				double Y_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
				double Yx_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
				double Yy_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
				double Yz_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
				double rw_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

				FP_OMP( for schedule(static) )
				for (int bi = 0; bi < b_len; bi++) {
					if (inv_norm[ bi ] == 0.0)
						continue;

					energy_kern += energy_at[ bi ];

					const int g_i        = atom_beg + bi;
					const double * sbv_i = sbv_all + (size_t)bi * n_bond;
					double * wb_i        = wb_all  + (size_t)bi * n_bond;
					const uint64_t bmask = sbv_mask[ bi ];
					const double c2_i    = c2_at[ bi ];

					if (c2_i != 0.0)
						fold_atom_b2_norm_deriv( kern, sbv_i, bmask, -c2_i, wb_i );

					const int s_i   = species[ g_i ];
					const int beg   = neigh_off[ g_i ];
					const int end   = neigh_off[ g_i + 1 ];
					const size_t i3 = (size_t)g_i * 3;
					double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;

					for (int k = beg; k < end; k++) {
						const int j_atom  = neigh_idx[ k ];
						const int s_n     = (neigh_sp_arr != nullptr) ? neigh_sp_arr[ k ] : species[ j_atom ];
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

						if (do_forces) {
							fi0 += fv0;
							fi1 += fv1;
							fi2 += fv2;

							const size_t j3 = (size_t)j_atom * 3;
							my_f[ j3 + 0 ] -= fv0;
							my_f[ j3 + 1 ] -= fv1;
							my_f[ j3 + 2 ] -= fv2;
						}

						if (do_stress) {
							s_acc0 += fv0 * x;
							s_acc1 += fv0 * y;
							s_acc2 += fv0 * z;
							s_acc3 += fv1 * y;
							s_acc4 += fv1 * z;
							s_acc5 += fv2 * z;
						}
					}

					if (do_forces) {
						my_f[ i3 + 0 ] += fi0;
						my_f[ i3 + 1 ] += fi1;
						my_f[ i3 + 2 ] += fi2;
					}
				}

				#ifdef CXF_FASTPOT_PROFILE
					prof_p3[ tid ] += (fp_wtime() - tp3_s);
				#endif
			}
		}

		#ifdef CXF_FASTPOT_PROFILE
			tot_p3_wall += (fp_wtime() - t_p3_0);
		#endif

	} // end outer atom macro-batch loop

	// Single lock-free parallel force reduction after all batches
	#ifdef CXF_FASTPOT_PROFILE
		const double t_red0 = fp_wtime();
	#endif

	if (do_forces) {
		FP_OMP( parallel for num_threads(par_thr) if(par_thr > 1) schedule(static) )
		for (size_t p = 0; p < f_len; p++) {
			double sum = 0.0;
			for (int t = 0; t < par_thr; t++)
				sum += thr_f_all[ (size_t)t * f_len + p ];
			forces_acc[ p ] += sum;
		}
	}

	#ifdef CXF_FASTPOT_PROFILE
		tot_red_wall += (fp_wtime() - t_red0);
	#endif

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
		for (int t = 0; t < par_thr; t++) {
			if (prof_p1[ t ] < p1_min) p1_min = prof_p1[ t ];
			if (prof_p1[ t ] > p1_max) p1_max = prof_p1[ t ];
			if (prof_p3[ t ] < p3_min) p3_min = prof_p3[ t ];
			if (prof_p3[ t ] > p3_max) p3_max = prof_p3[ t ];
		}
		FP_PRINTF( inst,
			"FastPot[B2 k=%d, batches=%d]: total=%.2f ms | P1(sbv+norm)=%.2f [thr %.2f..%.2f]  P2_setup=%.2f  P3(deriv+F)=%.2f [thr %.2f..%.2f]  red=%.2f\n",
			kernel_idx, n_batches,
			(t_total1 - t_total0) * 1e3,
			tot_p1_wall * 1e3, p1_min * 1e3, p1_max * 1e3,
			tot_p2_setup_wall * 1e3,
			tot_p3_wall * 1e3, p3_min * 1e3, p3_max * 1e3,
			tot_red_wall * 1e3 );

		if (tot_spec_tasks > 0) {
			double s2as = 0.0, s2ag = 0.0, s2al = 0.0, s2cg = 0.0, s2cc = 0.0;
			double fl2a = 0.0, fl2c = 0.0;
			double min2a = 1e30, max2a = 0.0, min2c = 1e30, max2c = 0.0;
			for (int t = 0; t < par_thr; t++) {
				s2as += prof_2a_s[ t ]; s2ag += prof_2a_g[ t ]; s2al += prof_2a_l[ t ];
				s2cg += prof_2c_g[ t ]; s2cc += prof_2c_c[ t ];
				fl2a += prof_fl_2a[ t ]; fl2c += prof_fl_2c[ t ];
				const double t2a = prof_2a_s[ t ] + prof_2a_g[ t ] + prof_2a_l[ t ];
				const double t2c = prof_2c_g[ t ] + prof_2c_c[ t ];
				if (t2a < min2a) min2a = t2a;
				if (t2a > max2a) max2a = t2a;
				if (t2c < min2c) min2c = t2c;
				if (t2c > max2c) max2c = t2c;
			}
			const double avg2ag = s2ag / (double)par_thr;
			const double avg2cg = s2cg / (double)par_thr;
			const double tf2a   = (avg2ag > 0.0) ? (fl2a / avg2ag * 1e-12) : 0.0;
			const double tf2c   = (avg2cg > 0.0) ? (fl2c / avg2cg * 1e-12) : 0.0;
			FP_PRINTF( inst,
				"  %s(tasks=%d, thr=%d): 2a=%.2f [tile=%.2f gemm=%.2f(%.2f TF/s, %.1f GF) lock=%.2f | thr %.2f..%.2f]  2b=%.2f  2c=%.2f [gemm=%.2f(%.2f TF/s, %.1f GF) wb=%.2f | thr %.2f..%.2f] ms\n",
				(tot_sd_tasks > 0) ? "SubspaceDual" : "SpectralQ",
				tot_spec_tasks, par_thr,
				tot_p2a_wall * 1e3, (s2as / par_thr) * 1e3, avg2ag * 1e3, tf2a, fl2a * 1e-9, (s2al / par_thr) * 1e3, min2a * 1e3, max2a * 1e3,
				tot_p2b_wall * 1e3,
				tot_p2c_wall * 1e3, avg2cg * 1e3, tf2c, fl2c * 1e-9, (s2cc / par_thr) * 1e3, min2c * 1e3, max2c * 1e3 );
		}
		if (tot_beta_pairs > 0) {
			double sbg = 0.0, flb = 0.0, minb = 1e30, maxb = 0.0;
			for (int t = 0; t < par_thr; t++) {
				sbg += prof_beta_g[ t ]; flb += prof_fl_beta[ t ];
				if (prof_beta_g[ t ] < minb) minb = prof_beta_g[ t ];
				if (prof_beta_g[ t ] > maxb) maxb = prof_beta_g[ t ];
			}
			const double avgbg = sbg / (double)par_thr;
			const double tfb   = (avgbg > 0.0) ? (flb / avgbg * 1e-12) : 0.0;
			FP_PRINTF( inst,
				"  BlockBeta(pairs=%d, thr=%d): wall=%.2f ms | avg_gemm=%.2f ms (%.2f TF/s, %.1f GF) [thr %.2f..%.2f]\n",
				tot_beta_pairs, par_thr,
				tot_beta_wall * 1e3, avgbg * 1e3, tfb, flb * 1e-9, minb * 1e3, maxb * 1e3 );
		}
		if (ran_linear_w) {
			FP_PRINTF( inst, "  LinearW(thr=%d): wall=%.2f ms\n", par_thr, tot_lin_wall * 1e3 );
		}
		if (tot_bse_tasks > 0) {
			const double tf2a = (tot_bse2a_wall > 0.0) ? (tot_bse_fl2a / tot_bse2a_wall * 1e-12) : 0.0;
			const double tf2c = (tot_bse2c_wall > 0.0) ? (tot_bse_fl2c / tot_bse2c_wall * 1e-12) : 0.0;
			FP_PRINTF( inst,
				"  BlockSparseE(tasks=%d, thr=%d): 2a=%.2f (%.2f TF/s, %.1f GF)  2b=%.2f  2c=%.2f (%.2f TF/s, %.1f GF) ms\n",
				tot_bse_tasks, par_thr,
				tot_bse2a_wall * 1e3, tf2a, tot_bse_fl2a * 1e-9,
				tot_bse2b_wall * 1e3,
				tot_bse2c_wall * 1e3, tf2c, tot_bse_fl2c * 1e-9 );
		}
	#else
		(void)inst;
		(void)kernel_idx;
	#endif
}




// -----------------------------------------------------------------------------
// Fast Zero-Allocation Cell-Packed Neighbor List Builder + Optional MD Verlet Skin
//   - verlet_skin <= 0.0 : Snapshot mode (stateless full rebuild every call).
//   - verlet_skin >  0.0 : MD mode (exact d_(1) + d_(2) + NPT cell-strain check).
// -----------------------------------------------------------------------------
static double build_internal_neighbor_list(
		FP_INST_PARAM
		const double * cell_cols_3x3,
		const bool periodic,
		const int n_atoms,
		const int * species,
		const double * pos_xyz,
		const double rcut,
		const double verlet_skin,
		FastPotWorkspace & ws,
		FastPotNeighborView & view
	) {

	#ifdef CXF_FASTPOT_PROFILE
		const double t_nl0 = fp_wtime();
	#else
		(void)inst;
	#endif

	view = FastPotNeighborView();
	view.n_atoms       = n_atoms;
	view.n_force_atoms = n_atoms;
	view.species       = species;
	view.rel_stride    = 1;

	ws.nl_offsets.assign( (size_t)n_atoms + 1, 0 );
	if ((n_atoms <= 0) || (rcut <= 0.0)) {
		view.neigh_offsets = ws.nl_offsets.data();
		return 0.0;
	}

	const bool is_periodic = periodic && (cell_cols_3x3 != nullptr);
	const bool use_verlet  = (verlet_skin > 0.0);
	const double rcut2     = rcut * rcut;
	double volume          = 0.0;
	double C[ 9 ]          = { 0.0 };
	double Cinv[ 9 ]       = { 0.0 };
	double heights[ 3 ]    = { 0.0, 0.0, 0.0 };
	double min_height      = 0.0;

	if (is_periodic) {
		for (int i = 0; i < 9; i++)
			C[ i ] = cell_cols_3x3[ i ];

		const double cx0 = C[ 4 ] * C[ 8 ] - C[ 5 ] * C[ 7 ];
		const double cy0 = C[ 5 ] * C[ 6 ] - C[ 3 ] * C[ 8 ];
		const double cz0 = C[ 3 ] * C[ 7 ] - C[ 4 ] * C[ 6 ];
		const double det = C[ 0 ] * cx0 + C[ 1 ] * cy0 + C[ 2 ] * cz0;
		volume = std::fabs( det );

		const double inv_det = (volume > 1.0e-15) ? (1.0 / det) : 0.0;
		Cinv[ 0 ] = cx0 * inv_det;
		Cinv[ 1 ] = cy0 * inv_det;
		Cinv[ 2 ] = cz0 * inv_det;
		Cinv[ 3 ] = (C[ 7 ] * C[ 2 ] - C[ 8 ] * C[ 1 ]) * inv_det;
		Cinv[ 4 ] = (C[ 8 ] * C[ 0 ] - C[ 6 ] * C[ 2 ]) * inv_det;
		Cinv[ 5 ] = (C[ 6 ] * C[ 1 ] - C[ 7 ] * C[ 0 ]) * inv_det;
		Cinv[ 6 ] = (C[ 1 ] * C[ 5 ] - C[ 2 ] * C[ 4 ]) * inv_det;
		Cinv[ 7 ] = (C[ 2 ] * C[ 3 ] - C[ 0 ] * C[ 5 ]) * inv_det;
		Cinv[ 8 ] = (C[ 0 ] * C[ 4 ] - C[ 1 ] * C[ 3 ]) * inv_det;

		min_height = 1.0e30;
		for (int k = 0; k < 3; k++) {
			const double nrm = std::sqrt(
				Cinv[ 3 * k + 0 ] * Cinv[ 3 * k + 0 ] +
				Cinv[ 3 * k + 1 ] * Cinv[ 3 * k + 1 ] +
				Cinv[ 3 * k + 2 ] * Cinv[ 3 * k + 2 ]
			);
			heights[ k ] = (nrm > 1.0e-15) ? (1.0 / nrm) : 0.0;
			if (heights[ k ] < min_height)
				min_height = heights[ k ];
		}
	}

	ws.nl_atom_tid.resize( (size_t)n_atoms );
	ws.nl_atom_beg.resize( (size_t)n_atoms );
	ws.nl_atom_cnt.resize( (size_t)n_atoms );

	// -------------------------------------------------------------------------
	// 1. MD Verlet Mode: Exact Displacement + NPT Strain Check & Fast Refresh
	// -------------------------------------------------------------------------
	const bool box_allows_verlet = !is_periodic || (min_height > 2.0 * verlet_skin);
	if (use_verlet && box_allows_verlet && ws.vl_valid &&
		(ws.vl_n_atoms == n_atoms) && (ws.vl_periodic == is_periodic) &&
		(ws.vl_rcut == rcut) && (ws.vl_skin == verlet_skin) &&
		(std::memcmp( species, ws.vl_species_ref.data(), (size_t)n_atoms * sizeof(int) ) == 0)) {

		bool can_reuse = false;
		if (is_periodic) {
			double strain_frob = 0.0;
			if (std::memcmp( C, ws.vl_C0, 9 * sizeof(double) ) != 0) {
				double fsq = 0.0;
				for (int r = 0; r < 3; r++) {
					for (int c = 0; c < 3; c++) {
						const double m_rc =
							ws.vl_C0[ 0 + r ] * Cinv[ 0 + c ] +
							ws.vl_C0[ 3 + r ] * Cinv[ 3 + c ] +
							ws.vl_C0[ 6 + r ] * Cinv[ 6 + c ] - ((r == c) ? 1.0 : 0.0);
						fsq += m_rc * m_rc;
					}
				}
				strain_frob = std::sqrt( fsq );
			}

			const double strain_margin = strain_frob * rcut;
			if (strain_margin < verlet_skin) {
				ws.vl_hat_x.resize( (size_t)n_atoms );
				ws.vl_hat_y.resize( (size_t)n_atoms );
				ws.vl_hat_z.resize( (size_t)n_atoms );

				double max1_sq = 0.0;
				double max2_sq = 0.0;
				const double * f0x = ws.vl_ref_x.data();
				const double * f0y = ws.vl_ref_y.data();
				const double * f0z = ws.vl_ref_z.data();
				double * hx        = ws.vl_hat_x.data();
				double * hy        = ws.vl_hat_y.data();
				double * hz        = ws.vl_hat_z.data();
				const double * C0  = ws.vl_C0;

				#ifdef CXF_FASTPOT_USE_OMP
					const int wrap_thr = (n_atoms >= 2048) ? fp_max_threads() : 1;
				#endif

				FP_OMP( parallel num_threads(wrap_thr) if(wrap_thr > 1) )
				{
					double loc_max1_sq = 0.0;
					double loc_max2_sq = 0.0;

					FP_OMP( for schedule(static) )
					for (int i = 0; i < n_atoms; i++) {

						const double px = pos_xyz[ 3 * i + 0 ];
						const double py = pos_xyz[ 3 * i + 1 ];
						const double pz = pos_xyz[ 3 * i + 2 ];
						double fa = Cinv[ 0 ] * px + Cinv[ 1 ] * py + Cinv[ 2 ] * pz;
						double fb = Cinv[ 3 ] * px + Cinv[ 4 ] * py + Cinv[ 5 ] * pz;
						double fc = Cinv[ 6 ] * px + Cinv[ 7 ] * py + Cinv[ 8 ] * pz;
						fa -= std::floor( fa ); if ((fa < 0.0) || (fa >= 1.0)) fa = 0.0;
						fb -= std::floor( fb ); if ((fb < 0.0) || (fb >= 1.0)) fb = 0.0;
						fc -= std::floor( fc ); if ((fc < 0.0) || (fc >= 1.0)) fc = 0.0;

						double dfa = fa - f0x[ i ];
						double dfb = fb - f0y[ i ];
						double dfc = fc - f0z[ i ];
						const double ma = std::floor( dfa + 0.5 );
						const double mb = std::floor( dfb + 0.5 );
						const double mc = std::floor( dfc + 0.5 );
						dfa -= ma; dfb -= mb; dfc -= mc;

						const double dx0 = dfa * C0[ 0 ] + dfb * C0[ 3 ] + dfc * C0[ 6 ];
						const double dy0 = dfa * C0[ 1 ] + dfb * C0[ 4 ] + dfc * C0[ 7 ];
						const double dz0 = dfa * C0[ 2 ] + dfb * C0[ 5 ] + dfc * C0[ 8 ];
						const double d2  = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
						if (d2 > loc_max1_sq) {
							loc_max2_sq = loc_max1_sq;
							loc_max1_sq = d2;
						} else if (d2 > loc_max2_sq)
							loc_max2_sq = d2;

						const double hfa = fa - ma;
						const double hfb = fb - mb;
						const double hfc = fc - mc;
						hx[ i ] = hfa * C[ 0 ] + hfb * C[ 3 ] + hfc * C[ 6 ];
						hy[ i ] = hfa * C[ 1 ] + hfb * C[ 4 ] + hfc * C[ 7 ];
						hz[ i ] = hfa * C[ 2 ] + hfb * C[ 5 ] + hfc * C[ 8 ];
					}

					FP_OMP( critical )
					{
						if (loc_max1_sq > max1_sq) {
							max2_sq = (loc_max2_sq > max1_sq) ? loc_max2_sq : max1_sq;
							max1_sq = loc_max1_sq;
						} else if (loc_max1_sq > max2_sq) {
							max2_sq = loc_max1_sq;
						}
					}
				}

				if ((std::sqrt( max1_sq ) + std::sqrt( max2_sq ) + strain_margin) < verlet_skin)
					can_reuse = true;
			}
		} else {
			double max1_sq = 0.0;
			double max2_sq = 0.0;
			const double * r0x = ws.vl_ref_x.data();
			const double * r0y = ws.vl_ref_y.data();
			const double * r0z = ws.vl_ref_z.data();
			for (int i = 0; i < n_atoms; i++) {
				const double dx = pos_xyz[ 3 * i + 0 ] - r0x[ i ];
				const double dy = pos_xyz[ 3 * i + 1 ] - r0y[ i ];
				const double dz = pos_xyz[ 3 * i + 2 ] - r0z[ i ];
				const double d2 = dx * dx + dy * dy + dz * dz;
				if (d2 > max1_sq) { max2_sq = max1_sq; max1_sq = d2; }
				else if (d2 > max2_sq) { max2_sq = d2; }
			}
			if ((std::sqrt( max1_sq ) + std::sqrt( max2_sq )) < verlet_skin)
				can_reuse = true;
		}

		if (can_reuse) {

			//const int use_thr = std::min( fp_max_threads(), std::max( 1, (n_atoms + 127) / 128 ) );
			const int use_thr = (n_atoms >= 64) ? fp_max_threads() : 1;

			if ((int)ws.nl_pools.size() < use_thr)
				ws.nl_pools.resize( (size_t)use_thr );

			const int * vl_off     = ws.vl_offsets.data();
			const int * vl_idx     = ws.vl_indices.data();
			const int * vl_sp      = ws.vl_species.data();
			const int16_t * vl_sa  = ws.vl_sa.data();
			const int16_t * vl_sb  = ws.vl_sb.data();
			const int16_t * vl_sc  = ws.vl_sc.data();
			const double * hx      = ws.vl_hat_x.data();
			const double * hy      = ws.vl_hat_y.data();
			const double * hz      = ws.vl_hat_z.data();

			FP_OMP( parallel num_threads(use_thr) if(use_thr > 1) )
			{
				const int tid = (use_thr > 1) ? fp_thread_id() : 0;
				FastPotWorkspace::ThreadNlPool & pool = ws.nl_pools[ tid ];
				pool.clear();

				FP_OMP( for schedule(static) )
				for (int i = 0; i < n_atoms; i++) {
					const int beg = (int)pool.j.size();
					const int kb  = vl_off[ i ];
					const int ke  = vl_off[ i + 1 ];
					if (is_periodic) {
						const double xi = hx[ i ], yi = hy[ i ], zi = hz[ i ];
						for (int k = kb; k < ke; k++) {
							const int j = vl_idx[ k ];
							double rx = hx[ j ] - xi;
							double ry = hy[ j ] - yi;
							double rz = hz[ j ] - zi;
							const int16_t sa = vl_sa[ k ], sb = vl_sb[ k ], sc = vl_sc[ k ];
							if ((sa | sb | sc) != 0) {
								rx += (double)sa * C[ 0 ] + (double)sb * C[ 3 ] + (double)sc * C[ 6 ];
								ry += (double)sa * C[ 1 ] + (double)sb * C[ 4 ] + (double)sc * C[ 7 ];
								rz += (double)sa * C[ 2 ] + (double)sb * C[ 5 ] + (double)sc * C[ 8 ];
							}
							const double d2 = rx * rx + ry * ry + rz * rz;
							if (d2 <= rcut2) {
								pool.j.push_back( j );
								pool.sp.push_back( vl_sp[ k ] );
								pool.r.push_back( std::sqrt( d2 ) );
								pool.x.push_back( rx );
								pool.y.push_back( ry );
								pool.z.push_back( rz );
							}
						}
					} else {
						const double xi = pos_xyz[ 3 * i + 0 ];
						const double yi = pos_xyz[ 3 * i + 1 ];
						const double zi = pos_xyz[ 3 * i + 2 ];
						for (int k = kb; k < ke; k++) {
							const int j = vl_idx[ k ];
							const double rx = pos_xyz[ 3 * j + 0 ] - xi;
							const double ry = pos_xyz[ 3 * j + 1 ] - yi;
							const double rz = pos_xyz[ 3 * j + 2 ] - zi;
							const double d2 = rx * rx + ry * ry + rz * rz;
							if (d2 <= rcut2) {
								pool.j.push_back( j );
								pool.sp.push_back( vl_sp[ k ] );
								pool.r.push_back( std::sqrt( d2 ) );
								pool.x.push_back( rx );
								pool.y.push_back( ry );
								pool.z.push_back( rz );
							}
						}
					}
					ws.nl_atom_tid[ i ] = tid;
					ws.nl_atom_beg[ i ] = beg;
					ws.nl_atom_cnt[ i ] = (int)pool.j.size() - beg;
				}

				FP_OMP_PRIMARY
				{
					int total_n = 0;
					for (int i = 0; i < n_atoms; i++) {
						ws.nl_offsets[ i ] = total_n;
						total_n += ws.nl_atom_cnt[ i ];
					}
					ws.nl_offsets[ n_atoms ] = total_n;
					ws.nl_indices.resize( (size_t)total_n );
					ws.nl_species.resize( (size_t)total_n );
					ws.nl_r.resize( (size_t)total_n );
					ws.nl_x.resize( (size_t)total_n );
					ws.nl_y.resize( (size_t)total_n );
					ws.nl_z.resize( (size_t)total_n );
				}

				FP_OMP( for schedule(static) )
				for (int i = 0; i < n_atoms; i++) {
					const int cnt = ws.nl_atom_cnt[ i ];
					if (cnt <= 0) continue;
					const FastPotWorkspace::ThreadNlPool & p = ws.nl_pools[ ws.nl_atom_tid[ i ] ];
					const int src = ws.nl_atom_beg[ i ];
					const int dst = ws.nl_offsets[ i ];
					std::memcpy( ws.nl_indices.data() + dst, p.j.data()  + src, (size_t)cnt * sizeof(int) );
					std::memcpy( ws.nl_species.data() + dst, p.sp.data() + src, (size_t)cnt * sizeof(int) );
					std::memcpy( ws.nl_r.data()       + dst, p.r.data()  + src, (size_t)cnt * sizeof(double) );
					std::memcpy( ws.nl_x.data()       + dst, p.x.data()  + src, (size_t)cnt * sizeof(double) );
					std::memcpy( ws.nl_y.data()       + dst, p.y.data()  + src, (size_t)cnt * sizeof(double) );
					std::memcpy( ws.nl_z.data()       + dst, p.z.data()  + src, (size_t)cnt * sizeof(double) );
				}
			}

			ws.vl_reuse_count++;
			view.volume        = volume;
			view.neigh_offsets = ws.nl_offsets.data();
			view.neigh_indices = ws.nl_indices.data();
			view.neigh_species = ws.nl_species.data();
			view.rel_r         = ws.nl_r.data();
			view.rel_x         = ws.nl_x.data();
			view.rel_y         = ws.nl_y.data();
			view.rel_z         = ws.nl_z.data();

			#ifdef CXF_FASTPOT_PROFILE
				FP_PRINTF( inst, "FastPot[NList]: %.3f ms (mode=verlet-reuse | pairs=%d / vl=%d)\n",
					(fp_wtime() - t_nl0) * 1e3, ws.nl_offsets[ n_atoms ], ws.vl_offsets[ n_atoms ] );
			#endif
			return volume;
		}
	}

	// -------------------------------------------------------------------------
	// 2. Full Zero-Allocation Cell-Packed Neighbor List Build
	// -------------------------------------------------------------------------
	const bool save_verlet = use_verlet && box_allows_verlet;
	const double r_search  = save_verlet ? (rcut + verlet_skin) : rcut;
	const double r_search2 = r_search * r_search;

	ws.nl_wrap_x.resize( (size_t)n_atoms );
	ws.nl_wrap_y.resize( (size_t)n_atoms );
	ws.nl_wrap_z.resize( (size_t)n_atoms );
	double * wx = ws.nl_wrap_x.data();
	double * wy = ws.nl_wrap_y.data();
	double * wz = ws.nl_wrap_z.data();

	int sweep[ 3 ] = { 0, 0, 0 };
	int ncell[ 3 ] = { 1, 1, 1 };
	bool use_cells = false;

	if (is_periodic) {
		ws.nl_frac_x.resize( (size_t)n_atoms );
		ws.nl_frac_y.resize( (size_t)n_atoms );
		ws.nl_frac_z.resize( (size_t)n_atoms );
		double * fx = ws.nl_frac_x.data();
		double * fy = ws.nl_frac_y.data();
		double * fz = ws.nl_frac_z.data();

		for (int i = 0; i < n_atoms; i++) {
			const double px = pos_xyz[ 3 * i + 0 ];
			const double py = pos_xyz[ 3 * i + 1 ];
			const double pz = pos_xyz[ 3 * i + 2 ];
			double fa = Cinv[ 0 ] * px + Cinv[ 1 ] * py + Cinv[ 2 ] * pz;
			double fb = Cinv[ 3 ] * px + Cinv[ 4 ] * py + Cinv[ 5 ] * pz;
			double fc = Cinv[ 6 ] * px + Cinv[ 7 ] * py + Cinv[ 8 ] * pz;
			fa -= std::floor( fa ); if ((fa < 0.0) || (fa >= 1.0)) fa = 0.0;
			fb -= std::floor( fb ); if ((fb < 0.0) || (fb >= 1.0)) fb = 0.0;
			fc -= std::floor( fc ); if ((fc < 0.0) || (fc >= 1.0)) fc = 0.0;
			fx[ i ] = fa; fy[ i ] = fb; fz[ i ] = fc;
			wx[ i ] = fa * C[ 0 ] + fb * C[ 3 ] + fc * C[ 6 ];
			wy[ i ] = fa * C[ 1 ] + fb * C[ 4 ] + fc * C[ 7 ];
			wz[ i ] = fa * C[ 2 ] + fb * C[ 5 ] + fc * C[ 8 ];
		}

		use_cells = (volume > 1.0e-12) && (n_atoms > 64);
		for (int k = 0; k < 3; k++) {
			const double h = heights[ k ];
			sweep[ k ] = (h > 1.0e-12) ? std::max( 1, (int)std::ceil( r_search / h ) ) : 1;
			if (use_cells) {
				const int nc = (int)std::floor( h / std::max( r_search, 1.0e-12 ) );
				if (nc < 3)
					use_cells = false;
				else
					ncell[ k ] = std::min( nc, 64 );
			}
		}
	} else {
		for (int i = 0; i < n_atoms; i++) {
			wx[ i ] = pos_xyz[ 3 * i + 0 ];
			wy[ i ] = pos_xyz[ 3 * i + 1 ];
			wz[ i ] = pos_xyz[ 3 * i + 2 ];
		}
		if (n_atoms > 64) {
			double minP[ 3 ] = { wx[ 0 ], wy[ 0 ], wz[ 0 ] };
			double maxP[ 3 ] = { wx[ 0 ], wy[ 0 ], wz[ 0 ] };
			for (int i = 1; i < n_atoms; i++) {
				if (wx[ i ] < minP[ 0 ]) minP[ 0 ] = wx[ i ];
				if (wx[ i ] > maxP[ 0 ]) maxP[ 0 ] = wx[ i ];
				if (wy[ i ] < minP[ 1 ]) minP[ 1 ] = wy[ i ];
				if (wy[ i ] > maxP[ 1 ]) maxP[ 1 ] = wy[ i ];
				if (wz[ i ] < minP[ 2 ]) minP[ 2 ] = wz[ i ];
				if (wz[ i ] > maxP[ 2 ]) maxP[ 2 ] = wz[ i ];
			}
			double binSz = std::max( r_search, 1.0e-6 );
			while (true) {
				const double nx = std::floor( (maxP[ 0 ] - minP[ 0 ]) / binSz ) + 1.0;
				const double ny = std::floor( (maxP[ 1 ] - minP[ 1 ]) / binSz ) + 1.0;
				const double nz = std::floor( (maxP[ 2 ] - minP[ 2 ]) / binSz ) + 1.0;
				if ((nx * ny * nz) <= 262144.0) {
					ncell[ 0 ] = std::max( 1, (int)nx );
					ncell[ 1 ] = std::max( 1, (int)ny );
					ncell[ 2 ] = std::max( 1, (int)nz );
					break;
				}
				binSz *= 1.25;
			}
			if ((ncell[ 0 ] * ncell[ 1 ] * ncell[ 2 ]) >= 8) {
				use_cells = true;
				const double invB = 1.0 / binSz;
				ws.nl_atom_ix.resize( (size_t)n_atoms );
				ws.nl_atom_iy.resize( (size_t)n_atoms );
				ws.nl_atom_iz.resize( (size_t)n_atoms );
				for (int i = 0; i < n_atoms; i++) {
					int ix = (int)((wx[ i ] - minP[ 0 ]) * invB);
					int iy = (int)((wy[ i ] - minP[ 1 ]) * invB);
					int iz = (int)((wz[ i ] - minP[ 2 ]) * invB);
					if (ix < 0) ix = 0; else if (ix >= ncell[ 0 ]) ix = ncell[ 0 ] - 1;
					if (iy < 0) iy = 0; else if (iy >= ncell[ 1 ]) iy = ncell[ 1 ] - 1;
					if (iz < 0) iz = 0; else if (iz >= ncell[ 2 ]) iz = ncell[ 2 ] - 1;
					ws.nl_atom_ix[ i ] = ix;
					ws.nl_atom_iy[ i ] = iy;
					ws.nl_atom_iz[ i ] = iz;
				}
			}
		}
	}

	// Counting-sort atoms into contiguous SoA cell arrays (zero pointer chasing)
	if (use_cells) {
		const int nx = ncell[ 0 ], ny = ncell[ 1 ], nz = ncell[ 2 ];
		const int n_cells = nx * ny * nz;
		ws.nl_cell_off.assign( (size_t)n_cells + 1, 0 );

		if (is_periodic) {
			ws.nl_atom_ix.resize( (size_t)n_atoms );
			ws.nl_atom_iy.resize( (size_t)n_atoms );
			ws.nl_atom_iz.resize( (size_t)n_atoms );
			const double * fx = ws.nl_frac_x.data();
			const double * fy = ws.nl_frac_y.data();
			const double * fz = ws.nl_frac_z.data();
			for (int i = 0; i < n_atoms; i++) {
				int ix = (int)(fx[ i ] * (double)nx); if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
				int iy = (int)(fy[ i ] * (double)ny); if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
				int iz = (int)(fz[ i ] * (double)nz); if (iz < 0) iz = 0; else if (iz >= nz) iz = nz - 1;
				ws.nl_atom_ix[ i ] = ix;
				ws.nl_atom_iy[ i ] = iy;
				ws.nl_atom_iz[ i ] = iz;
				ws.nl_cell_off[ (size_t)((ix * ny + iy) * nz + iz) + 1 ]++;
			}
		} else {
			for (int i = 0; i < n_atoms; i++)
				ws.nl_cell_off[ (size_t)((ws.nl_atom_ix[ i ] * ny + ws.nl_atom_iy[ i ]) * nz + ws.nl_atom_iz[ i ]) + 1 ]++;
		}

		for (int c = 0; c < n_cells; c++)
			ws.nl_cell_off[ c + 1 ] += ws.nl_cell_off[ c ];

		ws.nl_cell_cur.assign( ws.nl_cell_off.begin(), ws.nl_cell_off.begin() + n_cells );
		ws.nl_sort_x.resize( (size_t)n_atoms );
		ws.nl_sort_y.resize( (size_t)n_atoms );
		ws.nl_sort_z.resize( (size_t)n_atoms );
		ws.nl_sort_id.resize( (size_t)n_atoms );
		ws.nl_sort_sp.resize( (size_t)n_atoms );

		for (int i = 0; i < n_atoms; i++) {
			const int cid = (ws.nl_atom_ix[ i ] * ny + ws.nl_atom_iy[ i ]) * nz + ws.nl_atom_iz[ i ];
			const int dst = ws.nl_cell_cur[ cid ]++;
			ws.nl_sort_x[ dst ]  = wx[ i ];
			ws.nl_sort_y[ dst ]  = wy[ i ];
			ws.nl_sort_z[ dst ]  = wz[ i ];
			ws.nl_sort_id[ dst ] = i;
			ws.nl_sort_sp[ dst ] = species[ i ];
		}
	}

	if (save_verlet) {
		ws.nl_atom_vl_cnt.resize( (size_t)n_atoms );
		ws.vl_offsets.assign( (size_t)n_atoms + 1, 0 );
	}

	//const int use_thr = std::min( fp_max_threads(), std::max( 1, (n_atoms + 63) / 64 ) );
	const int use_thr = (n_atoms >= 64) ? fp_max_threads() : 1;

	if ((int)ws.nl_pools.size() < use_thr)
		ws.nl_pools.resize( (size_t)use_thr );

	const int nx = ncell[ 0 ], ny = ncell[ 1 ], nz = ncell[ 2 ];
	const int * cell_off = ws.nl_cell_off.data();
	const double * sx_p  = ws.nl_sort_x.data();
	const double * sy_p  = ws.nl_sort_y.data();
	const double * sz_p  = ws.nl_sort_z.data();
	const int * sid_p    = ws.nl_sort_id.data();
	const int * ssp_p    = ws.nl_sort_sp.data();

	#if defined(_OPENMP) && !defined(CXF_FASTPOT_NO_OMP)
		const int nl_chunk = std::max( 4, n_atoms / (use_thr * 8) );
	#endif

	FP_OMP( parallel num_threads(use_thr) if(use_thr > 1) )
	{
		const int tid = (use_thr > 1) ? fp_thread_id() : 0;
		FastPotWorkspace::ThreadNlPool & pool = ws.nl_pools[ tid ];
		pool.clear();

		//FP_OMP( for schedule(dynamic, 16) )
		FP_OMP( for schedule(dynamic, nl_chunk) )
		for (int i = 0; i < n_atoms; i++) {
			const int beg  = (int)pool.j.size();
			int active_cnt = 0;
			const double xi = wx[ i ], yi = wy[ i ], zi = wz[ i ];

			if (use_cells) {
				const int ix0 = ws.nl_atom_ix[ i ];
				const int iy0 = ws.nl_atom_iy[ i ];
				const int iz0 = ws.nl_atom_iz[ i ];

				for (int dx = -1; dx <= 1; dx++) {
					int ix = ix0 + dx;
					int16_t sa = 0;
					if (is_periodic) {
						if (ix < 0)        { ix += nx; sa = -1; }
						else if (ix >= nx) { ix -= nx; sa =  1; }
					} else if ((ix < 0) || (ix >= nx)) {
						continue;
					}
					for (int dy = -1; dy <= 1; dy++) {
						int iy = iy0 + dy;
						int16_t sb = 0;
						if (is_periodic) {
							if (iy < 0)        { iy += ny; sb = -1; }
							else if (iy >= ny) { iy -= ny; sb =  1; }
						} else if ((iy < 0) || (iy >= ny)) {
							continue;
						}
						for (int dz = -1; dz <= 1; dz++) {
							int iz = iz0 + dz;
							int16_t sc = 0;
							if (is_periodic) {
								if (iz < 0)        { iz += nz; sc = -1; }
								else if (iz >= nz) { iz -= nz; sc =  1; }
							} else if ((iz < 0) || (iz >= nz)) {
								continue;
							}

							const int cid = (ix * ny + iy) * nz + iz;
							const int cb  = cell_off[ cid ];
							const int ce  = cell_off[ cid + 1 ];
							if (cb == ce) continue;

							const bool zero_sh = ((sa | sb | sc) == 0);
							const double xbase = xi - (zero_sh ? 0.0 : ((double)sa * C[ 0 ] + (double)sb * C[ 3 ] + (double)sc * C[ 6 ]));
							const double ybase = yi - (zero_sh ? 0.0 : ((double)sa * C[ 1 ] + (double)sb * C[ 4 ] + (double)sc * C[ 7 ]));
							const double zbase = zi - (zero_sh ? 0.0 : ((double)sa * C[ 2 ] + (double)sb * C[ 5 ] + (double)sc * C[ 8 ]));

							for (int p = cb; p < ce; p++) {
								const double rx = sx_p[ p ] - xbase;
								const double ry = sy_p[ p ] - ybase;
								const double rz = sz_p[ p ] - zbase;
								const double d2 = rx * rx + ry * ry + rz * rz;
								if (d2 > r_search2) continue;
								const int j = sid_p[ p ];
								if (zero_sh && (j == i)) continue;

								const bool is_act = (d2 <= rcut2);
								pool.j.push_back( j );
								pool.sp.push_back( ssp_p[ p ] );
								pool.r.push_back( is_act ? std::sqrt( d2 ) : -1.0 );
								pool.x.push_back( rx );
								pool.y.push_back( ry );
								pool.z.push_back( rz );
								if (save_verlet && is_periodic) {
									pool.sa.push_back( sa );
									pool.sb.push_back( sb );
									pool.sc.push_back( sc );
								}
								if (is_act) active_cnt++;
							}
						}
					}
				}
			} else {
				const int sx_m = is_periodic ? sweep[ 0 ] : 0;
				const int sy_m = is_periodic ? sweep[ 1 ] : 0;
				const int sz_m = is_periodic ? sweep[ 2 ] : 0;

				for (int sa = -sx_m; sa <= sx_m; sa++) {
					for (int sb = -sy_m; sb <= sy_m; sb++) {
						for (int sc = -sz_m; sc <= sz_m; sc++) {
							const bool zero_sh = ((sa == 0) && (sb == 0) && (sc == 0));
							const double xbase = xi - (zero_sh ? 0.0 : ((double)sa * C[ 0 ] + (double)sb * C[ 3 ] + (double)sc * C[ 6 ]));
							const double ybase = yi - (zero_sh ? 0.0 : ((double)sa * C[ 1 ] + (double)sb * C[ 4 ] + (double)sc * C[ 7 ]));
							const double zbase = zi - (zero_sh ? 0.0 : ((double)sa * C[ 2 ] + (double)sb * C[ 5 ] + (double)sc * C[ 8 ]));

							for (int j = 0; j < n_atoms; j++) {
								const double rx = wx[ j ] - xbase;
								const double ry = wy[ j ] - ybase;
								const double rz = wz[ j ] - zbase;
								const double d2 = rx * rx + ry * ry + rz * rz;
								if (d2 > r_search2) continue;
								if (zero_sh && (j == i)) continue;

								const bool is_act = (d2 <= rcut2);
								pool.j.push_back( j );
								pool.sp.push_back( species[ j ] );
								pool.r.push_back( is_act ? std::sqrt( d2 ) : -1.0 );
								pool.x.push_back( rx );
								pool.y.push_back( ry );
								pool.z.push_back( rz );
								if (save_verlet && is_periodic) {
									pool.sa.push_back( (int16_t)sa );
									pool.sb.push_back( (int16_t)sb );
									pool.sc.push_back( (int16_t)sc );
								}
								if (is_act) active_cnt++;
							}
						}
					}
				}
			}

			ws.nl_atom_tid[ i ] = tid;
			ws.nl_atom_beg[ i ] = beg;
			ws.nl_atom_cnt[ i ] = active_cnt;
			if (save_verlet)
				ws.nl_atom_vl_cnt[ i ] = (int)pool.j.size() - beg;
		}

		FP_OMP_PRIMARY
		{
			int total_n = 0;
			for (int i = 0; i < n_atoms; i++) {
				ws.nl_offsets[ i ] = total_n;
				total_n += ws.nl_atom_cnt[ i ];
			}
			ws.nl_offsets[ n_atoms ] = total_n;
			ws.nl_indices.resize( (size_t)total_n );
			ws.nl_species.resize( (size_t)total_n );
			ws.nl_r.resize( (size_t)total_n );
			ws.nl_x.resize( (size_t)total_n );
			ws.nl_y.resize( (size_t)total_n );
			ws.nl_z.resize( (size_t)total_n );

			if (save_verlet) {
				int total_vl = 0;
				for (int i = 0; i < n_atoms; i++) {
					ws.vl_offsets[ i ] = total_vl;
					total_vl += ws.nl_atom_vl_cnt[ i ];
				}
				ws.vl_offsets[ n_atoms ] = total_vl;
				ws.vl_indices.resize( (size_t)total_vl );
				ws.vl_species.resize( (size_t)total_vl );
				if (is_periodic) {
					ws.vl_sa.resize( (size_t)total_vl );
					ws.vl_sb.resize( (size_t)total_vl );
					ws.vl_sc.resize( (size_t)total_vl );
				} else {
					ws.vl_sa.clear(); ws.vl_sb.clear(); ws.vl_sc.clear();
				}
			}
		}

		FP_OMP( for schedule(static) )
		for (int i = 0; i < n_atoms; i++) {
			const FastPotWorkspace::ThreadNlPool & p = ws.nl_pools[ ws.nl_atom_tid[ i ] ];
			const int src = ws.nl_atom_beg[ i ];

			if (!save_verlet) {
				const int cnt = ws.nl_atom_cnt[ i ];
				if (cnt <= 0) continue;
				const int dst = ws.nl_offsets[ i ];
				std::memcpy( ws.nl_indices.data() + dst, p.j.data()  + src, (size_t)cnt * sizeof(int) );
				std::memcpy( ws.nl_species.data() + dst, p.sp.data() + src, (size_t)cnt * sizeof(int) );
				std::memcpy( ws.nl_r.data()       + dst, p.r.data()  + src, (size_t)cnt * sizeof(double) );
				std::memcpy( ws.nl_x.data()       + dst, p.x.data()  + src, (size_t)cnt * sizeof(double) );
				std::memcpy( ws.nl_y.data()       + dst, p.y.data()  + src, (size_t)cnt * sizeof(double) );
				std::memcpy( ws.nl_z.data()       + dst, p.z.data()  + src, (size_t)cnt * sizeof(double) );
			} else {
				const int vcnt = ws.nl_atom_vl_cnt[ i ];
				if (vcnt <= 0) continue;
				const int vdst = ws.vl_offsets[ i ];
				std::memcpy( ws.vl_indices.data() + vdst, p.j.data()  + src, (size_t)vcnt * sizeof(int) );
				std::memcpy( ws.vl_species.data() + vdst, p.sp.data() + src, (size_t)vcnt * sizeof(int) );
				if (is_periodic) {
					std::memcpy( ws.vl_sa.data() + vdst, p.sa.data() + src, (size_t)vcnt * sizeof(int16_t) );
					std::memcpy( ws.vl_sb.data() + vdst, p.sb.data() + src, (size_t)vcnt * sizeof(int16_t) );
					std::memcpy( ws.vl_sc.data() + vdst, p.sc.data() + src, (size_t)vcnt * sizeof(int16_t) );
				}
				int ndst = ws.nl_offsets[ i ];
				for (int k = 0; k < vcnt; k++) {
					const double rv = p.r[ src + k ];
					if (rv >= 0.0) {
						ws.nl_indices[ ndst ] = p.j[ src + k ];
						ws.nl_species[ ndst ] = p.sp[ src + k ];
						ws.nl_r[ ndst ]       = rv;
						ws.nl_x[ ndst ]       = p.x[ src + k ];
						ws.nl_y[ ndst ]       = p.y[ src + k ];
						ws.nl_z[ ndst ]       = p.z[ src + k ];
						ndst++;
					}
				}
			}
		}
	}

	if (save_verlet) {
		ws.vl_valid    = true;
		ws.vl_periodic = is_periodic;
		ws.vl_n_atoms  = n_atoms;
		ws.vl_rcut     = rcut;
		ws.vl_skin     = verlet_skin;
		ws.vl_species_ref.assign( species, species + n_atoms );
		if (is_periodic) {
			std::memcpy( ws.vl_C0, C, 9 * sizeof(double) );
			ws.vl_ref_x.assign( ws.nl_frac_x.begin(), ws.nl_frac_x.begin() + n_atoms );
			ws.vl_ref_y.assign( ws.nl_frac_y.begin(), ws.nl_frac_y.begin() + n_atoms );
			ws.vl_ref_z.assign( ws.nl_frac_z.begin(), ws.nl_frac_z.begin() + n_atoms );
		} else {
			ws.vl_ref_x.assign( wx, wx + n_atoms );
			ws.vl_ref_y.assign( wy, wy + n_atoms );
			ws.vl_ref_z.assign( wz, wz + n_atoms );
		}
		ws.vl_rebuild_count++;
	} else {
		ws.vl_valid = false;
	}

	view.volume        = volume;
	view.neigh_offsets = ws.nl_offsets.data();
	view.neigh_indices = ws.nl_indices.data();
	view.neigh_species = ws.nl_species.data();
	view.rel_r         = ws.nl_r.data();
	view.rel_x         = ws.nl_x.data();
	view.rel_y         = ws.nl_y.data();
	view.rel_z         = ws.nl_z.data();

	#ifdef CXF_FASTPOT_PROFILE
		FP_PRINTF( inst, "FastPot[NList]: %.3f ms (mode=%s | cells=%d | pairs=%d%s)\n",
			(fp_wtime() - t_nl0) * 1e3,
			save_verlet ? "verlet-rebuild" : "snapshot",
			use_cells ? (nx * ny * nz) : 0,
			ws.nl_offsets[ n_atoms ],
			save_verlet ? (" / vl=" + std::to_string( ws.vl_offsets[ n_atoms ] )).c_str() : "" );
	#endif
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
	return m_impl && (m_impl->loaded || m_impl->zbl.enabled);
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
	size_t tot = m_impl->zbl.ram_bytes();
	for (size_t k = 0; k < m_impl->kernels.size(); k++)
		tot += m_impl->kernels[ k ].ram_bytes();
	return tot;
}


size_t CXF_FastPotential::estimated_file_bytes() const {
	if (!m_impl) return 0;
	size_t tot = 128 + m_impl->zbl.est_file_bytes();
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


void CXF_FastPotential::set_zbl(
		const std::vector<int> & species_Z,
		const double *           cutoff_matrix,
		const int                n_species,
		const double             max_pair_energy,
		const int                poly_order
	) {

	if (!m_impl)
		return;
	if (m_impl->loaded && (m_impl->nos > 0) && (n_species != m_impl->nos)) {
		FP_ERR( m_IN, "\nCXF_FastPotential::set_zbl(): Error: n_species (%d) != loaded ML model n_species (%d).\n\n",
			n_species, m_impl->nos );
		FP_ABORT();
	}

	m_impl->zbl.build( FP_INST_MEMBER_ARG species_Z, cutoff_matrix, n_species, max_pair_energy, poly_order );
	m_impl->species_Z = species_Z;
	if (m_impl->nos == 0)
		m_impl->nos = n_species;
	m_impl->last_zbl_stats = FastPotZBLStats();
	m_impl->update_max_cutoff();
}


void CXF_FastPotential::clear_zbl() {
	if (!m_impl)
		return;
	m_impl->zbl.clear();
	m_impl->last_zbl_stats = FastPotZBLStats();
	if (!m_impl->loaded)
		m_impl->nos = 0;
	m_impl->update_max_cutoff();
}


bool CXF_FastPotential::has_zbl() const {
	return m_impl && m_impl->zbl.enabled;
}


double CXF_FastPotential::zbl_max_cutoff() const {
	return (m_impl && m_impl->zbl.enabled) ? m_impl->zbl.max_rcut : 0.0;
}


const FastPotZBLStats & CXF_FastPotential::last_zbl_stats() const {
	static const FastPotZBLStats kEmptyZblStats;
	return m_impl ? m_impl->last_zbl_stats : kEmptyZblStats;
}


void CXF_FastPotential::set_verlet_skin( const double skin ) {
	if (!m_impl)
		return;
	m_impl->verlet_skin = (skin > 0.0) ? skin : 0.0;
	m_impl->ws.reset_verlet_cache();
	m_impl->ws.vl_rebuild_count = 0;
	m_impl->ws.vl_reuse_count   = 0;
}


double CXF_FastPotential::verlet_skin() const {
	return m_impl ? m_impl->verlet_skin : 0.0;
}


void CXF_FastPotential::reset_verlet_cache() {
	if (m_impl)
		m_impl->ws.reset_verlet_cache();
}


size_t CXF_FastPotential::verlet_rebuild_count() const {
	return m_impl ? m_impl->ws.vl_rebuild_count : 0;
}


size_t CXF_FastPotential::verlet_reuse_count() const {
	return m_impl ? m_impl->ws.vl_reuse_count : 0;
}


std::string CXF_FastPotential::summary_string() const {
	if (!is_loaded())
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
			oss << "    sp=" << s << ": " << fp_regime_name( sm.regime )
				<< " rank=" << sm.kept_rank << "/" << sm.orig_rank
				<< " (r64=" << sm.r64 << ", r32=" << sm.r32 << ")";
			if (sm.n_sparse > 0)
				oss << " M=" << sm.n_sparse;
			oss << " blks=" << sm.n_active_blocks << "/" << sm.n_total_blocks
				<< " RAM=" << ((double)sm.ram_bytes() / (1024.0 * 1024.0)) << " MB\n";
		}
	}

	if (m_impl->zbl.enabled) {
		oss << "  ZBL: enabled (active_pairs=" << m_impl->zbl.n_active_pairs
			<< ", max_rcut=" << m_impl->zbl.max_rcut
			<< ", poly_order=" << m_impl->zbl.poly_order
			<< ", max_pair_E=" << m_impl->zbl.max_pair_energy << ")\n";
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

	if (!is_loaded() || (nlist.n_atoms <= 0)) {
		if (m_impl)
			m_impl->last_zbl_stats = FastPotZBLStats();
		return;
	}

	validate_neighbor_view( FP_INST_MEMBER_ARG "CXF_FastPotential::predict_from_neighbors()", m_impl->nos, nlist );

	double virial[ 6 ] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
	double * vir_ptr   = (out_stress != nullptr) ? virial : nullptr;

	if (m_impl->loaded) {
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
	}

	if (m_impl->zbl.enabled) {
		#ifdef CXF_FASTPOT_PROFILE
			const double t_z0 = fp_wtime();
		#endif
		evaluate_zbl_from_neighbors(
			m_impl->zbl, nlist, m_impl->ws.thr_forces_buf,
			out_energy, out_forces, vir_ptr, m_impl->last_zbl_stats
		);
		#ifdef CXF_FASTPOT_PROFILE
			FP_PRINTF( m_IN, "FastPot[ZBL]: %.3f ms (path=nlist | E=%.4f | max_pair=%.4f | capped=%d)\n",
				(fp_wtime() - t_z0) * 1e3,
				m_impl->last_zbl_stats.total_energy,
				m_impl->last_zbl_stats.max_pair_energy,
				m_impl->last_zbl_stats.num_capped_pairs );
		#endif
	} else {
		m_impl->last_zbl_stats = FastPotZBLStats();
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

	if (!is_loaded() || (n_atoms <= 0)) {
		out_energy = 0.0;
		if ((out_forces != nullptr) && (n_atoms > 0))
			std::memset( out_forces, 0, (size_t)n_atoms * 3 * sizeof(double) );
		if (out_stress != nullptr)
			std::memset( out_stress, 0, 6 * sizeof(double) );
		if (m_impl)
			m_impl->last_zbl_stats = FastPotZBLStats();
		return;
	}

	validate_positions_input(
		FP_INST_MEMBER_ARG "CXF_FastPotential::predict_from_positions()",
		m_impl->nos, periodic, cell_cols_3x3, n_atoms, species, positions_xyz
	);

	// Fast ZBL-only path (skips full neighbor-list construction when no ML kernels are loaded)
	if (!m_impl->loaded && m_impl->zbl.enabled) {
		out_energy = 0.0;
		if (out_forces != nullptr)
			std::memset( out_forces, 0, (size_t)n_atoms * 3 * sizeof(double) );
		if (out_stress != nullptr)
			std::memset( out_stress, 0, 6 * sizeof(double) );

		double virial[ 6 ] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
		double * vir_ptr   = (out_stress != nullptr) ? virial : nullptr;

		evaluate_zbl_from_positions(
			m_impl->zbl, cell_cols_3x3, nullptr, periodic,
			n_atoms, species, positions_xyz,
			m_impl->ws.thr_forces_buf, m_impl->ws.zbl_wrap_buf, m_impl->ws.zbl_frac_buf,
			m_impl->ws.zbl_head_buf, m_impl->ws.zbl_next_buf,
			out_energy, out_forces, vir_ptr, m_impl->last_zbl_stats
		);

		if ((out_stress != nullptr) && periodic && (cell_cols_3x3 != nullptr)) {
			const double * C = cell_cols_3x3;
			const double vol = std::fabs(
				C[ 0 ] * (C[ 4 ] * C[ 8 ] - C[ 5 ] * C[ 7 ]) +
				C[ 1 ] * (C[ 5 ] * C[ 6 ] - C[ 3 ] * C[ 8 ]) +
				C[ 2 ] * (C[ 3 ] * C[ 7 ] - C[ 4 ] * C[ 6 ])
			);
			if (vol > 1.0e-15) {
				const double neg_inv_vol = -1.0 / vol;
				for (int c = 0; c < 6; c++)
					out_stress[ c ] = virial[ c ] * neg_inv_vol;
			}
		}
		return;
	}

	FastPotNeighborView view;
	build_internal_neighbor_list(
		FP_INST_MEMBER_ARG
		cell_cols_3x3, periodic, n_atoms, species, positions_xyz,
		m_impl->max_cutoff_val, m_impl->verlet_skin, m_impl->ws, view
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

void CXF_FastPotential::set_zbl(
		const std::vector<int> & species_Z,
		const CPKLAMatrixD &     bondlenmatrix,
		const double             max_pair_energy,
		const int                poly_order
	) {

	const int n_sp = (int)species_Z.size();
	if ((n_sp <= 0) || (bondlenmatrix.GetRows() != n_sp) || (bondlenmatrix.GetCols() != n_sp)) {
		FP_ERR( m_IN, "\nCXF_FastPotential::set_zbl(): Error: bondlenmatrix (%d x %d) does not match species_Z size (%d).\n\n",
			bondlenmatrix.GetRows(), bondlenmatrix.GetCols(), n_sp );
		FP_ABORT();
	}

	std::vector<double> rcut_flat( (size_t)n_sp * (size_t)n_sp, 0.0 );
	for (int r = 0; r < n_sp; r++) {
		for (int c = 0; c < n_sp; c++)
			rcut_flat[ (size_t)r * (size_t)n_sp + (size_t)c ] = bondlenmatrix( r, c );
	}
	set_zbl( species_Z, rcut_flat.data(), n_sp, max_pair_energy, poly_order );
}


FastPotBuildReport CXF_FastPotential::build_from_sparse_gp(
		const CXF_SparseGP & gp,
		const FastPotBuildOptions & opts,
		const CXF_Structure * calib_struc
	) {

	const double t_build0 = fp_wtime();
	FastPotBuildReport report;

	if (!m_impl)
		m_impl = std::make_unique<Impl>( m_IN );
	m_impl->clear_ml();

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
	bool any_tunable = false;
	bool any_p3plus  = false;
	for (int k = 0; k < n_kernels; k++) {
		if ((gp.m_kernels[ k ] == nullptr) ||
			!fp_str_ieq( gp.m_kernels[ k ]->m_kernel_name.c_str(), "NormalizedDotProduct" )) {
			report.message = "CXF_FastPotential currently supports only NormalizedDotProduct kernels.";
			return report;
		}
		const CXF_NormalizedDotProduct * ndp = (const CXF_NormalizedDotProduct *)gp.m_kernels[ k ];
		if (ndp->m_power < 1) {
			report.message = "NormalizedDotProduct kernel requires power >= 1.";
			return report;
		}
		if (ndp->m_power >= 2) any_tunable = true;
		if (ndp->m_power >= 3) any_p3plus  = true;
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
	const bool do_calib    = (calib_struc != nullptr) && (calib_struc->m_noa > 0);
	const bool rough_calib = do_calib && (opts.force_tol > 0.0) && any_tunable &&
		(opts.force_regime != FastPotKernelRegime::BlockSparseE);
	std::vector<std::vector<B2SpeciesSpectrum>> saved_specs;
	if (rough_calib)
		saved_specs.resize( (size_t)n_kernels );

	FastPotBuildOptions pack_opts = opts;
	if (rough_calib)
		pack_opts.verbose = false;

	double kappa = (opts.force_tol > 0.0) ? (any_p3plus ? 0.35 : 0.8) : 2.5;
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

		if ((m_impl->nos > 0) && (m_impl->nos != m_impl->kernels[ k ].nos)) {
 			report.message = "Kernel species count does not match existing model / ZBL species count.";
 			m_impl->clear_ml();
 			return report;
 		}
 		m_impl->nos = m_impl->kernels[ k ].nos;
 		if (m_impl->kernels[ k ].max_rcut > m_impl->ml_max_cutoff)
 			m_impl->ml_max_cutoff = m_impl->kernels[ k ].max_rcut;
	}

	m_impl->update_max_cutoff();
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
				ref_opts.force_regime = (ref_kernels[ k ].power >= 3)
					? FastPotKernelRegime::SubspaceDual
					: FastPotKernelRegime::Auto;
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
				for (int k = 0; k < n_kernels; k++) {
 					if (m_impl->kernels[ k ].desc_kind == FastPotDescKind::B2) {
 						predict_b2_kernel(
 							m_IN, k, m_impl->kernels[ k ], cview, m_impl->ws,
 							test_energy, test_forces.data(), nullptr
 						);
 					}
 				}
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
								fp_regime_name( sm.regime ),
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

	if (!is_loaded() || (n_atoms <= 0)) {
		if (m_impl)
			m_impl->last_zbl_stats = FastPotZBLStats();
		return;
	}

	// <--- GUARD 1: check m_species size before building view
	if ((int)structure.m_species.size() < n_atoms) {
		FP_ERR( m_IN, "\nCXF_FastPotential::predict(): Error: structure.m_species size (%llu) < m_noa (%d).\n\n",
			(unsigned long long)structure.m_species.size(), n_atoms );
		FP_ABORT();
	}

	double * efs = structure.m_mean_efs.GetRawPointer_RW();
	const FastPotNeighborView view = make_flare_neighbor_view( structure );

	const bool need_zbl_fallback =
		m_impl->zbl.enabled && (m_impl->zbl.max_rcut > structure.m_cutoff);

	if (!need_zbl_fallback) {
		// Normal path: validate_neighbor_view() runs inside predict_from_neighbors()
		predict_from_neighbors(
			view,
			efs[ 0 ],
			efs + 1,
			compute_stress ? (efs + 1 + 3 * n_atoms) : nullptr
		);
		return;
	}

	// Fallback path: CXF_Structure neighbor list cutoff < zbl.max_rcut.
	// Run ML kernels on the existing neighbor list and ZBL via position-based cell list.

	// <--- GUARD 2: validate positions & neighbor view on the fallback path
	if ((int)structure.m_positions.size() < n_atoms) {
		FP_ERR( m_IN, "\nCXF_FastPotential::predict(): Error: structure.m_positions size (%llu) < m_noa (%d).\n\n",
			(unsigned long long)structure.m_positions.size(), n_atoms );
		FP_ABORT();
	}
	if (m_impl->loaded) {
		validate_neighbor_view( FP_INST_MEMBER_ARG "CXF_FastPotential::predict()", m_impl->nos, view );
	} else {
		for (int i = 0; i < n_atoms; i++) {
			const int sp = structure.m_species[ i ];
			if ((sp < 0) || (sp >= m_impl->nos)) {
				FP_ERR( m_IN, "\nCXF_FastPotential::predict(): Error: structure.m_species[%d] = %d out of range [0, %d).\n\n",
					i, sp, m_impl->nos );
				FP_ABORT();
			}
		}
	}

	double virial[ 6 ] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
	double * vir_ptr   = compute_stress ? virial : nullptr;

	if (m_impl->loaded) {
		const int nk = (int)m_impl->kernels.size();
		for (int k = 0; k < nk; k++) {
			const FastPotKernel & kern = m_impl->kernels[ k ];
			if (kern.desc_kind == FastPotDescKind::B2) {
				predict_b2_kernel(
					FP_INST_MEMBER_ARG
					k, kern, view, m_impl->ws,
					efs[ 0 ], efs + 1, vir_ptr
				);
			} else {
				FP_ERR( m_IN, "\nCXF_FastPotential::predict(): Error: Descriptor kind %d not yet implemented.\n\n",
					(int)kern.desc_kind );
				FP_ABORT();
			}
		}
	}

	#ifdef CXF_FASTPOT_PROFILE
		const double t_z0 = fp_wtime();
	#endif

	std::vector<double> & pos_flat = m_impl->ws.zbl_pos_buf;
	pos_flat.resize( (size_t)n_atoms * 3 );
	for (int i = 0; i < n_atoms; i++) {
		pos_flat[ 3 * i + 0 ] = structure.m_positions[ i ][ 0 ];
		pos_flat[ 3 * i + 1 ] = structure.m_positions[ i ][ 1 ];
		pos_flat[ 3 * i + 2 ] = structure.m_positions[ i ][ 2 ];
	}

	double cell_cols[ 9 ]     = { 0.0 };
	double inv_cell_rows[ 9 ] = { 0.0 };
	if (structure.m_bPeriodic) {
		for (int c = 0; c < 3; c++) {
			for (int r = 0; r < 3; r++) {
				cell_cols[ 3 * c + r ]     = structure.m_cell( r, c );
				inv_cell_rows[ 3 * r + c ] = structure.m_cell_inverse( r, c );
			}
		}
	}

	evaluate_zbl_from_positions(
		m_impl->zbl,
		structure.m_bPeriodic ? cell_cols : nullptr,
		structure.m_bPeriodic ? inv_cell_rows : nullptr,
		structure.m_bPeriodic,
		n_atoms,
		structure.m_species.data(),
		pos_flat.data(),
		m_impl->ws.thr_forces_buf,
		m_impl->ws.zbl_wrap_buf,
		m_impl->ws.zbl_frac_buf,
		m_impl->ws.zbl_head_buf,
		m_impl->ws.zbl_next_buf,
		efs[ 0 ],
		efs + 1,
		vir_ptr,
		m_impl->last_zbl_stats
	);

	#ifdef CXF_FASTPOT_PROFILE
		FP_PRINTF( m_IN, "FastPot[ZBL]: %.3f ms (path=pos-fallback | E=%.4f | max_pair=%.4f | capped=%d)\n",
			(fp_wtime() - t_z0) * 1e3,
			m_impl->last_zbl_stats.total_energy,
			m_impl->last_zbl_stats.max_pair_energy,
			m_impl->last_zbl_stats.num_capped_pairs );
	#endif

	if (compute_stress && (structure.m_volume > 0.0)) {
		const double neg_inv_vol = -1.0 / structure.m_volume;
		double * stress_out = efs + 1 + 3 * n_atoms;
		for (int c = 0; c < 6; c++)
			stress_out[ c ] = virial[ c ] * neg_inv_vol;
	}
}



#endif // CXF_FASTPOT_WITH_FLARE








// =============================================================================
// Standalone ZBL Verification (FD Forces + Stress, Path Parity) & 64-Core Timing
// =============================================================================
namespace {

static bool zbl_test_invert_3x3_col_major(
		const double C[ 9 ], double Cinv_rows[ 9 ], double & volume, double heights[ 3 ]
	) {

	const double cx0 = C[ 4 ] * C[ 8 ] - C[ 5 ] * C[ 7 ];
	const double cy0 = C[ 5 ] * C[ 6 ] - C[ 3 ] * C[ 8 ];
	const double cz0 = C[ 3 ] * C[ 7 ] - C[ 4 ] * C[ 6 ];
	const double det = C[ 0 ] * cx0 + C[ 1 ] * cy0 + C[ 2 ] * cz0;
	volume = std::fabs( det );
	if (volume < 1.0e-12)
		return false;

	const double inv_det = 1.0 / det;
	Cinv_rows[ 0 ] = cx0 * inv_det;
	Cinv_rows[ 1 ] = cy0 * inv_det;
	Cinv_rows[ 2 ] = cz0 * inv_det;
	Cinv_rows[ 3 ] = (C[ 7 ] * C[ 2 ] - C[ 8 ] * C[ 1 ]) * inv_det;
	Cinv_rows[ 4 ] = (C[ 8 ] * C[ 0 ] - C[ 6 ] * C[ 2 ]) * inv_det;
	Cinv_rows[ 5 ] = (C[ 6 ] * C[ 1 ] - C[ 7 ] * C[ 0 ]) * inv_det;
	Cinv_rows[ 6 ] = (C[ 1 ] * C[ 5 ] - C[ 2 ] * C[ 4 ]) * inv_det;
	Cinv_rows[ 7 ] = (C[ 2 ] * C[ 3 ] - C[ 0 ] * C[ 5 ]) * inv_det;
	Cinv_rows[ 8 ] = (C[ 0 ] * C[ 4 ] - C[ 1 ] * C[ 3 ]) * inv_det;

	for (int d = 0; d < 3; d++) {
		const double g0 = Cinv_rows[ 3 * d + 0 ];
		const double g1 = Cinv_rows[ 3 * d + 1 ];
		const double g2 = Cinv_rows[ 3 * d + 2 ];
		heights[ d ] = 1.0 / std::sqrt( g0 * g0 + g1 * g1 + g2 * g2 );
	}
	return true;
}


static void zbl_test_make_triclinic_cell(
		std::mt19937 & rng, const int g0, const int g1, const int g2,
		const double spacing, double C[ 9 ], double Cinv_rows[ 9 ],
		double & volume, double heights[ 3 ]
	) {

	std::uniform_real_distribution<double> deg_dist( 76.0, 104.0 );
	std::uniform_real_distribution<double> ang_dist( 0.0, 2.0 * kFastPotPi );

	const double a = (double)g0 * spacing;
	const double b = (double)g1 * spacing;
	const double c = (double)g2 * spacing;

	const double alpha = deg_dist( rng ) * (kFastPotPi / 180.0);
	const double beta  = deg_dist( rng ) * (kFastPotPi / 180.0);
	const double gamma = deg_dist( rng ) * (kFastPotPi / 180.0);

	const double cosA = std::cos( alpha );
	const double cosB = std::cos( beta );
	const double cosG = std::cos( gamma );
	const double sinG = std::sin( gamma );

	const double cx = c * cosB;
	const double cy = c * (cosA - cosB * cosG) / sinG;
	const double cz = std::sqrt( std::max( 0.25 * c * c, c * c - cx * cx - cy * cy ) );

	// Upper-triangular cell (col-major: col 0 = a, col 1 = b, col 2 = c)
	const double U[ 9 ] = {
		a, 0.0, 0.0,
		b * cosG, b * sinG, 0.0,
		cx, cy, cz
	};

	// Random 3D rotation R = Rz * Ry * Rx (row-major 3x3)
	const double rx = ang_dist( rng ), ry = ang_dist( rng ), rz = ang_dist( rng );
	const double cxr = std::cos( rx ), sxr = std::sin( rx );
	const double cyr = std::cos( ry ), syr = std::sin( ry );
	const double czr = std::cos( rz ), szr = std::sin( rz );

	const double R[ 9 ] = {
		czr * cyr, czr * syr * sxr - szr * cxr, czr * syr * cxr + szr * sxr,
		szr * cyr, szr * syr * sxr + czr * cxr, szr * syr * cxr - czr * sxr,
		-syr,      cyr * sxr,                   cyr * cxr
	};

	for (int col = 0; col < 3; col++) {
		for (int row = 0; row < 3; row++) {
			C[ 3 * col + row ] =
				R[ 3 * row + 0 ] * U[ 3 * col + 0 ] +
				R[ 3 * row + 1 ] * U[ 3 * col + 1 ] +
				R[ 3 * row + 2 ] * U[ 3 * col + 2 ];
		}
	}

	zbl_test_invert_3x3_col_major( C, Cinv_rows, volume, heights );
}


// Exact reference full CSR neighbor list (all periodic images within r_list)
static void zbl_test_build_ref_nlist(
		const double C[ 9 ], const double Cinv_rows[ 9 ], const double heights[ 3 ],
		const int n_atoms, const int * species, const double * pos_xyz, const double r_list,
		std::vector<int> & offsets, std::vector<int> & indices, std::vector<int> & nsp,
		std::vector<double> & rel_r, std::vector<double> & rel_x,
		std::vector<double> & rel_y, std::vector<double> & rel_z
	) {

	std::vector<double> f0( (size_t)n_atoms ), f1( (size_t)n_atoms ), f2( (size_t)n_atoms );
	for (int i = 0; i < n_atoms; i++) {
		const double px = pos_xyz[ 3 * i + 0 ];
		const double py = pos_xyz[ 3 * i + 1 ];
		const double pz = pos_xyz[ 3 * i + 2 ];
		double fa = Cinv_rows[ 0 ] * px + Cinv_rows[ 1 ] * py + Cinv_rows[ 2 ] * pz;
		double fb = Cinv_rows[ 3 ] * px + Cinv_rows[ 4 ] * py + Cinv_rows[ 5 ] * pz;
		double fc = Cinv_rows[ 6 ] * px + Cinv_rows[ 7 ] * py + Cinv_rows[ 8 ] * pz;
		fa -= std::floor( fa ); if ((fa < 0.0) || (fa >= 1.0)) fa = 0.0;
		fb -= std::floor( fb ); if ((fb < 0.0) || (fb >= 1.0)) fb = 0.0;
		fc -= std::floor( fc ); if ((fc < 0.0) || (fc >= 1.0)) fc = 0.0;
		f0[ i ] = fa; f1[ i ] = fb; f2[ i ] = fc;
	}

	int max_k[ 3 ];
	for (int d = 0; d < 3; d++)
		max_k[ d ] = (int)std::floor( r_list / heights[ d ] + 0.5 ) + 1;

	struct PairEntry { int j; int sp; double r, x, y, z; };
	std::vector<std::vector<PairEntry>> per_atom( (size_t)n_atoms );
	const double r2_max = r_list * r_list;

	FP_OMP( parallel for schedule(dynamic, 8) )
	for (int i = 0; i < n_atoms; i++) {
		std::vector<PairEntry> & lst = per_atom[ i ];
		lst.reserve( 48 );
		for (int j = 0; j < n_atoms; j++) {
			double dfa = f0[ j ] - f0[ i ];
			double dfb = f1[ j ] - f1[ i ];
			double dfc = f2[ j ] - f2[ i ];
			dfa -= std::floor( dfa + 0.5 );
			dfb -= std::floor( dfb + 0.5 );
			dfc -= std::floor( dfc + 0.5 );

			for (int k0 = -max_k[ 0 ]; k0 <= max_k[ 0 ]; k0++) {
				const double sa = dfa + (double)k0;
				for (int k1 = -max_k[ 1 ]; k1 <= max_k[ 1 ]; k1++) {
					const double sb = dfb + (double)k1;
					for (int k2 = -max_k[ 2 ]; k2 <= max_k[ 2 ]; k2++) {
						if ((i == j) && (k0 == 0) && (k1 == 0) && (k2 == 0))
							continue;
						const double sc = dfc + (double)k2;
						const double rx = sa * C[ 0 ] + sb * C[ 3 ] + sc * C[ 6 ];
						const double ry = sa * C[ 1 ] + sb * C[ 4 ] + sc * C[ 7 ];
						const double rz = sa * C[ 2 ] + sb * C[ 5 ] + sc * C[ 8 ];
						const double d2 = rx * rx + ry * ry + rz * rz;
						if (d2 <= r2_max)
							lst.push_back( { j, species[ j ], std::sqrt( d2 ), rx, ry, rz } );
					}
				}
			}
		}
	}

	offsets.assign( (size_t)n_atoms + 1, 0 );
	int total = 0;
	for (int i = 0; i < n_atoms; i++) {
		offsets[ i ] = total;
		total += (int)per_atom[ i ].size();
	}
	offsets[ n_atoms ] = total;

	indices.resize( (size_t)total );
	nsp.resize( (size_t)total );
	rel_r.resize( (size_t)total );
	rel_x.resize( (size_t)total );
	rel_y.resize( (size_t)total );
	rel_z.resize( (size_t)total );

	for (int i = 0; i < n_atoms; i++) {
		const int base = offsets[ i ];
		const std::vector<PairEntry> & lst = per_atom[ i ];
		for (size_t k = 0; k < lst.size(); k++) {
			const int p  = base + (int)k;
			indices[ p ] = lst[ k ].j;
			nsp[ p ]     = lst[ k ].sp;
			rel_r[ p ]   = lst[ k ].r;
			rel_x[ p ]   = lst[ k ].x;
			rel_y[ p ]   = lst[ k ].y;
			rel_z[ p ]   = lst[ k ].z;
		}
	}
}

} // anonymous namespace





#ifdef CXF_FASTPOT_WITH_FLARE
bool RunFastPotZBLTest(
		CPKInstance & inst,
		const int n_atoms, const int n_species, const int n_fd_atoms,
		const int n_timing_iters, const unsigned int seed
	)
#else
bool RunFastPotZBLTest(
		const int n_atoms, const int n_species, const int n_fd_atoms,
		const int n_timing_iters, const unsigned int seed
	)
#endif
{
	#ifndef CXF_FASTPOT_WITH_FLARE
		const int inst = 0;
	#endif

	if ((n_atoms < 2) || (n_species < 1))
		return false;

	std::mt19937 rng( seed );

	// 1. Random species palette (Z in [1, 35]) and symmetric cutoff matrix in [2.1, 2.8] A
	std::uniform_int_distribution<int>    z_dist( 1, 35 );
	std::uniform_real_distribution<double> rc_dist( 2.1, 2.8 );

	std::vector<int> species_Z( (size_t)n_species );
	for (int s = 0; s < n_species; s++)
		species_Z[ s ] = z_dist( rng );

	std::vector<double> rcut_mat( (size_t)n_species * (size_t)n_species, 0.0 );
	for (int a = 0; a < n_species; a++) {
		for (int b = a; b < n_species; b++) {
			const double rc = rc_dist( rng );
			rcut_mat[ (size_t)a * (size_t)n_species + (size_t)b ] = rc;
			rcut_mat[ (size_t)b * (size_t)n_species + (size_t)a ] = rc;
		}
	}
	// Disable one off-diagonal pair (if n_species >= 3) to verify inactive-pair handling
	if (n_species >= 3) {
		rcut_mat[ 0 * (size_t)n_species + 1 ] = 0.0;
		rcut_mat[ 1 * (size_t)n_species + 0 ] = 0.0;
	}

	// 2. Random rotated triclinic cell + jittered lattice placement:
	//    spacing = 2.15 A, jitter <= 0.12 grid -> all pairs safely > 1.15 A (not capped)
	//    while thousands of pairs sit inside rCut in [2.1, 2.8] A (active ZBL).
	const int g0 = std::max( 2, (int)std::ceil( std::cbrt( (double)n_atoms ) ) );
	const int g1 = g0;
	const int g2 = std::max( 2, (n_atoms + g0 * g1 - 1) / (g0 * g1) );

	double C[ 9 ], Cinv[ 9 ], heights[ 3 ], volume = 0.0;
	zbl_test_make_triclinic_cell( rng, g0, g1, g2, 2.15, C, Cinv, volume, heights );

	std::vector<int> grid_slots( (size_t)(g0 * g1 * g2) );
	std::iota( grid_slots.begin(), grid_slots.end(), 0 );
	std::shuffle( grid_slots.begin(), grid_slots.end(), rng );

	std::uniform_real_distribution<double> jit_dist( -0.12, 0.12 );
	std::uniform_int_distribution<int>     sp_dist( 0, n_species - 1 );
	std::uniform_int_distribution<int>     wrap_dist( -2, 2 );

	std::vector<int>    species( (size_t)n_atoms );
	std::vector<double> pos_xyz( (size_t)n_atoms * 3 );

	for (int i = 0; i < n_atoms; i++) {
		const int slot = grid_slots[ i ];
		const int i2   = slot % g2;
		const int tmp  = slot / g2;
		const int i1   = tmp % g1;
		const int i0   = tmp / g1;

		// Deliberately unwrap by random integer cell shifts to test periodic wrapping
		const double fa = ((double)i0 + 0.5 + jit_dist( rng )) / (double)g0 + (double)wrap_dist( rng );
		const double fb = ((double)i1 + 0.5 + jit_dist( rng )) / (double)g1 + (double)wrap_dist( rng );
		const double fc = ((double)i2 + 0.5 + jit_dist( rng )) / (double)g2 + (double)wrap_dist( rng );

		pos_xyz[ 3 * i + 0 ] = fa * C[ 0 ] + fb * C[ 3 ] + fc * C[ 6 ];
		pos_xyz[ 3 * i + 1 ] = fa * C[ 1 ] + fb * C[ 4 ] + fc * C[ 7 ];
		pos_xyz[ 3 * i + 2 ] = fa * C[ 2 ] + fb * C[ 5 ] + fc * C[ 8 ];
		species[ i ]         = sp_dist( rng );
	}

	// 3. Configure ZBL-only CXF_FastPotential
	#ifdef CXF_FASTPOT_WITH_FLARE
		CXF_FastPotential pot( inst );
	#else
		CXF_FastPotential pot;
	#endif
	pot.set_zbl( species_Z, rcut_mat.data(), n_species, 1.0e6, 5 );

	double e_pos = 0.0, e_nl = 0.0;
	double s_pos[ 6 ] = { 0.0 }, s_nl[ 6 ] = { 0.0 };
	std::vector<double> f_pos( (size_t)n_atoms * 3, 0.0 );
	std::vector<double> f_nl(  (size_t)n_atoms * 3, 0.0 );

	pot.predict_from_positions( C, true, n_atoms, species.data(), pos_xyz.data(), e_pos, f_pos.data(), s_pos );
	const FastPotZBLStats st_pos = pot.last_zbl_stats();

	// Build a realistic 3.7 A neighbor list (like B2) and evaluate predict_from_neighbors()
	const double nlist_rcut = std::max( pot.zbl_max_cutoff(), 3.7 );
	std::vector<int> nl_off, nl_idx, nl_sp;
	std::vector<double> nl_r, nl_x, nl_y, nl_z;
	zbl_test_build_ref_nlist( C, Cinv, heights, n_atoms, species.data(), pos_xyz.data(), nlist_rcut,
		nl_off, nl_idx, nl_sp, nl_r, nl_x, nl_y, nl_z );

	FastPotNeighborView nview;
	nview.n_atoms       = n_atoms;
	nview.n_force_atoms = n_atoms;
	nview.volume        = volume;
	nview.species       = species.data();
	nview.neigh_offsets = nl_off.data();
	nview.neigh_indices = nl_idx.data();
	nview.neigh_species = nl_sp.data();
	nview.rel_r         = nl_r.data();
	nview.rel_x         = nl_x.data();
	nview.rel_y         = nl_y.data();
	nview.rel_z         = nl_z.data();
	nview.rel_stride    = 1;

	pot.predict_from_neighbors( nview, e_nl, f_nl.data(), s_nl );
	const FastPotZBLStats st_nl = pot.last_zbl_stats();

	// 4. Cross-path parity & Newton's 3rd law
	double dF_path_max = 0.0, f_scale = 1.0;
	double netF[ 3 ] = { 0.0, 0.0, 0.0 };
	for (int i = 0; i < n_atoms; i++) {
		for (int d = 0; d < 3; d++) {
			const double fp = f_pos[ 3 * i + d ];
			const double fn = f_nl[  3 * i + d ];
			netF[ d ] += fp;
			const double df = std::fabs( fp - fn );
			if (df > dF_path_max) dF_path_max = df;
			if (std::fabs( fp ) > f_scale) f_scale = std::fabs( fp );
		}
	}
	const double dE_path = std::fabs( e_pos - e_nl );
	const double netF_norm = std::sqrt( netF[ 0 ] * netF[ 0 ] + netF[ 1 ] * netF[ 1 ] + netF[ 2 ] * netF[ 2 ] );

	double dS_path_max = 0.0, s_scale = 1.0;
	for (int c = 0; c < 6; c++) {
		const double ds = std::fabs( s_pos[ c ] - s_nl[ c ] );
		if (ds > dS_path_max) dS_path_max = ds;
		if (std::fabs( s_pos[ c ] ) > s_scale) s_scale = std::fabs( s_pos[ c ] );
	}

	// 5. Central Finite Differences on Forces & Stress (using predict_from_positions)
	const double delta_r   = 1.0e-5; // [A]
	const double delta_eps = 1.0e-5; // dimensionless strain

	std::vector<int> active_atoms;
	active_atoms.reserve( (size_t)n_atoms );
	for (int i = 0; i < n_atoms; i++) {
		const double f2 = f_pos[ 3 * i + 0 ] * f_pos[ 3 * i + 0 ]
						+ f_pos[ 3 * i + 1 ] * f_pos[ 3 * i + 1 ]
						+ f_pos[ 3 * i + 2 ] * f_pos[ 3 * i + 2 ];
		if (f2 > 1.0e-6)
			active_atoms.push_back( i );
	}
	std::shuffle( active_atoms.begin(), active_atoms.end(), rng );
	const int n_fd = std::min( n_fd_atoms, (int)active_atoms.size() );

	std::vector<double> pert_pos = pos_xyz;
	double max_fd_f_abs = 0.0, max_fd_f_rel = 0.0;

	for (int idx = 0; idx < n_fd; idx++) {
		const int a = active_atoms[ idx ];
		for (int d = 0; d < 3; d++) {
			const double orig = pert_pos[ 3 * a + d ];
			double ep = 0.0, em = 0.0;

			pert_pos[ 3 * a + d ] = orig + delta_r;
			pot.predict_from_positions( C, true, n_atoms, species.data(), pert_pos.data(), ep, nullptr, nullptr );

			pert_pos[ 3 * a + d ] = orig - delta_r;
			pot.predict_from_positions( C, true, n_atoms, species.data(), pert_pos.data(), em, nullptr, nullptr );

			pert_pos[ 3 * a + d ] = orig;

			const double f_fd  = -(ep - em) / (2.0 * delta_r);
			const double f_an  = f_pos[ 3 * a + d ];
			const double err   = std::fabs( f_fd - f_an );
			const double r_err = err / std::max( 1.0, std::fabs( f_an ) );
			if (err   > max_fd_f_abs) max_fd_f_abs = err;
			if (r_err > max_fd_f_rel) max_fd_f_rel = r_err;
		}
	}

	// Stress FD: affine strain H' = (I +/- eps * E_ab) H, r' = (I +/- eps * E_ab) r
	//            sigma_ab = -(1 / V) * dE / d(eps_ab)  [order: xx, xy, xz, yy, yz, zz]
	const int s_pair[ 6 ][ 2 ] = { {0,0}, {0,1}, {0,2}, {1,1}, {1,2}, {2,2} };
	double max_fd_s_abs = 0.0, max_fd_s_rel = 0.0;

	for (int comp = 0; comp < 6; comp++) {
		const int ra = s_pair[ comp ][ 0 ];
		const int rb = s_pair[ comp ][ 1 ];
		double e_sign[ 2 ] = { 0.0, 0.0 };

		for (int sg = 0; sg < 2; sg++) {
			const double eps = (sg == 0) ? delta_eps : -delta_eps;
			double C_pert[ 9 ];
			std::memcpy( C_pert, C, 9 * sizeof(double) );
			for (int col = 0; col < 3; col++)
				C_pert[ 3 * col + ra ] += eps * C[ 3 * col + rb ];

			std::memcpy( pert_pos.data(), pos_xyz.data(), (size_t)n_atoms * 3 * sizeof(double) );
			for (int i = 0; i < n_atoms; i++)
				pert_pos[ 3 * i + ra ] += eps * pos_xyz[ 3 * i + rb ];

			pot.predict_from_positions( C_pert, true, n_atoms, species.data(), pert_pos.data(), e_sign[ sg ], nullptr, nullptr );
		}

		const double s_fd  = -(e_sign[ 0 ] - e_sign[ 1 ]) / (2.0 * delta_eps * volume);
		const double s_an  = s_pos[ comp ];
		const double err   = std::fabs( s_fd - s_an );
		const double r_err = err / std::max( 1.0, std::fabs( s_an ) );
		if (err   > max_fd_s_abs) max_fd_s_abs = err;
		if (r_err > max_fd_s_rel) max_fd_s_rel = r_err;
	}

	// 6. 64-Core Timing Benchmark (warm-up + n_timing_iters)
	double t_pos_sum = 0.0, t_pos_min = 1.0e30, t_pos_max = 0.0;
	double t_nl_sum  = 0.0, t_nl_min  = 1.0e30, t_nl_max  = 0.0;
	const int iters  = std::max( 1, n_timing_iters );

	pot.predict_from_positions( C, true, n_atoms, species.data(), pos_xyz.data(), e_pos, f_pos.data(), s_pos );
	for (int it = 0; it < iters; it++) {
		const double t0 = fp_wtime();
		pot.predict_from_positions( C, true, n_atoms, species.data(), pos_xyz.data(), e_pos, f_pos.data(), s_pos );
		const double dt = (fp_wtime() - t0) * 1.0e3;
		t_pos_sum += dt;
		if (dt < t_pos_min) t_pos_min = dt;
		if (dt > t_pos_max) t_pos_max = dt;
	}

	pot.predict_from_neighbors( nview, e_nl, f_nl.data(), s_nl );
	for (int it = 0; it < iters; it++) {
		const double t0 = fp_wtime();
		pot.predict_from_neighbors( nview, e_nl, f_nl.data(), s_nl );
		const double dt = (fp_wtime() - t0) * 1.0e3;
		t_nl_sum += dt;
		if (dt < t_nl_min) t_nl_min = dt;
		if (dt > t_nl_max) t_nl_max = dt;
	}

	const bool ok =
		(e_pos > 0.0) &&
		(st_pos.num_capped_pairs == 0) &&
		(st_nl.num_capped_pairs  == 0) &&
		(dE_path     <= 1.0e-10 * std::max( 1.0, std::fabs( e_pos ) )) &&
		(dF_path_max <= 1.0e-10 * f_scale) &&
		(dS_path_max <= 1.0e-10 * s_scale) &&
		(netF_norm   <= 1.0e-10 * f_scale * std::sqrt( (double)n_atoms )) &&
		(max_fd_f_rel <= 1.0e-5) &&
		(max_fd_s_rel <= 1.0e-5);

	FP_PRINTF( inst, "\n=== CXF_FastPotential Standalone ZBL Verification & Benchmark ===\n" );
	FP_PRINTF( inst, "  System     : N=%d, nos=%d, vol=%.1f A^3, max_rcut=%.2f A, nlist(%.2f A)=%d directed pairs, threads=%d\n",
		n_atoms, n_species, volume, pot.zbl_max_cutoff(), nlist_rcut, nl_off[ n_atoms ], fp_max_threads() );
	FP_PRINTF( inst, "  ZBL Stats  : E=%.4f kJ/mol | max_pair=%.4f kJ/mol | capped=%d (pos) / %d (nlist)\n",
		e_pos, st_pos.max_pair_energy, st_pos.num_capped_pairs, st_nl.num_capped_pairs );
	FP_PRINTF( inst, "  Path Parity: |dE|=%.3e | max|dF|=%.3e | max|dS|=%.3e | |sum F|=%.3e\n",
		dE_path, dF_path_max, dS_path_max, netF_norm );
	FP_PRINTF( inst, "  FD Forces  : (%d atoms x 3) max_abs=%.3e kJ/(mol*A) | max_rel=%.3e\n",
		n_fd, max_fd_f_abs, max_fd_f_rel );
	FP_PRINTF( inst, "  FD Stress  : (6 comps)       max_abs=%.3e kJ/(mol*A^3) | max_rel=%.3e\n",
		max_fd_s_abs, max_fd_s_rel );
	FP_PRINTF( inst, "  Timing (%2d): predict_from_positions = %.3f ms [%.3f..%.3f] | predict_from_neighbors = %.3f ms [%.3f..%.3f]\n",
		iters, t_pos_sum / (double)iters, t_pos_min, t_pos_max,
		t_nl_sum / (double)iters, t_nl_min, t_nl_max );
	FP_PRINTF( inst, "  Result     : %s\n\n", ok ? "PASS" : "FAIL" );

	return ok;
}






#ifdef CXF_FASTPOT_WITH_FLARE

namespace {


static inline double fp_diag_ipow( const double u, const int p ) noexcept {
	if (p == 0) return 1.0;
	if (p == 1) return u;
	if (p == 2) return u * u;
	if (p == 3) return (u * u) * u;
	double res = 1.0, base = u;
	int e = p;
	while (e > 0) {
		if ((e & 1) != 0) res *= base;
		base *= base;
		e >>= 1;
	}
	return res;
}


static void fp_diag_sym_eig( const Eigen::MatrixXd & M_in, Eigen::MatrixXd & vecs, std::vector<double> & evals ) {
	const int n = (int)M_in.rows();
	evals.assign( (size_t)n, 0.0 );
	vecs = M_in;
	if (n <= 0)
		return;

	#ifdef CXF_FASTPOT_USE_LAPACKE
		const lapack_int info = LAPACKE_dsyevd(
			LAPACK_COL_MAJOR, 'V', 'U',
			(lapack_int)n, vecs.data(), (lapack_int)n, evals.data()
		);
		if (info == 0)
			return;
	#endif

	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es( M_in );
	vecs = es.eigenvectors();
	const Eigen::VectorXd & ev = es.eigenvalues();
	for (int i = 0; i < n; i++)
		evals[ i ] = ev( i );
}


static void fp_diag_thin_svd_u( Eigen::MatrixXd & A_inout, Eigen::MatrixXd & U_out, std::vector<double> & s_out ) {
	const int m = (int)A_inout.rows();
	const int n = (int)A_inout.cols();
	const int r = (m < n) ? m : n;
	s_out.assign( (size_t)r, 0.0 );
	U_out.resize( m, r );
	if (r <= 0)
		return;

	#ifdef CXF_FASTPOT_USE_LAPACKE
		Eigen::MatrixXd VT( r, n );
		const lapack_int info = LAPACKE_dgesdd(
			LAPACK_COL_MAJOR, 'S',
			(lapack_int)m, (lapack_int)n,
			A_inout.data(), (lapack_int)m,
			s_out.data(), U_out.data(), (lapack_int)m,
			VT.data(), (lapack_int)r
		);
		if (info == 0)
			return;
	#endif

	#if EIGEN_VERSION_AT_LEAST( 3, 4, 90 )
		Eigen::BDCSVD<Eigen::MatrixXd, Eigen::ComputeThinU> svd( A_inout );
	#else
		Eigen::BDCSVD<Eigen::MatrixXd> svd( A_inout, Eigen::ComputeThinU );
	#endif
		
	U_out = svd.matrixU();
	const Eigen::VectorXd & sv = svd.singularValues();
	for (int i = 0; i < r; i++)
		s_out[ i ] = sv( i );
}


static int fp_diag_rank_for_tail( const std::vector<double> & s_desc, const double tail_tol ) noexcept {
	const int r = (int)s_desc.size();
	if (r <= 1)
		return r;
	const double bud2 = tail_tol * tail_tol;
	double drop2 = 0.0;
	int keep = r;
	for (int m = r - 1; m >= 1; m--) {
		const double sm2 = s_desc[ m ] * s_desc[ m ];
		if (drop2 + sm2 <= bud2) {
			drop2 += sm2;
			keep = m;
		} else {
			break;
		}
	}
	return keep;
}


static int fp_diag_count_gt( const std::vector<double> & s_desc, const double thresh ) noexcept {
	int cnt = 0;
	for (size_t i = 0; i < s_desc.size(); i++) {
		if (s_desc[ i ] > thresh) cnt++;
		else break;
	}
	return cnt;
}


// Accumulate species s's Pass-3 force & energy contribution from V_adj (d_act x n_st)
static void fp_diag_accum_species_ef(
		const FastPotKernel &       kern,
		const FastPotNeighborView & nlist,
		const std::vector<int> &    active_blocks,
		const std::vector<int> &    blk_row_off,
		const std::vector<int> &    atoms_s,
		const double *              sbv_all,
		const uint64_t *            sbv_mask,
		const double *              energy_s,
		const double *              c2_s,
		const Eigen::MatrixXd &     V_adj,
		double &                    energy_acc,
		std::vector<double> &       forces_acc
	) {

	const int n_st      = (int)atoms_s.size();
	if (n_st <= 0)
		return;

	const int nos       = kern.nos;
	const int lmax      = kern.lmax;
	const int n_harm    = kern.n_harmonics;
	const size_t n_bond = (size_t)kern.n_radial * (size_t)n_harm;
	const int n_act_blk = (int)active_blocks.size();
	const int d_act     = (int)V_adj.rows();
	const int n_atoms   = nlist.n_atoms;
	const int max_thr   = fp_max_threads();
	const int use_thr   = (n_st >= 32) ? max_thr : 1;
	const size_t f_len  = (size_t)n_atoms * 3;

	const int * species       = nlist.species;
	const int * neigh_off     = nlist.neigh_offsets;
	const int * neigh_idx     = nlist.neigh_indices;
	const int * neigh_sp_arr  = nlist.neigh_species;
	const double * rel_r      = nlist.rel_r;
	const double * rel_x      = nlist.rel_x;
	const double * rel_y      = nlist.rel_y;
	const double * rel_z      = nlist.rel_z;
	const std::ptrdiff_t rstr = nlist.rel_stride;

	std::vector<double> thr_f( (size_t)use_thr * f_len, 0.0 );
	double e_sum = 0.0;

	FP_OMP( parallel num_threads(use_thr) if(use_thr > 1) reduction(+:e_sum) )
	{
		const int tid = (use_thr > 1) ? fp_thread_id() : 0;
		double * my_f = thr_f.data() + (size_t)tid * f_len;
		PaddedSpinLock dummy_lock;
		std::vector<double> wb_i( n_bond, 0.0 );
		double w1_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double w2_loc[ kMaxRadN * (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double R_loc[ kMaxRadN ], dR_loc[ kMaxRadN ];
		double Y_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double Yx_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double Yy_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double Yz_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
		double rw_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];

		FP_OMP( for schedule(static) )
		for (int j = 0; j < n_st; j++) {
			const int g_i        = atoms_s[ j ];
			const double * sbv_i = sbv_all + (size_t)g_i * n_bond;
			const uint64_t bmask = sbv_mask[ g_i ];
			e_sum += energy_s[ j ];

			std::fill( wb_i.begin(), wb_i.end(), 0.0 );
			const double * vcol_all = V_adj.data() + (size_t)j * (size_t)d_act;

			for (int bi = 0; bi < n_act_blk; bi++) {
				const B2BlockMeta & bm = kern.b2_blocks[ active_blocks[ bi ] ];
				const uint64_t b1 = uint64_t{ 1 } << bm.s1;
				const uint64_t b2 = uint64_t{ 1 } << bm.s2;
				if (!((bmask & b1) && (bmask & b2)))
					continue;
				contract_b2_block_v_to_wbond(
					kern, bm, vcol_all + blk_row_off[ bi ], 1.0,
					sbv_i, w1_loc, w2_loc, wb_i.data(), dummy_lock
				);
			}

			if (c2_s[ j ] != 0.0)
				fold_atom_b2_norm_deriv( kern, sbv_i, bmask, -c2_s[ j ], wb_i.data() );

			const int s_i   = species[ g_i ];
			const int beg   = neigh_off[ g_i ];
			const int end   = neigh_off[ g_i + 1 ];
			const size_t i3 = (size_t)g_i * 3;
			double fi0 = 0.0, fi1 = 0.0, fi2 = 0.0;

			for (int k = beg; k < end; k++) {
				const int j_atom  = neigh_idx[ k ];
				const int s_n     = (neigh_sp_arr != nullptr) ? neigh_sp_arr[ k ] : species[ j_atom ];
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

				kern.spline.eval_vals_derivs( s_i, s_n, r, R_loc, dR_loc );
				eval_real_Y_vals_derivs( x, y, z, inv_r, lmax, Y_loc, Yx_loc, Yy_loc, Yz_loc );

				const double * wb_sp = wb_i.data() + (size_t)kern.bond_off[ s_n ];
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

				const double fv0 = fv_rad * (x * inv_r) + gx;
				const double fv1 = fv_rad * (y * inv_r) + gy;
				const double fv2 = fv_rad * (z * inv_r) + gz;
				fi0 += fv0; fi1 += fv1; fi2 += fv2;
				const size_t j3 = (size_t)j_atom * 3;
				my_f[ j3 + 0 ] -= fv0;
				my_f[ j3 + 1 ] -= fv1;
				my_f[ j3 + 2 ] -= fv2;
			}
			my_f[ i3 + 0 ] += fi0;
			my_f[ i3 + 1 ] += fi1;
			my_f[ i3 + 2 ] += fi2;
		}
	}

	energy_acc += e_sum;
	for (int t = 0; t < use_thr; t++) {
		const double * src = thr_f.data() + (size_t)t * f_len;
		for (size_t p = 0; p < f_len; p++)
			forces_acc[ p ] += src[ p ];
	}
}


} // anonymous namespace


void DiagnoseFastPotPowerSpectrum(
		CPKInstance &         inst,
		const CXF_SparseGP &  gp,
		const CXF_Structure * calib_struc,
		const int             kernel_idx
	) {

	const double t_all0 = fp_wtime();

	if ((kernel_idx < 0) || (kernel_idx >= gp.m_n_kernels) ||
		((int)gp.m_kernels.size() <= kernel_idx) ||
		((int)gp.m_oaDescriptors.size() <= kernel_idx) ||
		((int)gp.m_sparse_descriptors.size() <= kernel_idx)) {
		FP_ERR( inst, "\nDiagnoseFastPotPowerSpectrum(): Error: Invalid kernel_idx=%d.\n\n", kernel_idx );
		return;
	}
	if ((gp.m_kernels[ kernel_idx ] == nullptr) ||
		!fp_str_ieq( gp.m_kernels[ kernel_idx ]->m_kernel_name.c_str(), "NormalizedDotProduct" ) ||
		(gp.m_oaDescriptors[ kernel_idx ] == nullptr) ||
		!fp_str_ieq( gp.m_oaDescriptors[ kernel_idx ]->m_descriptor_name.c_str(), "B2" )) {
		FP_ERR( inst, "\nDiagnoseFastPotPowerSpectrum(): Error: Requires NormalizedDotProduct + B2 kernel.\n\n" );
		return;
	}

	const CXF_NormalizedDotProduct * ndp = (const CXF_NormalizedDotProduct *)gp.m_kernels[ kernel_idx ];
	const CXF_B2 * b2                    = (const CXF_B2 *)gp.m_oaDescriptors[ kernel_idx ];
	const CXF_ClusterDescriptor & envs   = gp.m_sparse_descriptors[ kernel_idx ];
	const int power                      = ndp->m_power;
	const double sigma                   = ndp->m_kernel_hyperparameters.empty() ? 0.0 : ndp->m_kernel_hyperparameters[ 0 ];
	const double sig_sq                  = sigma * sigma;

	if (power < 1) {
		FP_ERR( inst, "\nDiagnoseFastPotPowerSpectrum(): Error: Invalid kernel power=%d.\n\n", power );
		return;
	}

	int alpha_offset = 0;
	for (int k = 0; k < kernel_idx; k++)
		alpha_offset += gp.m_sparse_descriptors[ k ].m_n_clusters;
	const double * alpha_k = gp.m_alpha.GetRawPointer_Const() + alpha_offset;

	FastPotKernel kern;
	extract_b2_metadata_and_splines( inst, b2, sigma, power, 256, kern );

	const int nos      = kern.nos;
	const int n_types  = envs.m_n_types;
	const int n_blocks = kern.n_blocks;
	const int n_radial = kern.n_radial;
	const int n_l      = kern.n_l;
	const int n_harm   = kern.n_harmonics;
	const size_t n_bond = (size_t)n_radial * (size_t)n_harm;

	FP_PRINTF( inst, "\n================================================================================\n" );
	FP_PRINTF( inst, "=== FastPot B2 Power=%d Spectrum & Compression Diagnostic (k=%d) ===\n", power, kernel_idx );
	FP_PRINTF( inst, "  sigma=%.6g | nos=%d | D=%d | total_M=%d | threads=%d\n",
		sigma, nos, kern.n_desc, envs.m_n_clusters, fp_max_threads() );

	// Precompute Pass 1 on calib_struc if provided
	const bool has_calib = (calib_struc != nullptr) && (calib_struc->m_noa > 0);
	FastPotNeighborView cview;
	std::vector<double>   sbv_all;
	std::vector<double>   inv_norm_all;
	std::vector<uint64_t> sbv_mask_all;
	std::vector<std::vector<int>> calib_sp_atoms( (size_t)n_types );
	const int na = has_calib ? calib_struc->m_noa : 0;

	if (has_calib) {
		cview = make_flare_neighbor_view( *calib_struc );
		sbv_all.assign( (size_t)na * n_bond, 0.0 );
		inv_norm_all.assign( (size_t)na, 0.0 );
		sbv_mask_all.assign( (size_t)na, 0 );
		const double empty_sq = kEmptyNorm * kEmptyNorm;

		FP_OMP( parallel )
		{
			double R_loc[ kMaxRadN ];
			double Y_loc[ (kMaxRealYL + 1) * (kMaxRealYL + 1) ];
			FP_OMP( for schedule(static) )
			for (int i = 0; i < na; i++) {
				double * sbv_i = sbv_all.data() + (size_t)i * n_bond;
				const int s_i  = cview.species[ i ];
				const int beg  = cview.neigh_offsets[ i ];
				const int end  = cview.neigh_offsets[ i + 1 ];
				uint64_t bmask = 0;
				for (int k = beg; k < end; k++) {
					const int s_n = (cview.neigh_species != nullptr) ? cview.neigh_species[ k ] : cview.species[ cview.neigh_indices[ k ] ];
					const double r = cview.rel_r[ (std::ptrdiff_t)k * cview.rel_stride ];
					if (r > kern.cutoffs[ (size_t)s_i * (size_t)nos + (size_t)s_n ]) continue;
					const int N_sn = kern.nbas_rad[ s_n ];
					if (N_sn == 0) continue;
					const double x = cview.rel_x[ (std::ptrdiff_t)k * cview.rel_stride ];
					const double y = cview.rel_y[ (std::ptrdiff_t)k * cview.rel_stride ];
					const double z = cview.rel_z[ (std::ptrdiff_t)k * cview.rel_stride ];
					const double inv_r = (r > 0.0) ? (1.0 / r) : 0.0;
					kern.spline.eval_vals( s_i, s_n, r, R_loc );
					eval_real_Y_vals( x, y, z, inv_r, kern.lmax, Y_loc );
					double * dst_sp = sbv_i + (size_t)kern.bond_off[ s_n ];
					for (int n = 0; n < N_sn; n++) {
						const double rv = R_loc[ n ];
						double * dst_n  = dst_sp + (size_t)n * (size_t)n_harm;
						for (int h = 0; h < n_harm; h++)
							dst_n[ h ] += rv * Y_loc[ h ];
					}
					bmask |= (uint64_t{ 1 } << s_n);
				}
				sbv_mask_all[ i ] = bmask;
				if (bmask != 0) {
					const double nsq = compute_atom_b2_norm_sq( kern, sbv_i, bmask );
					inv_norm_all[ i ] = (nsq >= empty_sq) ? (1.0 / std::sqrt( nsq )) : 0.0;
				}
			}
		}

		for (int i = 0; i < na; i++) {
			if (inv_norm_all[ i ] == 0.0) continue;
			const int s = cview.species[ i ];
			if ((s >= 0) && (s < n_types))
				calib_sp_atoms[ s ].push_back( i );
		}
	}

	// Precompute original block column indices once
	std::vector<std::vector<int>> blk_orig_cols( (size_t)n_blocks );
	for (int b = 0; b < n_blocks; b++) {
		const B2BlockMeta & bm = kern.b2_blocks[ b ];
		if (bm.n_cols == 0) continue;
		blk_orig_cols[ b ].reserve( (size_t)bm.n_cols );
		const int r1_off = kern.rad_off[ bm.s1 ];
		const int r2_off = kern.rad_off[ bm.s2 ];
		if (bm.s1 == bm.s2) {
			for (int n1 = 0; n1 < bm.N1; n1++)
				for (int n2 = n1; n2 < bm.N1; n2++)
					for (int l = 0; l < n_l; l++)
						blk_orig_cols[ b ].push_back( (int)fp_b2_orig_col( r1_off + n1, r2_off + n2, l, n_radial, n_l ) );
		} else {
			for (int n1 = 0; n1 < bm.N1; n1++)
				for (int n2 = 0; n2 < bm.N2; n2++)
					for (int l = 0; l < n_l; l++)
						blk_orig_cols[ b ].push_back( (int)fp_b2_orig_col( r1_off + n1, r2_off + n2, l, n_radial, n_l ) );
		}
	}

	// Sweep configuration definitions for power >= 2
	struct SweepCfg {
		const char * name;
		int          mode;   // 0=HOSVD full FP32, 1=HOSVD full mix, 2=HOSVD abs_tol, 3=HOSVD tail, 4=ActSub tail
		double       param;
		int          tot_k;
		int          tot_r64;
		int          core3_fp64_sp;
		int          core3_fp32_sp;
		size_t       dual_ram_bytes;
		size_t       core3_ram_bytes;
		double       energy;
		std::vector<double> forces;
	};

	std::vector<SweepCfg> cfgs;
	if (power >= 2) {
		const double tails[ 7 ] = { 0.01, 0.05, 0.20, 0.50, 1.00, 2.00, 5.00 };
		const char * h_names[ 7 ] = {
			"HOSVD  tail<=0.01", "HOSVD  tail<=0.05", "HOSVD  tail<=0.20",
			"HOSVD  tail<=0.50", "HOSVD  tail<=1.00", "HOSVD  tail<=2.00", "HOSVD  tail<=5.00"
		};
		const char * a_names[ 7 ] = {
			"ActSub tail<=0.01", "ActSub tail<=0.05", "ActSub tail<=0.20",
			"ActSub tail<=0.50", "ActSub tail<=1.00", "ActSub tail<=2.00", "ActSub tail<=5.00"
		};
		cfgs.push_back( { "HOSVD  full (FP32 only)",  0, 0.0,   0, 0, 0, 0, 0, 0, 0.0, {} } );
		cfgs.push_back( { "HOSVD  full (FP64h+32t)",  1, 0.0,   0, 0, 0, 0, 0, 0, 0.0, {} } );
		cfgs.push_back( { "HOSVD  sig>1e-4 (mix)",    2, 1e-4,  0, 0, 0, 0, 0, 0, 0.0, {} } );
		cfgs.push_back( { "HOSVD  sig>1e-3 (mix)",    2, 1e-3,  0, 0, 0, 0, 0, 0, 0.0, {} } );
		for (int i = 0; i < 7; i++)
			cfgs.push_back( { h_names[ i ], 3, tails[ i ], 0, 0, 0, 0, 0, 0, 0.0, {} } );
		for (int i = 0; i < 7; i++)
			cfgs.push_back( { a_names[ i ], 4, tails[ i ], 0, 0, 0, 0, 0, 0, 0.0, {} } );
		if (has_calib) {
			for (size_t c = 0; c < cfgs.size(); c++)
				cfgs[ c ].forces.assign( (size_t)na * 3, 0.0 );
		}
	}

	double ref_energy = 0.0;
	std::vector<double> ref_forces( has_calib ? ((size_t)na * 3) : 0, 0.0 );
	double lin_energy = 0.0;
	std::vector<double> lin_forces( (has_calib && (power == 1)) ? ((size_t)na * 3) : 0, 0.0 );

	size_t tot_blk_sparse_bytes = 0;
	size_t tot_dense_act_bytes  = 0;
	int    tot_valid_M          = 0;

	// Per-species analysis loop
	for (int s = 0; s < n_types; s++) {
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & E = envs.m_descriptors[ s ];
			const CPKCustomFloat_DescVals * E_ptr = E.GetRawPointer_CM_Const();
		#else
			const CPKLAMatrixD & E = envs.m_descriptors[ s ];
			const double * E_ptr = E.GetRawPointer_CM_Const();
		#endif

		const int n_sp = E.GetRows();
		const int n_c  = E.GetCols();
		if ((n_sp == 0) || (n_c != kern.n_desc))
			continue;

		const int c_sparse = envs.m_cumulative_type_count[ s ];
		const double * en  = envs.m_descriptor_norms[ s ].GetRawPointer_Const();
		std::vector<int>    valid_rows;
		std::vector<double> inv_ni, a_vec;
		double max_abs_a = 0.0;
		for (int i = 0; i < n_sp; i++) {
			if (en[ i ] >= kEmptyNorm) {
				valid_rows.push_back( i );
				inv_ni.push_back( 1.0 / en[ i ] );
				const double ai = sig_sq * alpha_k[ c_sparse + i ];
				a_vec.push_back( ai );
				if (std::fabs( ai ) > max_abs_a) max_abs_a = std::fabs( ai );
			}
		}

		const int M = (int)valid_rows.size();
		if (M == 0)
			continue;
		tot_valid_M += M;

		// Detect active blocks & exact block-row fill factor
		const size_t ld_E = (size_t)n_sp;
		std::vector<int> blk_mb( (size_t)n_blocks, 0 );
		FP_OMP( parallel for schedule(dynamic, 1) )
		for (int b = 0; b < n_blocks; b++) {
			const int nc = kern.b2_blocks[ b ].n_cols;
			if (nc == 0) continue;
			std::vector<uint8_t> rnz( (size_t)M, 0 );
			for (int c = 0; c < nc; c++) {
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKCustomFloat_DescVals * src = E_ptr + (size_t)blk_orig_cols[ b ][ c ] * ld_E;
					for (int v = 0; v < M; v++)
						if ((double)src[ valid_rows[ v ] ] != 0.0) rnz[ v ] = 1;
				#else
					const double * src = E_ptr + (size_t)blk_orig_cols[ b ][ c ] * ld_E;
					for (int v = 0; v < M; v++)
						if (src[ valid_rows[ v ] ] != 0.0) rnz[ v ] = 1;
				#endif
			}
			int mb = 0;
			for (int v = 0; v < M; v++) mb += (int)rnz[ v ];
			blk_mb[ b ] = mb;
		}

		std::vector<int> active_blocks, blk_row_off;
		blk_row_off.push_back( 0 );
		size_t sp_blk_elems = 0;
		for (int b = 0; b < n_blocks; b++) {
			if (blk_mb[ b ] > 0) {
				active_blocks.push_back( b );
				blk_row_off.push_back( blk_row_off.back() + kern.b2_blocks[ b ].n_cols );
				sp_blk_elems += (size_t)blk_mb[ b ] * (size_t)kern.b2_blocks[ b ].n_cols;
			}
		}

		const int d_act     = blk_row_off.back();
		const int n_act_blk = (int)active_blocks.size();
		if (d_act == 0)
			continue;

		const size_t sp_dense_elems = (size_t)d_act * (size_t)M;
		const double fill_frac      = (double)sp_blk_elems / (double)sp_dense_elems;
		tot_blk_sparse_bytes       += sp_blk_elems * sizeof(double);
		tot_dense_act_bytes        += sp_dense_elems * sizeof(double);

		// Assemble E_hat (d_act x M)
		Eigen::MatrixXd E_hat( d_act, M );
		FP_OMP( parallel for schedule(dynamic, 1) )
		for (int bi = 0; bi < n_act_blk; bi++) {
			const int b    = active_blocks[ bi ];
			const int row0 = blk_row_off[ bi ];
			const int nc   = kern.b2_blocks[ b ].n_cols;
			for (int c = 0; c < nc; c++) {
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKCustomFloat_DescVals * src = E_ptr + (size_t)blk_orig_cols[ b ][ c ] * ld_E;
					for (int v = 0; v < M; v++)
						E_hat( row0 + c, v ) = (double)src[ valid_rows[ v ] ] * inv_ni[ v ];
				#else
					const double * src = E_ptr + (size_t)blk_orig_cols[ b ][ c ] * ld_E;
					for (int v = 0; v < M; v++)
						E_hat( row0 + c, v ) = src[ valid_rows[ v ] ] * inv_ni[ v ];
				#endif
			}
		}

		// Assemble compact normalized test descriptors S_hat (d_act x n_st) on calib_struc
		const std::vector<int> & atoms_s = calib_sp_atoms[ s ];
		const int n_st = has_calib ? (int)atoms_s.size() : 0;
		Eigen::MatrixXd S_hat;
		Eigen::MatrixXf S_hat_f;
		if (n_st > 0) {
			S_hat.setZero( d_act, n_st );
			for (int bi = 0; bi < n_act_blk; bi++) {
				const B2BlockMeta & bm = kern.b2_blocks[ active_blocks[ bi ] ];
				const int row0 = blk_row_off[ bi ];
				std::vector<int> blk_atoms;
				std::vector<int> blk_pos;
				const uint64_t bit1 = uint64_t{ 1 } << bm.s1;
				const uint64_t bit2 = uint64_t{ 1 } << bm.s2;
				for (int j = 0; j < n_st; j++) {
					const uint64_t m = sbv_mask_all[ atoms_s[ j ] ];
					if ((m & bit1) && (m & bit2)) {
						blk_atoms.push_back( atoms_s[ j ] );
						blk_pos.push_back( j );
					}
				}
				if (blk_atoms.empty()) continue;
				std::vector<double> tile( (size_t)bm.n_cols * blk_atoms.size(), 0.0 );
				build_b2_block_s_tile( kern, bm, sbv_all.data(), n_bond, inv_norm_all.data(),
					blk_atoms.data(), (int)blk_atoms.size(), tile.data(), (size_t)bm.n_cols );
				for (size_t jj = 0; jj < blk_atoms.size(); jj++) {
					std::memcpy( S_hat.col( blk_pos[ jj ] ).data() + row0,
						tile.data() + jj * (size_t)bm.n_cols, (size_t)bm.n_cols * sizeof(double) );
				}
			}
			S_hat_f = S_hat.cast<float>();

			// Exact FP64 dual reference for species s
			Eigen::MatrixXd U_ref( M, n_st );
			fp_gemm_d( true, false, M, n_st, d_act, 1.0, E_hat.data(), d_act, S_hat.data(), d_act, 0.0, U_ref.data(), M );
			Eigen::MatrixXd W_ref( M, n_st );
			std::vector<double> e_ref_s( (size_t)n_st, 0.0 ), c2_ref_s( (size_t)n_st, 0.0 );
			const double dp = (double)power;
			for (int j = 0; j < n_st; j++) {
				const double inr = inv_norm_all[ atoms_s[ j ] ];
				double es = 0.0;
				const double * uc = U_ref.col( j ).data();
				double * wc       = W_ref.col( j ).data();
				for (int i = 0; i < M; i++) {
					const double u    = uc[ i ];
					const double upm1 = fp_diag_ipow( u, power - 1 );
					const double au   = a_vec[ i ] * upm1;
					es      += au * u;
					wc[ i ]  = (dp * inr) * au;
				}
				e_ref_s[ j ]  = es;
				c2_ref_s[ j ] = (dp * inr * inr) * es;
			}
			Eigen::MatrixXd V_ref( d_act, n_st );
			fp_gemm_d( false, false, d_act, n_st, M, 1.0, E_hat.data(), d_act, W_ref.data(), M, 0.0, V_ref.data(), d_act );
			fp_diag_accum_species_ef( kern, cview, active_blocks, blk_row_off, atoms_s,
				sbv_all.data(), sbv_mask_all.data(), e_ref_s.data(), c2_ref_s.data(), V_ref,
				ref_energy, ref_forces );
		}

		// Special case: power == 1 (LinearW exact single-vector collapse)
		if (power == 1) {
			Eigen::VectorXd a_eig = Eigen::Map<const Eigen::VectorXd>( a_vec.data(), M );
			Eigen::VectorXd w_vec = E_hat * a_eig;
			FP_PRINTF( inst, "  sp=%d (M=%4d, D_act=%5d, blks=%2d, fill=%.1f%%, |a|_max=%.2e): LinearW ||w||=%.3e (RAM=%.2f KB)\n",
				s, M, d_act, n_act_blk, 100.0 * fill_frac, max_abs_a, w_vec.norm(),
				(double)d_act * sizeof(double) / 1024.0 );
			if (n_st > 0) {
				std::vector<double> e_l( (size_t)n_st, 0.0 ), c2_l( (size_t)n_st, 0.0 );
				Eigen::MatrixXd V_l( d_act, n_st );
				for (int j = 0; j < n_st; j++) {
					const double inr = inv_norm_all[ atoms_s[ j ] ];
					const double ej  = w_vec.dot( S_hat.col( j ) );
					e_l[ j ]  = ej;
					c2_l[ j ] = (inr * inr) * ej;
					V_l.col( j ) = inr * w_vec;
				}
				fp_diag_accum_species_ef( kern, cview, active_blocks, blk_row_off, atoms_s,
					sbv_all.data(), sbv_mask_all.data(), e_l.data(), c2_l.data(), V_l,
					lin_energy, lin_forces );
			}
			continue;
		}

		// Thin QR reduction: E_hat = Q_qr * R (or Q_qr = I, R = E_hat when d_act <= M)
		const bool use_qr = (d_act > M);
		const int r       = use_qr ? M : d_act;
		Eigen::MatrixXd Q_qr;
		Eigen::MatrixXd R;

		if (!use_qr) {
			R = std::move( E_hat );
		} else {
			R = Eigen::MatrixXd::Zero( M, M );
			#ifdef CXF_FASTPOT_USE_LAPACKE
				Q_qr = std::move( E_hat );
				std::vector<double> tau( (size_t)M, 0.0 );
				LAPACKE_dgeqrf( LAPACK_COL_MAJOR, (lapack_int)d_act, (lapack_int)M, Q_qr.data(), (lapack_int)d_act, tau.data() );
				for (int c = 0; c < M; c++)
					std::memcpy( R.col( c ).data(), Q_qr.col( c ).data(), (size_t)(c + 1) * sizeof(double) );
				LAPACKE_dorgqr( LAPACK_COL_MAJOR, (lapack_int)d_act, (lapack_int)M, (lapack_int)M, Q_qr.data(), (lapack_int)d_act, tau.data() );
			#else
				Eigen::HouseholderQR<Eigen::MatrixXd> qr( E_hat );
				R.triangularView<Eigen::Upper>() = qr.matrixQR().topRows( M ).triangularView<Eigen::Upper>();
				Q_qr = qr.householderQ() * Eigen::MatrixXd::Identity( d_act, M );
			#endif
		}

		// Compute exact Mode-1 HOSVD (V_hosvd, sig_hosvd) and Active Subspace (V_as, s_as)
		Eigen::MatrixXd V_hosvd( r, r ), V_as( r, r );
		std::vector<double> sig_hosvd( (size_t)r, 0.0 ), s_as( (size_t)r, 0.0 );
		constexpr double eps_ood = 1.0e-3;

		if (power == 2) {
			Eigen::MatrixXd Ra = R;
			for (int i = 0; i < M; i++) Ra.col( i ) *= a_vec[ i ];
			Eigen::MatrixXd B( r, r );
			fp_gemm_d( false, true, r, r, M, 1.0, Ra.data(), r, R.data(), r, 0.0, B.data(), r );
			B = 0.5 * (B + B.transpose());

			Eigen::MatrixXd V_raw;
			std::vector<double> ev_raw;
			fp_diag_sym_eig( B, V_raw, ev_raw );
			std::vector<int> ord( (size_t)r );
			std::iota( ord.begin(), ord.end(), 0 );
			std::sort( ord.begin(), ord.end(), [&]( const int i, const int j ) {
				return std::fabs( ev_raw[ i ] ) > std::fabs( ev_raw[ j ] );
			} );
			for (int m = 0; m < r; m++) {
				sig_hosvd[ m ]   = std::fabs( ev_raw[ ord[ m ] ] );
				V_hosvd.col( m ) = V_raw.col( ord[ m ] );
			}

			Eigen::MatrixXd H( r, M );
			fp_gemm_d( false, false, r, M, r, 2.0, B.data(), r, R.data(), r, 0.0, H.data(), r );
			Eigen::MatrixXd S_as( r, r );
			fp_gemm_d( false, true, r, r, M, 1.0 / (double)M, H.data(), r, H.data(), r, 0.0, S_as.data(), r );
			fp_gemm_d( false, true, r, r, r, 4.0 * eps_ood * eps_ood, B.data(), r, B.data(), r, 1.0, S_as.data(), r );
			S_as = 0.5 * (S_as + S_as.transpose());

			Eigen::MatrixXd Vas_raw;
			std::vector<double> evas_raw;
			fp_diag_sym_eig( S_as, Vas_raw, evas_raw );
			for (int m = 0; m < r; m++) {
				const int src = r - 1 - m;
				s_as[ m ]     = (evas_raw[ src ] > 0.0) ? std::sqrt( evas_raw[ src ] ) : 0.0;
				V_as.col( m ) = Vas_raw.col( src );
			}
		} else {
			// G = R^T * R (M x M), K = G^{o(power-1)} (PSD by Schur product theorem)
			Eigen::MatrixXd G( M, M );
			fp_gemm_d( true, false, M, M, r, 1.0, R.data(), r, R.data(), r, 0.0, G.data(), M );
			G = 0.5 * (G + G.transpose());

			Eigen::MatrixXd K( M, M );
			for (int j = 0; j < M; j++) {
				const double * gc = G.col( j ).data();
				double * kc       = K.col( j ).data();
				for (int i = 0; i < M; i++)
					kc[ i ] = fp_diag_ipow( gc[ i ], power - 1 );
			}

			Eigen::MatrixXd W_k;
			std::vector<double> mu_k;
			fp_diag_sym_eig( K, W_k, mu_k );
			for (int j = 0; j < M; j++) {
				const double sc = (mu_k[ j ] > 0.0) ? std::sqrt( mu_k[ j ] ) : 0.0;
				W_k.col( j ) *= sc;
			}

			// Linear-cancellation factor A = (R * diag(a)) * F
			Eigen::MatrixXd Ra = R;
			for (int i = 0; i < M; i++) Ra.col( i ) *= a_vec[ i ];
			Eigen::MatrixXd A( r, M );
			fp_gemm_d( false, false, r, M, M, 1.0, Ra.data(), r, W_k.data(), M, 0.0, A.data(), r );

			Eigen::MatrixXd AAt( r, r );
			fp_gemm_d( false, true, r, r, M, 1.0, A.data(), r, A.data(), r, 0.0, AAt.data(), r );

			fp_diag_thin_svd_u( A, V_hosvd, sig_hosvd );

			// Active-Subspace gradients H = R * W_grad with W_grad(i,j) = power * a_i * G(i,j)^(power-1)
			const double dp = (double)power;
			for (int j = 0; j < M; j++) {
				const double * gc = G.col( j ).data();
				double * kc       = K.col( j ).data();
				for (int i = 0; i < M; i++)
					kc[ i ] = (dp * a_vec[ i ]) * fp_diag_ipow( gc[ i ], power - 1 );
			}
			Eigen::MatrixXd H( r, M );
			fp_gemm_d( false, false, r, M, M, 1.0, R.data(), r, K.data(), M, 0.0, H.data(), r );

			Eigen::MatrixXd S_as( r, r );
			fp_gemm_d( false, true, r, r, M, 1.0 / (double)M, H.data(), r, H.data(), r, 0.0, S_as.data(), r );
			const double ood_w = (eps_ood * dp) * (eps_ood * dp);
			S_as.noalias() += ood_w * AAt;
			S_as = 0.5 * (S_as + S_as.transpose());

			Eigen::MatrixXd Vas_raw;
			std::vector<double> evas_raw;
			fp_diag_sym_eig( S_as, Vas_raw, evas_raw );
			for (int m = 0; m < r; m++) {
				const int src = r - 1 - m;
				s_as[ m ]     = (evas_raw[ src ] > 0.0) ? std::sqrt( evas_raw[ src ] ) : 0.0;
				V_as.col( m ) = Vas_raw.col( src );
			}
		}

		const double hess_mult = (double)(power * (power - 1));
		const int n_h64 = std::min( 64, fp_diag_count_gt( sig_hosvd, 100.0 / hess_mult ) );
		auto at_val = []( const std::vector<double> & v, const int idx ) -> double {
			return (idx < (int)v.size()) ? v[ idx ] : 0.0;
		};

		FP_PRINTF( inst, "  sp=%d (M=%4d, D_act=%5d, blks=%2d, fill=%.1f%%, BlkE=%.1f MB, |a|_max=%.2e, r64=%2d):\n",
			s, M, d_act, n_act_blk, 100.0 * fill_frac,
			(double)(sp_blk_elems * sizeof(double)) / (1024.0 * 1024.0), max_abs_a, n_h64 );
		FP_PRINTF( inst, "    HOSVD  rank(sig>tau): 1e-1:%4d  1e-2:%4d  1e-3:%4d  1e-4:%4d  1e-5:%4d | sig[0,25,50,100,200]=%.2e,%.2e,%.2e,%.2e,%.2e\n",
			fp_diag_count_gt( sig_hosvd, 1e-1 ), fp_diag_count_gt( sig_hosvd, 1e-2 ),
			fp_diag_count_gt( sig_hosvd, 1e-3 ), fp_diag_count_gt( sig_hosvd, 1e-4 ),
			fp_diag_count_gt( sig_hosvd, 1e-5 ),
			at_val( sig_hosvd, 0 ), at_val( sig_hosvd, 25 ), at_val( sig_hosvd, 50 ),
			at_val( sig_hosvd, 100 ), at_val( sig_hosvd, 200 ) );
		FP_PRINTF( inst, "    ActSub rank(s_m>tau): 1e-1:%4d  1e-2:%4d  1e-3:%4d  1e-4:%4d  (core3 lim: k<%d/%d) | s[0,25,50,100,200]=%.2e,%.2e,%.2e,%.2e,%.2e\n",
			fp_diag_count_gt( s_as, 1e-1 ), fp_diag_count_gt( s_as, 1e-2 ),
			fp_diag_count_gt( s_as, 1e-3 ), fp_diag_count_gt( s_as, 1e-4 ),
			(int)std::sqrt( 4.0 * (double)M ), (int)std::sqrt( 8.0 * (double)M ),
			at_val( s_as, 0 ), at_val( s_as, 25 ), at_val( s_as, 50 ),
			at_val( s_as, 100 ), at_val( s_as, 200 ) );

		// Precompute full spatial bases U (d_act x r) & C^T (M x r) for calib_struc sweep
		Eigen::MatrixXd U_h, U_a, CT_h, CT_a;
		Eigen::MatrixXf U_hf, U_af;
		if (n_st > 0) {
			if (use_qr) {
				U_h.resize( d_act, r );
				U_a.resize( d_act, r );
				fp_gemm_d( false, false, d_act, r, r, 1.0, Q_qr.data(), d_act, V_hosvd.data(), r, 0.0, U_h.data(), d_act );
				fp_gemm_d( false, false, d_act, r, r, 1.0, Q_qr.data(), d_act, V_as.data(),    r, 0.0, U_a.data(), d_act );
			} else {
				U_h = V_hosvd;
				U_a = V_as;
			}
			U_hf = U_h.cast<float>();
			U_af = U_a.cast<float>();
			CT_h.resize( M, r );
			CT_a.resize( M, r );
			fp_gemm_d( true, false, M, r, r, 1.0, R.data(), r, V_hosvd.data(), r, 0.0, CT_h.data(), M );
			fp_gemm_d( true, false, M, r, r, 1.0, R.data(), r, V_as.data(),    r, 0.0, CT_a.data(), M );
		}

		// Evaluate all sweep configurations for species s
		for (size_t ci = 0; ci < cfgs.size(); ci++) {
			SweepCfg & cfg = cfgs[ ci ];
			const bool is_as = (cfg.mode == 4);
			int k = r;
			int r64 = 0;

			if (cfg.mode == 0) {
				k = r; r64 = 0;
			} else if (cfg.mode == 1) {
				k = r; r64 = n_h64;
			} else if (cfg.mode == 2) {
				k   = std::max( 1, fp_diag_count_gt( sig_hosvd, cfg.param ) );
				r64 = std::min( k, n_h64 );
			} else if (cfg.mode == 3) {
				k   = fp_diag_rank_for_tail( sig_hosvd, cfg.param );
				r64 = std::min( k, n_h64 );
			} else {
				k   = fp_diag_rank_for_tail( s_as, cfg.param );
				r64 = std::min( k, std::min( 64, fp_diag_count_gt( s_as, 100.0 ) ) );
			}

			const int r32 = k - r64;
			cfg.tot_k   += k;
			cfg.tot_r64 += r64;
			const size_t u_bytes = (size_t)d_act * ((size_t)r64 * sizeof(double) + (size_t)r32 * sizeof(float));
			const size_t c_bytes = (size_t)k * (size_t)M * sizeof(double);
			cfg.dual_ram_bytes += u_bytes + c_bytes;

			if (power == 3) {
				const bool ok64 = ((int64_t)k * (int64_t)k < 4LL * (int64_t)M);
				const bool ok32 = ((int64_t)k * (int64_t)k < 8LL * (int64_t)M);
				if (ok64) cfg.core3_fp64_sp++;
				if (ok32) cfg.core3_fp32_sp++;
				const size_t g_bytes = ok32
					? ((size_t)k * ((size_t)k * (size_t)(k + 1) / 2) * (ok64 ? sizeof(double) : sizeof(float)))
					: c_bytes;
				cfg.core3_ram_bytes += u_bytes + g_bytes;
			}

			if (n_st <= 0)
				continue;

			const Eigen::MatrixXd & U_use  = is_as ? U_a  : U_h;
			const Eigen::MatrixXf & Uf_use = is_as ? U_af : U_hf;
			const Eigen::MatrixXd & CT_use = is_as ? CT_a : CT_h;

			// Pass 2a: Z_k = U64^T * S64 + U32^T * S32
			Eigen::MatrixXd Z_k( k, n_st );
			if (r64 > 0) {
				fp_gemm_d( true, false, r64, n_st, d_act, 1.0, U_use.data(), d_act, S_hat.data(), d_act, 0.0, Z_k.data(), k );
			}
			if (r32 > 0) {
				Eigen::MatrixXf Z32( r32, n_st );
				fp_gemm_s( true, false, r32, n_st, d_act, 1.0f, Uf_use.data() + (size_t)r64 * (size_t)d_act, d_act,
					S_hat_f.data(), d_act, 0.0f, Z32.data(), r32 );
				for (int j = 0; j < n_st; j++)
					for (int m = 0; m < r32; m++)
						Z_k( r64 + m, j ) = (double)Z32( m, j );
			}

			// Pass 2b: Exact FP64 dual in k-space
			Eigen::MatrixXd U_dot( M, n_st );
			fp_gemm_d( false, false, M, n_st, k, 1.0, CT_use.data(), M, Z_k.data(), k, 0.0, U_dot.data(), M );
			Eigen::MatrixXd W_k_mat( M, n_st );
			std::vector<double> e_s( (size_t)n_st, 0.0 ), c2_s( (size_t)n_st, 0.0 );
			const double dp = (double)power;
			for (int j = 0; j < n_st; j++) {
				const double inr = inv_norm_all[ atoms_s[ j ] ];
				double es = 0.0;
				const double * uc = U_dot.col( j ).data();
				double * wc       = W_k_mat.col( j ).data();
				for (int i = 0; i < M; i++) {
					const double u    = uc[ i ];
					const double upm1 = fp_diag_ipow( u, power - 1 );
					const double au   = a_vec[ i ] * upm1;
					es      += au * u;
					wc[ i ]  = (dp * inr) * au;
				}
				e_s[ j ]  = es;
				c2_s[ j ] = (dp * inr * inr) * es;
			}
			Eigen::MatrixXd Z_adj( k, n_st );
			fp_gemm_d( true, false, k, n_st, M, 1.0, CT_use.data(), M, W_k_mat.data(), M, 0.0, Z_adj.data(), k );

			// Pass 2c: V_adj = U64 * Z_adj64 + U32 * Z_adj32
			Eigen::MatrixXd V_adj = Eigen::MatrixXd::Zero( d_act, n_st );
			if (r64 > 0) {
				fp_gemm_d( false, false, d_act, n_st, r64, 1.0, U_use.data(), d_act, Z_adj.data(), k, 0.0, V_adj.data(), d_act );
			}
			if (r32 > 0) {
				Eigen::MatrixXf Z32_adj( r32, n_st );
				for (int j = 0; j < n_st; j++)
					for (int m = 0; m < r32; m++)
						Z32_adj( m, j ) = (float)Z_adj( r64 + m, j );
				Eigen::MatrixXf V32( d_act, n_st );
				fp_gemm_s( false, false, d_act, n_st, r32, 1.0f, Uf_use.data() + (size_t)r64 * (size_t)d_act, d_act,
					Z32_adj.data(), r32, 0.0f, V32.data(), d_act );
				V_adj.noalias() += V32.cast<double>();
			}

			fp_diag_accum_species_ef( kern, cview, active_blocks, blk_row_off, atoms_s,
				sbv_all.data(), sbv_mask_all.data(), e_s.data(), c2_s.data(), V_adj,
				cfg.energy, cfg.forces );
		}
	}

	FP_PRINTF( inst, "  Summary: valid_M=%d | BlockSparseE=%.1f MB vs DenseAct=%.1f MB (avg fill=%.1f%%)\n",
		tot_valid_M,
		(double)tot_blk_sparse_bytes / (1024.0 * 1024.0),
		(double)tot_dense_act_bytes / (1024.0 * 1024.0),
		(tot_dense_act_bytes > 0) ? (100.0 * (double)tot_blk_sparse_bytes / (double)tot_dense_act_bytes) : 0.0 );

	if (has_calib) {
		auto report_diff = [&]( const char * label, const double e_a, const std::vector<double> & f_a,
				const double e_b, const double * f_b ) {
			const double de_pa = std::fabs( e_a - e_b ) / (double)na;
			double ssq = 0.0, fmax = 0.0;
			for (int p = 0; p < 3 * na; p++) {
				const double d = std::fabs( f_a[ p ] - f_b[ p ] );
				ssq += d * d;
				if (d > fmax) fmax = d;
			}
			const double frmse = std::sqrt( ssq / (double)(3 * na) );
			FP_PRINTF( inst, "  %-28s | |dE|/at=%.3e | F_RMSE=%.4e | F_max=%.4e\n", label, de_pa, frmse, fmax );
		};

		if (calib_struc->m_mean_efs.GetDim() >= 1 + 3 * na) {
			const double * mefs = calib_struc->m_mean_efs.GetRawPointer_Const();
			double f2 = 0.0;
			for (int p = 0; p < 3 * na; p++) f2 += mefs[ 1 + p ] * mefs[ 1 + p ];
			if ((mefs[ 0 ] != 0.0) || (f2 > 0.0))
				report_diff( "RefDual vs calib.m_mean_efs", ref_energy, ref_forces, mefs[ 0 ], mefs + 1 );
		}

		if (power == 1) {
			report_diff( "LinearW vs RefDual", lin_energy, lin_forces, ref_energy, ref_forces.data() );
		} else {
			FP_PRINTF( inst, "\n  --- Empirical Compression Sweep on calib_struc (N=%d) ---\n", na );
			FP_PRINTF( inst, "  %-24s | %9s | %4s | %8s | %11s | %10s | %10s | %10s\n",
				"Config", "Kept k", "r64", "Dual MB", "Core3(64/32)", "|dE|/at", "F_RMSE", "F_max" );
			for (size_t ci = 0; ci < cfgs.size(); ci++) {
				const SweepCfg & cfg = cfgs[ ci ];
				const double de_pa = std::fabs( cfg.energy - ref_energy ) / (double)na;
				double ssq = 0.0, fmax = 0.0;
				for (int p = 0; p < 3 * na; p++) {
					const double d = std::fabs( cfg.forces[ p ] - ref_forces[ p ] );
					ssq += d * d;
					if (d > fmax) fmax = d;
				}
				const double frmse = std::sqrt( ssq / (double)(3 * na) );
				char c3_str[ 32 ];
				if (power == 3)
					std::snprintf( c3_str, sizeof(c3_str), "%d/%d (%.1fMB)", cfg.core3_fp64_sp, cfg.core3_fp32_sp,
						(double)cfg.core3_ram_bytes / (1024.0 * 1024.0) );
				else
					std::snprintf( c3_str, sizeof(c3_str), "n/a" );
				FP_PRINTF( inst, "  %-24s | %4d (%2.0f%%) | %4d | %8.1f | %11s | %10.3e | %10.4e | %10.4e\n",
					cfg.name, cfg.tot_k, 100.0 * (double)cfg.tot_k / (double)std::max( 1, tot_valid_M ),
					cfg.tot_r64, (double)cfg.dual_ram_bytes / (1024.0 * 1024.0), c3_str, de_pa, frmse, fmax );
			}
		}
	}

	FP_PRINTF( inst, "  Diagnostic completed in %.1f ms.\n", (fp_wtime() - t_all0) * 1e3 );
	FP_PRINTF( inst, "================================================================================\n\n" );
}


#endif // CXF_FASTPOT_WITH_FLARE





#endif




#endif






