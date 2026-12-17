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
######    (c) Omid Shayestehpour, Hossam Elgabarty,               ######
######        Robert Schade, Christian Dressler, Martin Brehm     ######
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



#ifdef PK_NDP_FAST_BRANCH



#include "sparse_gp_fast.h"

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

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>



// Output detailed timing profiles - only works with enabled OpenMP for now
//#define CXF_PROFILE_UNCERT
//#define CXF_PROFILE_PRED
//#define CXF_PROFILE_ENVS_STRUC
//#define CXF_DIAG_B2





// The Eigen include needs to go away here... Work in progress

#ifdef PK_USE_BLAS
	#define EIGEN_USE_BLAS
	#define EIGEN_USE_LAPACKE
#endif

#define EIGEN_MPL2_ONLY

#include "../../contrib/Eigen/Dense"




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




#ifdef __linux__
	#include <sys/mman.h>
#endif





// Anonymous namespace: code which is local to this source file

namespace {


// -----------------------------------------------------------------------------
// 2. Descriptor kind dispatch & error helper
// -----------------------------------------------------------------------------
constexpr double kEmptyThresh = 1.0e-8;




// -----------------------------------------------------------------------------
// 2b. Integer kernel-power helpers (NormalizedDotProduct::m_power >= 1),
// using if constexpr for P = 1..4 and exponentiation-by-squaring for P >= 5 so std::pow is never called in hot loops
// -----------------------------------------------------------------------------
template <typename KernelPtr>
inline int get_ndp_power( const KernelPtr kern ) {

	return static_cast<const CXF_NormalizedDotProduct*>( kern )->m_power;
}




template <int P>
static inline double ipow_fixed( const double u ) noexcept {

	if constexpr (P == 0)
		return 1.0;
	else if constexpr (P == 1)
		return u;
	else if constexpr (P == 2)
		return u * u;
	else if constexpr (P == 3)
		return (u * u) * u;
	else if constexpr (P == 4) {
		const double u2 = u * u;
		return u2 * u2;
	} else {
		const double half = ipow_fixed<P / 2>( u );
		return ((P & 1) != 0) ? ((half * half) * u) : (half * half);
	}
}




static inline double ipow_runtime( const double u, const int p ) noexcept {

	double res  = 1.0;
	double base = u;
	int exp     = p;
	while (exp > 0) {
		if (exp & 1)
			res *= base;
		exp >>= 1;
		if (exp > 0)
			base *= base;
	}
	return res;
}




template <int P>
static inline void fill_ndp_k_col_fixed(
		const double * __restrict d_col,
		const double * __restrict inv_ni,
		const int n_sp,
		const double inv_nj,
		const double sig_sq,
		double * __restrict k_col
) noexcept {

	if constexpr (P == 1) {
		const double s_nj = sig_sq * inv_nj;
		for (int i = 0; i < n_sp; i++)
			k_col[ i ] = (s_nj * inv_ni[ i ]) * d_col[ i ];
	} else if constexpr (P == 2) {
		const double s_nj2 = sig_sq * (inv_nj * inv_nj);
		for (int i = 0; i < n_sp; i++) {
			const double di = d_col[ i ] * inv_ni[ i ];
			k_col[ i ] = s_nj2 * (di * di);
		}
	} else {
		for (int i = 0; i < n_sp; i++) {
			const double u = (d_col[ i ] * inv_ni[ i ]) * inv_nj;
			k_col[ i ] = sig_sq * ipow_fixed<P>( u );
		}
	}
}




static inline void fill_ndp_k_col(
		const double * __restrict d_col,
		const double * __restrict inv_ni,
		const int n_sp,
		const double inv_nj,
		const double sig_sq,
		const int power,
		double * __restrict k_col
) noexcept {

	switch( power ) {

		case 1:
			fill_ndp_k_col_fixed<1>( d_col, inv_ni, n_sp, inv_nj, sig_sq, k_col );
			break;

		case 2:
			fill_ndp_k_col_fixed<2>( d_col, inv_ni, n_sp, inv_nj, sig_sq, k_col );
			break;

		case 3:
			fill_ndp_k_col_fixed<3>( d_col, inv_ni, n_sp, inv_nj, sig_sq, k_col );
			break;

		case 4:
			fill_ndp_k_col_fixed<4>( d_col, inv_ni, n_sp, inv_nj, sig_sq, k_col );
			break;

		default:
			for (int i = 0; i < n_sp; i++) {
				const double u = (d_col[ i ] * inv_ni[ i ]) * inv_nj;
				k_col[ i ] = sig_sq * ipow_runtime( u, power );
			}
			break;
	}
}




template <int P>
static inline void compute_ndp_mean_weights_col_fixed(
		const double * __restrict sa,
		const double * __restrict inv_ni,
		const double * __restrict d_col,
		const int n_sp, const double inv_nj,
		double * __restrict w_col,
		double & energy_j,
		double & f2_coeff_j
) noexcept {

	const double inv_nj2 = inv_nj * inv_nj;
	double sum_e = 0.0;

	if constexpr (P == 1) {
		for (int i = 0; i < n_sp; i++) {
			const double w = (sa[ i ] * inv_ni[ i ]) * inv_nj;
			w_col[ i ] = w;
			sum_e += w * d_col[ i ];
		}
		energy_j   = sum_e;
		f2_coeff_j = sum_e * inv_nj2;
	} else if constexpr (P == 2) {
		const double two_inv_nj2 = 2.0 * inv_nj2;
		for (int i = 0; i < n_sp; i++) {
			const double di = d_col[ i ] * inv_ni[ i ];
			const double sd = sa[ i ] * di;
			w_col[ i ] = (two_inv_nj2 * inv_ni[ i ]) * sd;
			sum_e += sd * di;
		}
		energy_j   = sum_e * inv_nj2;
		f2_coeff_j = two_inv_nj2 * energy_j;
	} else {
		constexpr double dp   = (double)P;
		const double p_inv_nj = dp * inv_nj;
		for (int i = 0; i < n_sp; i++) {
			const double ini   = inv_ni[ i ];
			const double u     = (d_col[ i ] * ini) * inv_nj;
			const double u_pm1 = ipow_fixed<P - 1>( u );
			const double su    = sa[ i ] * u_pm1;
			w_col[ i ] = (p_inv_nj * ini) * su;
			sum_e += su * u;
		}
		energy_j   = sum_e;
		f2_coeff_j = (dp * inv_nj2) * sum_e;
	}
}




static inline void compute_ndp_mean_weights_col(
		const double * __restrict sa,
		const double * __restrict inv_ni,
		const double * __restrict d_col,
		const int n_sp,
		const double inv_nj,
		const int power,
		double * __restrict w_col,
		double & energy_j,
		double & f2_coeff_j
) noexcept {

	switch( power ) {

		case 1:
			compute_ndp_mean_weights_col_fixed<1>( sa, inv_ni, d_col, n_sp, inv_nj, w_col, energy_j, f2_coeff_j );
			break;

		case 2:
			compute_ndp_mean_weights_col_fixed<2>( sa, inv_ni, d_col, n_sp, inv_nj, w_col, energy_j, f2_coeff_j );
			break;

		case 3:
			compute_ndp_mean_weights_col_fixed<3>( sa, inv_ni, d_col, n_sp, inv_nj, w_col, energy_j, f2_coeff_j );
			break;

		case 4:
			compute_ndp_mean_weights_col_fixed<4>( sa, inv_ni, d_col, n_sp, inv_nj, w_col, energy_j, f2_coeff_j );
			break;

		default: {
			const double dp       = (double)power;
			const double inv_nj2  = inv_nj * inv_nj;
			const double p_inv_nj = dp * inv_nj;
			double sum_e = 0.0;
			for (int i = 0; i < n_sp; i++) {
				const double ini   = inv_ni[ i ];
				const double u     = (d_col[ i ] * ini) * inv_nj;
				const double u_pm1 = ipow_runtime( u, power - 1 );
				const double su    = sa[ i ] * u_pm1;
				w_col[ i ] = (p_inv_nj * ini) * su;
				sum_e += su * u;
			}
			energy_j   = sum_e;
			f2_coeff_j = (dp * inv_nj2) * sum_e;
			break;
		}
	}
}




enum class DescKind { Unknown = 0, B1, B2, B3 };




inline DescKind parse_desc_kind( const std::string & name ) {

	if (strcmp_nocase( name.c_str(), "B1" ) == 0)
		return DescKind::B1;

	if (strcmp_nocase( name.c_str(), "B2" ) == 0)
		return DescKind::B2;

	if (strcmp_nocase( name.c_str(), "B3" ) == 0)
		return DescKind::B3;

	return DescKind::Unknown;
}





// -----------------------------------------------------------------------------
// 3. 64-byte aligned, hugepage-backed reusable scratch buffer (movable)
// -----------------------------------------------------------------------------
struct UninitializedAlignedBuffer {

	explicit UninitializedAlignedBuffer( CPKInstance & inst ) : m_IN( inst ), m_ptr( nullptr ), m_cap( 0 )
		#ifdef PK_MEMLOG
			, m_iMemLogID( PK_MEMLOG_FAST_Work_Buf )
		#endif
	{
	}


	UninitializedAlignedBuffer( CPKInstance & inst, CPKMemLogID id ) : m_IN( inst ), m_ptr( nullptr ), m_cap( 0 )
		#ifdef PK_MEMLOG
			, m_iMemLogID( id.m_iID )
		#endif
	{
		#ifndef PK_MEMLOG
			UNUSED( id );
		#endif
	}


	~UninitializedAlignedBuffer() {
		release();
	}


	UninitializedAlignedBuffer( const UninitializedAlignedBuffer & ) = delete;


	UninitializedAlignedBuffer & operator = ( const UninitializedAlignedBuffer & ) = delete;



	UninitializedAlignedBuffer( UninitializedAlignedBuffer && other ) noexcept
			: m_IN( other.m_IN ), m_ptr( other.m_ptr ), m_cap( other.m_cap )
		#ifdef PK_MEMLOG
			, m_iMemLogID( other.m_iMemLogID )
		#endif
	{
		other.m_ptr = nullptr;
		other.m_cap = 0;
		#ifdef PK_MEMLOG
			other.m_iMemLogID = PK_MEMLOG_FAST_Work_Buf;
		#endif
	}



	UninitializedAlignedBuffer & operator = ( UninitializedAlignedBuffer && other ) noexcept {
		if (this != &other) {
			release();
			m_ptr = other.m_ptr;
			m_cap = other.m_cap;
			PK_MEMLOG_FREE_VAR( other.m_iMemLogID, other.m_cap*sizeof(double) );
			other.m_ptr = nullptr;
			other.m_cap = 0;
			PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, m_cap*sizeof(double) );
		}
		return *this;
	}



	void release() {
		if (m_ptr) {
			PK_MEMLOG_FREE_VAR( m_iMemLogID, m_cap*sizeof(double) );
			::operator delete( m_ptr, std::align_val_t{64} );
			m_ptr = nullptr;
			m_cap = 0;
		}
	}



	double* ensure( size_t needed ) {
		if (needed > m_cap) {
			release();
			m_cap = needed + needed / 4;
			const size_t bytes = m_cap * sizeof(double);
			m_ptr = (double*)::operator new( bytes, std::align_val_t{64} );
			#ifdef __linux__
				if (bytes >= 2 * 1024 * 1024)
					madvise( m_ptr, bytes, MADV_HUGEPAGE );
			#endif
			PK_MEMLOG_ALLOCATE_VAR( m_iMemLogID, m_cap*sizeof(double) );
		}
		return m_ptr;
	}


	/*************************************************************************/


	CPKInstance & m_IN;
	double *m_ptr;
	size_t m_cap;
	#ifdef PK_MEMLOG
		int m_iMemLogID;
	#endif
};




// -----------------------------------------------------------------------------
// 4. Species-block lower-triangular L_inv cache (descriptor-agnostic, multi-kernel)
// -----------------------------------------------------------------------------
struct LInvSpeciesCache {

	struct RowStrip {
		int r0    = 0; // starting row in species block
		int mr    = 0; // strip height (<= MB)
		int k_len = 0; // active columns = r0 + mr (lower-triangular)
		Eigen::MatrixXd L_strip; // (mr x k_len), column-major
	};



	struct SpeciesBlock {
		int n_sparse = 0;
		std::vector<RowStrip> strips;
	};



	struct KernelBlock {
		bool is_block_lower_tri = true;
		int n_types    = 0;
		int n_clusters = 0;
		std::vector<int> c_sparse;
		std::vector<SpeciesBlock> by_species;
		Eigen::MatrixXd dense_fallback; // empty unless !is_block_lower_tri
	};



	explicit LInvSpeciesCache( CPKInstance & inst ) : m_IN( inst ), m_size( 0 ) {
	}


	~LInvSpeciesCache() {
		if (m_size != 0) {
			PK_MEMLOG_FREE_VAR( PK_MEMLOG_FAST_LInv_Cache, m_size );
			m_size = 0;
		}
	}



	void clear() {
		by_kernel.clear();
		if (m_size != 0) {
			PK_MEMLOG_FREE_VAR( PK_MEMLOG_FAST_LInv_Cache, m_size );
			m_size = 0;
		}
	}



	void build( const CPKLAMatrixD & L_inv, const std::vector<CXF_ClusterDescriptor> & sparse_descriptors ) {

		PK_TIMER_START_3( XFLARE_FNDP_BuildLInvCache );

		if (m_size != 0) {
			PK_MEMLOG_FREE_VAR( PK_MEMLOG_FAST_LInv_Cache, m_size );
			m_size = 0;
		}

		const Eigen::MatrixXd & L_map = *(Eigen::MatrixXd*)L_inv.GetEigenMatrix_Const();
		const int n_kernels = (int)sparse_descriptors.size();
		by_kernel.clear();
		by_kernel.resize( n_kernels );

		int sparse_offset = 0;

		for (int k = 0; k < n_kernels; k++) {

			LInvSpeciesCache::KernelBlock & kb = by_kernel[ k ];
			const CXF_ClusterDescriptor & envs = sparse_descriptors[ k ];
			kb.n_types    = envs.m_n_types;
			kb.n_clusters = envs.m_n_clusters;
			kb.c_sparse.resize( kb.n_types );
			kb.by_species.resize( kb.n_types );

			if ((sparse_offset + kb.n_clusters > L_map.rows()) ||
				(sparse_offset + kb.n_clusters > L_map.cols())) {
				m_IN.pkiprintf_err( "\nLInvSpeciesCache::build(): Error: L_inv dimensions smaller than total sparse cluster count.\n\n" );
				PKABORT;
			}

			std::vector<int> row_species( kb.n_clusters, -1 );
			for (int s = 0; s < kb.n_types; s++) {
				const int cs = envs.m_cumulative_type_count[ s ];
				const int ns = envs.m_n_clusters_by_type[ s ];
				kb.c_sparse[ s ] = cs;
				kb.by_species[ s ].n_sparse = ns;
				for (int r = 0; r < ns; r++)
					row_species[ cs + r ] = s;
			}

			// One-time safety check (< 1 ms): confirm species-block lower-triangularity
			double max_outside = 0.0;

			PK_PRAGMA_OMP( "omp parallel for reduction(max:max_outside) schedule(static)" )
			for (int col = 0; col < kb.n_clusters; col++) {
				const int sp_c = row_species[ col ];
				const double * col_ptr = L_map.col( sparse_offset + col ).data() + sparse_offset;
				for (int row = 0; row < kb.n_clusters; row++) {
					if ((row < col) || (row_species[ row ] != sp_c)) {
						const double v = std::abs( col_ptr[ row ] );
						if (v > max_outside)
							max_outside = v;
					}
				}
			}

			if (max_outside > 1.0e-14) {
				kb.is_block_lower_tri = false;
				kb.dense_fallback = L_map.block( sparse_offset, sparse_offset, kb.n_clusters, kb.n_clusters );
				m_size += (size_t)kb.n_clusters * kb.n_clusters * sizeof(double);
				sparse_offset += kb.n_clusters;
				continue;
			}

			kb.is_block_lower_tri = true;

			for (int s = 0; s < kb.n_types; s++) {

				LInvSpeciesCache::SpeciesBlock & sb = kb.by_species[ s ];
				const int ns = sb.n_sparse;

				if (ns == 0)
					continue;

				const int g0 = sparse_offset + kb.c_sparse[ s ];
				const int n_strips = (ns + MB - 1) / MB;
				sb.strips.resize( n_strips );

				PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
				for (int st = 0; st < n_strips; st++) {

					RowStrip & rs = sb.strips[ st ];
					rs.r0    = st * MB;
					rs.mr    = std::min( MB, ns - rs.r0 );
					rs.k_len = rs.r0 + rs.mr;
					rs.L_strip.setZero( rs.mr, rs.k_len );

					for (int c = 0; c < rs.k_len; c++) {
						const int r_start = std::max( 0, c - rs.r0 );
						const double *src = L_map.col( g0 + c ).data() + g0 + rs.r0 + r_start;
						double *dst       = rs.L_strip.col( c ).data() + r_start;
						std::memcpy( dst, src, (size_t)(rs.mr - r_start) * sizeof(double) );
					}
				}

				// Summed here, not in the parallel loop, to avoid a race on m_size
				for (int st = 0; st < n_strips; st++)
					m_size += (size_t)sb.strips[ st ].L_strip.size() * sizeof(double);
			}

			sparse_offset += kb.n_clusters;
		}

		if (m_size != 0) {
			PK_MEMLOG_ALLOCATE_VAR( PK_MEMLOG_FAST_LInv_Cache, m_size );
		}

		PK_TIMER_STOP_3( XFLARE_FNDP_BuildLInvCache );
	}


	/****************************************************************************/


	CPKInstance & m_IN;

	static constexpr int MB = 128; // row-strip height (~32-48 KB Q_strip in L1/L2)

	std::vector<KernelBlock> by_kernel;

	size_t m_size;

};




// -----------------------------------------------------------------------------
// 5. Per-kernel dot-product slot & shared transient workspace
// -----------------------------------------------------------------------------
struct KernelDotSlot {


	explicit KernelDotSlot( CPKInstance & inst ) : m_IN( inst ), dot_buf( inst, (CPKMemLogID)PK_MEMLOG_FAST_Dot_Cache ) {
	}


	void invalidate() {
		valid = false;
	}


	// Safety check when reuse_dot == true
	bool matches_structure( const CXF_DescriptorValues & struc ) const {

		if (!valid || (cached_n_atoms != struc.m_n_atoms))
			return false;
		if (cached_n_types != (int)struc.m_n_clusters_by_type.size())
			return false;
		for (int s = 0; s < cached_n_types; s++)
			if (cached_n_struc[ s ] != struc.m_n_clusters_by_type[ s ])
				return false;
		return true;
	}


	/****************************************************************/


	CPKInstance & m_IN;

	UninitializedAlignedBuffer dot_buf; // column-major (n_sparse x n_struc) per species

	bool valid = false;
	int cached_n_atoms = 0;
	int cached_n_types = 0;
	size_t cached_total_dot = 0;
	std::vector<int> cached_n_sparse;
	std::vector<int> cached_n_struc;
	std::vector<size_t> cached_dot_off;
	std::vector<std::vector<uint8_t>> cached_valid_atom;

	// Optional per-atom active-species bitmasks (populated by B2/B3)
	std::vector<std::vector<uint64_t>> cached_sbv_mask;

};




struct PredWorkspace {

	explicit PredWorkspace( CPKInstance & inst ) : m_IN( inst ), W_buf( inst ), S_buf( inst ),
		W_sub_buf( inst ), V_buf( inst ), f1_buf( inst ), thr_pred_buf( inst ), thr_q_buf( inst ) {
	}


	void ensure_kernels( int n_kernels ) {
		if ((int)dot_slots.size() != n_kernels) {
			//dot_slots.resize( n_kernels );
			while ((int)dot_slots.size() > n_kernels)
				dot_slots.pop_back();
			for (int z=(int)dot_slots.size();z<n_kernels;z++)
				dot_slots.emplace_back( m_IN );
		}
	}


	void invalidate_dots( int k = -1 ) {
		if ((k >= 0) && (k < (int)dot_slots.size()))
			dot_slots[ k ].invalidate();
		else
			for (auto & slot : dot_slots)
				slot.invalidate();
	}


	/**************************************************************/


	CPKInstance & m_IN;

	std::vector<KernelDotSlot> dot_slots; // one slot per kernel (fixes multi-kernel reuse_dot)

	// Shared transient scratch buffers (reused sequentially across kernels)
	UninitializedAlignedBuffer W_buf;        // K_s^T during variance; W during mean prediction
	UninitializedAlignedBuffer S_buf;        // packed structure descriptors (B2/B3)
	UninitializedAlignedBuffer W_sub_buf;    // packed sparse-block W (B2/B3)
	UninitializedAlignedBuffer V_buf;        // V = E^T * W (B1/B2) or w_bond_all (B3)
	UninitializedAlignedBuffer f1_buf;       // Variant A real f1 buffer (3 * total_neighbors)
	UninitializedAlignedBuffer thr_pred_buf; // lock-free thread-local mean prediction
	UninitializedAlignedBuffer thr_q_buf;    // lock-free thread-local uncertainty Q_self
};




// Polymorphic base for private B1 / B2 / B3 sparse caches inside this TU
struct DescCacheBase {
	DescKind kind = DescKind::Unknown;
	virtual ~DescCacheBase() = default;
};






// =============================================================================
// cxf_fast_pred.cpp — Part 2 of 4:
//   ACE B1 and B2 Sparse Caches, Dot Products, and Variant A Adjoint Force Dots
//   (Appends directly inside the anonymous namespace from Part 1)
// =============================================================================

// =============================================================================
// SECTION A: ACE B1 (2-body radial descriptor, no angular channels)
// =============================================================================

struct B1PredCache : DescCacheBase {


	struct SpeciesCache {
		int n_sparse = 0;
		int n_d      = 0;
		Eigen::MatrixXd E_T; // (n_d x n_sparse), column-major
	};



	explicit B1PredCache( CPKInstance & inst ) : m_IN( inst ) {
		kind = DescKind::B1;
	}


	~B1PredCache() {
		if (m_size != 0) {
			PK_MEMLOG_FREE( FAST_Pred_Cache_B1, m_size );
			m_size = 0;
		}
	}


	void build( const CXF_ClusterDescriptor & envs, int nos_, const std::vector<int> & nbas_rad_ ) {

		PK_TIMER_START_3( XFLARE_FNDP_BuildPredCache_B1 );

		if (m_size != 0) {
			PK_MEMLOG_FREE( FAST_Pred_Cache_B1, m_size );
		}

		m_size = 0;

		nos      = nos_;
		nbas_rad = nbas_rad_;
		rad_off.assign( nos + 1, 0 );
		for (int sp = 0; sp < nos; sp++)
			rad_off[ sp + 1 ] = rad_off[ sp ] + nbas_rad[ sp ];
		n_radial = rad_off[ nos ];

		const int n_types = envs.m_n_types;
		by_species.clear();
		by_species.resize( n_types );

		for (int s = 0; s < n_types; s++) {

			B1PredCache::SpeciesCache & sc = by_species[ s ];

			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & E = envs.m_descriptors[ s ];
				const CPKCustomFloat_DescVals *E_ptr = E.GetRawPointer_CM_Const();
			#else
				const CPKLAMatrixD & E = envs.m_descriptors[ s ];
				const double *E_ptr = E.GetRawPointer_CM_Const();
			#endif

			const int n_sp = E.GetRows();
			const int n_d  = E.GetCols();
			sc.n_sparse = n_sp;
			sc.n_d      = n_d;

			if ((n_sp == 0) || (n_d == 0))
				continue;

			sc.E_T.resize( n_d, n_sp );

			m_size += (size_t)n_d * n_sp * sizeof(double);

			const size_t ld_E = (size_t)n_sp;
			double *dst_base = sc.E_T.data();

			// Cache-blocked transpose: E (n_sp x n_d) -> E_T (n_d x n_sp)
			PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
			for (int r0 = 0; r0 < n_sp; r0 += 64) {

				const int rb = std::min( 64, n_sp - r0 );

				for (int c = 0; c < n_d; c++) {

					#ifdef PK_XFLARE_LOWPREC_DESC_VALS
						const CPKCustomFloat_DescVals *src = E_ptr + (size_t)c * ld_E + r0;
					#else
						const double *src = E_ptr + (size_t)c * ld_E + r0;
					#endif

					for (int r = 0; r < rb; r++)
						#ifdef PK_XFLARE_LOWPREC_DESC_VALS
							dst_base[ (size_t)(r0 + r) * n_d + c ] = (double)src[ r ];
						#else
							dst_base[ (size_t)(r0 + r) * n_d + c ] = src[ r ];
						#endif
				}
			}
		}

		if (m_size != 0) {
			PK_MEMLOG_ALLOCATE( FAST_Pred_Cache_B1, m_size );
		}

		PK_TIMER_STOP_3( XFLARE_FNDP_BuildPredCache_B1 );
	}


	/************************************************************************************/


	CPKInstance & m_IN;

	int nos      = 0;
	int n_radial = 0;
	std::vector<int> nbas_rad;
	std::vector<int> rad_off; // [nos + 1]
	std::vector<SpeciesCache> by_species;
	size_t m_size = 0;
};




static void compute_b1_dot_vals(
		CPKInstance & inst,
		const B1PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		KernelDotSlot & slot,
		PredWorkspace & ws
) {

	PK_TIMER_START_3B( inst, XFLARE_FNDP_ComputeDotVals_B1 );

	const int n_types = (int)pred_cache.by_species.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
	#endif

	slot.valid          = false;
	slot.cached_n_atoms = struc.m_n_atoms;
	slot.cached_n_types = n_types;
	slot.cached_n_sparse.assign(   n_types, 0 );
	slot.cached_n_struc.assign(    n_types, 0 );
	slot.cached_dot_off.assign(    n_types, 0 );
	slot.cached_valid_atom.assign( n_types, {} );
	slot.cached_sbv_mask.clear();


	struct PackSTask {
		int s;
		int j0;
		int jb;
	};


	struct DotTask {
		int s;
		int i0;
		int ni;
		int j0;
		int nj;
		int64_t weight;
	};


	std::vector<size_t>    s_off( n_types, 0 );
	std::vector<PackSTask> packS_tasks;
	std::vector<DotTask>   dot_tasks;

	size_t total_dot = 0;
	size_t total_S   = 0;

	for (int s = 0; s < n_types; s++) {

		const B1PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sparse = sc.n_sparse;
		const int n_struc  = struc.m_n_clusters_by_type[ s ];
		slot.cached_n_sparse[ s ] = n_sparse;
		slot.cached_n_struc[ s ]  = n_struc;

		slot.cached_valid_atom[ s ].assign( n_struc, 0 );

		if (n_struc > 0) {
			const double *norms = struc.m_descriptor_norms[ s ].GetRawPointer_Const();
			for (int j = 0; j < n_struc; j++)
				if (norms[ j ] >= kEmptyThresh)
					slot.cached_valid_atom[ s ][ j ] = 1;
		}

		if ((n_sparse) == 0 || (n_struc == 0) || (sc.n_d == 0))
			continue;

		if (struc.m_descriptors[ s ].GetCols() != sc.n_d) {
			inst.pkiprintf_err( "\ncompute_b1_dot_vals(): Error: B1 structure descriptor column count does not match sparse cache.\n\n" );
			PKABORT;
		}

		slot.cached_dot_off[ s ] = total_dot;
		total_dot += (size_t)n_sparse * n_struc;

		s_off[ s ] = total_S;
		total_S += (size_t)sc.n_d * n_struc;

		for (int j0 = 0; j0 < n_struc; j0 += 32)
			packS_tasks.push_back( { s, j0, std::min( 32, n_struc - j0 ) } );

		constexpr int ni_target = 64;
		constexpr int nj_target = 128;
		const int n_j_tiles = std::max( 1, (n_struc + nj_target - 1) / nj_target );
		const int nj_step   = (n_struc + n_j_tiles - 1) / n_j_tiles;
		const int n_i_tiles = std::max( 1, (n_sparse + ni_target - 1) / ni_target );
		const int ni_step   = (((n_sparse + n_i_tiles - 1) / n_i_tiles) + 7) / 8 * 8;

		for (int i0 = 0; i0 < n_sparse; i0 += ni_step) {
			const int ni = std::min( ni_step, n_sparse - i0 );
			for (int j0 = 0; j0 < n_struc; j0 += nj_step) {
				const int nj = std::min( nj_step, n_struc - j0 );
				dot_tasks.push_back( { s, i0, ni, j0, nj, (int64_t)ni * nj * sc.n_d } );
			}
		}
	}

	slot.cached_total_dot = total_dot;

	if (total_dot == 0) {
		slot.valid = true;
		PK_TIMER_STOP_3B( inst, XFLARE_FNDP_ComputeDotVals_B1 );
		return;
	}

	std::sort( dot_tasks.begin(), dot_tasks.end(), []( const DotTask & x, const DotTask & y ) {
			return x.weight > y.weight;
		} );

	const int n_packS = (int)packS_tasks.size();
	const int n_dot   = (int)dot_tasks.size();
	double *dot_ptr   = slot.dot_buf.ensure( total_dot );
	double *S_packed  = ws.S_buf.ensure( std::max<size_t>( 1, total_S ) );

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( { 1, n_packS, n_dot } ) );
	#endif


	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		// Pack S^T (n_d x n_struc) for contiguous TN DGEMM
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_packS; t++) {

			const PackSTask & pt = packS_tasks[ t ];
			const int n_d = pred_cache.by_species[ pt.s ].n_d;

			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & S = struc.m_descriptors[ pt.s ];
				const CPKCustomFloat_DescVals *Sp = S.GetRawPointer_CM_Const();
			#else
				const CPKLAMatrixD & S = struc.m_descriptors[ pt.s ];
				const double *Sp = S.GetRawPointer_CM_Const();
			#endif

			const size_t ld_S = (size_t)S.GetRows();
			double *dst_base = S_packed + s_off[ pt.s ];

			for (int c = 0; c < n_d; c++) {

				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKCustomFloat_DescVals *src = Sp + (size_t)c * ld_S + pt.j0;
				#else
					const double *src = Sp + (size_t)c * ld_S + pt.j0;
				#endif

				for (int k = 0; k < pt.jb; k++)
					#ifdef PK_XFLARE_LOWPREC_DESC_VALS
						dst_base[ (size_t)(pt.j0 + k) * n_d + c ] = (double)src[ k ];
					#else
						dst_base[ (size_t)(pt.j0 + k) * n_d + c ] = src[ k ];
					#endif
			}
		}

		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_dot; t++) {

			const DotTask & dt = dot_tasks[ t ];
			const B1PredCache::SpeciesCache & sc = pred_cache.by_species[ dt.s ];
			const int n_sp  = slot.cached_n_sparse[ dt.s ];
			const int n_st  = slot.cached_n_struc[ dt.s ];

			Eigen::Map<Eigen::MatrixXd> dot_vals( dot_ptr + slot.cached_dot_off[ dt.s ], n_sp, n_st );

			const auto E_slice = sc.E_T.middleCols( dt.i0, dt.ni );

			Eigen::Map<const Eigen::MatrixXd> S_slice(
				S_packed + s_off[ dt.s ] + (size_t)dt.j0 * sc.n_d,
				sc.n_d,
				dt.nj
			);

			dot_vals.block( dt.i0, dt.j0, dt.ni, dt.nj ).noalias() = E_slice.transpose() * S_slice;
		}
	}

	slot.valid = true;

	PK_TIMER_STOP_3B( inst, XFLARE_FNDP_ComputeDotVals_B1 );
}




static void compute_b1_force_dot_adjoint(
		const B1PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		const KernelDotSlot & slot,
		const double *W_ptr,
		const std::vector<int> & atom_species,
		double *f1_ptr,
		const std::vector<size_t> & f1_off,
		PredWorkspace & ws
) {

	#ifdef CXF_PROFILE_PRED
		const double t0 = omp_get_wtime();
	#endif

	const int nos      = pred_cache.nos;
	const int n_radial = pred_cache.n_radial;
	const int n_types  = (int)pred_cache.by_species.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
	#else
		constexpr int max_threads = 1;
	#endif


	struct VTask {
		int s;
		int j0;
		int jb;
		int64_t weight;
	};


	struct AtomSlot {
		int s;
		int j;
	};


	std::vector<size_t> v_off( n_types, 0 );
	std::vector<VTask> v_tasks;
	std::vector<AtomSlot> all_atoms;
	all_atoms.reserve( struc.m_n_atoms );

	size_t total_V = 0;


	// Scale j-strip width so V = E_T * W saturates all 64 cores
	const int jb_target = std::max( 8, std::min( 48,
		struc.m_n_atoms / std::max( 1, max_threads * 2 ) ) );

	for (int s = 0; s < n_types; s++) {

		const B1PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sparse = slot.cached_n_sparse[ s ];
		const int n_struc  = slot.cached_n_struc[ s ];

		if (n_struc == 0)
			continue;

		if ((n_sparse == 0) || (sc.n_d == 0)) {
			const size_t n_f1 = (size_t)struc.m_n_neighbors_by_type[ s ] * 3;
			if (n_f1 > 0)
				std::memset( f1_ptr + f1_off[ s ], 0, n_f1 * sizeof(double) );
			continue;
		}

		v_off[ s ] = total_V;
		total_V += (size_t)sc.n_d * n_struc;

		for (int j = 0; j < n_struc; j++)
			all_atoms.push_back( { s, j } );

		const int n_strips = std::max( 1, (n_struc + jb_target - 1) / jb_target );
		int j0 = 0;

		for (int st = 0; st < n_strips; st++) {
			const int rem    = n_struc - j0;
			const int rem_st = n_strips - st;
			const int jb = (rem_st == 1)
				? rem
				: std::min( rem, (rem + rem_st - 1) / rem_st );
			if (jb <= 0)
				break;
			v_tasks.push_back( { s, j0, jb, (int64_t)sc.n_d * n_sparse * jb } );
			j0 += jb;
		}
	}

	if (all_atoms.empty())
		return;

	std::sort( v_tasks.begin(), v_tasks.end(), []( const VTask & x, const VTask & y ) {
			return x.weight > y.weight;
		} );

	const int n_v     = (int)v_tasks.size();
	const int n_atoms = (int)all_atoms.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( { 1, n_v, n_atoms } ) );
	#endif

	double *V_ptr = ws.V_buf.ensure( std::max<size_t>( 1, total_V ) );

	#ifdef CXF_PROFILE_PRED
		const double t1 = omp_get_wtime();
		double t2 = t1;
	#endif

	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{

		thread_local std::vector<std::vector<int>> by_sp;

		if ((int)by_sp.size() < nos)
			by_sp.resize( nos );


		// 1. Dense NN DGEMM: V_strip (n_d x jb) = E_T * W_strip
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_v; t++) {

			const VTask & vt = v_tasks[ t ];
			const B1PredCache::SpeciesCache & sc = pred_cache.by_species[ vt.s ];
			const int n_sp = sc.n_sparse;

			Eigen::Map<const Eigen::MatrixXd> W_strip(
				W_ptr + slot.cached_dot_off[ vt.s ] + (size_t)vt.j0 * n_sp,
				n_sp, vt.jb
			);

			Eigen::Map<Eigen::MatrixXd> V_strip(
				V_ptr + v_off[ vt.s ] + (size_t)vt.j0 * sc.n_d,
				sc.n_d, vt.jb
			);

			V_strip.noalias() = sc.E_T * W_strip;
		}


		#ifdef CXF_PROFILE_PRED
			PK_PRAGMA_OMP_PRIMARY
			{
				t2 = omp_get_wtime();
			}
		#endif


		// 2. Species-sparse column-major contraction: f1_atom = D_atom * V.col( j)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 4)" )
		for (int idx = 0; idx < n_atoms; idx++) {

			const int s = all_atoms[ idx ].s;
			const int j = all_atoms[ idx ].j;
			const int n_neigh     = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh     = struc.m_cumulative_neighbor_counts[ s ][ j ];
			const int n_rows_atom = 3 * n_neigh;

			if (n_rows_atom == 0)
				continue;

			double *f1_atom = f1_ptr + f1_off[ s ] + (size_t)c_neigh * 3;
			std::memset( f1_atom, 0, (size_t)n_rows_atom * sizeof(double) );

			if (!slot.cached_valid_atom[ s ][ j ])
				continue;

			const B1PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];

			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
				const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & D = struc.m_descriptor_force_dervs[ s ];
				const CPKCustomFloat_ForceDervs *Dp = D.GetRawPointer_CM_Const();
			#else
				const CPKLAMatrixD & D = struc.m_descriptor_force_dervs[ s ];
				const double *Dp = D.GetRawPointer_CM_Const();
			#endif

			const size_t ld_D = (size_t)D.GetRows();
			const size_t r0   = (size_t)c_neigh * 3;
			const double *vc  = V_ptr + v_off[ s ] + (size_t)j * sc.n_d;

			if ((sc.n_d == n_radial) && (nos > 1) && !atom_species.empty()) {

				for (int sp = 0; sp < nos; sp++)
					by_sp[ sp ].clear();

				const int *neigh_id = struc.m_neighbor_indices[ s ].data() + c_neigh;

				for (int k = 0; k < n_neigh; k++)
					by_sp[ atom_species[ neigh_id[ k ] ] ].push_back( k );

				for (int sp = 0; sp < nos; sp++) {

					const int N_sp = pred_cache.nbas_rad[ sp ];
					const std::vector<int> & kvec = by_sp[ sp ];

					if ((N_sp == 0) || kvec.empty())
						continue;

					const int col_base  = pred_cache.rad_off[ sp ];
					const double *vc_sp = vc + col_base;

					for (int n_loc = 0; n_loc < N_sp; n_loc++) {
						const double vd = vc_sp[ n_loc ];
						if (vd == 0.0)
							continue;
						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
							const CPKCustomFloat_ForceDervs *d_col = Dp + (size_t)(col_base + n_loc) * ld_D + r0;
							for (int k : kvec) {
								const int r3 = 3 * k;
								f1_atom[ r3 + 0 ] += vd * (double)d_col[ r3 + 0 ];
								f1_atom[ r3 + 1 ] += vd * (double)d_col[ r3 + 1 ];
								f1_atom[ r3 + 2 ] += vd * (double)d_col[ r3 + 2 ];
							}
						#else
							const double *d_col = Dp + (size_t)(col_base + n_loc) * ld_D + r0;
							for (int k : kvec) {
								const int r3 = 3 * k;
								f1_atom[ r3 + 0 ] += vd * d_col[ r3 + 0 ];
								f1_atom[ r3 + 1 ] += vd * d_col[ r3 + 1 ];
								f1_atom[ r3 + 2 ] += vd * d_col[ r3 + 2 ];
							}
						#endif
					}
				}

			} else {

				for (int d = 0; d < sc.n_d; d++) {
					const double vd = vc[ d ];
					if (vd == 0.0)
						continue;
					#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
						const CPKCustomFloat_ForceDervs *d_col = Dp + (size_t)d * ld_D + r0;
						for (int r = 0; r < n_rows_atom; r++)
							f1_atom[ r ] += vd * (double)d_col[ r ];
					#else
						const double *d_col = Dp + (size_t)d * ld_D + r0;
						for (int r = 0; r < n_rows_atom; r++)
							f1_atom[ r ] += vd * d_col[ r ];
					#endif
				}
			}
		}
	}

	#ifdef CXF_PROFILE_PRED
		const double t3 = omp_get_wtime();
		std::printf( "  B1Adjoint: setup=%.2f  V=%.2f  contr=%.2f ms (n_v=%d)\n",
					(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, n_v );
	#endif
}




// =============================================================================
// SECTION B: ACE B2 (3-body real descriptor, pair-block sparsity)
// =============================================================================

inline int b2_pair_block_id( int s1, int s2, int nos ) {

	return s1 * nos - (s1 * (s1 - 1)) / 2 + (s2 - s1);
}




inline size_t b2_orig_desc_col( int n1, int n2, int l, int n_radial, int n_l ) {

	const int pair_idx = n1 * n_radial - (n1 * (n1 - 1)) / 2 + (n2 - n1);
	return (size_t)pair_idx * n_l + l;
}




struct B2PredCache : DescCacheBase {


	struct PairBlock {
		int s1 = 0, s2 = 0, n_cols = 0;
		std::vector<int> orig_cols;
		std::vector<int> e_rows;
		Eigen::MatrixXd E_sub_T; // (n_cols x e_rows.size()), column-major
	};



	struct SpeciesCache {
		int n_sparse = 0;
		std::vector<PairBlock> blocks;
		// Regime 2 only (total_sparse <= 1024): pre-unpacked E per (sp, l),
		// column-major ((n_sparse * nbas_rad[sp]) x n_radial),
		// row = i * nbas_rad[sp] + n_out, col = rad_off[s_other] + n_in.
		bool has_pre_E = false;
		std::vector<Eigen::MatrixXd> E_pre; // [sp * n_l + l]
	};



	explicit B2PredCache( CPKInstance & inst ) : m_IN( inst ) {
		kind = DescKind::B2;
	}


	~B2PredCache() {
		if (m_size != 0) {
			PK_MEMLOG_FREE( FAST_Pred_Cache_B2, m_size );
			m_size = 0;
		}
	}


	void build( const CXF_ClusterDescriptor & envs, int nos_, const std::vector<int> & nbas_rad_, int lmax_ ) {

		PK_TIMER_START_3( XFLARE_FNDP_BuildPredCache_B2 );

		if (m_size != 0) {
			PK_MEMLOG_FREE( FAST_Pred_Cache_B2, m_size );
		}

		m_size = 0;

		nos      = nos_;
		nbas_rad = nbas_rad_;
		lmax     = lmax_;
		n_l      = lmax + 1;
		n_blocks = nos * (nos + 1) / 2;

		const int n_harmonics = n_l * n_l;
		rad_off.assign( nos + 1, 0 );
		bond_off.assign( nos + 1, 0 );
		for (int sp = 0; sp < nos; sp++) {
			rad_off[ sp + 1 ]  = rad_off[ sp ] + nbas_rad[ sp ];
			bond_off[ sp + 1 ] = rad_off[ sp + 1 ] * n_harmonics;
		}
		n_radial = rad_off[ nos ];

		const int expected_nd = (n_radial * (n_radial + 1) / 2) * n_l;
		const int n_types     = envs.m_n_types;

		by_species.clear();
		by_species.resize( n_types );

		std::vector<int> blk_s1( n_blocks ), blk_s2( n_blocks );
		std::vector<std::vector<int>> blk_orig_cols( n_blocks );

		for (int s1 = 0; s1 < nos; s1++) {
			const int N1     = nbas_rad[ s1 ];
			const int r1_off = rad_off[ s1 ];
			for (int s2 = s1; s2 < nos; s2++) {
				const int N2     = nbas_rad[ s2 ];
				const int r2_off = rad_off[ s2 ];
				const int b = b2_pair_block_id( s1, s2, nos );
				blk_s1[ b ] = s1;
				blk_s2[ b ] = s2;
				std::vector<int> & cols = blk_orig_cols[ b ];
				if ((N1 == 0) || (N2 == 0))
					continue;
				if (s1 == s2) {
					cols.reserve( (N1 * (N1 + 1) / 2) * n_l );
					for (int n1_loc = 0; n1_loc < N1; n1_loc++) {
						const int n1 = r1_off + n1_loc;
						for (int n2_loc = n1_loc; n2_loc < N1; n2_loc++) {
							const int n2 = r2_off + n2_loc;
							for (int l = 0; l < n_l; l++)
								cols.push_back( (int)b2_orig_desc_col( n1, n2, l, n_radial, n_l ) );
						}
					}
				} else {
					cols.reserve( N1 * N2 * n_l );
					for (int n1_loc = 0; n1_loc < N1; n1_loc++) {
						const int n1 = r1_off + n1_loc;
						for (int n2_loc = 0; n2_loc < N2; n2_loc++) {
							const int n2 = r2_off + n2_loc;
							for (int l = 0; l < n_l; l++)
								cols.push_back( (int)b2_orig_desc_col( n1, n2, l, n_radial, n_l ) );
						}
					}
				}
			}
		}


		for (int s = 0; s < n_types; s++) {

			B2PredCache::SpeciesCache & sc = by_species[ s ];

			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & E = envs.m_descriptors[ s ];
				const CPKCustomFloat_DescVals *E_ptr = E.GetRawPointer_CM_Const();
			#else
				const CPKLAMatrixD & E = envs.m_descriptors[ s ];
				const double *E_ptr = E.GetRawPointer_CM_Const();
			#endif

			const int n_sp = E.GetRows();
			const int n_c  = E.GetCols();
			sc.n_sparse = n_sp;

			if ((n_sp == 0) || (n_c == 0))
				continue;

			if (n_c != expected_nd) {
				m_IN.pkiprintf_err( "\nB2PredCache::build(): Error: B2 sparse descriptor column count does not match settings.\n\n" );
				PKABORT;
			}

			sc.blocks.resize( n_blocks );

			const size_t ld_E = (size_t)n_sp;

			PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
			for (int b = 0; b < n_blocks; b++) {

				PairBlock & pb = sc.blocks[ b ];
				pb.s1          = blk_s1[ b ];
				pb.s2          = blk_s2[ b ];
				pb.orig_cols   = blk_orig_cols[ b ];
				pb.n_cols      = (int)pb.orig_cols.size();

				if (pb.n_cols == 0) {
					pb.E_sub_T.resize( 0, 0 );
					continue;
				}

				std::vector<uint8_t> row_nz( n_sp, 0 );

				for (int c = 0; c < pb.n_cols; c++) {

					#ifdef PK_XFLARE_LOWPREC_DESC_VALS
						const CPKCustomFloat_DescVals *src = E_ptr + (size_t)pb.orig_cols[ c ] * ld_E;
					#else
						const double *src = E_ptr + (size_t)pb.orig_cols[ c ] * ld_E;
					#endif

					for (int i = 0; i < n_sp; i++)
						#ifdef PK_XFLARE_LOWPREC_DESC_VALS
							if ((double)src[ i ] != 0.0)
						#else
							if (src[ i ] != 0.0)
						#endif
								row_nz[ i ] = 1;
				}

				pb.e_rows.reserve( n_sp );

				for (int i = 0; i < n_sp; i++)
					if (row_nz[ i ])
						pb.e_rows.push_back( i );

				const int mb = (int)pb.e_rows.size();
				pb.E_sub_T.resize( pb.n_cols, mb );

				if (mb == 0)
					continue;

				double *dst_base = pb.E_sub_T.data();

				for (int r0 = 0; r0 < mb; r0 += 64) {

					const int rb = std::min( 64, mb - r0 );

					for (int c = 0; c < pb.n_cols; c++) {

						#ifdef PK_XFLARE_LOWPREC_DESC_VALS
							const CPKCustomFloat_DescVals *src = E_ptr + (size_t)pb.orig_cols[ c ] * ld_E;
						#else
							const double *src = E_ptr + (size_t)pb.orig_cols[ c ] * ld_E;
						#endif

						if (mb == n_sp) {

							for (int r = 0; r < rb; r++)
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									dst_base[ (size_t)(r0 + r) * pb.n_cols + c ] = (double)src[ r0 + r ];
								#else
									dst_base[ (size_t)(r0 + r) * pb.n_cols + c ] = src[ r0 + r ];
								#endif

						} else {

							for (int r = 0; r < rb; r++)
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									dst_base[ (size_t)(r0 + r) * pb.n_cols + c ] = (double)src[ pb.e_rows[ r0 + r ] ];
								#else
									dst_base[ (size_t)(r0 + r) * pb.n_cols + c ] = src[ pb.e_rows[ r0 + r ] ];
								#endif
						}
					}
				}
			}

			// Summed here, not in the parallel loop, to avoid a race on m_size
			for (int b = 0; b < n_blocks; b++)
				m_size += (size_t)sc.blocks[ b ].E_sub_T.size() * sizeof(double);
		}

		int total_sparse = 0;

		for (int s = 0; s < n_types; s++)
			total_sparse += by_species[ s ].n_sparse;


		if ((total_sparse > 0) && (total_sparse <= 1024) && (n_radial > 0)) {


			struct PreTask {
				int s;
				int sp;
			};


			std::vector<PreTask> pre_tasks;

			pre_tasks.reserve( (size_t)n_types * (size_t)nos );

			for (int s = 0; s < n_types; s++) {

				B2PredCache::SpeciesCache & sc = by_species[ s ];
				if ((sc.n_sparse == 0) || sc.blocks.empty())
					continue;
				sc.has_pre_E = true;
				sc.E_pre.resize( (size_t)nos * (size_t)n_l );
				for (int sp = 0; sp < nos; sp++) {
					const int N_sp = nbas_rad[ sp ];
					if (N_sp == 0)
						continue;
					m_size += (size_t)n_l * ((size_t)sc.n_sparse * N_sp) * (size_t)n_radial * sizeof(double);
					pre_tasks.push_back( { s, sp } );
				}
			}

			const int n_pre = (int)pre_tasks.size();

			PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
			for (int t = 0; t < n_pre; t++) {

				const int s    = pre_tasks[ t ].s;
				const int sp   = pre_tasks[ t ].sp;
				const int N_sp = nbas_rad[ sp ];
				B2PredCache::SpeciesCache & sc = by_species[ s ];
				const int n_sp = sc.n_sparse;
				const int rows = n_sp * N_sp;
				const int cols = n_radial;

				for (int l = 0; l < n_l; l++)
					sc.E_pre[ (size_t)sp * n_l + l ].setZero( rows, cols );

				for (int s_other = 0; s_other < nos; s_other++) {

					const int N_so = nbas_rad[ s_other ];
					if (N_so == 0)
						continue;

					int b = 0, mode = 0;
					if (s_other == sp)     { b = b2_pair_block_id( sp, sp, nos );      mode = 0; }
					else if (sp < s_other) { b = b2_pair_block_id( sp, s_other, nos ); mode = 1; }
					else                   { b = b2_pair_block_id( s_other, sp, nos ); mode = 2; }

					const B2PredCache::PairBlock & pb = sc.blocks[ b ];
					const int mb = (int)pb.e_rows.size();

					if (mb == 0)
						continue;

					const int col_base = rad_off[ s_other ];
					const bool dense_r = (mb == n_sp);

					if (mode == 0) {

						for (int rr = 0; rr < mb; rr++) {
							const int i = dense_r ? rr : pb.e_rows[ rr ];
							const int row_base = i * N_sp;
							const double *col = pb.E_sub_T.col( rr ).data();
							int ci = 0;
							for (int n1 = 0; n1 < N_sp; n1++) {
								for (int n2 = n1; n2 < N_sp; n2++) {
									if (n1 == n2) {
										for (int l = 0; l < n_l; l++)
											sc.E_pre[ (size_t)sp * n_l + l ]( row_base + n1, col_base + n1 ) = 2.0 * col[ ci++ ];
									} else {
										for (int l = 0; l < n_l; l++) {
											const double val = col[ ci++ ];
											Eigen::MatrixXd & M = sc.E_pre[ (size_t)sp * n_l + l ];
											M( row_base + n1, col_base + n2 ) = val;
											M( row_base + n2, col_base + n1 ) = val;
										}
									}
								}
							}
						}

					} else if (mode == 1) {

						for (int rr = 0; rr < mb; rr++) {
							const int i = dense_r ? rr : pb.e_rows[ rr ];
							const int row_base = i * N_sp;
							const double *col = pb.E_sub_T.col( rr ).data();
							int ci = 0;
							for (int n1 = 0; n1 < N_sp; n1++)
								for (int n2 = 0; n2 < N_so; n2++)
									for (int l = 0; l < n_l; l++)
										sc.E_pre[ (size_t)sp * n_l + l ]( row_base + n1, col_base + n2 ) = col[ ci++ ];
						}

					} else {

						for (int rr = 0; rr < mb; rr++) {
							const int i = dense_r ? rr : pb.e_rows[ rr ];
							const int row_base = i * N_sp;
							const double *col = pb.E_sub_T.col( rr ).data();
							int ci = 0;
							for (int n1 = 0; n1 < N_so; n1++)
								for (int n2 = 0; n2 < N_sp; n2++)
									for (int l = 0; l < n_l; l++)
										sc.E_pre[ (size_t)sp * n_l + l ]( row_base + n2, col_base + n1 ) = col[ ci++ ];
						}
					}
				}
			}
		}

		if (m_size != 0) {
			PK_MEMLOG_ALLOCATE( FAST_Pred_Cache_B2, m_size );
		}


		#ifdef CXF_DIAG_B2
		{
			std::printf( "\n=== [DIAG B2PredCache] nos=%d n_radial=%d lmax=%d expected_nd=%d n_blocks=%d total_cache=%.1f MB ===\n",
				nos, n_radial, lmax, expected_nd, n_blocks, (double)m_size / (1024.0 * 1024.0) );
			for (int s = 0; s < n_types; s++) {
				const B2PredCache::SpeciesCache & sc = by_species[ s ];
				int n_diag_act = 0, n_off_act = 0, d_act = 0;
				size_t bytes_s = 0;
				for (const auto & pb : sc.blocks) {
					if (!pb.e_rows.empty()) {
						if (pb.s1 == pb.s2) n_diag_act++; else n_off_act++;
						d_act += pb.n_cols;
						bytes_s += (size_t)pb.E_sub_T.size() * sizeof(double);
					}
				}
				std::printf( "  sp=%d: n_sparse=%4d | active_blocks=%2d (diag=%d, off=%2d) | D_active=%5d | E_sub_T=%.1f MB\n",
					s, sc.n_sparse, n_diag_act + n_off_act, n_diag_act, n_off_act,
					d_act, (double)bytes_s / (1024.0 * 1024.0) );
			}
			std::fflush( stdout );
		}
		#endif


		PK_TIMER_STOP_3( XFLARE_FNDP_BuildPredCache_B2 );
	}


	/***********************************************************************/


	CPKInstance & m_IN;
	int nos = 0, lmax = 0, n_l = 0, n_radial = 0, n_blocks = 0;
	std::vector<int> nbas_rad;
	std::vector<int> rad_off;  // [nos + 1]
	std::vector<int> bond_off; // [nos + 1] = rad_off[sp] * n_harmonics
	std::vector<SpeciesCache> by_species;
	size_t m_size = 0;
};




static void compute_b2_dot_vals(
		CPKInstance & inst,
		const B2PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		KernelDotSlot & slot,
		PredWorkspace & ws
) {

	UNUSED( ws );

	PK_TIMER_START_3B( inst, XFLARE_FNDP_ComputeDotVals_B2 );

	#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
		const double td0 = omp_get_wtime();
	#endif

	const int nos          = pred_cache.nos;
	const int n_l          = pred_cache.n_l;
	const int n_harmonics  = n_l * n_l;
	const int n_blocks     = pred_cache.n_blocks;
	const int n_types      = (int)pred_cache.by_species.size();

	const double *sbv   = struc.m_single_bond_vals.GetRawPointer_CM_Const();
	const size_t  sbv_y = (size_t)struc.m_single_bond_vals.GetRows();

	const bool use_bitmask   = (nos <= 64);
	const uint64_t full_mask = (nos >= 64) ? ~uint64_t{0} : ((uint64_t{1} << nos) - 1);

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
	#else
		constexpr int max_threads = 1;
	#endif

	slot.valid          = false;
	slot.cached_n_atoms = struc.m_n_atoms;
	slot.cached_n_types = n_types;
	slot.cached_n_sparse.assign(   n_types, 0 );
	slot.cached_n_struc.assign(    n_types, 0 );
	slot.cached_dot_off.assign(    n_types, 0 );
	slot.cached_valid_atom.assign( n_types, {} );
	slot.cached_sbv_mask.assign(   n_types, {} );


	struct alignas(64) DotSpinLock {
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


	auto padded_ld = []( int n_cols ) -> int {
		int ld = ((n_cols + 7) / 8) * 8;
		const int rem = ld & 511;
		if (rem <= 32)       ld += (40 - rem);
		else if (rem >= 480) ld += (512 - rem) + 40;
		return ld;
	};


	struct DotBlockRef {
		int s;
		int b;
		int64_t weight;
	};


	struct DotTask {
		int s;
		int b;
		int r0;
		int mr;
		int c0;
		int nc;
	};


	std::vector<int> c_struc( n_types, 0 );
	int total_struc = 0;

	std::vector<std::vector<std::vector<int>>> s_atoms( n_types );
	std::vector<DotBlockRef> dot_blocks;
	std::vector<DotTask> dot_tasks;
	size_t total_dot = 0;

	for (int s = 0; s < n_types; s++) {

		const B2PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sparse = sc.n_sparse;
		const int n_struc  = struc.m_n_clusters_by_type[ s ];
		slot.cached_n_sparse[ s ] = n_sparse;
		slot.cached_n_struc[ s ]  = n_struc;

		c_struc[ s ]   = total_struc;
		total_struc += n_struc;

		slot.cached_valid_atom[ s ].assign( n_struc, 0 );
		slot.cached_sbv_mask[ s ].assign( n_struc, full_mask );

		if (n_struc > 0) {

			const double *norms = struc.m_descriptor_norms[ s ].GetRawPointer_Const();

			for (int j = 0; j < n_struc; j++) {

				if (norms[ j ] < kEmptyThresh)
					continue;

				slot.cached_valid_atom[ s ][ j ] = 1;

				if (!use_bitmask)
					continue;

				const int atom = struc.m_atom_indices[ s ][ j ];
				const double *sbv_atom = sbv + (size_t)atom * sbv_y;
				uint64_t bm = 0;
				for (int sp = 0; sp < nos; sp++) {
					const int nbv_sp = pred_cache.nbas_rad[ sp ] * n_harmonics;
					if (nbv_sp == 0)
						continue;
					const double *blk = sbv_atom + (size_t)pred_cache.bond_off[ sp ];
					for (int p = 0; p < nbv_sp; p++) {
						if (blk[ p ] != 0.0) {
							bm |= (uint64_t{1} << sp);
							break;
						}
					}
				}
				slot.cached_sbv_mask[ s ][ j ] = bm;
			}
		}

		if ((n_sparse == 0) || (n_struc == 0) || sc.blocks.empty())
			continue;

		slot.cached_dot_off[ s ] = total_dot;
		total_dot += (size_t)n_sparse * (size_t)n_struc;

		s_atoms[ s ].resize( n_blocks );

		for (int b = 0; b < n_blocks; b++) {

			const B2PredCache::PairBlock & pb = sc.blocks[ b ];
			const int mb = (int)pb.e_rows.size();

			if (mb == 0)
				continue;

			const uint64_t bit1 = use_bitmask ? (uint64_t{1} << pb.s1) : 0;
			const uint64_t bit2 = use_bitmask ? (uint64_t{1} << pb.s2) : 0;
			s_atoms[ s ][ b ].reserve( n_struc );

			for (int j = 0; j < n_struc; j++) {
				if (!slot.cached_valid_atom[ s ][ j ])
					continue;
				if (!use_bitmask)
					s_atoms[ s ][ b ].push_back( j );
				else {
					const uint64_t bm = slot.cached_sbv_mask[ s ][ j ];
					if ((bm & bit1) && (bm & bit2))
						s_atoms[ s ][ b ].push_back( j );
				}
			}

			const int ns = (int)s_atoms[ s ][ b ].size();

			if (ns > 0)
 				dot_blocks.push_back( { s, b, (int64_t)pb.n_cols * (int64_t)mb * (int64_t)ns } );		
		}
	}

	slot.cached_total_dot = total_dot;

	if (total_dot == 0) {
		slot.valid = true;
		PK_TIMER_STOP_3B( inst, XFLARE_FNDP_ComputeDotVals_B2 );
		return;
	}

	int64_t total_dot_work = 0;
	for (const auto & db : dot_blocks)
		total_dot_work += db.weight;

	const size_t l2_bytes     = GetEffectiveL2CacheSize();
	//const int s_tile_max_dbl  = (int)(l2_bytes / (2 * sizeof(double))); // L2 / 2
	//const int tmp_dot_max_dbl = (int)(l2_bytes / (2 * sizeof(double))); // L2 / 2
	const int s_tile_max_dbl   = (int)((l2_bytes * 5) / (8 * sizeof(double))); // 5/8 L2
	const int tmp_dot_max_dbl  = (int)((2 * l2_bytes) / sizeof(double));       // 2 * L2 (1-2 DGEMMs/task)
	const int64_t max_task_w  = std::max<int64_t>( 1, (total_dot_work * 3) / (4 * max_threads) );

	auto n_j_strips_for_block = [&]( int s, int b, int jb_t ) -> int {
		const B2PredCache::PairBlock & pb = pred_cache.by_species[ s ].blocks[ b ];
		const int mb     = (int)pb.e_rows.size();
		const int ns     = (int)s_atoms[ s ][ b ].size();
		const int ld_p   = padded_ld( pb.n_cols );
		const int jb_lim = std::max( 16, std::min( jb_t, s_tile_max_dbl / std::max( 1, ld_p ) ) );
		const int n_buf  = std::max( 1, (ns + jb_lim - 1) / jb_lim );
		const int64_t bw = (int64_t)pb.n_cols * (int64_t)mb * (int64_t)ns;
		const int n_w    = (int)std::max<int64_t>( 1, (bw + max_task_w - 1) / max_task_w );
		return std::min( ns, std::max( n_buf, n_w ) );
	};

	auto count_j_tasks = [&]( int jb_t ) {
		int cnt = 0;
		for (const auto & db : dot_blocks)
			cnt += n_j_strips_for_block( db.s, db.b, jb_t );
		return cnt;
	};

	//constexpr int kJbChoices[] = { 96, 64, 48, 24, 16 };
	constexpr int kJbChoices[] = { 128, 96, 64, 48, 24, 16 };
	int jb_target = 16;
	int est_tasks = 0;
	for (int cand : kJbChoices) {
		jb_target = cand;
		est_tasks = count_j_tasks( jb_target );
		if (est_tasks >= 3 * max_threads)
			break;
	}

	// Only split along mb into separate tasks when few blocks/atoms would under-saturate cores
	const int r_split_factor = (est_tasks < 2 * max_threads)
		? std::max( 1, (2 * max_threads + est_tasks - 1) / std::max( 1, est_tasks ) )
		: 1;

	// LPT sort by heaviest single-strip weight; sibling c0 strips stay consecutive for L3 reuse
	for (auto & db : dot_blocks) {
		const B2PredCache::PairBlock & pb = pred_cache.by_species[ db.s ].blocks[ db.b ];
		const int mb         = (int)pb.e_rows.size();
		const int ns         = (int)s_atoms[ db.s ][ db.b ].size();
		const int n_j_strips = n_j_strips_for_block( db.s, db.b, jb_target );
		const int n_r_strips = (r_split_factor > 1)
			? std::max( 1, std::min( r_split_factor, mb / 256 ) )
			: 1;
		const int max_nc     = (ns + n_j_strips - 1) / n_j_strips;
		const int max_mr     = (mb + n_r_strips - 1) / n_r_strips;
		db.weight            = (int64_t)pb.n_cols * (int64_t)max_mr * (int64_t)max_nc;
	}

	std::sort( dot_blocks.begin(), dot_blocks.end(), []( const DotBlockRef & x, const DotBlockRef & y ) {
			return x.weight > y.weight;
		} );

	dot_tasks.reserve( (size_t)est_tasks * (size_t)r_split_factor );

	for (const auto & db : dot_blocks) {

		const B2PredCache::PairBlock & pb = pred_cache.by_species[ db.s ].blocks[ db.b ];
		const int mb         = (int)pb.e_rows.size();
		const int ns         = (int)s_atoms[ db.s ][ db.b ].size();
		const int n_j_strips = n_j_strips_for_block( db.s, db.b, jb_target );
		const int n_r_strips = (r_split_factor > 1)
			? std::max( 1, std::min( r_split_factor, mb / 256 ) )
			: 1;

		int r0 = 0;
		for (int rs = 0; rs < n_r_strips; rs++) {
			const int rem_r  = mb - r0;
			const int rem_rs = n_r_strips - rs;
			const int mr = (rem_rs == 1)
				? rem_r
				: std::min( rem_r, (((rem_r + rem_rs - 1) / rem_rs + 7) / 8) * 8 );
			if (mr <= 0)
				break;

			int c0 = 0;
			for (int js = 0; js < n_j_strips; js++) {
				const int rem_c  = ns - c0;
				const int rem_js = n_j_strips - js;
				const int nc = (rem_js == 1)
					? rem_c
					: std::min( rem_c, (((rem_c + rem_js - 1) / rem_js + 7) / 8) * 8 );
				if (nc <= 0)
					break;
				dot_tasks.push_back( { db.s, db.b, r0, mr, c0, nc } );
				c0 += nc;
			}
			r0 += mr;
		}
	}

	const int n_dot = (int)dot_tasks.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( 1, n_dot ) );
	#elif defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
		constexpr int use_threads = 1;
	#endif

	double *dot_ptr = slot.dot_buf.ensure( total_dot );
	std::unique_ptr<DotSpinLock[]> col_locks( new DotSpinLock[ std::max( 1, total_struc ) ] );

	#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
		const double td1 = omp_get_wtime();
		double td2 = td1;
		std::vector<double> prof_pack( use_threads, 0.0 );
		std::vector<double> prof_gemm( use_threads, 0.0 );
		std::vector<double> prof_lock( use_threads, 0.0 );
		std::vector<double> prof_fl(   use_threads, 0.0 );
	#endif

	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				const int tid = omp_get_thread_num();
			#else
				constexpr int tid = 0;
			#endif
			double my_pack = 0.0, my_gemm = 0.0, my_lock = 0.0, my_fl = 0.0;
		#endif

		thread_local std::vector<double> s_tile_buf;
		thread_local std::vector<double> tmp_dot_buf;
		alignas(64) double tile[ 8 ][ 32 ];


		// 1. Zero dot_ptr in parallel
		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int c_idx = 0; c_idx < total_struc; c_idx++) {
			int s = 0;
			while ((s + 1 < n_types) && (c_idx >= c_struc[ s + 1 ]))
				s++;
			const int j    = c_idx - c_struc[ s ];
			const int n_sp = slot.cached_n_sparse[ s ];
			if (n_sp > 0)
				std::memset(
					dot_ptr + slot.cached_dot_off[ s ] + (size_t)j * n_sp,
					0, (size_t)n_sp * sizeof(double)
				);
		}

		#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
			PK_PRAGMA_OMP_PRIMARY { td2 = omp_get_wtime(); }
		#endif


		// 2. L2-fused packS_tile + wide-panel TN DGEMM + staggered per-atom scatter
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_dot; t++) {

			const DotTask & dt  = dot_tasks[ t ];
			const int s         = dt.s;
			const int b         = dt.b;
			const B2PredCache::PairBlock & pb = pred_cache.by_species[ s ].blocks[ b ];
			const std::vector<int> & satom = s_atoms[ s ][ b ];
			const int n_sp      = slot.cached_n_sparse[ s ];
			const int n_st      = slot.cached_n_struc[ s ];
			const int ns        = (int)satom.size();
			const int mb        = (int)pb.e_rows.size();
			const int n_cols    = pb.n_cols;
			const size_t ld_p   = (size_t)padded_ld( n_cols );
			const size_t need_s = ld_p * (size_t)dt.nc;

			if (s_tile_buf.size() < need_s)
				s_tile_buf.resize( need_s );

			#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
				const double tp0 = omp_get_wtime();
			#endif

			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & S = struc.m_descriptors[ s ];
				const CPKCustomFloat_DescVals *Sp = S.GetRawPointer_CM_Const();
			#else
				const CPKLAMatrixD & S = struc.m_descriptors[ s ];
				const double *Sp = S.GetRawPointer_CM_Const();
			#endif

			const size_t ld_S  = (size_t)S.GetRows();
			const bool dense_j = (ns == n_st);

			for (int cc0 = 0; cc0 < n_cols; cc0 += 32) {
				const int cb = std::min( 32, n_cols - cc0 );
				for (int jj0 = 0; jj0 < dt.nc; jj0 += 8) {
					const int jb = std::min( 8, dt.nc - jj0 );
					if (dense_j) {
						const int j_base = dt.c0 + jj0;
						for (int cc = 0; cc < cb; cc++) {
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								const CPKCustomFloat_DescVals *src = Sp + (size_t)pb.orig_cols[ cc0 + cc ] * ld_S + j_base;
							#else
								const double *src = Sp + (size_t)pb.orig_cols[ cc0 + cc ] * ld_S + j_base;
							#endif
							for (int k = 0; k < jb; k++)
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									tile[ k ][ cc ] = (double)src[ k ];
								#else
									tile[ k ][ cc ] = src[ k ];
								#endif
						}
					} else {
						const int *j_ptr = satom.data() + dt.c0 + jj0;
						for (int cc = 0; cc < cb; cc++) {
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								const CPKCustomFloat_DescVals *src = Sp + (size_t)pb.orig_cols[ cc0 + cc ] * ld_S;
							#else
								const double *src = Sp + (size_t)pb.orig_cols[ cc0 + cc ] * ld_S;
							#endif
							for (int k = 0; k < jb; k++)
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									tile[ k ][ cc ] = (double)src[ j_ptr[ k ] ];
								#else
									tile[ k ][ cc ] = src[ j_ptr[ k ] ];
								#endif
						}
					}
					for (int k = 0; k < jb; k++)
						std::memcpy(
							s_tile_buf.data() + (size_t)(jj0 + k) * ld_p + cc0,
							tile[ k ],
							(size_t)cb * sizeof(double)
						);
				}
			}

			#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
				my_pack += (omp_get_wtime() - tp0);
			#endif

			Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> S_slice(
				s_tile_buf.data(), n_cols, dt.nc,
				Eigen::OuterStride<>( (Eigen::Index)ld_p )
			);

			double *dot_s_base = dot_ptr + slot.cached_dot_off[ s ];
			const bool dense_r = (mb == n_sp);

			// Keep tmp_dot <= ~2 * L2 with balanced panels (1-2 DGEMMs/task)
			//const int mr_cap  = std::max( 256, (64 * 1024) / std::max( 1, dt.nc ) );
			const int mr_cap  = std::max( 256, tmp_dot_max_dbl / std::max( 1, dt.nc ) );
			const int n_rsub  = std::max( 1, (dt.mr + mr_cap - 1) / mr_cap );
			const int mr_step = (n_rsub == 1)
				? dt.mr
				: ((((dt.mr + n_rsub - 1) / n_rsub) + 7) / 8) * 8;

			for (int r_off = 0; r_off < dt.mr; r_off += mr_step) {

				const int r_cur = dt.r0 + r_off;
				const int mr    = std::min( mr_step, dt.mr - r_off );
				const size_t need_tmp = (size_t)mr * (size_t)dt.nc;

				if (tmp_dot_buf.size() < need_tmp)
					tmp_dot_buf.resize( need_tmp );

				const auto E_slice = pb.E_sub_T.middleCols( r_cur, mr );
				Eigen::Map<Eigen::MatrixXd> tmp_dot( tmp_dot_buf.data(), mr, dt.nc );

				#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
					const double tg0 = omp_get_wtime();
				#endif

				tmp_dot.noalias() = E_slice.transpose() * S_slice;

				#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
					const double tg1 = omp_get_wtime();
					my_gemm += (tg1 - tg0);
					my_fl   += 2.0 * (double)mr * (double)dt.nc * (double)n_cols;
				#endif

				const int *erows = pb.e_rows.data() + r_cur;
				const int cc_off = (dt.nc > 1) ? ((b * 7 + (r_cur >> 8) * 13) % dt.nc) : 0;

				for (int cc_i = 0; cc_i < dt.nc; cc_i++) {

					int cc = cc_i + cc_off;
					if (cc >= dt.nc)
						cc -= dt.nc;

					const int j           = satom[ dt.c0 + cc ];
					double *dst_col       = dot_s_base + (size_t)j * n_sp;
					const double *src_col = tmp_dot.col( cc ).data();

					col_locks[ c_struc[ s ] + j ].lock();
					if (dense_r) {
						double *dst_sub = dst_col + r_cur;
						for (int rr = 0; rr < mr; rr++)
							dst_sub[ rr ] += src_col[ rr ];
					} else
						for (int rr = 0; rr < mr; rr++)
							dst_col[ erows[ rr ] ] += src_col[ rr ];
					col_locks[ c_struc[ s ] + j ].unlock();
				}

				#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
					my_lock += (omp_get_wtime() - tg1);
				#endif
			}
		}

		#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
			prof_pack[ tid ] = my_pack;
			prof_gemm[ tid ] = my_gemm;
			prof_lock[ tid ] = my_lock;
			prof_fl[ tid ]   = my_fl;
		#endif
	}


	#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_PRED) || defined(CXF_PROFILE_ENVS_STRUC)
		const double td3 = omp_get_wtime();
		double s_pk = 0.0, s_gm = 0.0, s_lk = 0.0, fl_tot = 0.0;
		double min_t = 1e30, max_t = 0.0;
		for (int t = 0; t < use_threads; t++) {
			s_pk   += prof_pack[ t ];
			s_gm   += prof_gemm[ t ];
			s_lk   += prof_lock[ t ];
			fl_tot += prof_fl[ t ];
			const double tot = prof_pack[ t ] + prof_gemm[ t ] + prof_lock[ t ];
			if (tot < min_t) min_t = tot;
			if (tot > max_t) max_t = tot;
		}
		const double avg_gm = s_gm / use_threads;
		const double gm_tf  = (avg_gm > 0.0) ? (fl_tot / avg_gm * 1e-12) : 0.0;
		std::printf( "  B2Dot: total=%.2f | setup=%.2f zero=%.2f work=%.2f ms (n_dot=%d, thr=%d)\n",
			(td3 - td0) * 1e3, (td1 - td0) * 1e3, (td2 - td1) * 1e3, (td3 - td2) * 1e3, n_dot, use_threads );
		std::printf( "    B2Dot split: avg[ packS=%.2f gemm=%.2f (%.2f TF/s) lock+scat=%.2f ] thr[ min=%.2f max=%.2f ] ms\n",
			(s_pk / use_threads) * 1e3, avg_gm * 1e3, gm_tf, (s_lk / use_threads) * 1e3,
			min_t * 1e3, max_t * 1e3 );
	#endif


	#ifdef CXF_DIAG_B2
	{
		//static bool diag_dot_done = false;
		//if (!diag_dot_done) {
			//diag_dot_done = true;
			double dot_gf = 0.0, max_task_gf = 0.0;
			for (const auto & dt : dot_tasks) {
				const B2PredCache::PairBlock & pb = pred_cache.by_species[ dt.s ].blocks[ dt.b ];
				const double gf = 2.0e-9 * (double)pb.n_cols * (double)dt.mr * (double)dt.nc;
				//const double gf = 2.0e-9 * (double)dt.weight;
				dot_gf += gf;
				if (gf > max_task_gf) max_task_gf = gf;
			}
			int n_valid = 0, sum_pop = 0;
			for (int s = 0; s < n_types; s++) {
				for (int j = 0; j < slot.cached_n_struc[ s ]; j++) {
					if (!slot.cached_valid_atom[ s ][ j ]) continue;
					n_valid++;
					uint64_t m = slot.cached_sbv_mask[ s ][ j ];
					while (m) { sum_pop += (int)(m & 1); m >>= 1; }
				}
			}
			std::printf( "=== [DIAG B2Dot] n_dot=%d | total=%.2f GFLOPs | avg_task=%.4f GF | max_task=%.4f GF | avg_active_sp/atom=%.2f ===\n",
				n_dot, dot_gf, n_dot > 0 ? dot_gf / n_dot : 0.0, max_task_gf,
				n_valid > 0 ? (double)sum_pop / n_valid : 0.0 );
			std::fflush( stdout );
		//}
	}
	#endif


	slot.valid = true;

	PK_TIMER_STOP_3B( inst, XFLARE_FNDP_ComputeDotVals_B2 );
}




static void compute_b2_force_dot_adjoint(
		const B2PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		const KernelDotSlot & slot,
		const double *W_ptr,
		const std::vector<int> & atom_species,
		const std::vector<int> & force_start,
		double *f1_ptr,
		const std::vector<size_t> & f1_off,
		PredWorkspace & ws
) {

	#ifdef CXF_PROFILE_PRED
		const double t0 = omp_get_wtime();
	#endif

	const int nos          = pred_cache.nos;
	const int n_l          = pred_cache.n_l;
	const int n_radial     = pred_cache.n_radial;
	const int n_harmonics  = n_l * n_l;
	const int n_blocks     = pred_cache.n_blocks;
	const int n_types      = (int)pred_cache.by_species.size();

	const double *sbv      = struc.m_single_bond_vals.GetRawPointer_CM_Const();

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
		const CPKCustomFloat_ForceDervs *sbfd = struc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const double *sbfd   = struc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif

	const size_t   sbv_y  = (size_t)struc.m_single_bond_vals.GetRows();
	const size_t   sbfd_y = (size_t)struc.m_single_bond_force_dervs.GetRows();

	const bool use_bitmask   = (nos <= 64);
	const uint64_t full_mask = (nos >= 64) ? ~uint64_t{0} : ((uint64_t{1} << nos) - 1);

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
	#else
		constexpr int max_threads = 1;
	#endif


	struct SpeciesWork {
		int n_sparse = 0, n_struc = 0;
		size_t dot_off = 0;
		std::vector<uint64_t> neigh_mask;
		std::vector<std::vector<int>> v_atoms;
		std::vector<size_t> v_off, wsub_off;
		std::vector<int> v_pos; // [b * n_struc + j ]
	};


	struct PackWTask {
		int s;
		int b;
		int jj0;
		int jjb;
	};


	struct AtomSlot {
		int s;
		int j;
	};


	struct VBlockRef {
		int s;
		int b;
		int64_t weight;
	};


	struct VTask {
		int s;
		int b;
		int j0;
		int jb;
	};


	std::vector<SpeciesWork> sw( n_types );
	std::vector<PackWTask> packW_tasks;
	std::vector<AtomSlot>  all_atoms;
	std::vector<VBlockRef> v_blocks;
	std::vector<VTask>     v_tasks;

	size_t total_Wsub = 0, total_V = 0;
	all_atoms.reserve( struc.m_n_atoms );

	for (int s = 0; s < n_types; s++) {

		const B2PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sparse = slot.cached_n_sparse[ s ];
		const int n_struc  = slot.cached_n_struc[ s ];

		if (n_struc == 0)
			continue;

		if ((n_sparse == 0) || sc.blocks.empty()) {
			const size_t n_f1 = (size_t)struc.m_n_neighbors_by_type[ s ] * 3;
			if (n_f1 > 0)
				std::memset( f1_ptr + f1_off[ s ], 0, n_f1 * sizeof(double) );
			continue;
		}

		SpeciesWork & w = sw[ s ];
		w.n_sparse = n_sparse;
		w.n_struc  = n_struc;
		w.dot_off  = slot.cached_dot_off[ s ];

		const std::vector<uint8_t> & valid_atom = slot.cached_valid_atom[ s ];
		const std::vector<uint64_t> & sbv_mask  = slot.cached_sbv_mask[ s ];

		w.neigh_mask.assign( n_struc, full_mask );

		for (int j = 0; j < n_struc; j++) {

			all_atoms.push_back( { s, j } );

			if (!valid_atom[ j ] || !use_bitmask)
				continue;

			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
			uint64_t nm = 0;
			for (int k = 0; k < n_neigh; k++)
				nm |= (uint64_t{1} << atom_species[ struc.m_neighbor_indices[ s ][ c_neigh + k ] ]);
			w.neigh_mask[ j ] = nm;
		}

		w.v_atoms.resize(  n_blocks );
		w.v_off.assign(    n_blocks, 0 );
		w.wsub_off.assign( n_blocks, 0 );
		w.v_pos.assign( (size_t)n_blocks * n_struc, -1 );

		for (int b = 0; b < n_blocks; b++) {

			const B2PredCache::PairBlock & pb = sc.blocks[ b ];
			const int mb = (int)pb.e_rows.size();

			if (mb == 0)
				continue;

			const uint64_t bit1 = use_bitmask ? (uint64_t{1} << pb.s1) : 0;
			const uint64_t bit2 = use_bitmask ? (uint64_t{1} << pb.s2) : 0;

			w.v_atoms[ b ].reserve( n_struc );

			for (int j = 0; j < n_struc; j++) {

				if (!valid_atom[ j ])
					continue;

				bool active = true;

				if (use_bitmask) {
					const bool b1 = (sbv_mask[ j ] & bit1) != 0;
					const bool b2 = (sbv_mask[ j ] & bit2) != 0;
					const bool n1 = (w.neigh_mask[ j ] & bit1) != 0;
					const bool n2 = (w.neigh_mask[ j ] & bit2) != 0;
					active = (n1 && b2) || (n2 && b1);
				}

				if (active) {
					w.v_pos[ (size_t)b * n_struc + j ] = (int)w.v_atoms[ b ].size();
					w.v_atoms[ b ].push_back( j );
				}
			}

			const int nv = (int)w.v_atoms[ b ].size();
			if (nv > 0) {
				w.v_off[ b ] = total_V;
				total_V += (size_t)pb.n_cols * nv;
				if (!((mb == n_sparse) && (nv == n_struc))) {
					w.wsub_off[ b ] = total_Wsub;
					total_Wsub += (size_t)mb * nv;
					for (int jj0 = 0; jj0 < nv; jj0 += 32)
						packW_tasks.push_back( { s, b, jj0, std::min( 32, nv - jj0 ) } );
				}
				v_blocks.push_back( { s, b, (int64_t)pb.n_cols * mb * nv } );
			}
		}
	}

	if (all_atoms.empty())
		return;

	int64_t total_v_work = 0;
	for (const auto & vb : v_blocks)
		total_v_work += vb.weight;

	const int64_t max_task_w = std::max<int64_t>( 1, (total_v_work * 3) / (4 * max_threads) );

	auto n_strips_for_block = [&]( int s, int b, int jb_t ) -> int {
		const B2PredCache::PairBlock & pb = pred_cache.by_species[ s ].blocks[ b ];
		const int nv     = (int)sw[ s ].v_atoms[ b ].size();
		const int mb     = (int)pb.e_rows.size();
		const int n_buf  = std::max( 1, (nv + jb_t - 1) / jb_t );
		const int64_t bw = (int64_t)pb.n_cols * (int64_t)mb * (int64_t)nv;
		const int n_w    = (int)std::max<int64_t>( 1, (bw + max_task_w - 1) / max_task_w );
		return std::min( nv, std::max( n_buf, n_w ) );
	};

	//constexpr int kJbChoices[] = { 96, 64, 48, 24, 16 };
	constexpr int kJbChoices[] = { 128, 96, 64, 48, 24, 16 };
	int jb_target = 16;
	for (int cand : kJbChoices) {
		jb_target = cand;
		int cnt = 0;
		for (const auto & vb : v_blocks)
			cnt += n_strips_for_block( vb.s, vb.b, jb_target );
		if (cnt >= 3 * max_threads)
			break;
	}

	// LPT sort by heaviest single-strip weight; sibling j-strips stay consecutive for L3 reuse
	for (auto & vb : v_blocks) {
		const B2PredCache::PairBlock & pb = pred_cache.by_species[ vb.s ].blocks[ vb.b ];
		const int nv       = (int)sw[ vb.s ].v_atoms[ vb.b ].size();
		const int mb       = (int)pb.e_rows.size();
		const int n_strips = n_strips_for_block( vb.s, vb.b, jb_target );
		const int max_jb   = (nv + n_strips - 1) / n_strips;
		vb.weight          = (int64_t)pb.n_cols * (int64_t)mb * (int64_t)max_jb;
	}

	std::sort( v_blocks.begin(), v_blocks.end(), []( const VBlockRef & x, const VBlockRef & y ) {
			return x.weight > y.weight;
		} );

	v_tasks.reserve( v_blocks.size() * 4 );

	for (const auto & vb : v_blocks) {
		const int nv       = (int)sw[ vb.s ].v_atoms[ vb.b ].size();
		const int n_strips = n_strips_for_block( vb.s, vb.b, jb_target );
		int j0 = 0;
		for (int st = 0; st < n_strips; st++) {
			const int rem    = nv - j0;
			const int rem_st = n_strips - st;
			const int jb = (rem_st == 1)
				? rem
				: std::min( rem, (((rem + rem_st - 1) / rem_st + 7) / 8) * 8 );
			if (jb <= 0)
				break;
			v_tasks.push_back( { vb.s, vb.b, j0, jb } );
			j0 += jb;
		}
	}

	const int n_atoms     = (int)all_atoms.size();
	const int n_packW     = (int)packW_tasks.size();
	const int n_v         = (int)v_tasks.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( {1, n_v, n_atoms } ) );
	#elif defined(CXF_PROFILE_PRED)
		constexpr int use_threads = 1;
	#endif

	double *Wsub_ptr = ws.W_sub_buf.ensure( std::max<size_t>( 1, total_Wsub ) );
	double *V_packed = ws.V_buf.ensure(     std::max<size_t>( 1, total_V ) );

	#ifdef CXF_PROFILE_PRED
		const double t1 = omp_get_wtime();
		double t2 = t1, t3 = t1;
		std::vector<double> prof_v( use_threads, 0.0 ), prof_vfl( use_threads, 0.0 );
	#endif

	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		#ifdef CXF_PROFILE_PRED
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				const int tid = omp_get_thread_num();
			#else
				constexpr int tid = 0;
			#endif
			double my_v = 0.0, my_vfl = 0.0;
		#endif

		thread_local std::vector<double> w_bond;
		if (w_bond.size() < (size_t)n_radial * n_harmonics)
			w_bond.resize( (size_t)n_radial * n_harmonics );


		// 1. Pack W_sub in 32-atom chunks across all sparse blocks
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_packW; t++) {

			const PackWTask & pt = packW_tasks[ t ];
			const B2PredCache::PairBlock & pb = pred_cache.by_species[ pt.s ].blocks[ pt.b ];
			const SpeciesWork & w = sw[ pt.s ];
			const int n_sp = w.n_sparse;
			const int mb = (int)pb.e_rows.size();
			const std::vector<int> & va = w.v_atoms[ pt.b ];
			double *dst_blk = Wsub_ptr + w.wsub_off[ pt.b ];

			for (int k = 0; k < pt.jjb; k++) {
				const int jj = pt.jj0 + k;
				const double *src = W_ptr + w.dot_off + (size_t)va[ jj ] * n_sp;
				double *dst       = dst_blk + (size_t)jj * mb;
				if (mb == n_sp)
					std::memcpy( dst, src, (size_t)mb * sizeof(double) );
				else
					for (int r = 0; r < mb; r++)
						dst[ r ] = src[ pb.e_rows[ r ] ];
			}
		}


		#ifdef CXF_PROFILE_PRED
			PK_PRAGMA_OMP_PRIMARY
			{
				t2 = omp_get_wtime();
			}
		#endif


		// 2. Contiguous NN DGEMM: V_strip = E_sub_T * W_strip
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_v; t++) {

			const VTask & vt = v_tasks[ t ];
			const B2PredCache::PairBlock & pb = pred_cache.by_species[ vt.s ].blocks[ vt.b ];
			const SpeciesWork & w = sw[ vt.s ];
			const int mb = (int)pb.e_rows.size();
			const int nv = (int)w.v_atoms[ vt.b ].size();
			const double *Wb_p = ((mb == w.n_sparse) && (nv == w.n_struc))
									  ? (W_ptr + w.dot_off)
									  : (Wsub_ptr + w.wsub_off[ vt.b ]);

			Eigen::Map<const Eigen::MatrixXd> W_strip(
				Wb_p + (size_t)vt.j0 * mb, mb, vt.jb
			);

			Eigen::Map<Eigen::MatrixXd> V_strip(
				V_packed + w.v_off[ vt.b ] + (size_t)vt.j0 * pb.n_cols, pb.n_cols, vt.jb
			);

			#ifdef CXF_PROFILE_PRED
				const double tv0 = omp_get_wtime();
			#endif
			
			V_strip.noalias() = pb.E_sub_T * W_strip;

			#ifdef CXF_PROFILE_PRED
				my_v   += (omp_get_wtime() - tv0);
				my_vfl += 2.0 * (double)pb.n_cols * (double)mb * (double)vt.jb;
			#endif
		}

		#ifdef CXF_PROFILE_PRED
			prof_v[ tid ]   = my_v;
			prof_vfl[ tid ] = my_vfl;
			PK_PRAGMA_OMP_PRIMARY
			{
				t3 = omp_get_wtime();
			}
		#endif


		// 3. Bond contraction (V -> w_bond -> real f1 per neighbor)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 2)" )
		for (int idx = 0; idx < n_atoms; idx++) {

			const int s       = all_atoms[ idx ].s;
			const int j       = all_atoms[ idx ].j;
			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];

			if (n_neigh == 0)
				continue;

			double *f1_atom = f1_ptr + f1_off[ s ] + (size_t)c_neigh * 3;

			if (!slot.cached_valid_atom[ s ][ j ]) {
				std::memset( f1_atom, 0, (size_t)n_neigh * 3 * sizeof(double) );
				continue;
			}

			const SpeciesWork & w = sw[ s ];
			const B2PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
			const int atom  = struc.m_atom_indices[ s ][ j ];
			const double *sbv_atom = sbv + (size_t)atom * sbv_y;
			const uint64_t nm = w.neigh_mask[ j ];
			const uint64_t bm = slot.cached_sbv_mask[ s ][ j ];

			for (int sp = 0; sp < nos; sp++) {
				const int nbv_sp = pred_cache.nbas_rad[ sp ] * n_harmonics;
				if ((nbv_sp > 0) && (!use_bitmask || (nm & (uint64_t{1} << sp))))
					std::memset( &w_bond[ (size_t)pred_cache.bond_off[ sp ] ], 0, (size_t)nbv_sp * sizeof(double) );
			}

			for (int b = 0; b < n_blocks; b++) {

				const int jj = w.v_pos[ (size_t)b * w.n_struc + j ];

				if (jj < 0)
					continue;

				const B2PredCache::PairBlock & pb = sc.blocks[ b ];
				const double *vcol = V_packed + w.v_off[ b ] + (size_t)jj * pb.n_cols;
				const int s1     = pb.s1;
				const int s2     = pb.s2;
				const int N1     = pred_cache.nbas_rad[ s1 ];
				const int N2     = pred_cache.nbas_rad[ s2 ];
				const int r1_off = pred_cache.rad_off[ s1 ];
				const int r2_off = pred_cache.rad_off[ s2 ];
				int ci = 0;

				if (s1 == s2) {
					for (int n1_loc = 0; n1_loc < N1; n1_loc++) {
						const int n1 = r1_off + n1_loc;
						for (int n2_loc = n1_loc; n2_loc < N1; n2_loc++) {
							const int n2 = r2_off + n2_loc;
							for (int l = 0; l < n_l; l++) {
								const double v  = vcol[ ci++ ];
								const int lm0   = l * l;
								const int n_m   = 2 * l + 1;
								const int base1 = n1 * n_harmonics + lm0;
								const int base2 = n2 * n_harmonics + lm0;
								if (n1_loc == n2_loc) {
									const double v2 = 2.0 * v;
									for (int m = 0; m < n_m; m++)
										w_bond[ base1 + m ] += v2 * sbv_atom[ base1 + m ];
								} else {
									for (int m = 0; m < n_m; m++) {
										w_bond[ base1 + m ] += v * sbv_atom[ base2 + m ];
										w_bond[ base2 + m ] += v * sbv_atom[ base1 + m ];
									}
								}
							}
						}
					}
				} else {
					const bool do1 = !use_bitmask ||
						(((nm & (uint64_t{1} << s1)) != 0) && ((bm & (uint64_t{1} << s2)) != 0));
					const bool do2 = !use_bitmask ||
						(((nm & (uint64_t{1} << s2)) != 0) && ((bm & (uint64_t{1} << s1)) != 0));
					for (int n1_loc = 0; n1_loc < N1; n1_loc++) {
						const int n1 = r1_off + n1_loc;
						for (int n2_loc = 0; n2_loc < N2; n2_loc++) {
							const int n2 = r2_off + n2_loc;
							for (int l = 0; l < n_l; l++) {
								const double v  = vcol[ ci++ ];
								const int lm0   = l * l;
								const int n_m   = 2 * l + 1;
								const int base1 = n1 * n_harmonics + lm0;
								const int base2 = n2 * n_harmonics + lm0;
								if (do1 && do2) {
									for (int m = 0; m < n_m; m++) {
										w_bond[ base1 + m ] += v * sbv_atom[ base2 + m ];
										w_bond[ base2 + m ] += v * sbv_atom[ base1 + m ];
									}
								} else if (do1) {
									for (int m = 0; m < n_m; m++)
										w_bond[ base1 + m ] += v * sbv_atom[ base2 + m ];
								} else if (do2) {
									for (int m = 0; m < n_m; m++)
										w_bond[ base2 + m ] += v * sbv_atom[ base1 + m ];
								}
							}
						}
					}
				}
			}

			const size_t fstart_a = (size_t)force_start[ atom ];

			for (int k = 0; k < n_neigh; k++) {

				const int neigh_idx = struc.m_neighbor_indices[ s ][ c_neigh + k ];
				const int sp_k      = atom_species[ neigh_idx ];
				const int k0        = pred_cache.bond_off[ sp_k ];
				const int nbv_k     = pred_cache.nbas_rad[ sp_k ] * n_harmonics;
				const size_t frow   = fstart_a + (size_t)k * 3;

				double f1_0 = 0.0;
				double f1_1 = 0.0;
				double f1_2 = 0.0;

				for (int p = 0; p < nbv_k; p++) {
					const double wp    = w_bond[ k0 + p ];
					#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
						const CPKCustomFloat_ForceDervs *col = sbfd + (size_t)(k0 + p) * sbfd_y + frow;
						f1_0 += wp * (double)col[ 0 ];
						f1_1 += wp * (double)col[ 1 ];
						f1_2 += wp * (double)col[ 2 ];
					#else
						const double *col = sbfd + (size_t)(k0 + p) * sbfd_y + frow;
						f1_0 += wp * col[ 0 ];
						f1_1 += wp * col[ 1 ];
						f1_2 += wp * col[ 2 ];
					#endif
				}

				double *dst = f1_atom + (size_t)k * 3;
				dst[ 0 ] = f1_0;
				dst[ 1 ] = f1_1;
				dst[ 2 ] = f1_2;
			}
		}
	}


	#ifdef CXF_PROFILE_PRED
		const double t4 = omp_get_wtime();
		double sum_v = 0.0, fl_tot = 0.0;
		double min_v = 1e30, max_v = 0.0;
		for (int t = 0; t < use_threads; t++) {
			sum_v  += prof_v[ t ];
			fl_tot += prof_vfl[ t ];
			if (prof_v[ t ] < min_v) min_v = prof_v[ t ];
			if (prof_v[ t ] > max_v) max_v = prof_v[ t ];
		}
		const double avg_v = sum_v / use_threads;
		const double v_tf  = (avg_v > 0.0) ? (fl_tot / avg_v * 1e-12) : 0.0;
		std::printf( "  B2Adjoint: setup=%.2f  packW=%.2f  V=%.2f  contr=%.2f ms\n",
			(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3 );
		std::printf( "    B2V split (n_v=%d, thr=%d): avg[ gemm=%.2f (%.2f TF/s) ] thr[ min=%.2f max=%.2f ] ms\n",
			n_v, use_threads, avg_v * 1e3, v_tf, min_v * 1e3, max_v * 1e3 );
	#endif


	#ifdef CXF_DIAG_B2
	{
		//static bool diag_v_done = false;
		//if (!diag_v_done) {
			//diag_v_done = true;
			double v_gf = 0.0, max_task_gf = 0.0;
			for (const auto & vt : v_tasks) {
				const B2PredCache::PairBlock & pb = pred_cache.by_species[ vt.s ].blocks[ vt.b ];
				const double gf = 2.0e-9 * (double)pb.n_cols * (double)pb.e_rows.size() * (double)vt.jb;
				v_gf += gf;
				if (gf > max_task_gf) max_task_gf = gf;
			}
			std::printf( "=== [DIAG B2V] n_v_blocks=%d n_v_tasks=%d | total=%.2f GFLOPs | avg_task=%.4f GF | max_task=%.4f GF ===\n",
				(int)v_blocks.size(), n_v, v_gf, n_v > 0 ? v_gf / n_v : 0.0, max_task_gf );
			std::fflush( stdout );
		//}
	}
	#endif
}







// =============================================================================
// SECTION C: ACE B3 (4-body complex descriptor, triplet-block sparsity)
//   - Separable L1D-resident AVX-512 cube contraction (U1 shared by Terms 2 & 3)
//   - Block-parallel B3Dot DGEMM + single-read conflict-free tiled packS
// =============================================================================


// Cache-line-padded spinlock (C++17-compatible; held for ~100-300 ns)
struct alignas(64) PaddedSpinLock {

	void lock() noexcept {
		while (locked.exchange( 1, std::memory_order_acquire ) != 0) {
			while (locked.load( std::memory_order_relaxed ) != 0) {
				// spin on shared cache line
			}
		}
	}


	void unlock() noexcept {
		locked.store( 0, std::memory_order_release );
	}


	/**********************************************************************/


	std::atomic<uint8_t> locked{ 0 };
};




// Pad S_packed leading dimension to 64 B alignment and away from 4 KB (512-double)
// Zen 4 L1D set-associativity multiples.
inline int padded_b3_ld( int n_cols ) {

	int ld = ((n_cols + 7) / 8) * 8;
	const int rem = ld & 511;
	if (rem <= 32)       ld += (40 - rem);
	else if (rem >= 480) ld += (512 - rem) + 40;
	return ld;
}




// Standard textbook Wigner-3j symbol via Racah formula (Condon-Shortley phase)
static double compute_wigner3j( int j1, int j2, int j3, int m1, int m2, int m3 ) {

	if (m1 + m2 + m3 != 0)
		return 0.0;

	if ((std::abs( m1 ) > j1) || (std::abs( m2 ) > j2) || (std::abs( m3 ) > j3))
		return 0.0;

	if ((j3 < std::abs( j1 - j2 )) || (j3 > j1 + j2))
		return 0.0;

	const int max_n = j1 + j2 + j3 + 1;
	std::vector<double> fact( (size_t)max_n + 1, 1.0 );
	const bool use_log = (max_n > 170);

	if (use_log) {
		for (int n = 0; n <= max_n; n++)
			fact[ n ] = std::lgamma( (double)(n + 1) );
	} else
		for (int n = 2; n <= max_n; n++)
			fact[ n ] = fact[ n - 1 ] * (double)n;

	const int k_min = std::max( { 0, j2 - j3 - m1, j1 - j3 + m2 } );
	const int k_max = std::min( { j1 + j2 - j3, j1 - m1, j2 + m2 } );

	if (k_min > k_max)
		return 0.0;

	const double phase = (((j1 - j2 - m3) & 1) != 0) ? -1.0 : 1.0;

	if (!use_log) {

		const double tri = (fact[ j1 + j2 - j3 ] * fact[ j1 - j2 + j3 ] * fact[ -j1 + j2 + j3 ])
						 / fact[ j1 + j2 + j3 + 1 ];

		const double mfact = fact[ j1 + m1 ] * fact[ j1 - m1 ]
						   * fact[ j2 + m2 ] * fact[ j2 - m2 ]
						   * fact[ j3 + m3 ] * fact[ j3 - m3 ];

		const double pre = phase * std::sqrt( tri * mfact );

		double sum = 0.0;

		for (int k = k_min; k <= k_max; k++) {
			const double sgn = ((k & 1) != 0) ? -1.0 : 1.0;
			const double den = fact[ k ]
							 * fact[ j1 + j2 - j3 - k ]
							 * fact[ j1 - m1 - k ]
							 * fact[ j2 + m2 - k ]
							 * fact[ j3 - j2 + m1 + k ]
							 * fact[ j3 - j1 - m2 + k ];
			sum += sgn / den;
		}

		return pre * sum;

	} else {

		const double log_pre = 0.5 * (
			fact[ j1 + j2 - j3 ] + fact[ j1 - j2 + j3 ] + fact[ -j1 + j2 + j3 ] - fact[ j1 + j2 + j3 + 1 ]
		  + fact[ j1 + m1 ] + fact[ j1 - m1 ]
		  + fact[ j2 + m2 ] + fact[ j2 - m2 ]
		  + fact[ j3 + m3 ] + fact[ j3 - m3 ]
		);

		double sum = 0.0;

		for (int k = k_min; k <= k_max; k++) {
			const double sgn = ((k & 1) != 0) ? -1.0 : 1.0;
			const double log_den = fact[ k ]
								 + fact[ j1 + j2 - j3 - k ]
								 + fact[ j1 - m1 - k ]
								 + fact[ j2 + m2 - k ]
								 + fact[ j3 - j2 + m1 + k ]
								 + fact[ j3 - j1 - m2 + k ];
			sum += sgn * std::exp( log_pre - log_den );
		}

		return phase * sum;
	}
}




// Per-l_idx angular basis structured for separable U1/U3 cube contraction
struct B3AngularBasis {


	struct MTriplet {
		int m1_off = 0; // in [0, l1 ]       (h1 = h1_base + m1_off)
		int h1     = 0;
		int h2     = 0;
		int m3_off = 0; // in [0, 2*l3 ]     (h3 = h3_base + m3_off)
		int h3     = 0;
		double w3j = 0.0;
	};



	struct LBlock {
		int l1      = 0;
		int l2      = 0;
		int l3      = 0;
		int h1_base = 0;
		int d1      = 0; // kept m1 >= l1 => d1 = l1 + 1
		int h3_base = 0;
		int d3      = 0; // m3 in [0..2*l3 ] => d3 = 2*l3 + 1
		std::vector<MTriplet> triplets;
	};



	void build( int lmax_ ) {

		lmax        = lmax_;
		n_harmonics = (lmax + 1) * (lmax + 1);
		max_d1      = lmax + 1;
		max_d3      = 2 * lmax + 1;
		l_blocks.clear();

		// Exact loop ordering matching CXF_B3::precompute_angular_indices
		for (int l1 = 0; l1 <= lmax; l1++) {

			for (int l2 = 0; l2 <= lmax; l2++) {

				for (int l3 = 0; l3 <= lmax; l3++) {

					if ((std::abs( l1 - l2 ) > l3) || (l3 > l1 + l2))
						continue;

					if (((l1 + l2 + l3) & 1) != 0)
						continue;

					LBlock lb;
					lb.l1      = l1;
					lb.l2      = l2;
					lb.l3      = l3;
					lb.h1_base = l1 * l1 + l1;
					lb.d1      = l1 + 1;
					lb.h3_base = l3 * l3;
					lb.d3      = 2 * l3 + 1;

					for (int m1 = 0; m1 < 2 * l1 + 1; m1++) {
						for (int m2 = 0; m2 < 2 * l2 + 1; m2++) {
							for (int m3 = 0; m3 < 2 * l3 + 1; m3++) {

								if (m1 + m2 + m3 - l1 - l2 - l3 != 0)
									continue;

								double weight = 0.0;

								if ((m1 > l1) || ((m1 == l1) && (m2 > l2)))
									weight = 2.0;
								else if ((m1 == l1) && (m2 == l2))
									weight = 1.0;
								else
									continue;

								const double w3j = weight * compute_wigner3j(
									l1, l2, l3, m1 - l1, m2 - l2, m3 - l3
								);

								if (w3j == 0.0)
									continue;

								lb.triplets.push_back( {
									m1 - l1,
									l1 * l1 + m1,
									l2 * l2 + m2,
									m3,
									l3 * l3 + m3,
									w3j
								} );
							}
						}
					}

					l_blocks.push_back( std::move( lb ) );
				}
			}
		}
		n_ls = (int)l_blocks.size();
	}


	/*************************************************************************/


	int lmax        = -1;
	int n_harmonics = 0;
	int n_ls        = 0;
	int max_d1      = 0;
	int max_d3      = 0;
	std::vector<LBlock> l_blocks;
};




struct B3PredCache : DescCacheBase {


	struct BlockMeta {
		int s1 = 0, s2 = 0, s3 = 0;
		int N1 = 0, N2 = 0, N3 = 0;
		int shape  = 0; // 0: s1==s2==s3, 1: s1==s2<s3, 2: s1<s2==s3, 3: s1<s2<s3
		int n_tri  = 0; // valid (a,b,c) triplets per l_idx
		int n_cols = 0; // n_tri * n_ls (ordered as [l_idx][u])
		std::vector<int> orig_cols;
		// Maps valid triplet index u -> (a * N2 + b) * N3 + c in the (N1 x N2 x N3) box
		std::vector<int> tri_dst_idx;
	};



	struct TripletBlock {
		std::vector<int> e_rows;
		Eigen::MatrixXd E_sub_T; // (n_cols x e_rows.size()), column-major
	};



	struct SpeciesCache {
		int n_sparse = 0;
		std::vector<TripletBlock> blocks;
	};



	explicit B3PredCache( CPKInstance & inst ) : m_IN( inst ) {
		kind = DescKind::B3;
	}


	~B3PredCache() {
		if (m_size != 0) {
			PK_MEMLOG_FREE( FAST_Pred_Cache_B3, m_size );
			m_size = 0;
		}
	}



	void build( const CXF_ClusterDescriptor & envs, int nos_, const std::vector<int> & nbas_rad_, int lmax_ ) {

		PK_TIMER_START_3( XFLARE_FNDP_BuildPredCache_B3 );

		if (m_size != 0) {
			PK_MEMLOG_FREE( FAST_Pred_Cache_B3, m_size );
		}

		m_size = 0;

		nos         = nos_;
		nbas_rad    = nbas_rad_;
		lmax        = lmax_;
		ang.build( lmax );
		n_ls        = ang.n_ls;
		n_harmonics = ang.n_harmonics;
		n_blocks    = nos * (nos + 1) * (nos + 2) / 6;

		rad_off.assign( nos + 1, 0 );
		bond_off.assign( nos + 1, 0 );
		max_N = 0;
		for (int sp = 0; sp < nos; sp++) {
			rad_off[ sp + 1 ]  = rad_off[ sp ] + nbas_rad[ sp ];
			bond_off[ sp + 1 ] = rad_off[ sp + 1 ] * n_harmonics;
			if (nbas_rad[ sp ] > max_N)
				max_N = nbas_rad[ sp ];
		}
		n_radial = rad_off[ nos ];

		const size_t n_rad_tri = (size_t)n_radial
							   * (size_t)(n_radial + 1)
							   * (size_t)(n_radial + 2) / 6;

		n_d = (int)(n_rad_tri * (size_t)n_ls);


		// 1. Partition global B3 columns into species-triplet blocks ordered as [l_idx][u]
		block_meta.clear();
		block_meta.resize( n_blocks );

		std::vector<int> blk_lookup( (size_t)nos * nos * nos, -1 );
		std::vector<std::vector<int>> blk_tri_bases( n_blocks );

		int bid = 0;
		for (int s1 = 0; s1 < nos; s1++) {
			for (int s2 = s1; s2 < nos; s2++) {
				for (int s3 = s2; s3 < nos; s3++) {
					B3PredCache::BlockMeta & bm = block_meta[ bid ];
					bm.s1 = s1;
					bm.s2 = s2;
					bm.s3 = s3;
					bm.N1 = nbas_rad[ s1 ];
					bm.N2 = nbas_rad[ s2 ];
					bm.N3 = nbas_rad[ s3 ];
					if ((s1 == s2) && (s2 == s3)) bm.shape = 0;
					else if (s1 == s2)            bm.shape = 1;
					else if (s2 == s3)            bm.shape = 2;
					else                          bm.shape = 3;

					if ((bm.N1 > 0) && (bm.N2 > 0) && (bm.N3 > 0)) {
						const bool eq12 = ((bm.shape == 0) || (bm.shape == 1));
						const bool eq23 = ((bm.shape == 0) || (bm.shape == 2));
						for (int a = 0; a < bm.N1; a++)
							for (int b_ = (eq12 ? a : 0); b_ < bm.N2; b_++)
								for (int c = (eq23 ? b_ : 0); c < bm.N3; c++)
									bm.tri_dst_idx.push_back( (a * bm.N2 + b_) * bm.N3 + c );
					}

					blk_tri_bases[ bid ].reserve( bm.tri_dst_idx.size() );
					blk_lookup[ ((size_t)s1 * nos + s2) * nos + s3 ] = bid++;
				}
			}
		}

		std::vector<int> rad_species( n_radial, 0 );
		for (int sp = 0; sp < nos; sp++)
			for (int n = rad_off[ sp ]; n < rad_off[ sp + 1 ]; n++)
				rad_species[ n ] = sp;

		int col_base = 0;
		for (int n1 = 0; n1 < n_radial; n1++) {
			const int s1 = rad_species[ n1 ];
			for (int n2 = n1; n2 < n_radial; n2++) {
				const int s2 = rad_species[ n2 ];
				for (int n3 = n2; n3 < n_radial; n3++) {
					const int s3 = rad_species[ n3 ];
					const int b  = blk_lookup[ ((size_t)s1 * nos + s2) * nos + s3 ];
					blk_tri_bases[ b ].push_back( col_base );
					col_base += n_ls;
				}
			}
		}

		for (int b = 0; b < n_blocks; b++) {
			B3PredCache::BlockMeta & bm = block_meta[ b ];
			bm.n_tri  = (int)blk_tri_bases[ b ].size();
			bm.n_cols = bm.n_tri * n_ls;
			bm.orig_cols.reserve( bm.n_cols );
			for (int l = 0; l < n_ls; l++)
				for (int base : blk_tri_bases[ b ])
					bm.orig_cols.push_back( base + l );
		}


		// 2. Compress nonzero sparse rows into E_sub_T across all (s, b) tasks in parallel
		const int n_types = envs.m_n_types;
		by_species.clear();
		by_species.resize( n_types );


		struct BuildTask {
			int s;
			int b;
			int64_t weight;
		};


		std::vector<BuildTask> tasks;
		tasks.reserve( (size_t)n_types * n_blocks );

		for (int s = 0; s < n_types; s++) {

			B3PredCache::SpeciesCache & sc = by_species[ s ];

			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & E = envs.m_descriptors[ s ];
			#else
				const CPKLAMatrixD & E = envs.m_descriptors[ s ];
			#endif

			const int n_sp = E.GetRows();
			const int n_c  = E.GetCols();
			sc.n_sparse    = n_sp;

			if ((n_sp == 0) || (n_c == 0))
				continue;

			if (n_c != n_d) {
				m_IN.pkiprintf_err( "\nB3PredCache::build(): Error: B3 sparse descriptor column count does not match settings / angular basis.\n\n" );
				PKABORT;
			}

			sc.blocks.resize( n_blocks );

			for (int b = 0; b < n_blocks; b++)
				tasks.push_back( { s, b, (int64_t)n_sp * block_meta[ b ].n_cols } );
		}

		std::sort( tasks.begin(), tasks.end(), []( const BuildTask & x, const BuildTask & y ) {
				return x.weight > y.weight;
			} );

		const int n_tasks = (int)tasks.size();

		PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
		for (int t = 0; t < n_tasks; t++) {

			const int s    = tasks[ t ].s;
			const int b    = tasks[ t ].b;
			const int n_sp = by_species[ s ].n_sparse;
			const B3PredCache::BlockMeta & bm = block_meta[ b ];
			B3PredCache::TripletBlock & tb    = by_species[ s ].blocks[ b ];

			if (bm.n_cols == 0) {
				tb.E_sub_T.resize( 0, 0 );
				continue;
			}

			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & E = envs.m_descriptors[ s ];
				const CPKCustomFloat_DescVals *Ep = E.GetRawPointer_CM_Const();
			#else
				const CPKLAMatrixD & E = envs.m_descriptors[ s ];
				const double *Ep = E.GetRawPointer_CM_Const();
			#endif

			const size_t ld_E = (size_t)n_sp;

			std::vector<uint8_t> row_nz( n_sp, 0 );
			int nz_count = 0;

			for (int c = 0; (c < bm.n_cols) && (nz_count < n_sp); c++) {

				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKCustomFloat_DescVals *src = Ep + (size_t)bm.orig_cols[ c ] * ld_E;
				#else
					const double *src = Ep + (size_t)bm.orig_cols[ c ] * ld_E;
				#endif

				for (int i = 0; i < n_sp; i++) {

					#ifdef PK_XFLARE_LOWPREC_DESC_VALS
						if (!row_nz[ i ] && ((double)src[ i ] != 0.0)) {
					#else
						if (!row_nz[ i ] && (src[ i ] != 0.0)) {
					#endif
							row_nz[ i ] = 1;
							nz_count++;
					}
				}
			}

			tb.e_rows.reserve( nz_count );
			for (int i = 0; i < n_sp; i++)
				if (row_nz[ i ])
					tb.e_rows.push_back( i );

			const int mb = (int)tb.e_rows.size();
			tb.E_sub_T.resize( bm.n_cols, mb );

			if (mb == 0)
				continue;

			double *dst_base   = tb.E_sub_T.data();
			const size_t nc_sz = (size_t)bm.n_cols;

			for (int r0 = 0; r0 < mb; r0 += 64) {

				const int rb = std::min( 64, mb - r0 );

				for (int c = 0; c < bm.n_cols; c++) {

					#ifdef PK_XFLARE_LOWPREC_DESC_VALS
						const CPKCustomFloat_DescVals *src = Ep + (size_t)bm.orig_cols[ c ] * ld_E;
					#else
						const double *src = Ep + (size_t)bm.orig_cols[ c ] * ld_E;
					#endif

					if (mb == n_sp) {
						for (int r = 0; r < rb; r++)
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								dst_base[ (size_t)(r0 + r) * nc_sz + c ] = (double)src[ r0 + r ];
							#else
								dst_base[ (size_t)(r0 + r) * nc_sz + c ] = src[ r0 + r ];
							#endif
					} else {
						for (int r = 0; r < rb; r++)
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								dst_base[ (size_t)(r0 + r) * nc_sz + c ] = (double)src[ tb.e_rows[ r0 + r ] ];
							#else
								dst_base[ (size_t)(r0 + r) * nc_sz + c ] = src[ tb.e_rows[ r0 + r ] ];
							#endif
					}
				}
			}
		}

		// Summed here, not in the parallel loop, to avoid a race on m_size
		for (int s = 0; s < n_types; s++)
			for (const B3PredCache::TripletBlock & tb : by_species[ s ].blocks)
				m_size += (size_t)tb.E_sub_T.size() * sizeof(double);

		if (m_size != 0) {
			PK_MEMLOG_ALLOCATE( FAST_Pred_Cache_B3, m_size );
		}

		PK_TIMER_STOP_3( XFLARE_FNDP_BuildPredCache_B3 );
	}


	/*************************************************************************************/


	CPKInstance & m_IN;
	int nos = 0, max_N = 0, lmax = 0, n_ls = 0, n_harmonics = 0, n_radial = 0;
	int n_blocks = 0, n_d = 0;
	std::vector<int> nbas_rad;
	std::vector<int> rad_off;  // [nos + 1]
	std::vector<int> bond_off; // [nos + 1] = rad_off[sp] * n_harmonics
	B3AngularBasis ang;
	std::vector<BlockMeta> block_meta; // [n_blocks], shared across all central species
	std::vector<SpeciesCache> by_species;
	size_t m_size = 0;
};




static void compute_b3_dot_vals(
		CPKInstance & inst,
		const B3PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		KernelDotSlot & slot,
		PredWorkspace & ws
) {

	PK_TIMER_START_3B( inst, XFLARE_FNDP_ComputeDotVals_B3 );

	#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
		const double td0 = omp_get_wtime();
	#endif

	const int nos          = pred_cache.nos;
	const int n_harmonics  = pred_cache.n_harmonics;
	const int n_blocks     = pred_cache.n_blocks;
	const int n_types      = (int)pred_cache.by_species.size();

	const std::complex<double> *sbv = struc.m_complex_single_bond_vals.GetRawPointer_CM_Const();
	const size_t sbv_y = (size_t)struc.m_complex_single_bond_vals.GetRows();

	const bool use_bitmask   = (nos <= 64);
	const uint64_t full_mask = (nos >= 64) ? ~uint64_t{0} : ((uint64_t{1} << nos) - 1);

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads    = omp_get_max_threads();
	#endif

	slot.valid          = false;
	slot.cached_n_atoms = struc.m_n_atoms;
	slot.cached_n_types = n_types;
	slot.cached_n_sparse.assign( n_types, 0 );
	slot.cached_n_struc.assign( n_types, 0 );
	slot.cached_dot_off.assign( n_types, 0 );
	slot.cached_valid_atom.assign( n_types, {} );
	slot.cached_sbv_mask.assign( n_types, {} );


	struct PackSTask {
		int s;
		int b;
		int c0;
		int nc;
	};


	struct DotBlockRef {
		int s;
		int b;
		int64_t weight;
	};


	struct DotTask {
		int s;
		int b;
		int r0;
		int mr;
		int c0;
		int nc;
	};


	std::vector<int> c_struc( n_types, 0 );
	int total_struc = 0;

	std::vector<std::vector<std::vector<int>>> s_atoms( n_types );
	std::vector<std::vector<size_t>> s_off( n_types );
	std::vector<std::vector<int>> s_ld( n_types );
	std::vector<PackSTask>   packS_tasks;
	std::vector<DotBlockRef> dot_blocks;
	std::vector<DotTask>     dot_tasks;

	size_t total_dot = 0, total_S = 0;

	for (int s = 0; s < n_types; s++) {

		const B3PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sparse = sc.n_sparse;
		const int n_struc  = struc.m_n_clusters_by_type[ s ];
		slot.cached_n_sparse[ s ] = n_sparse;
		slot.cached_n_struc[ s ]  = n_struc;

		c_struc[ s ]   = total_struc;
		total_struc += n_struc;

		slot.cached_valid_atom[ s ].assign( n_struc, 0 );
		slot.cached_sbv_mask[ s ].assign( n_struc, full_mask );

		if (n_struc > 0) {

			const double *norms = struc.m_descriptor_norms[ s ].GetRawPointer_Const();

			for (int j = 0; j < n_struc; j++) {

				if (norms[ j ] < kEmptyThresh)
					continue;

				slot.cached_valid_atom[ s ][ j ] = 1;

				if (!use_bitmask)
					continue;

				const int atom = struc.m_atom_indices[ s ][ j ];
				const std::complex<double> *sbv_atom = sbv + (size_t)atom * sbv_y;
				uint64_t bm = 0;

				for (int sp = 0; sp < nos; sp++) {
					const int nbv_sp = pred_cache.nbas_rad[ sp ] * n_harmonics;
					if (nbv_sp == 0)
						continue;
					const std::complex<double> *blk = sbv_atom + (size_t)pred_cache.bond_off[ sp ];
					for (int p = 0; p < nbv_sp; p++) {
						if ((blk[ p ].real() != 0.0) || (blk[ p ].imag() != 0.0)) {
							bm |= (uint64_t{1} << sp);
							break;
						}
					}
				}

				slot.cached_sbv_mask[ s ][ j ] = bm;
			}
		}

		if ((n_sparse == 0) || (n_struc == 0) || sc.blocks.empty())
			continue;

		if (struc.m_descriptors[ s ].GetCols() != pred_cache.n_d) {
			inst.pkiprintf_err( "\ncompute_b3_dot_vals(): Error: B3 structure descriptor column count does not match sparse cache.\n\n" );
			PKABORT;
		}

		slot.cached_dot_off[ s ] = total_dot;
		total_dot += (size_t)n_sparse * n_struc;

		s_atoms[ s ].resize( n_blocks );
		s_off[ s ].assign( n_blocks, 0 );
		s_ld[ s ].assign( n_blocks, 0 );

		for (int b = 0; b < n_blocks; b++) {

			const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ b ];
			const B3PredCache::TripletBlock & tb = sc.blocks[ b ];
			const int mb = (int)tb.e_rows.size();

			if (mb == 0)
				continue;

			const uint64_t bit1 = use_bitmask ? (uint64_t{1} << bm.s1) : 0;
			const uint64_t bit2 = use_bitmask ? (uint64_t{1} << bm.s2) : 0;
			const uint64_t bit3 = use_bitmask ? (uint64_t{1} << bm.s3) : 0;
			s_atoms[ s ][ b ].reserve( n_struc );

			for (int j = 0; j < n_struc; j++) {
				if (!slot.cached_valid_atom[ s ][ j ])
					continue;
				if (!use_bitmask)
					s_atoms[ s ][ b ].push_back( j );
				else {
					const uint64_t mask = slot.cached_sbv_mask[ s ][ j ];
					if ((mask & bit1) && (mask & bit2) && (mask & bit3))
						s_atoms[ s ][ b ].push_back( j );
				}
			}

			const int ns = (int)s_atoms[ s ][ b ].size();

			if (ns > 0) {

				const int ld_p  = padded_b3_ld( bm.n_cols );
				s_ld[ s ][ b ]  = ld_p;
				s_off[ s ][ b ] = total_S;
				total_S += (size_t)ld_p * ns;

				// Split packS along columns so every column of S is read ONCE across all cores
				constexpr int c_chunk = 1024;

				for (int c0 = 0; c0 < bm.n_cols; c0 += c_chunk)
					packS_tasks.push_back( { s, b, c0, std::min( c_chunk, bm.n_cols - c0 ) } );

				dot_blocks.push_back( { s, b, (int64_t)bm.n_cols * mb * ns } );
			}
		}
	}

	slot.cached_total_dot = total_dot;

	if (total_dot == 0) {
		slot.valid = true;
		PK_TIMER_STOP_3B( inst, XFLARE_FNDP_ComputeDotVals_B3 );
		return;
	}


	// Check max active sparse rows per block: for Regime 2 (max_mb <= 128),
	// L2-fused packS_tile + gemm eliminates the ~2.5 GB DRAM round-trip of S_packed.
	int max_mb = 0;
	for (const auto & db : dot_blocks) {
		const int mb = (int)pred_cache.by_species[ db.s ].blocks[ db.b ].e_rows.size();
		if (mb > max_mb)
			max_mb = mb;
	}

	if (max_mb <= 128) {


		struct FusedDotTask {
			int s;
			int b;
			int c0;
			int nc;
			int64_t weight;
		};


		std::vector<FusedDotTask> fused_tasks;
		fused_tasks.reserve( dot_blocks.size() * 8 );

		for (const auto & db : dot_blocks) {

			const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ db.b ];
			const int mb   = (int)pred_cache.by_species[ db.s ].blocks[ db.b ].e_rows.size();
			const int ns   = (int)s_atoms[ db.s ][ db.b ].size();
			const int ld_p = s_ld[ db.s ][ db.b ];
			// Keep thread-local S_tile <= ~768 KB (fits cleanly in Zen 4 1 MB private L2)
			const int c_chunk = std::max( 4, std::min( 16, (96 * 1024) / std::max( 1, ld_p ) ) );
			const int n_ch    = std::max( 1, (ns + c_chunk - 1) / c_chunk );
			int c0 = 0;

			for (int ch = 0; ch < n_ch; ch++) {
				const int rem    = ns - c0;
				const int rem_ch = n_ch - ch;
				const int nc     = (rem + rem_ch - 1) / rem_ch;
				if (nc <= 0)
					break;
				fused_tasks.push_back( {
						db.s, db.b, c0, nc,
						(int64_t)bm.n_cols * (int64_t)mb * (int64_t)nc
					} );
				c0 += nc;
			}
		}

		std::sort( fused_tasks.begin(), fused_tasks.end(), []( const FusedDotTask & x, const FusedDotTask & y ) {
				return x.weight > y.weight;
			} );

		const int n_fused = (int)fused_tasks.size();

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int use_threads = std::min( max_threads, std::max( 1, n_fused ) );
		#elif defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
			constexpr int use_threads = 1;
		#endif

		double *dot_ptr = slot.dot_buf.ensure( total_dot );
		std::unique_ptr<PaddedSpinLock[]> col_locks( new PaddedSpinLock[ std::max( 1, total_struc ) ] );

		#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
			const double td1 = omp_get_wtime();
		#endif

		PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
		{
			thread_local std::vector<double> s_tile_buf;
			thread_local std::vector<double> tmp_dot_buf;
			alignas(64) double tile[ 8 ][ 32 ];

			PK_PRAGMA_OMP( "omp for schedule(static)" )
			for (int c_idx = 0; c_idx < total_struc; c_idx++) {
				int s = 0;
				while ((s + 1 < n_types) && (c_idx >= c_struc[ s + 1 ]))
					s++;
				const int j    = c_idx - c_struc[ s ];
				const int n_sp = slot.cached_n_sparse[ s ];
				if (n_sp > 0)
					std::memset(
						dot_ptr + slot.cached_dot_off[ s ] + (size_t)j * n_sp,
						0, (size_t)n_sp * sizeof(double)
					);
			}

			PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
			for (int t = 0; t < n_fused; t++) {

				const FusedDotTask & ft = fused_tasks[ t ];
				const int s          = ft.s;
				const int b          = ft.b;
				const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ b ];
				const B3PredCache::TripletBlock & tb = pred_cache.by_species[ s ].blocks[ b ];
				const std::vector<int> & satom = s_atoms[ s ][ b ];
				const int n_sp       = slot.cached_n_sparse[ s ];
				const int n_st       = slot.cached_n_struc[ s ];
				const int ns         = (int)satom.size();
				const int mb         = (int)tb.e_rows.size();
				const int n_cols     = bm.n_cols;
				const size_t ld_pack = (size_t)s_ld[ s ][ b ];

				const size_t need_s = ld_pack * (size_t)ft.nc;

				if (s_tile_buf.size() < need_s)
					s_tile_buf.resize( need_s );

				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & S = struc.m_descriptors[ s ];
					const CPKCustomFloat_DescVals *Sp = S.GetRawPointer_CM_Const();
				#else
					const CPKLAMatrixD & S = struc.m_descriptors[ s ];
					const double *Sp = S.GetRawPointer_CM_Const();
				#endif

				const size_t ld_S  = (size_t)S.GetRows();
				const bool dense_j = (ns == n_st);

				for (int cc0 = 0; cc0 < n_cols; cc0 += 32) {
					const int cb = std::min( 32, n_cols - cc0 );
					for (int jj0 = 0; jj0 < ft.nc; jj0 += 8) {
						const int jb = std::min( 8, ft.nc - jj0 );
						if (dense_j) {
							const int j_base = ft.c0 + jj0;
							for (int cc = 0; cc < cb; cc++) {
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									const CPKCustomFloat_DescVals *src = Sp + (size_t)bm.orig_cols[ cc0 + cc ] * ld_S + j_base;
								#else
									const double *src = Sp + (size_t)bm.orig_cols[ cc0 + cc ] * ld_S + j_base;
								#endif
								for (int k = 0; k < jb; k++)
									#ifdef PK_XFLARE_LOWPREC_DESC_VALS
										tile[ k ][ cc ] = (double)src[ k ];
									#else
										tile[ k ][ cc ] = src[ k ];
									#endif
							}
						} else {
							const int *j_ptr = satom.data() + ft.c0 + jj0;
							for (int cc = 0; cc < cb; cc++) {
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									const CPKCustomFloat_DescVals *src = Sp + (size_t)bm.orig_cols[ cc0 + cc ] * ld_S;
								#else
									const double *src = Sp + (size_t)bm.orig_cols[ cc0 + cc ] * ld_S;
								#endif
								for (int k = 0; k < jb; k++)
									#ifdef PK_XFLARE_LOWPREC_DESC_VALS
										tile[ k ][ cc ] = (double)src[ j_ptr[ k ] ];
									#else
										tile[ k ][ cc ] = src[ j_ptr[ k ] ];
									#endif
							}
						}
						for (int k = 0; k < jb; k++)
							std::memcpy(
								s_tile_buf.data() + (size_t)(jj0 + k) * ld_pack + cc0,
								tile[ k ],
								(size_t)cb * sizeof(double)
							);
					}
				}

				const size_t need_tmp = (size_t)mb * (size_t)ft.nc;

				if (tmp_dot_buf.size() < need_tmp)
					tmp_dot_buf.resize( need_tmp );

				Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> S_slice(
					s_tile_buf.data(), n_cols, ft.nc,
					Eigen::OuterStride<>( (Eigen::Index)ld_pack )
				);

				Eigen::Map<Eigen::MatrixXd> tmp_dot( tmp_dot_buf.data(), mb, ft.nc );

				tmp_dot.noalias() = tb.E_sub_T.transpose() * S_slice;

				double *dot_s_base = dot_ptr + slot.cached_dot_off[ s ];
				const int *erows   = tb.e_rows.data();
				const bool dense_r = (mb == n_sp);

				for (int cc = 0; cc < ft.nc; cc++) {

					const int j           = satom[ ft.c0 + cc ];
					double *dst_col       = dot_s_base + (size_t)j * n_sp;
					const double *src_col = tmp_dot.col( cc ).data();

					col_locks[ c_struc[ s ] + j ].lock();

					if (dense_r) {
						for (int rr = 0; rr < mb; rr++)
							dst_col[ rr ] += src_col[ rr ];
					} else
						for (int rr = 0; rr < mb; rr++)
							dst_col[ erows[ rr ] ] += src_col[ rr ];

					col_locks[ c_struc[ s ] + j ].unlock();
				}
			}
		}

		#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
			const double td2 = omp_get_wtime();
			std::printf( "  B3Dot[ fused ]: setup=%.2f  fused=%.2f ms (n_tasks=%d, thr=%d)\n",
						(td1 - td0) * 1e3, (td2 - td1) * 1e3, n_fused, use_threads );
		#endif

		slot.valid = true;
		PK_TIMER_STOP_3B( inst, XFLARE_FNDP_ComputeDotVals_B3 );
		return;
	}


	// Regime 1 (max_mb > 128): global S_packed so large E_sub_T blocks are streamed fewer times
	std::sort( dot_blocks.begin(), dot_blocks.end(), []( const DotBlockRef & x, const DotBlockRef & y ) {
			return x.weight > y.weight;
		} );

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int min_tasks = 4 * max_threads;
	#else
		constexpr int min_tasks = 1;
	#endif

	auto count_b3_tasks = [&]( int mr_t, int jb_t ) {
		int cnt = 0;
		for (const auto & db : dot_blocks) {
			const int mb = (int)pred_cache.by_species[ db.s ].blocks[ db.b ].e_rows.size();
			const int ns = (int)s_atoms[ db.s ][ db.b ].size();
			cnt += std::max( 1, (mb + mr_t - 1) / mr_t )
			     * std::max( 1, (ns + jb_t - 1) / jb_t );
		}
		return cnt;
	};

	// Maximize TN-DGEMM reuse of E_sub_T (keeping tmp_dot <= 393 KB in L2) while
	// stepping down automatically on small systems so all cores stay saturated.
	constexpr int kTileChoices[][ 2 ] = {
		{ 384, 128 }, { 384, 96 }, { 256, 64 }, { 256, 32 }, { 192, 24 }, { 128, 16 }
	};
	int mr_target = 128;
	int jb_target = 16;
	for (const auto & tc : kTileChoices) {
		mr_target = tc[ 0 ];
		jb_target = tc[ 1 ];
		if (count_b3_tasks( mr_target, jb_target ) >= min_tasks)
			break;
	}

	dot_tasks.reserve( dot_blocks.size() * 4 );

	for (const auto & db : dot_blocks) {

		const int mb = (int)pred_cache.by_species[ db.s ].blocks[ db.b ].e_rows.size();
		const int ns = (int)s_atoms[ db.s ][ db.b ].size();
		const int n_r_strips = std::max( 1, (mb + mr_target - 1) / mr_target );
		const int n_j_strips = std::max( 1, (ns + jb_target - 1) / jb_target );

		int r0 = 0;

		for (int rs = 0; rs < n_r_strips; rs++) {

			const int rem_r  = mb - r0;
			const int rem_rs = n_r_strips - rs;
			const int mr = (rem_rs == 1)
				? rem_r
				: std::min( rem_r, (((rem_r + rem_rs - 1) / rem_rs + 7) / 8) * 8 );

			if (mr <= 0)
				break;

			int c0 = 0;

			for (int js = 0; js < n_j_strips; js++) {
				const int rem_c  = ns - c0;
				const int rem_js = n_j_strips - js;
				const int nc = (rem_js == 1)
					? rem_c
					: std::min( rem_c, (((rem_c + rem_js - 1) / rem_js + 7) / 8) * 8 );
				if (nc <= 0)
					break;
				dot_tasks.push_back( { db.s, db.b, r0, mr, c0, nc } );
				c0 += nc;
			}

			r0 += mr;
		}
	}

	const int n_packS = (int)packS_tasks.size();
	const int n_dot   = (int)dot_tasks.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( { 1, n_packS, n_dot } ) );
	#elif defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
		constexpr int use_threads = 1;
	#endif

	double *dot_ptr  = slot.dot_buf.ensure( total_dot );
	double *S_packed = ws.S_buf.ensure( std::max<size_t>( 1, total_S ) );

	std::unique_ptr<PaddedSpinLock[]> col_locks( new PaddedSpinLock[ std::max( 1, total_struc ) ] );

	#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
		const double td1 = omp_get_wtime();
		double td2 = td1;
		std::vector<double> prof_b3gm( use_threads, 0.0 );
		std::vector<double> prof_b3lk( use_threads, 0.0 );
		std::vector<double> prof_b3fl( use_threads, 0.0 );
	#endif

	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				const int tid = omp_get_thread_num();
			#else
				constexpr int tid = 0;
			#endif
			double my_gm = 0.0, my_lk = 0.0, my_fl = 0.0;
		#endif

		thread_local std::vector<double> tmp_dot_buf;
		alignas(64) double tile[ 8 ][ 32 ];

		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int c_idx = 0; c_idx < total_struc; c_idx++) {
			int s = 0;
			while ((s + 1 < n_types) && (c_idx >= c_struc[ s + 1 ]))
				s++;
			const int j    = c_idx - c_struc[ s ];
			const int n_sp = slot.cached_n_sparse[ s ];
			if (n_sp > 0)
				std::memset(
					dot_ptr + slot.cached_dot_off[ s ] + (size_t)j * n_sp,
					0, (size_t)n_sp * sizeof(double)
				);
		}

		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_packS; t++) {

			const PackSTask & pt = packS_tasks[ t ];
			const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ pt.b ];
			const std::vector<int> & satom = s_atoms[ pt.s ][ pt.b ];
			const int ns         = (int)satom.size();
			const int n_struc    = slot.cached_n_struc[ pt.s ];

			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & S = struc.m_descriptors[ pt.s ];
				const CPKCustomFloat_DescVals *Sp = S.GetRawPointer_CM_Const();
			#else
				const CPKLAMatrixD & S = struc.m_descriptors[ pt.s ];
				const double *Sp = S.GetRawPointer_CM_Const();
			#endif

			const size_t ld_S    = (size_t)S.GetRows();
			const size_t ld_pack = (size_t)s_ld[ pt.s ][ pt.b ];
			double *dst_base     = S_packed + s_off[ pt.s ][ pt.b ];

			const int c_end = pt.c0 + pt.nc;
			for (int cc0 = pt.c0; cc0 < c_end; cc0 += 32) {
				const int cb = std::min( 32, c_end - cc0 );
				for (int jj0 = 0; jj0 < ns; jj0 += 8) {
					const int jb = std::min( 8, ns - jj0 );
					if (ns == n_struc) {
						for (int cc = 0; cc < cb; cc++) {
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								const CPKCustomFloat_DescVals *src = Sp + (size_t)bm.orig_cols[ cc0 + cc ] * ld_S + jj0;
							#else
								const double *src = Sp + (size_t)bm.orig_cols[ cc0 + cc ] * ld_S + jj0;
							#endif
							for (int k = 0; k < jb; k++)
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									tile[ k ][ cc ] = (double)src[ k ];
								#else
									tile[ k ][ cc ] = src[ k ];
								#endif
						}
					} else {
						for (int cc = 0; cc < cb; cc++) {
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								const CPKCustomFloat_DescVals *src = Sp + (size_t)bm.orig_cols[ cc0 + cc ] * ld_S;
							#else
								const double *src = Sp + (size_t)bm.orig_cols[ cc0 + cc ] * ld_S;
							#endif
							for (int k = 0; k < jb; k++)
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									tile[ k ][ cc ] = (double)src[ satom[ jj0 + k ] ];
								#else
									tile[ k ][ cc ] = src[ satom[ jj0 + k ] ];
								#endif
						}
					}
					for (int k = 0; k < jb; k++) {
						std::memcpy(
							dst_base + (size_t)(jj0 + k) * ld_pack + cc0,
							tile[ k ],
							(size_t)cb * sizeof(double)
						);
					}
				}
			}
		}


		#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
			PK_PRAGMA_OMP_PRIMARY
			{
				td2 = omp_get_wtime();
			}
		#endif


		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_dot; t++) {

			const DotTask & dt   = dot_tasks[ t ];
			const int s          = dt.s;
			const int b          = dt.b;
			const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ b ];
			const B3PredCache::TripletBlock & tb = pred_cache.by_species[ s ].blocks[ b ];
			const std::vector<int> & satom = s_atoms[ s ][ b ];
			const int n_sp       = slot.cached_n_sparse[ s ];
			const int mb         = (int)tb.e_rows.size();
			const size_t ld_pack = (size_t)s_ld[ s ][ b ];

			const size_t need_tmp = (size_t)dt.mr * dt.nc;

			if (tmp_dot_buf.size() < need_tmp)
				tmp_dot_buf.resize( need_tmp );

			const auto E_slice = tb.E_sub_T.middleCols( dt.r0, dt.mr );

			Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> S_slice(
				S_packed + s_off[ s ][ b ] + (size_t)dt.c0 * ld_pack,
				bm.n_cols, dt.nc, Eigen::OuterStride<>( (Eigen::Index)ld_pack )
			);

			Eigen::Map<Eigen::MatrixXd> tmp_dot( tmp_dot_buf.data(), dt.mr, dt.nc );

			#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
				const double tg0 = omp_get_wtime();
			#endif
			
			tmp_dot.noalias() = E_slice.transpose() * S_slice;

			#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
				const double tg1 = omp_get_wtime();
				my_gm += (tg1 - tg0);
				my_fl += 2.0 * (double)dt.mr * (double)dt.nc * (double)bm.n_cols;
			#endif

			double *dot_s_base = dot_ptr + slot.cached_dot_off[ s ];
			const int *erows   = tb.e_rows.data() + dt.r0;
			const bool dense_r = (mb == n_sp);
			const int cc_off = (dt.nc > 1) ? ((b * 7 + (dt.r0 >> 8) * 13) % dt.nc) : 0;

			for (int cc_i = 0; cc_i < dt.nc; cc_i++) {

				int cc = cc_i + cc_off;
				if (cc >= dt.nc)
					cc -= dt.nc;

				const int j           = satom[ dt.c0 + cc ];
				double *dst_col       = dot_s_base + (size_t)j * n_sp;
				const double *src_col = tmp_dot.col( cc ).data();

				col_locks[ c_struc[ s ] + j ].lock();

				if (dense_r) {
					double *dst_sub = dst_col + dt.r0;
					for (int rr = 0; rr < dt.mr; rr++)
						dst_sub[ rr ] += src_col[ rr ];
				} else
					for (int rr = 0; rr < dt.mr; rr++)
						dst_col[ erows[ rr ] ] += src_col[ rr ];

				col_locks[ c_struc[ s ] + j ].unlock();
			}

			#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
				my_lk += (omp_get_wtime() - tg1);
			#endif
		}

		#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
			prof_b3gm[ tid ] = my_gm;
			prof_b3lk[ tid ] = my_lk;
			prof_b3fl[ tid ] = my_fl;
		#endif
	}

	#if defined(CXF_PROFILE_UNCERT) || defined(CXF_PROFILE_ENVS_STRUC)
		const double td3 = omp_get_wtime();
		double s_gm = 0.0, s_lk = 0.0, fl_tot = 0.0;
		double min_t = 1e30, max_t = 0.0;
		for (int t = 0; t < use_threads; t++) {
			s_gm   += prof_b3gm[ t ];
			s_lk   += prof_b3lk[ t ];
			fl_tot += prof_b3fl[ t ];
			const double tot = prof_b3gm[ t ] + prof_b3lk[ t ];
			if (tot < min_t) min_t = tot;
			if (tot > max_t) max_t = tot;
		}
		const double avg_gm = s_gm / use_threads;
		const double gm_tf  = (avg_gm > 0.0) ? (fl_tot / avg_gm * 1e-12) : 0.0;
		std::printf( "  B3Dot: setup=%.2f  packS=%.2f  gemm=%.2f ms (n_packS=%d, n_dot=%d, thr=%d)\n",
			(td1 - td0) * 1e3, (td2 - td1) * 1e3, (td3 - td2) * 1e3, n_packS, n_dot, use_threads );
		std::printf( "    B3Dot split: avg[ gemm=%.2f (%.2f TF/s) lock+scat=%.2f ] thr[ min=%.2f max=%.2f ] ms\n",
			avg_gm * 1e3, gm_tf, (s_lk / use_threads) * 1e3, min_t * 1e3, max_t * 1e3 );
	#endif

	slot.valid = true;

	PK_TIMER_STOP_3B( inst, XFLARE_FNDP_ComputeDotVals_B3 );
}




// -----------------------------------------------------------------------------
// Separable AVX-512-friendly L1D cube contraction kernels for B3
// -----------------------------------------------------------------------------


// U_re[ m ][ 0..inner_len-1 ] = sum_{a=0..N_outer-1} v_re[ (h_base+m)*N_outer + a ] * M[ a*inner_len + 0..inner_len-1 ]
static inline void b3_contract_outer_dim(
		const double * __restrict M,
		const double * __restrict v_re,
		const double * __restrict v_im,
		double * __restrict U_re,
		double * __restrict U_im,
		const int h_base,
		const int d_len,
		const int N_outer,
		const int inner_len
) {

	for (int m = 0; m < d_len; m++) {

		const double * __restrict vr = v_re + (size_t)(h_base + m) * N_outer;
		const double * __restrict vi = v_im + (size_t)(h_base + m) * N_outer;
		double * __restrict ur       = U_re + (size_t)m * inner_len;
		double * __restrict ui       = U_im + (size_t)m * inner_len;

		// a = 0 initializes U_re/U_im (no separate memset needed)
		{
			const double cr = vr[ 0 ];
			const double ci = vi[ 0 ];
			const double * __restrict m0 = M;
			for (int bc = 0; bc < inner_len; bc++) {
				const double mv = m0[ bc ];
				ur[ bc ] = cr * mv;
				ui[ bc ] = ci * mv;
			}
		}

		for (int a = 1; a < N_outer; a++) {
			const double cr = vr[ a ];
			const double ci = vi[ a ];
			const double * __restrict ma = M + (size_t)a * inner_len;
			for (int bc = 0; bc < inner_len; bc++) {
				const double mv = ma[ bc ];
				ur[ bc ] += cr * mv;
				ui[ bc ] += ci * mv;
			}
		}
	}
}




// Accumulates w_out[ 0..N_out-1 ] += w3j * sum_{k=0..N_k-1} U[ k*N_out + 0..N_out-1 ] * v[ k ]
static inline void b3_contract_pair_to_w(
		const double * __restrict ur_slice,
		const double * __restrict ui_slice,
		const double * __restrict vr,
		const double * __restrict vi,
		double * __restrict wr_out,
		double * __restrict wi_out,
		const double w3j,
		const int N_k,
		const int N_out
) {

	// Small stack accumulator (supports up to N_out <= 64 directly in registers/L1)
	alignas(64) double ar[ 64 ];
	alignas(64) double ai[ 64 ];

	{
		const double v0r = vr[ 0 ];
		const double v0i = vi[ 0 ];
		for (int j = 0; j < N_out; j++) {
			const double u0r = ur_slice[ j ];
			const double u0i = ui_slice[ j ];
			ar[ j ] = u0r * v0r - u0i * v0i;
			ai[ j ] = u0r * v0i + u0i * v0r;
		}
	}

	for (int k = 1; k < N_k; k++) {
		const double vkr = vr[ k ];
		const double vki = vi[ k ];
		const double * __restrict ukr = ur_slice + (size_t)k * N_out;
		const double * __restrict uki = ui_slice + (size_t)k * N_out;
		for (int j = 0; j < N_out; j++) {
			const double ur = ukr[ j ];
			const double ui = uki[ j ];
			ar[ j ] += ur * vkr - ui * vki;
			ai[ j ] += ur * vki + ui * vkr;
		}
	}

	for (int j = 0; j < N_out; j++) {
		wr_out[ j ] += w3j * ar[ j ];
		wi_out[ j ] += w3j * ai[ j ];
	}
}




static void compute_b3_force_dot_adjoint(
		CPKInstance & inst,
		const B3PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		const KernelDotSlot & slot,
		const double *W_ptr,
		const std::vector<int> & atom_species,
		const std::vector<int> & force_start,
		double *f1_ptr,
		const std::vector<size_t> & f1_off,
		PredWorkspace & ws
) {

	#ifdef CXF_PROFILE_PRED
		const double t0 = omp_get_wtime();
	#endif

	const int nos           = pred_cache.nos;
	const int max_N         = pred_cache.max_N;
	const int max_N2        = max_N * max_N;
	const int max_N3        = max_N * max_N * max_N;
	const int n_ls          = pred_cache.n_ls;
	const int n_harmonics   = pred_cache.n_harmonics;
	const int n_radial      = pred_cache.n_radial;
	const int max_bond_vals = max_N * n_harmonics;
	const int n_rad_harm    = n_radial * n_harmonics;
	const int n_blocks      = pred_cache.n_blocks;
	const int n_types       = (int)pred_cache.by_species.size();
	const int n_atoms_tot   = struc.m_n_atoms;

	if (max_N > 64) {
		inst.pkiprintf_err( "\ncompute_b3_force_dot_adjoint(): Error: B3 fast contraction supports m_nbas_rad[sp] <= 64 radial functions per species.\n\n" );
		PKABORT;
	}

	const std::complex<double> *sbv = struc.m_complex_single_bond_vals.GetRawPointer_CM_Const();

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
		const CPKCustomComplex<CPKCustomFloat_ForceDervs> *sbfd = struc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const std::complex<double> *sbfd = struc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif

	const size_t sbv_y  = (size_t)struc.m_complex_single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)struc.m_complex_single_bond_force_dervs.GetRows();

	const bool use_bitmask   = (nos <= 64);
	const uint64_t full_mask = (nos >= 64) ? ~uint64_t{0} : ((uint64_t{1} << nos) - 1);

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
	#endif


	struct SpeciesWork {
		int n_sparse = 0;
		int n_struc = 0;
		size_t dot_off = 0;
		std::vector<uint64_t> neigh_mask;
		std::vector<std::vector<int>> v_atoms;
		std::vector<size_t> wsub_off;
	};


	struct PackWTask {
		int s;
		int b;
		int jj0;
		int jjb;
	};


	struct AtomSlot {
		int s;
		int j;
	};


	struct VBlockRef {
		int s;
		int b;
		int64_t weight;
	};


	struct VTask {
		int s;
		int b;
		int j0;
		int jb;
	};


	std::vector<SpeciesWork> sw( n_types );
	std::vector<PackWTask>   packW_tasks;
	std::vector<AtomSlot>    all_atoms;
	std::vector<VBlockRef>   v_blocks;
	std::vector<VTask>       v_tasks;

	size_t total_Wsub = 0;
	all_atoms.reserve( n_atoms_tot );

	for (int s = 0; s < n_types; s++) {

		const B3PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sparse = slot.cached_n_sparse[ s ];
		const int n_struc  = slot.cached_n_struc[ s ];

		if (n_struc == 0)
			continue;

		if ((n_sparse == 0) || sc.blocks.empty()) {
			const size_t n_f1 = (size_t)struc.m_n_neighbors_by_type[ s ] * 3;
			if (n_f1 > 0)
				std::memset( f1_ptr + f1_off[ s ], 0, n_f1 * sizeof(double) );
			continue;
		}

		SpeciesWork & w = sw[ s ];
		w.n_sparse = n_sparse;
		w.n_struc  = n_struc;
		w.dot_off  = slot.cached_dot_off[ s ];

		const std::vector<uint8_t> & valid_atom = slot.cached_valid_atom[ s ];
		const std::vector<uint64_t> & sbv_mask  = slot.cached_sbv_mask[ s ];

		w.neigh_mask.assign( n_struc, full_mask );

		for (int j = 0; j < n_struc; j++) {

			all_atoms.push_back( { s, j } );

			if (!valid_atom[ j ] || !use_bitmask)
				continue;

			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
			uint64_t nm = 0;
			for (int k = 0; k < n_neigh; k++)
				nm |= (uint64_t{1} << atom_species[ struc.m_neighbor_indices[ s ][ c_neigh + k ] ]);
			w.neigh_mask[ j ] = nm;
		}

		w.v_atoms.resize( n_blocks );
		w.wsub_off.assign( n_blocks, 0 );

		for (int b = 0; b < n_blocks; b++) {

			const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ b ];
			const B3PredCache::TripletBlock & tb = sc.blocks[ b ];
			const int mb = (int)tb.e_rows.size();

			if (mb == 0)
				continue;

			const uint64_t bit1 = use_bitmask ? (uint64_t{1} << bm.s1) : 0;
			const uint64_t bit2 = use_bitmask ? (uint64_t{1} << bm.s2) : 0;
			const uint64_t bit3 = use_bitmask ? (uint64_t{1} << bm.s3) : 0;
			w.v_atoms[ b ].reserve( n_struc );

			for (int j = 0; j < n_struc; j++) {

				if (!valid_atom[ j ])
					continue;

				bool active = true;

				if (use_bitmask) {
					const uint64_t bmask = sbv_mask[ j ];
					const uint64_t nmask = w.neigh_mask[ j ];
					const bool b1 = (bmask & bit1) != 0;
					const bool b2 = (bmask & bit2) != 0;
					const bool b3 = (bmask & bit3) != 0;
					const bool n1 = (nmask & bit1) != 0;
					const bool n2 = (nmask & bit2) != 0;
					const bool n3 = (nmask & bit3) != 0;
					active = (n1 && b2 && b3) || (n2 && b1 && b3) || (n3 && b1 && b2);
				}

				if (active)
					w.v_atoms[ b ].push_back( j );
			}

			const int nv = (int)w.v_atoms[ b ].size();

			if (nv > 0) {
				if (!((mb == n_sparse) && (nv == n_struc))) {
					w.wsub_off[ b ] = total_Wsub;
					total_Wsub += (size_t)mb * nv;
					for (int jj0 = 0; jj0 < nv; jj0 += 32)
						packW_tasks.push_back( { s, b, jj0, std::min( 32, nv - jj0 ) } );
				}
				v_blocks.push_back( { s, b, (int64_t)bm.n_cols * mb * nv } );
			}
		}
	}

	if (all_atoms.empty())
		return;

	int64_t total_v_work = 0;
	for (const auto & vb : v_blocks)
		total_v_work += vb.weight;

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int min_v_tasks    = 5 * max_threads;
		const int64_t max_task_w = std::max<int64_t>( 1, (total_v_work * 3) / (5 * max_threads) );
	#else
		constexpr int min_v_tasks = 1;
		const int64_t max_task_w  = std::max<int64_t>( 1, total_v_work );
	#endif

	auto n_strips_for_block = [&]( int s, int b, int jb_cap, int v_buf_cap, int jb_min ) -> int {
		const int nv         = (int)sw[ s ].v_atoms[ b ].size();
		const int n_cols     = pred_cache.block_meta[ b ].n_cols;
		const int mb         = (int)pred_cache.by_species[ s ].blocks[ b ].e_rows.size();
		const int jb_buf     = std::max( jb_min, std::min( jb_cap, v_buf_cap / std::max( 1, n_cols ) ) );
		const int n_buf      = std::max( 1, (nv + jb_buf - 1) / jb_buf );
		const int64_t blk_w  = (int64_t)n_cols * (int64_t)mb * (int64_t)nv;
		const int n_w        = (int)std::max<int64_t>( 1, (blk_w + max_task_w - 1) / max_task_w );
		return std::min( nv, std::max( n_buf, n_w ) );
	};

	auto count_v_tasks = [&]( int jb_cap, int v_buf_cap, int jb_min ) {
		int cnt = 0;
		for (const auto & vb : v_blocks)
			cnt += n_strips_for_block( vb.s, vb.b, jb_cap, v_buf_cap, jb_min );
		return cnt;
	};

	// Widen jb toward 96-128 for BLAS-3 NN-DGEMM efficiency while keeping >= 5 waves/core
	constexpr int kVChoices[][ 3 ] = {
		{ 128, 786432, 16 },
		{  96, 655360, 16 },
		{  64, 524288, 12 },
		{  48, 327680,  8 },
		{  32, 262144,  8 },
		{  16, 131072,  8 }
	};
	int jb_cap = 48, v_buf_cap = 327680, jb_min = 8;
	for (const auto & vc : kVChoices) {
		jb_cap    = vc[ 0 ];
		v_buf_cap = vc[ 1 ];
		jb_min    = vc[ 2 ];
		if (count_v_tasks( jb_cap, v_buf_cap, jb_min ) >= min_v_tasks)
			break;
	}

	// Sort blocks by heaviest single-strip weight (LPT) so large tasks launch at t=0
	// while sibling j-strips remain consecutive for L3 reuse of E_sub_T.
	for (auto & vb : v_blocks) {
		const int nv       = (int)sw[ vb.s ].v_atoms[ vb.b ].size();
		const int n_cols   = pred_cache.block_meta[ vb.b ].n_cols;
		const int mb       = (int)pred_cache.by_species[ vb.s ].blocks[ vb.b ].e_rows.size();
		const int n_strips = n_strips_for_block( vb.s, vb.b, jb_cap, v_buf_cap, jb_min );
		const int max_jb   = (nv + n_strips - 1) / n_strips;
		vb.weight          = (int64_t)n_cols * (int64_t)mb * (int64_t)max_jb;
	}

	std::sort( v_blocks.begin(), v_blocks.end(), []( const VBlockRef & x, const VBlockRef & y ) {
			return x.weight > y.weight;
		} );

	v_tasks.reserve( v_blocks.size() * 4 );

	for (const auto & vb : v_blocks) {

		const int nv       = (int)sw[ vb.s ].v_atoms[ vb.b ].size();
		const int n_strips = n_strips_for_block( vb.s, vb.b, jb_cap, v_buf_cap, jb_min );
		int j0 = 0;

		for (int st = 0; st < n_strips; st++) {

			const int rem    = nv - j0;
			const int rem_st = n_strips - st;
			const int jb = (rem_st == 1)
				? rem
				: std::min( rem, (((rem + rem_st - 1) / rem_st + 7) / 8) * 8 );
			if (jb <= 0)
				break;
			v_tasks.push_back( { vb.s, vb.b, j0, jb } );
			j0 += jb;
		}
	}

	const int n_atoms = (int)all_atoms.size();
	const int n_packW = (int)packW_tasks.size();
	const int n_v     = (int)v_tasks.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( { 1, n_v, n_atoms } ) );
	#elif defined(CXF_PROFILE_PRED)
		constexpr int use_threads = 1;
	#endif

	const size_t w_bond_plane = (size_t)n_atoms_tot * (size_t)n_rad_harm;
	double *Wsub_ptr          = ws.W_sub_buf.ensure( std::max<size_t>( 1, total_Wsub ) );
	double *w_bond_all        = ws.V_buf.ensure( std::max<size_t>( 1, 2 * w_bond_plane ) );
	double *w_bond_re_all     = w_bond_all;
	double *w_bond_im_all     = w_bond_all + w_bond_plane;

	std::unique_ptr<PaddedSpinLock[]> atom_locks( new PaddedSpinLock[ std::max( 1, n_atoms_tot ) ] );
	const B3AngularBasis & ang = pred_cache.ang;

	#ifdef CXF_PROFILE_PRED
		const double t1 = omp_get_wtime();
		double t2 = t1, t3 = t1;
		std::vector<double> prof_vgemm(  use_threads, 0.0 );
		std::vector<double> prof_tcontr( use_threads, 0.0 );
		std::vector<double> prof_lock(   use_threads, 0.0 );
	#endif

	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{

		#ifdef CXF_PROFILE_PRED
			const int tid = omp_get_thread_num();
			double my_vgemm = 0.0, my_tcontr = 0.0, my_lock = 0.0;
		#endif

		thread_local std::vector<double> v_strip_buf;
		// L1D-resident contraction workspaces
		thread_local std::vector<double> C_buf, CT_buf;
		thread_local std::vector<double> U1_re, U1_im, U1T_re, U1T_im, U3_re, U3_im;
		thread_local std::vector<double> v1_re, v1_im, v2_re, v2_im, v3_re, v3_im;
		thread_local std::vector<double> w1_re, w1_im, w2_re, w2_im, w3_re, w3_im;

		if ((int)C_buf.size() < max_N3) {
			C_buf.resize( max_N3 );
			CT_buf.resize( max_N3 );
		}

		const size_t u1_need = (size_t)ang.max_d1 * max_N2;
		const size_t u3_need = (size_t)ang.max_d3 * max_N2;

		if (U1_re.size() < u1_need) {
			U1_re.resize(  u1_need );
			U1_im.resize(  u1_need );
			U1T_re.resize( u1_need );
			U1T_im.resize( u1_need );
		}

		if (U3_re.size() < u3_need) {
			U3_re.resize(  u3_need );
			U3_im.resize(  u3_need );
		}

		if ((int)w1_re.size() < max_bond_vals) {
			v1_re.resize( max_bond_vals );
			v1_im.resize( max_bond_vals );
			v2_re.resize( max_bond_vals );
			v2_im.resize( max_bond_vals );
			v3_re.resize( max_bond_vals );
			v3_im.resize( max_bond_vals );
			w1_re.resize( max_bond_vals );
			w1_im.resize( max_bond_vals );
			w2_re.resize( max_bond_vals );
			w2_im.resize( max_bond_vals );
			w3_re.resize( max_bond_vals );
			w3_im.resize( max_bond_vals );
		}


		// 0. Zero w_bond_all in parallel
		if (n_rad_harm > 0) {
			PK_PRAGMA_OMP( "omp for schedule(static)" )
			for (int a = 0; a < n_atoms_tot; a++) {
				const size_t off = (size_t)a * (size_t)n_rad_harm;
				std::memset( w_bond_re_all + off, 0, (size_t)n_rad_harm * sizeof(double) );
				std::memset( w_bond_im_all + off, 0, (size_t)n_rad_harm * sizeof(double) );
			}
		}


		// 1. Pack W_sub in 32-atom chunks across all sparse blocks
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_packW; t++) {

			const PackWTask & pt = packW_tasks[ t ];
			const B3PredCache::TripletBlock & tb = pred_cache.by_species[ pt.s ].blocks[ pt.b ];
			const SpeciesWork & w = sw[ pt.s ];
			const int n_sp = w.n_sparse;
			const int mb = (int)tb.e_rows.size();
			const std::vector<int> & va = w.v_atoms[ pt.b ];
			double *dst_blk = Wsub_ptr + w.wsub_off[ pt.b ];

			for (int k = 0; k < pt.jjb; k++) {
				const int jj = pt.jj0 + k;
				const double *src = W_ptr + w.dot_off + (size_t)va[ jj ] * n_sp;
				double *dst       = dst_blk + (size_t)jj * mb;
				if (mb == n_sp)
					std::memcpy( dst, src, (size_t)mb * sizeof(double) );
				else
					for (int r = 0; r < mb; r++)
						dst[ r ] = src[ tb.e_rows[ r ] ];
			}
		}


		#ifdef CXF_PROFILE_PRED
			PK_PRAGMA_OMP_PRIMARY
			{
				t2 = omp_get_wtime();
			}
		#endif


		// 2. Fused NN DGEMM (V_strip = E_sub_T * W_strip) + L1D separable box contraction
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_v; t++) {

			const VTask & vt = v_tasks[ t ];
			const int s      = vt.s;
			const int b      = vt.b;
			const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ b ];
			const B3PredCache::TripletBlock & tb = pred_cache.by_species[ s ].blocks[ b ];
			const SpeciesWork & w = sw[ s ];
			const int mb     = (int)tb.e_rows.size();
			const int nv     = (int)w.v_atoms[ b ].size();
			const int n_cols = bm.n_cols;
			const int n_tri  = bm.n_tri;

			const size_t need_v = (size_t)n_cols * (size_t)vt.jb;

			if (v_strip_buf.size() < need_v)
				v_strip_buf.resize( need_v );

			const double *Wb_p = ((mb == w.n_sparse) && (nv == w.n_struc))
									  ? (W_ptr + w.dot_off)
									  : (Wsub_ptr + w.wsub_off[ b ]);

			Eigen::Map<const Eigen::MatrixXd> W_strip(
				Wb_p + (size_t)vt.j0 * mb, mb, vt.jb
			);

			Eigen::Map<Eigen::MatrixXd> V_strip( v_strip_buf.data(), n_cols, vt.jb );

			#ifdef CXF_PROFILE_PRED
				const double a0 = omp_get_wtime();
			#endif

			V_strip.noalias() = tb.E_sub_T * W_strip;

			#ifdef CXF_PROFILE_PRED
				const double a1 = omp_get_wtime();
				my_vgemm += (a1 - a0);
				double task_lock = 0.0;
			#endif

			const int s1        = bm.s1;
			const int s2        = bm.s2;
			const int s3        = bm.s3;
			const int N1        = bm.N1;
			const int N2        = bm.N2;
			const int N3        = bm.N3;
			const int N12       = N1 * N2;
			const int N23       = N2 * N3;
			const int N123      = N12 * N3;
			const int nbv1      = N1 * n_harmonics;
			const int nbv2      = N2 * n_harmonics;
			const int nbv3      = N3 * n_harmonics;
			const bool is_full  = (bm.shape == 3);
			const int *dst_idx  = bm.tri_dst_idx.data();
			const uint64_t bit1 = use_bitmask ? (uint64_t{1} << s1) : 0;
			const uint64_t bit2 = use_bitmask ? (uint64_t{1} << s2) : 0;
			const uint64_t bit3 = use_bitmask ? (uint64_t{1} << s3) : 0;

			for (int kk = 0; kk < vt.jb; kk++) {

				const int j        = w.v_atoms[ b ][ vt.j0 + kk ];
				const int atom     = struc.m_atom_indices[ s ][ j ];
				const double *vcol = v_strip_buf.data() + (size_t)kk * n_cols;

				bool do1 = true, do2 = true, do3 = true;

				if (use_bitmask) {
					const uint64_t bmask = slot.cached_sbv_mask[ s ][ j ];
					const uint64_t nmask = w.neigh_mask[ j ];
					const bool b1 = (bmask & bit1) != 0;
					const bool b2 = (bmask & bit2) != 0;
					const bool b3 = (bmask & bit3) != 0;
					do1 = ((nmask & bit1) != 0) && b2 && b3;
					do2 = ((nmask & bit2) != 0) && b1 && b3;
					do3 = ((nmask & bit3) != 0) && b1 && b2;
				}

				if (!(do1 || do2 || do3))
					continue;

				// Pack needed sbv species slices into SoA [h * N_k + n_loc] (L1D-resident)
				const std::complex<double> *sbv_atom = sbv + (size_t)atom * sbv_y;

				if (do2 || do3) {
					const std::complex<double> *src = sbv_atom + (size_t)pred_cache.bond_off[ s1 ];
					for (int n_loc = 0; n_loc < N1; n_loc++) {
						for (int h = 0; h < n_harmonics; h++) {
							const std::complex<double> & z = src[ n_loc * n_harmonics + h ];
							v1_re[ h * N1 + n_loc ] = z.real();
							v1_im[ h * N1 + n_loc ] = z.imag();
						}
					}
				}

				if (do1 || do3) {
					const std::complex<double> *src = sbv_atom + (size_t)pred_cache.bond_off[ s2 ];
					for (int n_loc = 0; n_loc < N2; n_loc++) {
						for (int h = 0; h < n_harmonics; h++) {
							const std::complex<double> & z = src[ n_loc * n_harmonics + h ];
							v2_re[ h * N2 + n_loc ] = z.real();
							v2_im[ h * N2 + n_loc ] = z.imag();
						}
					}
				}

				if (do1 || do2) {
					const std::complex<double> *src = sbv_atom + (size_t)pred_cache.bond_off[ s3 ];
					for (int n_loc = 0; n_loc < N3; n_loc++) {
						for (int h = 0; h < n_harmonics; h++) {
							const std::complex<double> & z = src[ n_loc * n_harmonics + h ];
							v3_re[ h * N3 + n_loc ] = z.real();
							v3_im[ h * N3 + n_loc ] = z.imag();
						}
					}
				}

				if (do1) {
					std::memset( w1_re.data(), 0, (size_t)nbv1 * sizeof(double) );
					std::memset( w1_im.data(), 0, (size_t)nbv1 * sizeof(double) );
				}

				if (do2) {
					std::memset( w2_re.data(), 0, (size_t)nbv2 * sizeof(double) );
					std::memset( w2_im.data(), 0, (size_t)nbv2 * sizeof(double) );
				}

				if (do3) {
					std::memset( w3_re.data(), 0, (size_t)nbv3 * sizeof(double) );
					std::memset( w3_im.data(), 0, (size_t)nbv3 * sizeof(double) );
				}

				// Stream each l_idx box through L1D once for all active terms
				for (int l_idx = 0; l_idx < n_ls; l_idx++) {

					const B3AngularBasis::LBlock & lb = ang.l_blocks[ l_idx ];

					if (lb.triplets.empty())
						continue;

					const double *vl = vcol + (size_t)l_idx * n_tri;
					const double *C_ptr = vl;

					if (!is_full) {
						std::memset( C_buf.data(), 0, (size_t)N123 * sizeof(double) );
						for (int u = 0; u < n_tri; u++)
							C_buf[ dst_idx[ u ] ] = vl[ u ];
						C_ptr = C_buf.data();
					}

					// Shared U1(m1; b, c) = sum_a v1(h1, a) * C(a, b, c) for Terms 2 & 3
					if (do2 || do3) {

						b3_contract_outer_dim(
							C_ptr, v1_re.data(), v1_im.data(),
							U1_re.data(), U1_im.data(),
							lb.h1_base, lb.d1, N1, N23
						);

						// Term 3: w3(h3, c) += w3j * sum_b U1(m1; b, c) * v2(h2, b)
						if (do3) {
							for (const auto & tm : lb.triplets) {
								b3_contract_pair_to_w(
									U1_re.data() + (size_t)tm.m1_off * N23,
									U1_im.data() + (size_t)tm.m1_off * N23,
									v2_re.data() + (size_t)tm.h2 * N2,
									v2_im.data() + (size_t)tm.h2 * N2,
									w3_re.data() + (size_t)tm.h3 * N3,
									w3_im.data() + (size_t)tm.h3 * N3,
									tm.w3j, N2, N3
								);
							}
						}

						// Term 2: transpose U1(m1; b, c) -> U1T(m1; c, b), then unit-stride in b
						if (do2) {
							for (int m = 0; m < lb.d1; m++) {
								const double *sr = U1_re.data()  + (size_t)m * N23;
								const double *si = U1_im.data()  + (size_t)m * N23;
								double *dr       = U1T_re.data() + (size_t)m * N23;
								double *di       = U1T_im.data() + (size_t)m * N23;
								for (int ib = 0; ib < N2; ib++) {
									for (int ic = 0; ic < N3; ic++) {
										dr[ ic * N2 + ib ] = sr[ ib * N3 + ic ];
										di[ ic * N2 + ib ] = si[ ib * N3 + ic ];
									}
								}
							}
							for (const auto & tm : lb.triplets) {
								b3_contract_pair_to_w(
									U1T_re.data() + (size_t)tm.m1_off * N23,
									U1T_im.data() + (size_t)tm.m1_off * N23,
									v3_re.data()  + (size_t)tm.h3 * N3,
									v3_im.data()  + (size_t)tm.h3 * N3,
									w2_re.data()  + (size_t)tm.h2 * N2,
									w2_im.data()  + (size_t)tm.h2 * N2,
									tm.w3j, N3, N2
								);
							}
						}
					}

					// Term 1: CT(c; b, a) = C(a, b, c) -> U3(m3; b, a) -> unit-stride in a
					if (do1) {

						double *ct = CT_buf.data();

						for (int ia = 0; ia < N1; ia++) {
							const double *ca = C_ptr + (size_t)ia * N23;
							for (int ib = 0; ib < N2; ib++) {
								const double *cab = ca + (size_t)ib * N3;
								const int ba = ib * N1 + ia;
								for (int ic = 0; ic < N3; ic++)
									ct[ ic * N12 + ba ] = cab[ ic ];
							}
						}

						b3_contract_outer_dim(
							ct, v3_re.data(), v3_im.data(),
							U3_re.data(), U3_im.data(),
							lb.h3_base, lb.d3, N3, N12
						);

						for (const auto & tm : lb.triplets) {
							b3_contract_pair_to_w(
								U3_re.data() + (size_t)tm.m3_off * N12,
								U3_im.data() + (size_t)tm.m3_off * N12,
								v2_re.data() + (size_t)tm.h2 * N2,
								v2_im.data() + (size_t)tm.h2 * N2,
								w1_re.data() + (size_t)tm.h1 * N1,
								w1_im.data() + (size_t)tm.h1 * N1,
								tm.w3j, N2, N1
							);
						}
					}
				}

				// Merge 1-3 tiny species slices into w_bond_all[ atom ] (transpose [h][n] -> [n][h])
				#ifdef CXF_PROFILE_PRED
					const double l0 = omp_get_wtime();
				#endif

				const size_t base_a = (size_t)atom * (size_t)n_rad_harm;

				atom_locks[ atom ].lock();

				if (do1) {
					double *dr = w_bond_re_all + base_a + (size_t)pred_cache.bond_off[ s1 ];
					double *di = w_bond_im_all + base_a + (size_t)pred_cache.bond_off[ s1 ];
					for (int n_loc = 0; n_loc < N1; n_loc++) {
						double *dr_n = dr + (size_t)n_loc * n_harmonics;
						double *di_n = di + (size_t)n_loc * n_harmonics;
						for (int h = 0; h < n_harmonics; h++) {
							dr_n[ h ] += w1_re[ h * N1 + n_loc ];
							di_n[ h ] += w1_im[ h * N1 + n_loc ];
						}
					}
				}

				if (do2) {
					double *dr = w_bond_re_all + base_a + (size_t)pred_cache.bond_off[ s2 ];
					double *di = w_bond_im_all + base_a + (size_t)pred_cache.bond_off[ s2 ];
					for (int n_loc = 0; n_loc < N2; n_loc++) {
						double *dr_n = dr + (size_t)n_loc * n_harmonics;
						double *di_n = di + (size_t)n_loc * n_harmonics;
						for (int h = 0; h < n_harmonics; h++) {
							dr_n[ h ] += w2_re[ h * N2 + n_loc ];
							di_n[ h ] += w2_im[ h * N2 + n_loc ];
						}
					}
				}

				if (do3) {
					double *dr = w_bond_re_all + base_a + (size_t)pred_cache.bond_off[ s3 ];
					double *di = w_bond_im_all + base_a + (size_t)pred_cache.bond_off[ s3 ];
					for (int n_loc = 0; n_loc < N3; n_loc++) {
						double *dr_n = dr + (size_t)n_loc * n_harmonics;
						double *di_n = di + (size_t)n_loc * n_harmonics;
						for (int h = 0; h < n_harmonics; h++) {
							dr_n[ h ] += w3_re[ h * N3 + n_loc ];
							di_n[ h ] += w3_im[ h * N3 + n_loc ];
						}
					}
				}

				atom_locks[ atom ].unlock();

				#ifdef CXF_PROFILE_PRED
					task_lock += (omp_get_wtime() - l0);
				#endif
			}


			#ifdef CXF_PROFILE_PRED
				const double a2 = omp_get_wtime();
				my_lock   += task_lock;
				my_tcontr += (a2 - a1) - task_lock;
			#endif

		} // implicit barrier: w_bond_all ready


		#ifdef CXF_PROFILE_PRED
			prof_vgemm[ tid ]  = my_vgemm;
			prof_tcontr[ tid ] = my_tcontr;
			prof_lock[ tid ]   = my_lock;
			PK_PRAGMA_OMP_PRIMARY
			{
				t3 = omp_get_wtime();
			}
		#endif


		// 3. Neighbor contraction: f1(k, c) = sum_p Re( sbfd(k, c, p) * w_bond(atom, sp_k, p) )
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 2)" )
		for (int idx = 0; idx < n_atoms; idx++) {

			const int s       = all_atoms[ idx ].s;
			const int j       = all_atoms[ idx ].j;
			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];

			if (n_neigh == 0)
				continue;

			double *f1_atom = f1_ptr + f1_off[ s ] + (size_t)c_neigh * 3;

			if (!slot.cached_valid_atom[ s ][ j ]) {
				std::memset( f1_atom, 0, (size_t)n_neigh * 3 * sizeof(double) );
				continue;
			}

			const int atom        = struc.m_atom_indices[ s ][ j ];
			const size_t base_a   = (size_t)atom * (size_t)n_rad_harm;
			const size_t fstart_a = (size_t)force_start[ atom ];

			for (int k = 0; k < n_neigh; k++) {

				const int neigh_idx = struc.m_neighbor_indices[ s ][ c_neigh + k ];
				const int sp_k      = atom_species[ neigh_idx ];
				const int k0        = pred_cache.bond_off[ sp_k ];
				const int nbv_k     = pred_cache.nbas_rad[ sp_k ] * n_harmonics;
				const size_t frow   = fstart_a + (size_t)k * 3;
				const double *wr_p  = w_bond_re_all + base_a + k0;
				const double *wi_p  = w_bond_im_all + base_a + k0;

				double f1_0 = 0.0, f1_1 = 0.0, f1_2 = 0.0;

				for (int p = 0; p < nbv_k; p++) {
					const double wr = wr_p[ p ];
					const double wi = wi_p[ p ];
					#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
						const CPKCustomComplex<CPKCustomFloat_ForceDervs> *col = sbfd + (size_t)(k0 + p) * sbfd_y + frow;
						f1_0 += (double)col[ 0 ].real() * wr - (double)col[ 0 ].imag() * wi;
						f1_1 += (double)col[ 1 ].real() * wr - (double)col[ 1 ].imag() * wi;
						f1_2 += (double)col[ 2 ].real() * wr - (double)col[ 2 ].imag() * wi;
					#else
						const std::complex<double> *col = sbfd + (size_t)(k0 + p) * sbfd_y + frow;
						f1_0 += col[ 0 ].real() * wr - col[ 0 ].imag() * wi;
						f1_1 += col[ 1 ].real() * wr - col[ 1 ].imag() * wi;
						f1_2 += col[ 2 ].real() * wr - col[ 2 ].imag() * wi;
					#endif
				}

				double *dst = f1_atom + (size_t)k * 3;
				dst[ 0 ] = f1_0;
				dst[ 1 ] = f1_1;
				dst[ 2 ] = f1_2;
			}
		}
	}

	#ifdef CXF_PROFILE_PRED
		const double t4 = omp_get_wtime();
		double sum_vg = 0.0, sum_tc = 0.0, sum_lk = 0.0;
		double min_tot = 1e30, max_tot = 0.0;
		for (int tid = 0; tid < use_threads; tid++) {
			sum_vg += prof_vgemm[ tid ];
			sum_tc += prof_tcontr[ tid ];
			sum_lk += prof_lock[ tid ];
			const double tot = prof_vgemm[ tid ] + prof_tcontr[ tid ] + prof_lock[ tid ];
			if (tot < min_tot)
				min_tot = tot;
			if (tot > max_tot)
				max_tot = tot;
		}
		const double avg_vg = (sum_vg / use_threads) * 1e3;
		const double avg_tc = (sum_tc / use_threads) * 1e3;
		const double avg_lk = (sum_lk / use_threads) * 1e3;
		std::printf( "  B3Adjoint: setup=%.2f  packW=%.2f  V+T=%.2f  neigh=%.2f ms\n",
			(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3 );
		std::printf( "    V+T split (n_v=%d, thr=%d): avg[ V_gemm=%.2f  T_contr=%.2f  lock=%.2f ]  thr_tot[ min=%.2f  max=%.2f ] ms\n",
			n_v, use_threads, avg_vg, avg_tc, avg_lk, min_tot * 1e3, max_tot * 1e3 );
	#endif
}







// =============================================================================
// cxf_fast_pred.cpp — Part 4 of 4:
//   Dispatch Helpers, Shared Uncertainty & NDP Mean Prediction (+ PK_XFLARE_STRESS),
//   and CXF_FastPredContext::Impl / Public API
//   (Appends directly inside the anonymous namespace from Part 3)
// =============================================================================


// -----------------------------------------------------------------------------
// 1. Descriptor cache construction & dot-product dispatch
// -----------------------------------------------------------------------------
static std::unique_ptr<DescCacheBase> build_desc_cache(
		CPKInstance & inst,
		const CXF_Descriptor *desc,
		const CXF_ClusterDescriptor & envs
) {

	if (desc == nullptr) {
		inst.pkiprintf_err( "\nbuild_desc_cache(): Error: Null CXF_Descriptor pointer while building prediction cache.\n\n" );
		PKABORT;
	}

	const DescKind kind = parse_desc_kind( desc->m_descriptor_name );

	switch (kind) {

		case DescKind::B1: {
			const CXF_B1 *pdesc = (CXF_B1*)desc;
			const std::vector<int> & cfg = pdesc->m_descriptor_settings;
			if ((cfg.size() < 1) || ((int)pdesc->m_nbas_rad.size() != cfg[ 0 ])) {
				inst.pkiprintf_err( "\nbuild_desc_cache(): Error: B1 descriptor requires valid nos and m_nbas_rad of size nos.\n\n" );
				PKABORT;
			}
			auto cache = std::make_unique<B1PredCache>( inst );
			cache->build( envs, cfg[ 0 ], pdesc->m_nbas_rad );
			return cache;
		}

		case DescKind::B2: {
			const CXF_B2 *pdesc = (CXF_B2*)desc;
			const std::vector<int> & cfg = pdesc->m_descriptor_settings;
			if ((cfg.size() < 3) || ((int)pdesc->m_nbas_rad.size() != cfg[ 0 ])) {
				inst.pkiprintf_err( "\nbuild_desc_cache(): Error: B2 descriptor requires at least 3 settings (nos, N, lmax) and m_nbas_rad of size nos.\n\n" );
				PKABORT;
			}
			auto cache = std::make_unique<B2PredCache>( inst );
			cache->build( envs, cfg[ 0 ], pdesc->m_nbas_rad, cfg[ 2 ] );
			return cache;
		}

		case DescKind::B3: {
			const CXF_B3 *pdesc = (CXF_B3*)desc;
			const std::vector<int> & cfg = pdesc->m_descriptor_settings;
			if ((cfg.size() < 3) || ((int)pdesc->m_nbas_rad.size() != cfg[ 0 ])) {
				inst.pkiprintf_err( "\nbuild_desc_cache(): Error: B3 descriptor requires at least 3 settings (nos, N, lmax) and m_nbas_rad of size nos.\n\n" );
				PKABORT;
			}
			auto cache = std::make_unique<B3PredCache>( inst );
			cache->build( envs, cfg[ 0 ], pdesc->m_nbas_rad, cfg[ 2 ] );
			return cache;
		}

		default:
			inst.pkiprintf_err( "\nbuild_desc_cache(): Error: Unsupported descriptor type in fast prediction path (expected B1, B2, or B3).\n\n" );
			PKABORT;
	}
}




static void dispatch_compute_dot_vals(
		CPKInstance & inst,
		const DescCacheBase & cache,
		const CXF_DescriptorValues & struc,
		KernelDotSlot & slot,
		PredWorkspace & ws
) {

	switch (cache.kind) {

		case DescKind::B1:
			compute_b1_dot_vals( inst, static_cast<const B1PredCache &>( cache ), struc, slot, ws );
			break;

		case DescKind::B2:
			compute_b2_dot_vals( inst, static_cast<const B2PredCache &>( cache ), struc, slot, ws );
			break;

		case DescKind::B3:
			compute_b3_dot_vals( inst, static_cast<const B3PredCache &>( cache ), struc, slot, ws );
			break;

		default:
			inst.pkiprintf_err( "\ndispatch_compute_dot_vals(): Error: Invalid DescKind in dispatch_compute_dot_vals.\n\n" );
			PKABORT;
	}
}




// -----------------------------------------------------------------------------
// 2. Shared uncertainty computation from cached dot_vals (descriptor-agnostic)
// -----------------------------------------------------------------------------
static CPKLAVectorD compute_uncertainties_from_dots(
		const CXF_ClusterDescriptor & envs,
		const CXF_DescriptorValues & struc,
		const double sig_sq,
		const int power,
		const LInvSpeciesCache::KernelBlock & kb,
		const KernelDotSlot & slot,
		PredWorkspace & ws,
		CPKInstance & inst
) {

	PK_TIMER_START_3B( inst, XFLARE_FNDP_CompUncFromDots );

	const int n_types = envs.m_n_types;

	std::vector<int> c_struc( n_types, 0 );
	int total_clusters = 0;

	for (int s = 0; s < n_types; s++) {
		c_struc[ s ] = total_clusters;
		total_clusters += struc.m_n_clusters_by_type[ s ];
	}

	CPKLAVectorD rho = CPKLAVectorD::Zero( inst, total_clusters );

	if ((total_clusters == 0) || (sig_sq <= 0.0)) {
		PK_TIMER_STOP_3B( inst, XFLARE_FNDP_CompUncFromDots );
		return rho;
	}

	double *rho_ptr        = rho.GetRawPointer_RW();
	const size_t total_dot = slot.cached_total_dot;
	const double *dot_ptr  = (total_dot > 0) ? slot.dot_buf.m_ptr : nullptr;
	const std::vector<size_t> & dot_off = slot.cached_dot_off;

	// Precompute inv_ni[ s ][ i ] = 1 / norm_i (0 if norm_i < kEmptyThresh)
	std::vector<std::vector<double>> inv_ni( n_types );
	for (int s = 0; s < n_types; s++) {
		const int n_sp = envs.m_n_clusters_by_type[ s ];
		inv_ni[ s ].resize( n_sp );
		if (n_sp > 0) {
			const double *en = envs.m_descriptor_norms[ s ].GetRawPointer_Const();
			for (int i = 0; i < n_sp; i++) {
				const double ni = en[ i ];
				inv_ni[ s ][ i ] = (ni < kEmptyThresh) ? 0.0 : (1.0 / ni);
			}
		}
	}

	// Rare fallback if m_L_inv was not species-block lower-triangular
	if (!kb.is_block_lower_tri) {

		Eigen::VectorXd Q_self = Eigen::VectorXd::Zero( total_clusters );

		if ((kb.n_clusters > 0) && (dot_ptr != nullptr)) {

			Eigen::MatrixXd K_T = Eigen::MatrixXd::Zero( kb.n_clusters, total_clusters );

			for (int s = 0; s < n_types; s++) {

				const int n_sp = envs.m_n_clusters_by_type[ s ];
				const int n_st = struc.m_n_clusters_by_type[ s ];

				if ((n_sp == 0) || (n_st == 0))
					continue;

				const int cs_env    = envs.m_cumulative_type_count[ s ];
				const int cs_st     = c_struc[ s ];
				const double *snorm = struc.m_descriptor_norms[ s ].GetRawPointer_Const();

				PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
				for (int j = 0; j < n_st; j++) {
					const double nj = snorm[ j ];
					if (nj < kEmptyThresh)
						continue;
					const double inv_nj = 1.0 / nj;
					const double *d_col = dot_ptr + dot_off[ s ] + (size_t)j * n_sp;
					double *k_col       = K_T.col( cs_st + j ).data() + cs_env;
					fill_ndp_k_col( d_col, inv_ni[ s ].data(), n_sp, inv_nj, sig_sq, power, k_col );
				}
			}

			const Eigen::MatrixXd Q1 = kb.dense_fallback * K_T;
			Q_self = Q1.cwiseProduct( Q1 ).colwise().sum().transpose();
		}

		const double inv_sig_sq = 1.0 / sig_sq;
		for (int s = 0; s < n_types; s++) {
			const int n_st = struc.m_n_clusters_by_type[ s ];
			if (n_st == 0)
				continue;
			const double *snorm = struc.m_descriptor_norms[ s ].GetRawPointer_Const();
			for (int j = 0; j < n_st; j++) {
				if (snorm[ j ] >= kEmptyThresh) {
					const int idx = c_struc[ s ] + j;
					rho_ptr[ idx ] = (sig_sq - Q_self( idx )) * inv_sig_sq;
				}
			}
		}
		PK_TIMER_STOP_3B( inst, XFLARE_FNDP_CompUncFromDots );
		return rho;
	}


	// Fast path: species-block-diagonal lower-triangular L_inv_s * K_s^T
	struct AtomSlot {
		int s;
		int j;
	};


	struct StripRef {
		int s;
		int st;
		int64_t weight;
	};


	struct QTask {
		int s;
		int st;
		int j0;
		int jb;
	};


	std::vector<AtomSlot> k_atoms;
	std::vector<StripRef> strip_refs;
	k_atoms.reserve( total_clusters );

	for (int s = 0; s < n_types; s++) {

		const int n_sp = kb.by_species[ s ].n_sparse;
		const int n_st = struc.m_n_clusters_by_type[ s ];

		if ((n_sp == 0) || (n_st == 0))
			continue;

		for (int j = 0; j < n_st; j++)
			k_atoms.push_back( { s, j } );

		const std::vector<LInvSpeciesCache::RowStrip> & strips = kb.by_species[ s ].strips;

		for (int st = 0; st < (int)strips.size(); st++) {
			const LInvSpeciesCache::RowStrip & rs = strips[ st ];
			strip_refs.push_back( { s, st, (int64_t)rs.mr * rs.k_len * n_st } );
		}
	}

	// Heaviest strips first; sibling j-blocks consecutive so adjacent cores share L_strip in L3
	std::sort( strip_refs.begin(), strip_refs.end(), []( const StripRef & a, const StripRef & b ) {
			return a.weight > b.weight;
		} );

	//constexpr int JB = 48; // keeps K_sub inside Zen 4 1 MB private L2
	//std::vector<QTask> q_tasks;
	//q_tasks.reserve( strip_refs.size() * 4 );
	//
	//for (const auto & sr : strip_refs) {
	//	const int n_st = struc.m_n_clusters_by_type[ sr.s ];
	//	const int n_jb = std::max( 1, (n_st + JB - 1) / JB );
	//	int j0 = 0;
	//	for (int b = 0; b < n_jb; b++) {
	//		const int rem   = n_st - j0;
	//		const int rem_b = n_jb - b;
	//		const int jb = (rem_b == 1)
	//			? rem
	//			: std::min( rem, (((rem + rem_b - 1) / rem_b + 7) / 8) * 8 );
	//		if (jb <= 0)
	//			break;
	//		q_tasks.push_back( { sr.s, sr.st, j0, jb } );
	//		j0 += jb;
	//	}
	//}
		
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads_u = omp_get_max_threads();
	#else
		constexpr int max_threads_u = 1;
	#endif

	int64_t total_q_work = 0;
	for (const auto & sr : strip_refs)
		total_q_work += sr.weight;

	const int64_t max_q_w = std::max<int64_t>( 1, (total_q_work * 3) / (5 * max_threads_u) );
	const int jb_l2_cap   = (GetEffectiveL2CacheSize() < 1024 * 1024) ? 64 : 96;

	auto n_jb_for_strip = [&]( const StripRef & sr, int jb_t ) -> int {
		const int n_st   = struc.m_n_clusters_by_type[ sr.s ];
		const int n_buf  = std::max( 1, (n_st + jb_t - 1) / jb_t );
		const int n_w    = (int)std::max<int64_t>( 1, (sr.weight + max_q_w - 1) / max_q_w );
		return std::min( n_st, std::max( n_buf, n_w ) );
	};

	constexpr int kQJbChoices[] = { 96, 64, 48 };
	int JB = 48;
	for (int cand : kQJbChoices) {
		if (cand > jb_l2_cap)
			continue;
		JB = cand;
		int cnt = 0;
		for (const auto & sr : strip_refs)
			cnt += n_jb_for_strip( sr, JB );
		if (cnt >= 3 * max_threads_u)
			break;
	}

	std::vector<QTask> q_tasks;
	q_tasks.reserve( strip_refs.size() * 4 );

	for (const auto & sr : strip_refs) {
		const int n_st = struc.m_n_clusters_by_type[ sr.s ];
		const int n_jb = n_jb_for_strip( sr, JB );
		int j0 = 0;
		for (int b = 0; b < n_jb; b++) {
			const int rem   = n_st - j0;
			const int rem_b = n_jb - b;
			const int jb = (rem_b == 1)
				? rem
				: std::min( rem, (((rem + rem_b - 1) / rem_b + 7) / 8) * 8 );
			if (jb <= 0)
				break;
			q_tasks.push_back( { sr.s, sr.st, j0, jb } );
			j0 += jb;
		}
	}

	const int n_k_atoms = (int)k_atoms.size();
	const int n_q_tasks = (int)q_tasks.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( omp_get_max_threads(), std::max( { 1, n_q_tasks, n_k_atoms } ) );
	#else
		constexpr int use_threads = 1;
	#endif

	// Reuse ws.W_buf for K_s^T so slot.dot_buf remains untouched for predict_mean( reuse_dot=true)
	double *K_ptr     = (total_dot > 0) ? ws.W_buf.ensure( total_dot ) : nullptr;
	double *thr_q_all = ws.thr_q_buf.ensure( (size_t)use_threads * total_clusters );

	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int tid       = omp_get_thread_num();
			const int n_threads = omp_get_num_threads();
		#else
			constexpr int tid       = 0;
			constexpr int n_threads = 1;
		#endif

		thread_local std::vector<double> q_strip_buf;
		double *my_q = thr_q_all + (size_t)tid * total_clusters;

		std::memset( my_q, 0, (size_t)total_clusters * sizeof(double) );


		// 1. Build K_s^T(i, j) = sig_sq * (dot(i, j) / (norm_i * norm_j))^power
		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int idx = 0; idx < n_k_atoms; idx++) {

			const int s    = k_atoms[ idx ].s;
			const int j    = k_atoms[ idx ].j;
			const int n_sp = kb.by_species[ s ].n_sparse;
			double *k_col  = K_ptr + dot_off[ s ] + (size_t)j * n_sp;

			const double nj = struc.m_descriptor_norms[ s ]( j );

			if (nj < kEmptyThresh) {
				std::memset( k_col, 0, (size_t)n_sp * sizeof(double) );
				continue;
			}

			const double inv_nj = 1.0 / nj;
			const double *d_col = dot_ptr + dot_off[ s ] + (size_t)j * n_sp;

			fill_ndp_k_col( d_col, inv_ni[ s ].data(), n_sp, inv_nj, sig_sq, power, k_col );

		} // implicit barrier: K_ptr ready


		// 2. Lower-triangular row-strip DGEMM + on-the-fly column-wise sum of squares
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_q_tasks; t++) {

			const QTask & qt = q_tasks[ t ];
			const int s      = qt.s;
			const int n_sp   = kb.by_species[ s ].n_sparse;
			const LInvSpeciesCache::RowStrip & rs = kb.by_species[ s ].strips[ qt.st ];

			const size_t need_q = (size_t)rs.mr * qt.jb;

			if (q_strip_buf.size() < need_q)
				q_strip_buf.resize( need_q );

			Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> K_sub(
				K_ptr + dot_off[ s ] + (size_t)qt.j0 * n_sp,
				rs.k_len, qt.jb, Eigen::OuterStride<>(n_sp)
			);

			Eigen::Map<Eigen::MatrixXd> Q_strip( q_strip_buf.data(), rs.mr, qt.jb );
			Q_strip.noalias() = rs.L_strip * K_sub;

			double *dst_q = my_q + c_struc[ s ] + qt.j0;

			for (int jj = 0; jj < qt.jb; jj++) {
				const double *qcol = Q_strip.col( jj ).data();
				double sum_sq = 0.0;
				for (int r = 0; r < rs.mr; r++)
					sum_sq += qcol[ r ] * qcol[ r ];
				dst_q[ jj ] += sum_sq;
			}

		} // implicit barrier: thr_q_all ready

		// 3. Reduce Q_self and compute normalized spilling factor rho
		const double inv_sig_sq = 1.0 / sig_sq;

		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int s = 0; s < n_types; s++) {

			const int n_st = struc.m_n_clusters_by_type[ s ];

			if (n_st == 0)
				continue;

			const int base      = c_struc[ s ];
			const double *snorm = struc.m_descriptor_norms[ s ].GetRawPointer_Const();

			for (int j = 0; j < n_st; j++) {
				if (snorm[ j ] < kEmptyThresh)
					continue; // rho stays 0.0
				const int idx = base + j;
				double q_sum = 0.0;
				// OpenMP can start fewer threads than use_threads
				for (int t = 0; t < n_threads; t++)
					q_sum += thr_q_all[ (size_t)t * total_clusters + idx ];
				rho_ptr[ idx ] = (sig_sq - q_sum) * inv_sig_sq;
			}
		}
	}

	PK_TIMER_STOP_3B( inst, XFLARE_FNDP_CompUncFromDots );

	return rho;
}




namespace {

#ifdef CXF_DIAG_B2
static void diagnose_b2_beta_spectrum(
		const CXF_ClusterDescriptor & envs,
		const B2PredCache & pred_cache,
		const double sig_sq,
		const double *alpha_k
) {
	const int n_types = (int)pred_cache.by_species.size();
	std::printf( "\n=== [DIAG B2 beta_s & E_hat spectra] (sig_sq=%.6g) ===\n", sig_sq );

	for (int s = 0; s < n_types; s++) {
		const B2PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sp = sc.n_sparse;
		if ((n_sp == 0) || sc.blocks.empty()) continue;

		int d_act = 0;
		for (const auto & pb : sc.blocks)
			if (!pb.e_rows.empty()) d_act += pb.n_cols;
		if (d_act == 0) continue;

		const int c_sparse = envs.m_cumulative_type_count[ s ];
		const double *en   = envs.m_descriptor_norms[ s ].GetRawPointer_Const();
		std::vector<double> inv_ni( n_sp, 0.0 );
		Eigen::VectorXd a = Eigen::VectorXd::Zero( n_sp );
		double tr_exact = 0.0, max_abs_a = 0.0;
		int n_valid = 0;

		for (int i = 0; i < n_sp; i++) {
			if (en[ i ] >= kEmptyThresh) {
				inv_ni[ i ] = 1.0 / en[ i ];
				a( i )      = sig_sq * alpha_k[ c_sparse + i ];
				tr_exact   += a( i );
				max_abs_a   = std::max( max_abs_a, std::abs( a( i ) ) );
				n_valid++;
			}
		}

		// Assemble compact normalized sparse descriptor matrix E_hat (d_act x n_sp)
		Eigen::MatrixXd E_hat = Eigen::MatrixXd::Zero( d_act, n_sp );
		int row_off = 0;
		for (const auto & pb : sc.blocks) {
			const int mb = (int)pb.e_rows.size();
			if (mb == 0) continue;
			for (int rr = 0; rr < mb; rr++) {
				const int i = pb.e_rows[ rr ];
				if (inv_ni[ i ] > 0.0)
					E_hat.block( row_off, i, pb.n_cols, 1 ) = pb.E_sub_T.col( rr ) * inv_ni[ i ];
			}
			row_off += pb.n_cols;
		}

		// Build core symmetric matrix B (same nonzero eigenvalues as beta_s) and G (sigma^2 of E_hat)
		Eigen::MatrixXd B, G;
		if (d_act <= n_sp) {
			Eigen::MatrixXd Ea = E_hat;
			for (int i = 0; i < n_sp; i++) Ea.col( i ) *= a( i );
			B.noalias() = Ea * E_hat.transpose();
			G.noalias() = E_hat * E_hat.transpose();
		} else {
			Eigen::HouseholderQR<Eigen::MatrixXd> qr( E_hat );
			Eigen::MatrixXd R = Eigen::MatrixXd::Zero( n_sp, n_sp );
			R.triangularView<Eigen::Upper>() = qr.matrixQR().topRows( n_sp ).triangularView<Eigen::Upper>();
			Eigen::MatrixXd Ra = R;
			for (int i = 0; i < n_sp; i++) Ra.col( i ) *= a( i );
			B.noalias() = Ra * R.transpose();
			G.noalias() = R * R.transpose();
		}
		B = 0.5 * (B + B.transpose());
		G = 0.5 * (G + G.transpose());

		Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_b( B, Eigen::EigenvaluesOnly );
		Eigen::VectorXd ev_b = es_b.eigenvalues();
		const double tr_err = std::abs( tr_exact - ev_b.sum() );

		std::vector<double> abs_lam( (size_t)ev_b.size() );
		for (int i = 0; i < ev_b.size(); i++) abs_lam[ i ] = std::abs( ev_b( i ) );
		std::sort( abs_lam.begin(), abs_lam.end(), std::greater<double>() );

		auto count_gt = [&]( double tau ) {
			return (int)(std::lower_bound( abs_lam.begin(), abs_lam.end(), tau, std::greater<double>() ) - abs_lam.begin());
		};
		auto lam_at = [&]( int r ) {
			return (r < (int)abs_lam.size()) ? abs_lam[ r ] : 0.0;
		};

		// Singular value energy capture of E_hat (for SVD-compressed xi=2 uncertainty)
		Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_g( G, Eigen::EigenvaluesOnly );
		Eigen::VectorXd ev_g = es_g.eigenvalues(); // ascending
		double total_var = 0.0;
		for (int i = 0; i < ev_g.size(); i++)
			if (ev_g( i ) > 0.0) total_var += ev_g( i );
		auto svd_rank = [&]( double frac ) {
			double acc = 0.0;
			int k = 0;
			for (int i = (int)ev_g.size() - 1; i >= 0; i--) {
				if (ev_g( i ) > 0.0) acc += ev_g( i );
				k++;
				if (acc >= frac * total_var) return k;
			}
			return k;
		};

		std::printf( "  sp=%d (M=%d, D_act=%d, |a|_max=%.2e, tr_err=%.2e):\n",
			s, n_sp, d_act, max_abs_a, tr_err );
		std::printf( "    beta_s rank(|lam|>tau): 1e-2:%4d  1e-3:%4d  1e-4:%4d  1e-5:%4d  1e-6:%4d\n",
			count_gt(1e-2), count_gt(1e-3), count_gt(1e-4), count_gt(1e-5), count_gt(1e-6) );
		std::printf( "    beta_s |lam[r]|:        r=0:%.2e  r=50:%.2e  r=100:%.2e  r=200:%.2e  r=300:%.2e  r=500:%.2e\n",
			lam_at(0), lam_at(50), lam_at(100), lam_at(200), lam_at(300), lam_at(500) );
		std::printf( "    E_hat  SVD rank(var):   99%%:%4d  99.9%%:%4d  99.99%%:%4d  99.999%%:%4d\n",
			svd_rank(0.99), svd_rank(0.999), svd_rank(0.9999), svd_rank(0.99999) );
		std::fflush( stdout );
	}
}
#endif


}




// -----------------------------------------------------------------------------
// 3. Shared NormalizedDotProduct mean predictor (Variant A: real f1 boundary)
//    Accumulates kernel k's energy, forces, and optional stress directly into pred_acc.
// -----------------------------------------------------------------------------
static void accumulate_ndp_predict_mean(
		CPKInstance & inst,
		const int kernel_idx,
		const CXF_ClusterDescriptor & envs,
		const DescCacheBase & cache,
		const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps,
		const int power,
		const double *alpha_k,
		KernelDotSlot & slot,
		PredWorkspace & ws,
		const bool reuse_dot,
		double *pred_acc,
		const int pred_size
) {

	#ifdef CXF_PROFILE_PRED
		const double t0 = omp_get_wtime();
	#endif

	if (hyps.empty()) {
		inst.pkiprintf_err( "\naccumulate_ndp_predict_mean(): Error: NormalizedDotProduct kernel has empty hyperparameter vector.\n\n" );
		PKABORT;
	}


	// 1. Reuse dot_vals from compute_cluster_uncertainties(), or compute them now
	const bool did_reuse = reuse_dot && slot.matches_structure( struc );

	if (!did_reuse)
		dispatch_compute_dot_vals( inst, cache, struc, slot, ws );

	#ifdef CXF_PROFILE_PRED
		const double t1 = omp_get_wtime();
	#endif

	const size_t total_dot = slot.cached_total_dot;

	if (total_dot == 0)
		return;

	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];
	const int n_types   = envs.m_n_types;
	const int n_atoms   = struc.m_n_atoms;


	#ifdef CXF_DIAG_B2
	{
		static bool diag_beta_done = false;
		if (!diag_beta_done && (cache.kind == DescKind::B2) && (power == 2) && (envs.m_n_clusters >= 9000)) {
			diag_beta_done = true;
			diagnose_b2_beta_spectrum( envs, static_cast<const B2PredCache &>( cache ), sig_sq, alpha_k );
		}
	}
	#endif


	// Precompute atom_species & force_start for this descriptor's neighbor list (needed by B2/B3)
	std::vector<int> atom_species;
	std::vector<int> force_start;

	//if (cache.kind == DescKind::B2 || cache.kind == DescKind::B3) {
		atom_species.assign( n_atoms, 0 );
		force_start.assign( n_atoms + 1, 0 );
		const int n_idx_types = (int)struc.m_atom_indices.size();
		for (int ts = 0; ts < n_idx_types; ts++) {
			const std::vector<int> & idx = struc.m_atom_indices[ ts ];
			const std::vector<int> & cnt = struc.m_neighbor_counts[ ts ];
			for (size_t ti = 0; ti < idx.size(); ti++) {
				atom_species[ idx[ ti ] ] = ts;
				force_start[ idx[ ti ] + 1 ] = cnt[ ti ] * 3;
			}
		}
		for (int a = 0; a < n_atoms; a++)
			force_start[ a + 1 ] += force_start[ a ];
	//}


	struct AtomSlot {
		int s;
		int j;
	};


	std::vector<AtomSlot> all_atoms;

	all_atoms.reserve( n_atoms );

	std::vector<std::vector<double>> inv_ni( n_types );
	std::vector<std::vector<double>> sa( n_types );
	std::vector<std::vector<double>> f2_coeff( n_types );
	std::vector<size_t> f1_off( n_types, 0 );
	size_t total_f1 = 0;

	for (int s = 0; s < n_types; s++) {

		f1_off[ s ] = total_f1;
		total_f1 += (size_t)struc.m_n_neighbors_by_type[ s ] * 3;

		const int n_sp = slot.cached_n_sparse[ s ];
		const int n_st = slot.cached_n_struc[ s ];

		if ((n_sp == 0) || (n_st == 0))
			continue;

		f2_coeff[ s ].assign( n_st, 0.0 );

		for (int j = 0; j < n_st; j++)
			all_atoms.push_back( { s, j } );

		const int c_sparse = envs.m_cumulative_type_count[ s ];
		const double *en   = envs.m_descriptor_norms[ s ].GetRawPointer_Const();

		inv_ni[ s ].resize( n_sp );
		sa[ s ].resize( n_sp );

		for (int i = 0; i < n_sp; i++) {
			const double ni = en[ i ];
			if (ni < kEmptyThresh) {
				inv_ni[ s ][ i ] = 0.0;
				sa[ s ][ i ]     = 0.0;
			} else {
				inv_ni[ s ][ i ] = 1.0 / ni;
				sa[ s ][ i ]     = sig_sq * alpha_k[ c_sparse + i ];
			}
		}
	}

	if (all_atoms.empty())
		return;

	const int n_act_atoms = (int)all_atoms.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
		const int w_threads   = std::min( max_threads, std::max( 1, n_act_atoms ) );
	#endif

	const double *dot_ptr = slot.dot_buf.m_ptr; // read-only: preserved in slot
	double *W_ptr         = ws.W_buf.ensure( total_dot );
	double *f1_ptr        = ws.f1_buf.ensure( std::max<size_t>( 1, total_f1 ) );

	double energy_total = 0.0;


	// 2. Build adjoint weights W( i, j), energy_total, and f2_coeff[ s ][ j ]
	PK_PRAGMA_OMP( "omp parallel for num_threads(w_threads) reduction(+:energy_total) schedule(static)" )
	for (int idx = 0; idx < n_act_atoms; idx++) {

		const int s    = all_atoms[ idx ].s;
		const int j    = all_atoms[ idx ].j;
		const int n_sp = slot.cached_n_sparse[ s ];
		const size_t off = slot.cached_dot_off[ s ] + (size_t)j * n_sp;
		double *w_col  = W_ptr + off;

		if (!slot.cached_valid_atom[ s ][ j ]) {
			std::memset( w_col, 0, (size_t)n_sp * sizeof(double) );
			continue;
		}

		const double inv_nj = 1.0 / struc.m_descriptor_norms[ s ]( j );
		const double *d_col = dot_ptr + off;
		double energy_j = 0.0;

		compute_ndp_mean_weights_col(
			sa[ s ].data(), inv_ni[ s ].data(), d_col, n_sp, inv_nj, power,
			w_col, energy_j, f2_coeff[ s ][ j ]
		);

		energy_total += energy_j;
	}

	#ifdef CXF_PROFILE_PRED
		const double t2 = omp_get_wtime();
	#endif


	// 3. Descriptor-specific adjoint contraction: W -> real f1(3 * total_neighbors)
	switch (cache.kind) {

		case DescKind::B1:
			compute_b1_force_dot_adjoint(
				static_cast<const B1PredCache &>( cache ), struc, slot,
				W_ptr, atom_species, f1_ptr, f1_off, ws
			);
			break;

		case DescKind::B2:
			compute_b2_force_dot_adjoint(
				static_cast<const B2PredCache &>( cache ), struc, slot,
				W_ptr, atom_species, force_start, f1_ptr, f1_off, ws
			);
			break;

		case DescKind::B3:
			compute_b3_force_dot_adjoint(
				inst, static_cast<const B3PredCache &>( cache ), struc, slot,
				W_ptr, atom_species, force_start, f1_ptr, f1_off, ws
			);
			break;

		default:
			inst.pkiprintf_err( "\naccumulate_ndp_predict_mean(): Error: Invalid DescKind in accumulate_ndp_predict_mean.\n\n" );
			PKABORT;
	}

	#ifdef CXF_PROFILE_PRED
		const double t3 = omp_get_wtime();
	#endif


	// 4. Shared lock-free force + optional stress accumulation and reduction into pred_acc
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int acc_threads = std::min( max_threads, std::max( 1, n_act_atoms ) );
	#else
		constexpr int acc_threads = 1;
	#endif

	double *thr_pred_all  = ws.thr_pred_buf.ensure( (size_t)acc_threads * pred_size );

	const int stress_base = 1 + 3 * n_atoms;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
	#endif

	PK_PRAGMA_OMP( "omp parallel num_threads(acc_threads)" )
	{
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int tid       = omp_get_thread_num();
			const int n_threads = omp_get_num_threads();
		#else
			constexpr int tid       = 0;
			constexpr int n_threads = 1;
		#endif

		double *my_pred = thr_pred_all + (size_t)tid * pred_size;

		std::memset( my_pred, 0, (size_t)pred_size * sizeof(double) );

		PK_PRAGMA_OMP( "omp for schedule(dynamic, 4)" )
		for (int idx = 0; idx < n_act_atoms; idx++) {

			const int s = all_atoms[ idx ].s;
			const int j = all_atoms[ idx ].j;

			if (!slot.cached_valid_atom[ s ][ j ])
				continue;

			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];

			if (n_neigh == 0)
				continue;

			const int c_neigh   = struc.m_cumulative_neighbor_counts[ s ][ j ];
			const int atom_idx3 = 1 + 3 * struc.m_atom_indices[ s ][ j ];
			const double f2_c   = f2_coeff[ s ][ j ];
			const double *sfd   = struc.m_descriptor_force_dots[ s ].GetRawPointer_Const();
			const double *f1_s  = f1_ptr + f1_off[ s ];
			const std::vector<int> & neigh_id = struc.m_neighbor_indices[ s ];

			#ifdef PK_XFLARE_STRESS
				const double *ncoords = struc.m_neighbor_coordinates[ s ].GetRawPointer_CM_Const();
				const size_t ld_nc     = (size_t)struc.m_neighbor_coordinates[ s ].GetRows();
			#endif

			for (int k = 0; k < n_neigh; k++) {

				const int ind        = c_neigh + k;
				const int ind3       = 3 * ind;
				const int neigh_idx3 = 1 + 3 * neigh_id[ ind ];

				const double fv0 = f1_s[ ind3 + 0 ] - f2_c * sfd[ ind3 + 0 ];
				const double fv1 = f1_s[ ind3 + 1 ] - f2_c * sfd[ ind3 + 1 ];
				const double fv2 = f1_s[ ind3 + 2 ] - f2_c * sfd[ ind3 + 2 ];

				my_pred[ atom_idx3  + 0 ] += fv0;
				my_pred[ atom_idx3  + 1 ] += fv1;
				my_pred[ atom_idx3  + 2 ] += fv2;
				my_pred[ neigh_idx3 + 0 ] -= fv0;
				my_pred[ neigh_idx3 + 1 ] -= fv1;
				my_pred[ neigh_idx3 + 2 ] -= fv2;

				#ifdef PK_XFLARE_STRESS
					// Matches original_envs_struc_with_stress.cpp upper-triangular order:
					// (xx, xy, xz, yy, yz, zz) with unsymmetrized fv[ comp ] * r[ comp2 ]
					const double rx = ncoords[ ind ];
					const double ry = ncoords[ ld_nc + ind ];
					const double rz = ncoords[ 2 * ld_nc + ind ];
					my_pred[ stress_base + 0 ] += fv0 * rx;
					my_pred[ stress_base + 1 ] += fv0 * ry;
					my_pred[ stress_base + 2 ] += fv0 * rz;
					my_pred[ stress_base + 3 ] += fv1 * ry;
					my_pred[ stress_base + 4 ] += fv1 * rz;
					my_pred[ stress_base + 5 ] += fv2 * rz;
				#endif
			}

		} // implicit barrier: all thread-local predictions ready

		// Lock-free parallel reduction, accumulating (+=) into pred_acc
		// (OpenMP can start fewer threads than acc_threads)
		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int p = 1; p < stress_base; p++) {
			double sum = 0.0;
			for (int t = 0; t < n_threads; t++)
				sum += thr_pred_all[ (size_t)t * pred_size + p ];
			pred_acc[ p ] += sum;
		}

		#ifdef PK_XFLARE_STRESS
			PK_PRAGMA_OMP( "omp single" )
			{
				for (int c = 0; c < 6; c++) {
					const int p = stress_base + c;
					double sum = 0.0;
					for (int t = 0; t < n_threads; t++)
						sum += thr_pred_all[ (size_t)t * pred_size + p ];
					pred_acc[ p ] -= sum * vol_inv;
				}
			}
		#endif
	}

	pred_acc[ 0 ] += energy_total;

	#ifdef CXF_PROFILE_PRED
		const double t4 = omp_get_wtime();
		std::printf( "PredMean[ k=%d, reuse=%d ]: total=%.2f ms | dot=%.2f W=%.2f adj=%.2f acc=%.2f\n",
			kernel_idx, did_reuse ? 1 : 0, (t4 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3 );
	#else
		UNUSED( kernel_idx );
	#endif
}








// =============================================================================
// SECTION D: Fast NormalizedDotProduct envs_struc() for Training (B1 / B2 / B3)
//   - Regime 1 (large n_sparse): disjoint sparse row strips (zero locks)
//   - Regime 2 (small n_sparse): automatic strip + atom-chunk splitting
// =============================================================================


constexpr int kEnvsStrucMaxIB = 64;




struct EnvsStrucStrip {
	int s  = 0;
	int i0 = 0;
	int ib = 0;
};




struct EnvsStrucTask {
	int strip_id     = 0;
	int s            = 0;
	int i0           = 0;
	int ib           = 0;
	int j_begin      = 0;
	int j_end        = 0;
	int jc           = 0;
	int partial_slot = -1; // -1 => writes directly to kern_ptr; >=0 => writes to partial buffer
	int64_t weight   = 0;
};




struct EnvsStrucSchedule {

	void build(
			const CXF_ClusterDescriptor & envs,
			const CXF_DescriptorValues & struc,
			const KernelDotSlot & slot,
			const int max_threads,
			const int min_tasks_per_thread = 3
	) {

		const int n_types = envs.m_n_types;
		const int n_out   = 1 + 3 * struc.m_n_atoms + 6;
		inv_ni.assign( n_types, {} );
		inv_nj.assign( n_types, {} );
		c_sparse.assign( n_types, 0 );
		strips_per_species.assign( n_types, 0 );
		strips.clear();
		tasks.clear();
		uses_j_split = false;
		n_partial_slots = 0;
		total_partial_doubles = 0;
		partial_off.clear();
		strip_partial_slots.clear();

		int total_active_sparse = 0;

		for (int s = 0; s < n_types; s++) {

			c_sparse[ s ] = envs.m_cumulative_type_count[ s ];
			const int n_sp = slot.cached_n_sparse[ s ];
			const int n_st = slot.cached_n_struc[ s ];

			if ((n_sp == 0) || (n_st == 0))
				continue;

			total_active_sparse += n_sp;

			inv_ni[ s ].resize( n_sp );
			const double *en = envs.m_descriptor_norms[ s ].GetRawPointer_Const();
			for (int i = 0; i < n_sp; i++) {
				const double ni = en[ i ];
				inv_ni[ s ][ i ] = (ni < kEmptyThresh) ? 0.0 : (1.0 / ni);
			}

			inv_nj[ s ].assign( n_st, 0.0 );
			const double *sn = struc.m_descriptor_norms[ s ].GetRawPointer_Const();
			for (int j = 0; j < n_st; j++) {
				if (slot.cached_valid_atom[ s ][ j ])
					inv_nj[ s ][ j ] = 1.0 / sn[ j ];
			}
		}

		if (total_active_sparse == 0)
			return;

		// Aim for ~4 full waves on 64 cores in Regime 1 (minimal tail, L2-resident strips),
		// and small ib (8 or 16) in Regime 2 so j_chunks stays small (3-4) for lock-free reduction.
		int ib_target = 8;
		if (total_active_sparse <= max_threads * 6)
			ib_target = 8;
		else if (total_active_sparse <= max_threads * 16)
			ib_target = 16;
		else {
			int ideal = total_active_sparse / std::max( 1, max_threads * 4 );
			ideal = ((ideal + 2) / 4) * 4;
			ib_target = std::max( 16, std::min( kEnvsStrucMaxIB, ideal ) );
		}

		for (int s = 0; s < n_types; s++) {

			const int n_sp = slot.cached_n_sparse[ s ];
			const int n_st = slot.cached_n_struc[ s ];

			if ((n_sp == 0) || (n_st == 0))
				continue;

			const int n_st_strips = std::max( 1, (n_sp + ib_target - 1) / ib_target );
			strips_per_species[ s ] = n_st_strips;

			int i0 = 0;
			for (int st = 0; st < n_st_strips; st++) {
				const int rem    = n_sp - i0;
				const int rem_st = n_st_strips - st;
				const int ib = (rem_st == 1)
					? rem
					: std::min( rem, std::min( kEnvsStrucMaxIB,
						(rem + rem_st - 1) / rem_st ) );
				if (ib <= 0)
					break;
				strips.push_back( { s, i0, ib } );
				i0 += ib;
			}
		}

		const int n_strips = (int)strips.size();
		std::vector<int> n_jc_strip( n_strips, 1 );

		if (n_strips < max_threads) {

			// Distribute j-chunks proportionally to strip work to hit exact waves (3 * max_threads)
			int64_t total_work = 0;
			int max_possible_tasks = 0;

			for (int sid = 0; sid < n_strips; sid++) {
				const int n_st = slot.cached_n_struc[ strips[ sid ].s ];
				total_work += (int64_t)strips[ sid ].ib * (int64_t)n_st;
				max_possible_tasks += n_st;
			}

			const int target_tasks = std::min( max_possible_tasks, std::max( n_strips, max_threads * std::max( 1, min_tasks_per_thread ) ) );
			int sum_jc = 0;

			for (int sid = 0; sid < n_strips; sid++) {
				const int n_st = slot.cached_n_struc[ strips[ sid ].s ];
				const double w = (double)strips[ sid ].ib * (double)n_st;
				int nj = (int)std::llround( w * target_tasks / std::max( 1.0, (double)total_work ) );
				nj = std::max( 1, std::min( n_st, nj ) );
				n_jc_strip[ sid ] = nj;
				sum_jc += nj;
			}

			// Adjust by +/-1 to land exactly on target_tasks (zero wave tail)
			while (sum_jc < target_tasks) {
				int best = -1;
				double best_load = -1.0;
				for (int sid = 0; sid < n_strips; sid++) {
					const int n_st = slot.cached_n_struc[ strips[ sid ].s ];
					if (n_jc_strip[ sid ] >= n_st)
						continue;
					const double load = (double)strips[ sid ].ib * n_st / n_jc_strip[ sid ];
					if (load > best_load) {
						best_load = load;
						best = sid;
					}
				}
				if (best < 0)
					break;
				n_jc_strip[ best ]++;
				sum_jc++;
			}

			while (sum_jc > target_tasks) {
				int best = -1;
				double best_load = 1e30;
				for (int sid = 0; sid < n_strips; sid++) {
					if (n_jc_strip[ sid ] <= 1)
						continue;
					const int n_st = slot.cached_n_struc[ strips[ sid ].s ];
					const double load = (double)strips[ sid ].ib * n_st / (n_jc_strip[ sid ] - 1);
					if (load < best_load) {
						best_load = load;
						best = sid;
					}
				}
				if (best < 0)
					break;
				n_jc_strip[ best ]--;
				sum_jc--;
			}
		}

		strip_partial_slots.resize( n_strips );
		tasks.reserve( (size_t)std::max( n_strips, max_threads * std::max( 1, min_tasks_per_thread ) ) );

		for (int sid = 0; sid < n_strips; sid++) {

			const EnvsStrucStrip & st = strips[ sid ];
			const int n_st = slot.cached_n_struc[ st.s ];
			const int n_jc = n_jc_strip[ sid ];

			if (n_jc > 1)
				uses_j_split = true;

			int j0 = 0;

			for (int jc = 0; jc < n_jc; jc++) {

				const int rem    = n_st - j0;
				const int rem_jc = n_jc - jc;
				const int jb     = (rem + rem_jc - 1) / rem_jc;

				if (jb <= 0)
					break;

				int pslot = -1;

				if (jc > 0) {
					pslot = n_partial_slots++;
					partial_off.push_back( total_partial_doubles );
					total_partial_doubles += (size_t)st.ib * (size_t)n_out;
					strip_partial_slots[ sid ].push_back( pslot );
				}

				tasks.push_back( {
						sid, st.s, st.i0, st.ib, j0, j0 + jb, jc, pslot,
						(int64_t)st.ib * (int64_t)jb
					} );

				j0 += jb;
			}
		}
	}


	/************************************************************************************/


	std::vector<std::vector<double>> inv_ni;
	std::vector<std::vector<double>> inv_nj;
	std::vector<int> c_sparse;
	std::vector<EnvsStrucStrip> strips;
	std::vector<EnvsStrucTask>  tasks;
	std::vector<int> strips_per_species;
	bool uses_j_split = false;

	// Lock-free partial reduction metadata (used when uses_j_split == true)
	int n_partial_slots = 0;
	size_t total_partial_doubles = 0;
	std::vector<size_t> partial_off;
	std::vector<std::vector<int>> strip_partial_slots;
};




static inline void build_atom_species_and_force_start(
		const CXF_DescriptorValues & struc,
		std::vector<int> & atom_species,
		std::vector<int> & force_start
) {

	const int n_atoms = struc.m_n_atoms;
	atom_species.assign( n_atoms, 0 );
	force_start.assign( n_atoms + 1, 0 );
	const int n_idx_types = (int)struc.m_atom_indices.size();

	for (int ts = 0; ts < n_idx_types; ts++) {
		const std::vector<int> & idx = struc.m_atom_indices[ ts ];
		const std::vector<int> & cnt = struc.m_neighbor_counts[ ts ];
		for (size_t ti = 0; ti < idx.size(); ti++) {
			atom_species[ idx[ ti ] ] = ts;
			force_start[ idx[ ti ] + 1 ] = cnt[ ti ] * 3;
		}
	}

	for (int a = 0; a < n_atoms; a++)
		force_start[ a + 1 ] += force_start[ a ];
}




// With u = d[r]/(norm_i*norm_j): c1[r] = P*sig_sq*u^(P-1)/(norm_i*norm_j), c2[r] = P*sig_sq*u^P/norm_j^2,
// and the energy contribution sig_sq*u^P is accumulated into e_acc[r].
template <int P, bool AccumEnergy>
static inline void compute_atom_c1_c2_fixed(
		const double * __restrict inv_ni,
		const double * __restrict d_col,
		const double inv_nj,
		const double sig_sq,
		const int ib,
		double * __restrict c1,
		double * __restrict c2,
		double * __restrict e_acc
) noexcept {

	const double inv_nj2 = inv_nj * inv_nj;

	if constexpr (P == 1) {

		const double s_nj = sig_sq * inv_nj;
		for (int r = 0; r < ib; r++) {
			const double c1r = s_nj * inv_ni[ r ];
			const double er  = c1r * d_col[ r ];
			c1[ r ] = c1r;
			c2[ r ] = er * inv_nj2;
			if constexpr (AccumEnergy)
				e_acc[ r ] += er;
		}

	} else if constexpr (P == 2) {

		const double s_nj2   = sig_sq * inv_nj2;
		const double two_nj2 = 2.0 * inv_nj2;
		for (int r = 0; r < ib; r++) {
			const double ini = inv_ni[ r ];
			const double di  = d_col[ r ] * ini;
			const double sdi = s_nj2 * di;
			const double er  = sdi * di;
			c1[ r ] = (2.0 * sdi) * ini;
			c2[ r ] = two_nj2 * er;
			if constexpr (AccumEnergy)
				e_acc[ r ] += er;
		}

	} else {

		constexpr double dp   = (double)P;
		const double p_sig_nj = dp * sig_sq * inv_nj;
		const double p_nj2    = dp * inv_nj2;
		for (int r = 0; r < ib; r++) {
			const double ini   = inv_ni[ r ];
			const double u     = (d_col[ r ] * ini) * inv_nj;
			const double u_pm1 = ipow_fixed<P - 1>( u );
			const double er    = (sig_sq * u_pm1) * u;
			c1[ r ] = (p_sig_nj * ini) * u_pm1;
			c2[ r ] = p_nj2 * er;
			if constexpr (AccumEnergy)
				e_acc[ r ] += er;
		}
	}

	if constexpr (!AccumEnergy) {
		UNUSED( e_acc );
	}
}




template <bool AccumEnergy>
static inline void compute_atom_c1_c2_dispatch(
		const double * __restrict inv_ni,
		const double * __restrict d_col,
		const double inv_nj,
		const double sig_sq,
		const int power,
		const int ib,
		double * __restrict c1,
		double * __restrict c2,
		double * __restrict e_acc
) noexcept {

	switch (power) {

		case 1:
			compute_atom_c1_c2_fixed<1, AccumEnergy>( inv_ni, d_col, inv_nj, sig_sq, ib, c1, c2, e_acc );
			break;

		case 2:
			compute_atom_c1_c2_fixed<2, AccumEnergy>( inv_ni, d_col, inv_nj, sig_sq, ib, c1, c2, e_acc );
			break;

		case 3:
			compute_atom_c1_c2_fixed<3, AccumEnergy>( inv_ni, d_col, inv_nj, sig_sq, ib, c1, c2, e_acc );
			break;

		case 4:
			compute_atom_c1_c2_fixed<4, AccumEnergy>( inv_ni, d_col, inv_nj, sig_sq, ib, c1, c2, e_acc );
			break;

		default: {
			const double dp       = (double)power;
			const double inv_nj2  = inv_nj * inv_nj;
			const double p_sig_nj = dp * sig_sq * inv_nj;
			const double p_nj2    = dp * inv_nj2;
			for (int r = 0; r < ib; r++) {
				const double ini   = inv_ni[ r ];
				const double u     = (d_col[ r ] * ini) * inv_nj;
				const double u_pm1 = ipow_runtime( u, power - 1 );
				const double er    = (sig_sq * u_pm1) * u;
				c1[ r ] = (p_sig_nj * ini) * u_pm1;
				c2[ r ] = p_nj2 * er;
				if constexpr (AccumEnergy)
					e_acc[ r ] += er;
			}
			if constexpr (!AccumEnergy) {
				UNUSED( e_acc );
			}
			break;
		}
	}
}




static inline void compute_atom_c1_c2_and_energy(
		const double * __restrict inv_ni,
		const double * __restrict d_col,
		const double inv_nj,
		const double sig_sq,
		const int power,
		const int ib,
		double * __restrict c1,
		double * __restrict c2,
		double * __restrict e_acc
) noexcept {

	compute_atom_c1_c2_dispatch<true>( inv_ni, d_col, inv_nj, sig_sq, power, ib, c1, c2, e_acc );
}




static inline void compute_atom_c1_c2(
		const double * __restrict inv_ni,
		const double * __restrict d_col,
		const double inv_nj,
		const double sig_sq,
		const int power,
		const int ib,
		double * __restrict c1,
		double * __restrict c2
) noexcept {

	compute_atom_c1_c2_dispatch<false>( inv_ni, d_col, inv_nj, sig_sq, power, ib, c1, c2, nullptr );
}




template <int P>
static inline void accum_atom_energy_strip_fixed(
		const double * __restrict inv_ni,
		const double * __restrict d_col,
		const double inv_nj,
		const double sig_sq,
		const int ib,
		double * __restrict e_acc
) noexcept {

	if constexpr (P == 1) {

		const double s_nj = sig_sq * inv_nj;
		for (int r = 0; r < ib; r++)
			e_acc[ r ] += (s_nj * inv_ni[ r ]) * d_col[ r ];

	} else if constexpr (P == 2) {

		const double s_nj2 = sig_sq * (inv_nj * inv_nj);
		for (int r = 0; r < ib; r++) {
			const double di = d_col[ r ] * inv_ni[ r ];
			e_acc[ r ] += s_nj2 * (di * di);
		}

	} else {

		for (int r = 0; r < ib; r++) {
			const double u = (d_col[ r ] * inv_ni[ r ]) * inv_nj;
			e_acc[ r ] += sig_sq * ipow_fixed<P>( u );
		}
	}
}




static inline void accum_atom_energy_strip(
		const double * __restrict inv_ni,
		const double * __restrict d_col,
		const double inv_nj,
		const double sig_sq,
		const int power,
		const int ib,
		double * __restrict e_acc
) noexcept {

	switch (power) {

		case 1:
			accum_atom_energy_strip_fixed<1>( inv_ni, d_col, inv_nj, sig_sq, ib, e_acc );
			break;

		case 2:
			accum_atom_energy_strip_fixed<2>( inv_ni, d_col, inv_nj, sig_sq, ib, e_acc );
			break;

		case 3:
			accum_atom_energy_strip_fixed<3>( inv_ni, d_col, inv_nj, sig_sq, ib, e_acc );
			break;

		case 4:
			accum_atom_energy_strip_fixed<4>( inv_ni, d_col, inv_nj, sig_sq, ib, e_acc );
			break;

		default:
			for (int r = 0; r < ib; r++) {
				const double u = (d_col[ r ] * inv_ni[ r ]) * inv_nj;
				e_acc[ r ] += sig_sq * ipow_runtime( u, power );
			}
			break;
	}
}




// Scales fd_atom (ib x 3*n_neigh, col-major) in-place into force_kern_val (fv),
// accumulates central-atom forces & optional stress outside the lock, and commits
// unit-stride column-major updates into kern_ptr.
static inline void scatter_atom_fd_strip(
		double * __restrict fd_atom,
		const double * __restrict c1,
		const double * __restrict c2,
		const CXF_DescriptorValues & struc,
		const int s,
		const int j,
		const int g_i0,
		const int ib,
		double * __restrict kern_ptr,
		const size_t ld_K,
		double * __restrict s_acc,
		PaddedSpinLock *strip_lock
) {

	const int n_neigh = struc.m_neighbor_counts[ s ][ j ];

	if (n_neigh == 0)
		return;

	const int c_neigh   = struc.m_cumulative_neighbor_counts[ s ][ j ];
	const int atom_idx3 = 1 + 3 * struc.m_atom_indices[ s ][ j ];
	const double *sfd   = struc.m_descriptor_force_dots[ s ].GetRawPointer_Const();
	const std::vector<int> & neigh_id = struc.m_neighbor_indices[ s ];

	#ifdef PK_XFLARE_STRESS
		const double *ncoords  = struc.m_neighbor_coordinates[ s ].GetRawPointer_CM_Const();
		const size_t ld_nc     = (size_t)struc.m_neighbor_coordinates[ s ].GetRows();
		double * __restrict s0 = s_acc + 0 * kEnvsStrucMaxIB;
		double * __restrict s1 = s_acc + 1 * kEnvsStrucMaxIB;
		double * __restrict s2 = s_acc + 2 * kEnvsStrucMaxIB;
		double * __restrict s3 = s_acc + 3 * kEnvsStrucMaxIB;
		double * __restrict s4 = s_acc + 4 * kEnvsStrucMaxIB;
		double * __restrict s5 = s_acc + 5 * kEnvsStrucMaxIB;
	#else
		UNUSED( s_acc );
	#endif

	alignas(64) double a_acc0[ kEnvsStrucMaxIB ];
	alignas(64) double a_acc1[ kEnvsStrucMaxIB ];
	alignas(64) double a_acc2[ kEnvsStrucMaxIB ];

	for (int r = 0; r < ib; r++) {
		a_acc0[ r ] = 0.0;
		a_acc1[ r ] = 0.0;
		a_acc2[ r ] = 0.0;
	}

	// 1. Transform fd -> fv and accumulate central-atom & stress terms (lock-free)
	for (int k = 0; k < n_neigh; k++) {

		const int ind  = c_neigh + k;
		const int ind3 = 3 * ind;
		const double sfd0 = sfd[ ind3 + 0 ];
		const double sfd1 = sfd[ ind3 + 1 ];
		const double sfd2 = sfd[ ind3 + 2 ];

		double * __restrict col0 = fd_atom + (size_t)(3 * k    ) * ib;
		double * __restrict col1 = fd_atom + (size_t)(3 * k + 1) * ib;
		double * __restrict col2 = fd_atom + (size_t)(3 * k + 2) * ib;

		#ifdef PK_XFLARE_STRESS
			const double rx = ncoords[ ind ];
			const double ry = ncoords[ ld_nc + ind ];
			const double rz = ncoords[ 2 * ld_nc + ind ];
		#endif

		for (int r = 0; r < ib; r++) {

			const double c1r = c1[ r ];
			const double c2r = c2[ r ];
			const double fv0 = c1r * col0[ r ] - c2r * sfd0;
			const double fv1 = c1r * col1[ r ] - c2r * sfd1;
			const double fv2 = c1r * col2[ r ] - c2r * sfd2;

			col0[ r ]    = fv0;
			col1[ r ]    = fv1;
			col2[ r ]    = fv2;
			a_acc0[ r ] += fv0;
			a_acc1[ r ] += fv1;
			a_acc2[ r ] += fv2;

			#ifdef PK_XFLARE_STRESS
				s0[ r ] += fv0 * rx;
				s1[ r ] += fv0 * ry;
				s2[ r ] += fv0 * rz;
				s3[ r ] += fv1 * ry;
				s4[ r ] += fv1 * rz;
				s5[ r ] += fv2 * rz;
			#endif
		}
	}

	// 2. Unit-stride column-major commit into kern_mat
	if (strip_lock)
		strip_lock->lock();

	double * __restrict dst_a0 = kern_ptr + (size_t)(atom_idx3    ) * ld_K + g_i0;
	double * __restrict dst_a1 = kern_ptr + (size_t)(atom_idx3 + 1) * ld_K + g_i0;
	double * __restrict dst_a2 = kern_ptr + (size_t)(atom_idx3 + 2) * ld_K + g_i0;

	for (int r = 0; r < ib; r++) {
		dst_a0[ r ] += a_acc0[ r ];
		dst_a1[ r ] += a_acc1[ r ];
		dst_a2[ r ] += a_acc2[ r ];
	}

	for (int k = 0; k < n_neigh; k++) {

		const int neigh_idx3 = 1 + 3 * neigh_id[ c_neigh + k ];
		const double * __restrict col0 = fd_atom + (size_t)(3 * k    ) * ib;
		const double * __restrict col1 = fd_atom + (size_t)(3 * k + 1) * ib;
		const double * __restrict col2 = fd_atom + (size_t)(3 * k + 2) * ib;

		double * __restrict dst_n0 = kern_ptr + (size_t)(neigh_idx3    ) * ld_K + g_i0;
		double * __restrict dst_n1 = kern_ptr + (size_t)(neigh_idx3 + 1) * ld_K + g_i0;
		double * __restrict dst_n2 = kern_ptr + (size_t)(neigh_idx3 + 2) * ld_K + g_i0;

		for (int r = 0; r < ib; r++) {
			dst_n0[ r ] -= col0[ r ];
			dst_n1[ r ] -= col1[ r ];
			dst_n2[ r ] -= col2[ r ];
		}
	}

	if (strip_lock)
		strip_lock->unlock();
}




static inline void commit_energy_and_stress_strip(
		const double * __restrict e_acc,
		const double * __restrict s_acc,
		const int g_i0,
		const int ib,
		const int stress_base,
		const double vol_inv,
		double * __restrict kern_ptr,
		const size_t ld_K,
		PaddedSpinLock *strip_lock
) {

	if (strip_lock)
		strip_lock->lock();

	double * __restrict dst_e = kern_ptr + g_i0;
	for (int r = 0; r < ib; r++)
		dst_e[ r ] += e_acc[ r ];

	#ifdef PK_XFLARE_STRESS
		for (int c = 0; c < 6; c++) {
			const double * __restrict sc = s_acc + (size_t)c * kEnvsStrucMaxIB;
			double * __restrict dst_s    = kern_ptr + (size_t)(stress_base + c) * ld_K + g_i0;
			for (int r = 0; r < ib; r++)
				dst_s[ r ] -= sc[ r ] * vol_inv;
		}
	#else
		UNUSED( s_acc );
		UNUSED( stress_base );
		UNUSED( vol_inv );
		UNUSED( ld_K );
	#endif

	if (strip_lock)
		strip_lock->unlock();
}




// =============================================================================
// SECTION D1: envs_struc_b1 (2-body radial descriptor)
// =============================================================================


// Fused unit-stride column-major scatter for one atom's neighbors of species `sp` in B1
static inline void scatter_b1_sp_fd_strip(
		double * __restrict fd_sp,
		const double * __restrict c1,
		const double * __restrict c2,
		const CXF_DescriptorValues & struc,
		const int s,
		const int * __restrict pair_inds,
		const int n_k,
		const int g_i0,
		const int ib,
		double * __restrict kern_ptr,
		const size_t ld_K,
		double * __restrict a_acc0,
		double * __restrict a_acc1,
		double * __restrict a_acc2,
		double * __restrict s_acc
) {

	const double *sfd = struc.m_descriptor_force_dots[ s ].GetRawPointer_Const();
	const std::vector<int> & neigh_id = struc.m_neighbor_indices[ s ];

	#ifdef PK_XFLARE_STRESS
		const double *ncoords  = struc.m_neighbor_coordinates[ s ].GetRawPointer_CM_Const();
		const size_t ld_nc     = (size_t)struc.m_neighbor_coordinates[ s ].GetRows();
		double * __restrict s0 = s_acc + 0 * kEnvsStrucMaxIB;
		double * __restrict s1 = s_acc + 1 * kEnvsStrucMaxIB;
		double * __restrict s2 = s_acc + 2 * kEnvsStrucMaxIB;
		double * __restrict s3 = s_acc + 3 * kEnvsStrucMaxIB;
		double * __restrict s4 = s_acc + 4 * kEnvsStrucMaxIB;
		double * __restrict s5 = s_acc + 5 * kEnvsStrucMaxIB;
	#else
		UNUSED( s_acc );
	#endif

	for (int kk = 0; kk < n_k; kk++) {

		const int ind        = pair_inds[ kk ];
		const int ind3       = 3 * ind;
		const int neigh_idx3 = 1 + 3 * neigh_id[ ind ];
		const double sfd0    = sfd[ ind3     ];
		const double sfd1    = sfd[ ind3 + 1 ];
		const double sfd2    = sfd[ ind3 + 2 ];

		const double * __restrict col0 = fd_sp + (size_t)(3 * kk    ) * ib;
		const double * __restrict col1 = fd_sp + (size_t)(3 * kk + 1) * ib;
		const double * __restrict col2 = fd_sp + (size_t)(3 * kk + 2) * ib;

		double * __restrict dst_n0 = kern_ptr + (size_t)(neigh_idx3    ) * ld_K + g_i0;
		double * __restrict dst_n1 = kern_ptr + (size_t)(neigh_idx3 + 1) * ld_K + g_i0;
		double * __restrict dst_n2 = kern_ptr + (size_t)(neigh_idx3 + 2) * ld_K + g_i0;

		#ifdef PK_XFLARE_STRESS
			const double rx = ncoords[ ind ];
			const double ry = ncoords[ ld_nc + ind ];
			const double rz = ncoords[ 2 * ld_nc + ind ];
		#endif

		for (int r = 0; r < ib; r++) {

			const double c1r = c1[ r ];
			const double c2r = c2[ r ];
			const double fv0 = c1r * col0[ r ] - c2r * sfd0;
			const double fv1 = c1r * col1[ r ] - c2r * sfd1;
			const double fv2 = c1r * col2[ r ] - c2r * sfd2;

			a_acc0[ r ] += fv0;
			a_acc1[ r ] += fv1;
			a_acc2[ r ] += fv2;
			dst_n0[ r ] -= fv0;
			dst_n1[ r ] -= fv1;
			dst_n2[ r ] -= fv2;

			#ifdef PK_XFLARE_STRESS
				s0[ r ] += fv0 * rx;
				s1[ r ] += fv0 * ry;
				s2[ r ] += fv0 * rz;
				s3[ r ] += fv1 * ry;
				s4[ r ] += fv1 * rz;
				s5[ r ] += fv2 * rz;
			#endif
		}
	}
}




static void envs_struc_b1(
		CPKInstance & inst,
		const CXF_ClusterDescriptor & envs,
		const B1PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		const KernelDotSlot & slot,
		const double sig_sq,
		const int power,
		double *kern_ptr,
		const size_t ld_K,
		UninitializedAlignedBuffer & dt_pack_buf,
		UninitializedAlignedBuffer & partial_kern_buf
) {

	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t0 = omp_get_wtime();
	#endif

	const int nos      = pred_cache.nos;
	const int n_radial = pred_cache.n_radial;
	const int n_types  = (int)pred_cache.by_species.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
	#else
		constexpr int max_threads = 1;
	#endif

	const int n_out = 1 + 3 * struc.m_n_atoms + 6;

	// Use 2 waves in Regime 2 to keep lock-free partial buffer compact
	EnvsStrucSchedule sched;
	sched.build( envs, struc, slot, max_threads, 2 );

	if (sched.tasks.empty())
		return;

	std::vector<int> atom_species, force_start;

	build_atom_species_and_force_start( struc, atom_species, force_start );


	// Group valid neighbors by (s, sp) in increasing atom order j so any [j_begin, j_end)
	// maps to a single contiguous range [p_begin, p_end) in DT_sp.
	struct PackDTask {
		int s;
		int sp;
		int p0;
		int pb;
	};


	std::vector<std::vector<std::vector<int>>> sp_j_off( n_types );
	std::vector<std::vector<std::vector<int>>> pair_ind( n_types );
	std::vector<size_t> dt_sp_off( (size_t)n_types * (size_t)nos, 0 );
	std::vector<PackDTask> packD_tasks;
	size_t total_DT = 0;

	for (int s = 0; s < n_types; s++) {

		const B1PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sp = slot.cached_n_sparse[ s ];
		const int n_st = slot.cached_n_struc[ s ];

		if ((n_sp == 0) || (n_st == 0) || (sc.n_d == 0))
			continue;

		if (sc.n_d != n_radial) {
			inst.pkiprintf_err( "\nenvs_struc_b1(): Error: B1 envs_struc expects n_d == sum(m_nbas_rad).\n\n" );
			PKABORT;
		}

		if ((struc.m_descriptor_force_dervs[ s ].GetRows() > 0) &&
			(struc.m_descriptor_force_dervs[ s ].GetCols() != sc.n_d)) {
			inst.pkiprintf_err( "\nenvs_struc_b1(): Error: B1 m_descriptor_force_dervs column count does not match sparse cache.\n\n" );
			PKABORT;
		}

		sp_j_off[ s ].assign( nos, std::vector<int>( n_st + 1, 0 ) );
		pair_ind[ s ].resize( nos );

		// Pass 1: count neighbors per (sp, j)
		const std::vector<int> & n_ids = struc.m_neighbor_indices[ s ];

		for (int j = 0; j < n_st; j++) {
			if (!slot.cached_valid_atom[ s ][ j ])
				continue;
			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
			for (int k = 0; k < n_neigh; k++) {
				const int sp = atom_species[ n_ids[ c_neigh + k ] ];
				sp_j_off[ s ][ sp ][ j + 1 ]++;
			}
		}

		// Prefix sum & allocate per-(s, sp) packed D slices
		for (int sp = 0; sp < nos; sp++) {
			std::vector<int> & off = sp_j_off[ s ][ sp ];
			for (int j = 0; j < n_st; j++)
				off[ j + 1 ] += off[ j ];
			const int n_pairs = off[ n_st ];
			const int N_sp    = pred_cache.nbas_rad[ sp ];
			pair_ind[ s ][ sp ].resize( (size_t)n_pairs );
			if ((n_pairs > 0) && (N_sp > 0)) {
				dt_sp_off[ (size_t)s * nos + sp ] = total_DT;
				total_DT += (size_t)n_pairs * 3 * (size_t)N_sp;
				for (int p0 = 0; p0 < n_pairs; p0 += 256)
					packD_tasks.push_back( { s, sp, p0, std::min( 256, n_pairs - p0 ) } );
			}
		}

		// Pass 2: fill contiguous ind = c_neigh + k per (s, sp)
		std::vector<int> cur( nos, 0 );
		for (int j = 0; j < n_st; j++) {
			if (!slot.cached_valid_atom[ s ][ j ])
				continue;
			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
			for (int k = 0; k < n_neigh; k++) {
				const int ind = c_neigh + k;
				const int sp  = atom_species[ n_ids[ ind ] ];
				pair_ind[ s ][ sp ][ cur[ sp ]++ ] = ind;
			}
		}
	}

	double *DT_sp_ptr   = (total_DT > 0) ? dt_pack_buf.ensure( total_DT ) : nullptr;
	double *partial_ptr = (sched.total_partial_doubles > 0)
		? partial_kern_buf.ensure( sched.total_partial_doubles )
		: nullptr;

	for (auto & tk : sched.tasks) {
		int64_t neigh_sum = 0;
		for (int j = tk.j_begin; j < tk.j_end; j++)
			neigh_sum += struc.m_neighbor_counts[ tk.s ][ j ];
		tk.weight = (int64_t)tk.ib * std::max<int64_t>( 1, neigh_sum );
	}

	std::sort( sched.tasks.begin(), sched.tasks.end(), []( const EnvsStrucTask & x, const EnvsStrucTask & y ) {
			return x.weight > y.weight;
		} );

	const int n_packD  = (int)packD_tasks.size();
	const int n_tasks  = (int)sched.tasks.size();
	const int n_strips = (int)sched.strips.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( { 1, n_packD, n_tasks } ) );
	#elif defined(CXF_PROFILE_ENVS_STRUC)
		constexpr int use_threads = 1;
	#endif

	const int stress_base = 1 + 3 * struc.m_n_atoms;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
	#else
		const double vol_inv = 0.0;
	#endif

	const double *dot_ptr = slot.dot_buf.m_ptr;

	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t1 = omp_get_wtime();
		double t2 = t1, t3_mid = t1;
		std::vector<double> prof_gemm( use_threads, 0.0 );
		std::vector<double> prof_scat( use_threads, 0.0 );
		std::vector<double> prof_fl(   use_threads, 0.0 );
	#endif

	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		#ifdef CXF_PROFILE_ENVS_STRUC
			const int tid = omp_get_thread_num();
			double my_gemm = 0.0, my_scat = 0.0, my_fl = 0.0;
		#endif

		thread_local std::vector<double> E_sp_buf;
		thread_local std::vector<double> fd_batch_buf;
		thread_local std::vector<double> task_c1, task_c2;
		thread_local std::vector<double> task_a0, task_a1, task_a2;
		thread_local std::vector<int> valid_j;
		alignas(64) double tile[ 24 ][ 32 ];


		// 1. Parallel 8x32 tiled species-sparse packD (reads & writes only active N_sp cols/neighbor)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_packD; t++) {

			const PackDTask & pt = packD_tasks[ t ];

			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
				const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & D = struc.m_descriptor_force_dervs[ pt.s ];
				const CPKCustomFloat_ForceDervs *Dp = D.GetRawPointer_CM_Const();
			#else
				const CPKLAMatrixD & D = struc.m_descriptor_force_dervs[ pt.s ];
				const double *Dp = D.GetRawPointer_CM_Const();
			#endif

			const size_t ld_D  = (size_t)D.GetRows();
			const int N_sp     = pred_cache.nbas_rad[ pt.sp ];
			const int col_base = pred_cache.rad_off[ pt.sp ];
			const int *inds    = pair_ind[ pt.s ][ pt.sp ].data() + pt.p0;
			double *dst_base   = DT_sp_ptr + dt_sp_off[ (size_t)pt.s * nos + pt.sp ];

			for (int n0 = 0; n0 < N_sp; n0 += 32) {
				const int nb = std::min( 32, N_sp - n0 );
				for (int pp = 0; pp < pt.pb; pp += 8) {
					const int pk = std::min( 8, pt.pb - pp );
					for (int nn = 0; nn < nb; nn++) {
						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
							const CPKCustomFloat_ForceDervs *src = Dp + (size_t)(col_base + n0 + nn) * ld_D;
							for (int u = 0; u < pk; u++) {
								const size_t r3 = (size_t)inds[ pp + u ] * 3;
								tile[ 3 * u + 0 ][ nn ] = (double)src[ r3 + 0 ];
								tile[ 3 * u + 1 ][ nn ] = (double)src[ r3 + 1 ];
								tile[ 3 * u + 2 ][ nn ] = (double)src[ r3 + 2 ];
							}
						#else
							const double *src = Dp + (size_t)(col_base + n0 + nn) * ld_D;
							for (int u = 0; u < pk; u++) {
								const size_t r3 = (size_t)inds[ pp + u ] * 3;
								tile[ 3 * u + 0 ][ nn ] = src[ r3 + 0 ];
								tile[ 3 * u + 1 ][ nn ] = src[ r3 + 1 ];
								tile[ 3 * u + 2 ][ nn ] = src[ r3 + 2 ];
							}
						#endif
					}
					for (int u = 0; u < pk; u++) {
						const size_t p_dst = (size_t)(pt.p0 + pp + u) * 3;
						std::memcpy( dst_base + (p_dst + 0) * N_sp + n0, tile[ 3 * u + 0 ],
									 (size_t)nb * sizeof(double) );
						std::memcpy( dst_base + (p_dst + 1) * N_sp + n0, tile[ 3 * u + 1 ],
									 (size_t)nb * sizeof(double) );
						std::memcpy( dst_base + (p_dst + 2) * N_sp + n0, tile[ 3 * u + 2 ],
									 (size_t)nb * sizeof(double) );
					}
				}
			}
		}


		#ifdef CXF_PROFILE_ENVS_STRUC
			PK_PRAGMA_OMP_PRIMARY
			{
				t2 = omp_get_wtime();
			}
		#endif


		// 2. 100% Lock-Free Species-Block K=N_sp DGEMM + Fused Unit-Stride Scatter
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_tasks; t++) {

			const EnvsStrucTask & tk = sched.tasks[ t ];
			const int s    = tk.s;
			const int i0   = tk.i0;
			const int ib   = tk.ib;
			const int g_i0 = sched.c_sparse[ s ] + i0;
			const B1PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
			const int n_sp = slot.cached_n_sparse[ s ];

			if (sc.n_d == 0)
				continue;

			double *dst_kern = kern_ptr;
			size_t dst_ld    = ld_K;
			int dst_i0       = g_i0;

			if (tk.partial_slot >= 0) {
				dst_kern = partial_ptr + sched.partial_off[ tk.partial_slot ];
				dst_ld   = (size_t)ib;
				dst_i0   = 0;
				std::memset( dst_kern, 0, (size_t)ib * (size_t)n_out * sizeof(double) );
			}

			const double *ini_ptr = sched.inv_ni[ s ].data() + i0;
			const double *dot_s   = dot_ptr + slot.cached_dot_off[ s ];

			const int n_span = tk.j_end - tk.j_begin;
			const size_t span_ib = (size_t)n_span * (size_t)ib;
			if (task_c1.size() < span_ib) {
				task_c1.resize( span_ib );
				task_c2.resize( span_ib );
				task_a0.resize( span_ib );
				task_a1.resize( span_ib );
				task_a2.resize( span_ib );
			}

			std::memset( task_a0.data(), 0, span_ib * sizeof(double) );
			std::memset( task_a1.data(), 0, span_ib * sizeof(double) );
			std::memset( task_a2.data(), 0, span_ib * sizeof(double) );

			alignas(64) double e_acc[ kEnvsStrucMaxIB ];
			alignas(64) double s_acc[ 6 * kEnvsStrucMaxIB ];
			std::memset( e_acc, 0, (size_t)ib * sizeof(double) );

			#ifdef PK_XFLARE_STRESS
				std::memset( s_acc, 0, sizeof(s_acc) );
			#endif

			valid_j.clear();

			for (int j = tk.j_begin; j < tk.j_end; j++) {
				if (!slot.cached_valid_atom[ s ][ j ])
					continue;
				valid_j.push_back( j );
				const int a = j - tk.j_begin;
				compute_atom_c1_c2_and_energy(
					ini_ptr, dot_s + (size_t)j * n_sp + i0,
					sched.inv_nj[ s ][ j ], sig_sq, power, ib,
					task_c1.data() + (size_t)a * ib,
					task_c2.data() + (size_t)a * ib,
					e_acc
				);
			}

			if (valid_j.empty())
				continue;

			for (int sp = 0; sp < nos; sp++) {

				const int N_sp = pred_cache.nbas_rad[ sp ];
				if (N_sp == 0)
					continue;

				const std::vector<int> & off = sp_j_off[ s ][ sp ];
				const int p_begin = off[ tk.j_begin ];
				const int p_end   = off[ tk.j_end ];

				if (p_begin == p_end)
					continue;

				const size_t e_sp_need = (size_t)ib * (size_t)N_sp;
				if (E_sp_buf.size() < e_sp_need)
					E_sp_buf.resize( e_sp_need );

				// Pack tiny L1D-resident E_sp (ib x N_sp) once per (task, sp)
				const int col_base = pred_cache.rad_off[ sp ];

				for (int r = 0; r < ib; r++) {
					const double *src = sc.E_T.col( i0 + r ).data() + col_base;
					for (int n_loc = 0; n_loc < N_sp; n_loc++)
						E_sp_buf[ (size_t)n_loc * ib + r ] = src[ n_loc ];
				}

				Eigen::Map<const Eigen::MatrixXd> E_sp_map( E_sp_buf.data(), ib, N_sp );

				const double *DT_sp = DT_sp_ptr + dt_sp_off[ (size_t)s * nos + sp ];
				const int *p_inds   = pair_ind[ s ][ sp ].data();

				int j = tk.j_begin;

				while (j < tk.j_end) {

					const int p0 = off[ j ];

					if (p0 == off[ j + 1 ]) {
						j++;
						continue;
					}

					int jb1 = j + 1;

					while ((jb1 < tk.j_end) && ((off[ jb1 ] - p0) < 256))
						jb1++;

					const int p1        = off[ jb1 ];
					const int batch_p   = p1 - p0;
					const int n_cols_fd = batch_p * 3;
					const size_t need   = (size_t)ib * (size_t)n_cols_fd;

					if (fd_batch_buf.size() < need)
						fd_batch_buf.resize( need );

					#ifdef CXF_PROFILE_ENVS_STRUC
						const double pg0 = omp_get_wtime();
					#endif

					Eigen::Map<const Eigen::MatrixXd> DT_sub(
						DT_sp + (size_t)p0 * 3 * N_sp, N_sp, n_cols_fd
					);

					Eigen::Map<Eigen::MatrixXd> fd_batch( fd_batch_buf.data(), ib, n_cols_fd );

					fd_batch.noalias() = E_sp_map * DT_sub;

					#ifdef CXF_PROFILE_ENVS_STRUC
						const double pg1 = omp_get_wtime();
						my_gemm += (pg1 - pg0);
						my_fl   += 2.0 * (double)ib * N_sp * n_cols_fd;
					#endif

					for (int ja = j; ja < jb1; ja++) {
						const int pa0 = off[ ja ];
						const int n_k = off[ ja + 1 ] - pa0;
						if (n_k == 0)
							continue;
						const int a = ja - tk.j_begin;
						scatter_b1_sp_fd_strip(
							fd_batch_buf.data() + (size_t)(pa0 - p0) * 3 * ib,
							task_c1.data() + (size_t)a * ib,
							task_c2.data() + (size_t)a * ib,
							struc, s, p_inds + pa0, n_k, dst_i0, ib,
							dst_kern, dst_ld,
							task_a0.data() + (size_t)a * ib,
							task_a1.data() + (size_t)a * ib,
							task_a2.data() + (size_t)a * ib,
							s_acc
						);
					}

					#ifdef CXF_PROFILE_ENVS_STRUC
						my_scat += (omp_get_wtime() - pg1);
					#endif

					j = jb1;
				}
			}

			#ifdef CXF_PROFILE_ENVS_STRUC
				const double psc_end = omp_get_wtime();
			#endif

			for (int ja : valid_j) {
				if (struc.m_neighbor_counts[ s ][ ja ] == 0)
					continue;
				const int a         = ja - tk.j_begin;
				const int atom_idx3 = 1 + 3 * struc.m_atom_indices[ s ][ ja ];
				const double * __restrict a0 = task_a0.data() + (size_t)a * ib;
				const double * __restrict a1 = task_a1.data() + (size_t)a * ib;
				const double * __restrict a2 = task_a2.data() + (size_t)a * ib;
				double * __restrict dst_a0 = dst_kern + (size_t)(atom_idx3    ) * dst_ld + dst_i0;
				double * __restrict dst_a1 = dst_kern + (size_t)(atom_idx3 + 1) * dst_ld + dst_i0;
				double * __restrict dst_a2 = dst_kern + (size_t)(atom_idx3 + 2) * dst_ld + dst_i0;
				for (int r = 0; r < ib; r++) {
					dst_a0[ r ] += a0[ r ];
					dst_a1[ r ] += a1[ r ];
					dst_a2[ r ] += a2[ r ];
				}
			}

			commit_energy_and_stress_strip(
				e_acc, s_acc, dst_i0, ib, stress_base, vol_inv, dst_kern, dst_ld, nullptr
			);

			#ifdef CXF_PROFILE_ENVS_STRUC
				my_scat += (omp_get_wtime() - psc_end);
			#endif

		} // implicit barrier


		#ifdef CXF_PROFILE_ENVS_STRUC
			PK_PRAGMA_OMP_PRIMARY
			{
				t3_mid = omp_get_wtime();
			}
		#endif


		// 3. 100% Lock-Free parallel column-wise reduction (Regime 2 only)
		if (sched.n_partial_slots > 0) {
			PK_PRAGMA_OMP( "omp for schedule(static)" )
			for (int c = 0; c < n_out; c++) {
				double * __restrict col_dst_base = kern_ptr + (size_t)c * ld_K;
				for (int sid = 0; sid < n_strips; sid++) {
					const std::vector<int> & pslots = sched.strip_partial_slots[ sid ];
					if (pslots.empty())
						continue;
					const EnvsStrucStrip & st = sched.strips[ sid ];
					const int ib = st.ib;
					double * __restrict dst = col_dst_base + sched.c_sparse[ st.s ] + st.i0;
					for (int ps : pslots) {
						const double * __restrict src = partial_ptr + sched.partial_off[ ps ] + (size_t)c * ib;
						for (int r = 0; r < ib; r++)
							dst[ r ] += src[ r ];
					}
				}
			}
		}

		#ifdef CXF_PROFILE_ENVS_STRUC
			prof_gemm[ tid ] = my_gemm;
			prof_scat[ tid ] = my_scat;
			prof_fl[ tid ]   = my_fl;
		#endif
	}


	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t3 = omp_get_wtime();
		double s_gm = 0.0, s_sc = 0.0, fl_tot = 0.0;
		double min_tot = 1e30, max_tot = 0.0;
		for (int tid = 0; tid < use_threads; tid++) {
			s_gm   += prof_gemm[ tid ];
			s_sc   += prof_scat[ tid ];
			fl_tot += prof_fl[ tid ];
			const double tot = prof_gemm[ tid ] + prof_scat[ tid ];
			if (tot < min_tot)
				min_tot = tot;
			if (tot > max_tot)
				max_tot = tot;
		}
		const double avg_gm = s_gm / use_threads;
		const double gm_tf  = (avg_gm > 0.0) ? (fl_tot / avg_gm * 1e-12) : 0.0;
		std::printf( "  B1EnvsStruc: setup=%.2f  packD=%.2f  dgemm+scat=%.2f  red=%.2f ms (strips=%d, tasks=%d, jsplit=%d)\n",
			(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3_mid - t2) * 1e3, (t3 - t3_mid) * 1e3, n_strips, n_tasks, sched.uses_j_split ? 1 : 0 );
		std::printf( "    B1 split (thr=%d): avg[ gemm=%.2f (%.2f TF/s)  scat=%.2f ]  thr[ min=%.2f  max=%.2f ] ms\n",
			use_threads, avg_gm * 1e3, gm_tf, (s_sc / use_threads) * 1e3, min_tot * 1e3, max_tot * 1e3 );
	#endif
}





// =============================================================================
// Shared Per-Species Neighbor Index & Per-Species Scatter (used by B2 and B3)
// =============================================================================


struct AtomSpNeighIndex {

	void build( const CXF_DescriptorValues & struc, const std::vector<int> & atom_species,
			const int nos_ ) {

		nos     = nos_;
		n_types = (int)struc.m_n_clusters_by_type.size();
		c_struc.assign( n_types, 0 );
		species_k_base.assign( n_types, 0 );

		total_struc = 0;

		for (int s = 0; s < n_types; s++) {
			c_struc[ s ]   = total_struc;
			total_struc += struc.m_n_clusters_by_type[ s ];
		}

		const size_t n_slots = (size_t)total_struc * (size_t)nos;
		off.assign( n_slots + 1, 0 );

		// Pass 1: count neighbors per (s, j, sp)
		for (int s = 0; s < n_types; s++) {
			const int n_st = struc.m_n_clusters_by_type[ s ];
			for (int j = 0; j < n_st; j++) {
				const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
				const size_t base = (size_t)(c_struc[ s ] + j) * (size_t)nos;
				const std::vector<int> & n_ids = struc.m_neighbor_indices[ s ];
				for (int k = 0; k < n_neigh; k++) {
					const int sp = atom_species[ n_ids[ c_neigh + k ] ];
					off[ base + (size_t)sp + 1 ]++;
				}
			}
		}

		// Prefix sum
		for (size_t i = 0; i < n_slots; i++)
			off[ i + 1 ] += off[ i ];

		for (int s = 0; s < n_types; s++)
			species_k_base[ s ] = off[ (size_t)c_struc[ s ] * (size_t)nos ];

		const int total_k = off[ n_slots ];

		k_list.resize( (size_t)total_k );

		// Pass 2: scatter local neighbor indices k into CSR buckets
		std::vector<int> cursor = off;
		for (int s = 0; s < n_types; s++) {
			const int n_st = struc.m_n_clusters_by_type[ s ];
			for (int j = 0; j < n_st; j++) {
				const int n_neigh  = struc.m_neighbor_counts[ s ][ j ];
				const int c_neigh  = struc.m_cumulative_neighbor_counts[ s ][ j ];
				const size_t base  = (size_t)(c_struc[ s ] + j) * (size_t)nos;
				const std::vector<int> & n_ids = struc.m_neighbor_indices[ s ];
				for (int k = 0; k < n_neigh; k++) {
					const int sp = atom_species[ n_ids[ c_neigh + k ] ];
					k_list[ cursor[ base + (size_t)sp ]++ ] = k;
				}
			}
		}
	}


	inline int offset( int s, int j, int sp ) const {
		return off[ (size_t)(c_struc[ s ] + j) * (size_t)nos + (size_t)sp ];
	}


	inline int count( int s, int j, int sp ) const {
		const size_t idx = (size_t)(c_struc[ s ] + j) * (size_t)nos + (size_t)sp;
		return off[ idx + 1 ] - off[ idx ];
	}


	inline const int* data( int s, int j, int sp ) const {
		return k_list.data() + offset( s, j, sp );
	}


	/****************************************************************************/


	int nos         = 0;
	int n_types     = 0;
	int total_struc = 0;

	std::vector<int> c_struc;        // [n_types ] starting atom slot per central species
	std::vector<int> species_k_base; // [n_types ] starting offset in k_list per central species
	std::vector<int> off;            // [total_struc * nos + 1 ] CSR offsets into k_list
	std::vector<int> k_list;         // local neighbor index k in [0, n_neigh)
};




// Transforms fd_sp (ib x 3*n_k, col-major) -> fv_sp (or computes -c2*sfd if !has_fd),
// accumulates central-atom forces (a_acc0..2) and optional stress (s_acc) lock-free,
// and commits unit-stride neighbor force columns (-fv_sp) into kern_ptr.
static inline void scatter_atom_sp_fd_strip(
		double * __restrict fd_sp,
		const bool has_fd,
		const double * __restrict c1,
		const double * __restrict c2,
		const CXF_DescriptorValues & struc,
		const int s,
		const int j,
		const int * __restrict neigh_k,
		const int n_k,
		const int g_i0,
		const int ib,
		double * __restrict kern_ptr,
		const size_t ld_K,
		double * __restrict a_acc0,
		double * __restrict a_acc1,
		double * __restrict a_acc2,
		double * __restrict s_acc,
		PaddedSpinLock *strip_lock
) {

	if (n_k == 0)
		return;

	const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
	const double *sfd = struc.m_descriptor_force_dots[ s ].GetRawPointer_Const();
	const std::vector<int> & neigh_id = struc.m_neighbor_indices[ s ];

	#ifdef PK_XFLARE_STRESS
		const double *ncoords  = struc.m_neighbor_coordinates[ s ].GetRawPointer_CM_Const();
		const size_t ld_nc     = (size_t)struc.m_neighbor_coordinates[ s ].GetRows();
		double * __restrict s0 = s_acc + 0 * kEnvsStrucMaxIB;
		double * __restrict s1 = s_acc + 1 * kEnvsStrucMaxIB;
		double * __restrict s2 = s_acc + 2 * kEnvsStrucMaxIB;
		double * __restrict s3 = s_acc + 3 * kEnvsStrucMaxIB;
		double * __restrict s4 = s_acc + 4 * kEnvsStrucMaxIB;
		double * __restrict s5 = s_acc + 5 * kEnvsStrucMaxIB;
	#else
		UNUSED( s_acc );
	#endif


	// 1. Lock-free transform -> fv_sp + central-atom & stress accumulation
	for (int kk = 0; kk < n_k; kk++) {

		const int k    = neigh_k[ kk ];
		const int ind  = c_neigh + k;
		const int ind3 = 3 * ind;
		const double sfd0 = sfd[ ind3 + 0 ];
		const double sfd1 = sfd[ ind3 + 1 ];
		const double sfd2 = sfd[ ind3 + 2 ];

		double * __restrict col0 = fd_sp + (size_t)(3 * kk    ) * ib;
		double * __restrict col1 = fd_sp + (size_t)(3 * kk + 1) * ib;
		double * __restrict col2 = fd_sp + (size_t)(3 * kk + 2) * ib;

		#ifdef PK_XFLARE_STRESS
			const double rx = ncoords[ ind ];
			const double ry = ncoords[ ld_nc + ind ];
			const double rz = ncoords[ 2 * ld_nc + ind ];
		#endif

		if (has_fd) {

			for (int r = 0; r < ib; r++) {

				const double c1r = c1[ r ];
				const double c2r = c2[ r ];
				const double fv0 = c1r * col0[ r ] - c2r * sfd0;
				const double fv1 = c1r * col1[ r ] - c2r * sfd1;
				const double fv2 = c1r * col2[ r ] - c2r * sfd2;

				col0[ r ]    = fv0;
				col1[ r ]    = fv1;
				col2[ r ]    = fv2;
				a_acc0[ r ] += fv0;
				a_acc1[ r ] += fv1;
				a_acc2[ r ] += fv2;

				#ifdef PK_XFLARE_STRESS
					s0[ r ] += fv0 * rx;
					s1[ r ] += fv0 * ry;
					s2[ r ] += fv0 * rz;
					s3[ r ] += fv1 * ry;
					s4[ r ] += fv1 * rz;
					s5[ r ] += fv2 * rz;
				#endif
			}

		} else {

			for (int r = 0; r < ib; r++) {

				const double c2r = c2[ r ];
				const double fv0 = -c2r * sfd0;
				const double fv1 = -c2r * sfd1;
				const double fv2 = -c2r * sfd2;

				col0[ r ]    = fv0;
				col1[ r ]    = fv1;
				col2[ r ]    = fv2;
				a_acc0[ r ] += fv0;
				a_acc1[ r ] += fv1;
				a_acc2[ r ] += fv2;

				#ifdef PK_XFLARE_STRESS
					s0[ r ] += fv0 * rx;
					s1[ r ] += fv0 * ry;
					s2[ r ] += fv0 * rz;
					s3[ r ] += fv1 * ry;
					s4[ r ] += fv1 * rz;
					s5[ r ] += fv2 * rz;
				#endif
			}
		}
	}


	// 2. Unit-stride column-major commit of neighbor forces into kern_ptr
	if (strip_lock)
		strip_lock->lock();

	for (int kk = 0; kk < n_k; kk++) {

		const int k          = neigh_k[ kk ];
		const int neigh_idx3 = 1 + 3 * neigh_id[ c_neigh + k ];
		const double * __restrict col0 = fd_sp + (size_t)(3 * kk    ) * ib;
		const double * __restrict col1 = fd_sp + (size_t)(3 * kk + 1) * ib;
		const double * __restrict col2 = fd_sp + (size_t)(3 * kk + 2) * ib;

		double * __restrict dst_n0 = kern_ptr + (size_t)(neigh_idx3    ) * ld_K + g_i0;
		double * __restrict dst_n1 = kern_ptr + (size_t)(neigh_idx3 + 1) * ld_K + g_i0;
		double * __restrict dst_n2 = kern_ptr + (size_t)(neigh_idx3 + 2) * ld_K + g_i0;

		for (int r = 0; r < ib; r++) {
			dst_n0[ r ] -= col0[ r ];
			dst_n1[ r ] -= col1[ r ];
			dst_n2[ r ] -= col2[ r ];
		}
	}

	if (strip_lock)
		strip_lock->unlock();
}




static inline void commit_batch_central_forces(
		const int *batch_j,
		const int n_batch,
		const CXF_DescriptorValues & struc,
		const int s,
		const int g_i0,
		const int ib,
		const double * __restrict batch_a0,
		const double * __restrict batch_a1,
		const double * __restrict batch_a2,
		double * __restrict kern_ptr,
		const size_t ld_K,
		PaddedSpinLock *strip_lock
) {

	if (strip_lock)
		strip_lock->lock();

	for (int a = 0; a < n_batch; a++) {

		const int j = batch_j[ a ];

		if (struc.m_neighbor_counts[ s ][ j ] == 0)
			continue;

		const int atom_idx3 = 1 + 3 * struc.m_atom_indices[ s ][ j ];
		const double * __restrict a0 = batch_a0 + (size_t)a * ib;
		const double * __restrict a1 = batch_a1 + (size_t)a * ib;
		const double * __restrict a2 = batch_a2 + (size_t)a * ib;

		double * __restrict dst_a0 = kern_ptr + (size_t)(atom_idx3    ) * ld_K + g_i0;
		double * __restrict dst_a1 = kern_ptr + (size_t)(atom_idx3 + 1) * ld_K + g_i0;
		double * __restrict dst_a2 = kern_ptr + (size_t)(atom_idx3 + 2) * ld_K + g_i0;

		for (int r = 0; r < ib; r++) {
			dst_a0[ r ] += a0[ r ];
			dst_a1[ r ] += a1[ r ];
			dst_a2[ r ] += a2[ r ];
		}
	}

	if (strip_lock)
		strip_lock->unlock();
}




// =============================================================================
// SECTION D2: envs_struc_b2 (3-body real descriptor, bond-space factorization)
// =============================================================================



// Packs SBFD for one atom's neighbors of species `sp` into (nbv_sp x 3*n_k),
// column-major, with row index = h * N_sp + n_loc to match G_atom without transposition.
static inline void pack_b2_sbfd_atom_sp(
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
			const CPKCustomFloat_ForceDervs * __restrict sbfd,
		#else
			const double * __restrict sbfd,
		#endif
		const size_t sbfd_y,
		const size_t fstart_a,
		const int sp_col_base,
		const int N_sp,
		const int n_harmonics,
		const int * __restrict neigh_k,
		const int n_k,
		double * __restrict dst
) {

	const int nbv_sp = N_sp * n_harmonics;

	for (int n_loc = 0; n_loc < N_sp; n_loc++) {

		const int col_n = sp_col_base + n_loc * n_harmonics;

		for (int h = 0; h < n_harmonics; h++) {

			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
				const CPKCustomFloat_ForceDervs * __restrict src_col =
					sbfd + (size_t)(col_n + h) * sbfd_y + fstart_a;
			#else
				const double * __restrict src_col =
					sbfd + (size_t)(col_n + h) * sbfd_y + fstart_a;
			#endif

			const int row_hn = h * N_sp + n_loc;

			for (int kk = 0; kk < n_k; kk++) {
				const size_t k3 = (size_t)neigh_k[ kk ] * 3;
				const size_t c0 = (size_t)(3 * kk) * nbv_sp + row_hn;
				#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
					dst[ c0 + 0 * nbv_sp ] = (double)src_col[ k3 + 0 ];
					dst[ c0 + 1 * nbv_sp ] = (double)src_col[ k3 + 1 ];
					dst[ c0 + 2 * nbv_sp ] = (double)src_col[ k3 + 2 ];
				#else
					dst[ c0 + 0 * nbv_sp ] = src_col[ k3 + 0 ];
					dst[ c0 + 1 * nbv_sp ] = src_col[ k3 + 1 ];
					dst[ c0 + 2 * nbv_sp ] = src_col[ k3 + 2 ];
				#endif
			}
		}
	}
}





static void envs_struc_b2(
		CPKInstance & inst,
		const CXF_ClusterDescriptor & envs,
		const B2PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		const KernelDotSlot & slot,
		const double sig_sq,
		const int power,
		double *kern_ptr,
		const size_t ld_K,
		UninitializedAlignedBuffer & sbfd_pack_buf,
		UninitializedAlignedBuffer & partial_kern_buf
) {

	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t0 = omp_get_wtime();
	#endif

	const int nos         = pred_cache.nos;
	const int n_l         = pred_cache.n_l;
	const int n_radial    = pred_cache.n_radial;
	const int n_harmonics = n_l * n_l;
	const int n_types     = (int)pred_cache.by_species.size();
	const int n_out       = 1 + 3 * struc.m_n_atoms + 6;

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
	#else
		constexpr int max_threads = 1;
	#endif

	const bool use_bitmask = (nos <= 64);

	const double *sbv = struc.m_single_bond_vals.GetRawPointer_CM_Const();

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
		const CPKCustomFloat_ForceDervs *sbfd = struc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const double *sbfd = struc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif

	const size_t sbv_y  = (size_t)struc.m_single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)struc.m_single_bond_force_dervs.GetRows();

	if (struc.m_single_bond_force_dervs.GetCols() < n_radial * n_harmonics) {
		inst.pkiprintf_err( "\nenvs_struc_b2(): Error: B2 m_single_bond_force_dervs column count smaller than n_radial * n_harmonics.\n\n" );
		PKABORT;
	}

	EnvsStrucSchedule sched;
	sched.build( envs, struc, slot, max_threads, 3 );

	if (sched.tasks.empty())
		return;

	std::vector<int> atom_species, force_start;

	build_atom_species_and_force_start( struc, atom_species, force_start );

	AtomSpNeighIndex sp_idx;

	sp_idx.build( struc, atom_species, nos );


	// Pre-pack SBFD_T once in parallel when reused across >= 2 strips/species (<= 512 MB)
	struct PackSbfdAtom {
		int s;
		int j;
	};


	std::vector<uint8_t> use_packed_sbfd( n_types, 0 );
	std::vector<size_t> sbfd_slot_off( (size_t)sp_idx.total_struc * (size_t)nos, 0 );
	std::vector<PackSbfdAtom> pack_sbfd_atoms;
	size_t total_sbfd_pack = 0;
	constexpr size_t kMaxPrepackDoubles = 64ULL * 1024ULL * 1024ULL; // 512 MB

	for (int s = 0; s < n_types; s++) {

		const B2PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];

		if ((slot.cached_n_sparse[ s ] == 0) || (slot.cached_n_struc[ s ] == 0) || sc.blocks.empty())
			continue;

		if (sched.strips_per_species[ s ] < 2)
			continue;

		const int n_st = slot.cached_n_struc[ s ];
		size_t need_s  = 0;

		for (int j = 0; j < n_st; j++) {
			if (!slot.cached_valid_atom[ s ][ j ] || (struc.m_neighbor_counts[ s ][ j ] == 0))
				continue;
			for (int sp = 0; sp < nos; sp++) {
				const int n_k  = sp_idx.count( s, j, sp );
				const int N_sp = pred_cache.nbas_rad[ sp ];
				if ((n_k > 0) && (N_sp > 0))
					need_s += (size_t)n_k * 3 * (size_t)N_sp * (size_t)n_harmonics;
			}
		}

		if ((need_s == 0) || (total_sbfd_pack + need_s > kMaxPrepackDoubles))
			continue;

		use_packed_sbfd[ s ] = 1;

		for (int j = 0; j < n_st; j++) {
			if (!slot.cached_valid_atom[ s ][ j ] || (struc.m_neighbor_counts[ s ][ j ] == 0))
				continue;
			bool has_any = false;
			const size_t base = (size_t)(sp_idx.c_struc[ s ] + j) * (size_t)nos;
			for (int sp = 0; sp < nos; sp++) {
				const int n_k  = sp_idx.count( s, j, sp );
				const int N_sp = pred_cache.nbas_rad[ sp ];
				if ((n_k > 0) && (N_sp > 0)) {
					sbfd_slot_off[ base + (size_t)sp ] = total_sbfd_pack;
					total_sbfd_pack += (size_t)n_k * 3 * (size_t)N_sp * (size_t)n_harmonics;
					has_any = true;
				}
			}
			if (has_any)
				pack_sbfd_atoms.push_back( { s, j } );
		}
	}

	double *sbfd_packed = (total_sbfd_pack > 0) ? sbfd_pack_buf.ensure( total_sbfd_pack ) : nullptr;
	double *partial_ptr = (sched.total_partial_doubles > 0)
		? partial_kern_buf.ensure( sched.total_partial_doubles )
		: nullptr;

	for (auto & tk : sched.tasks) {
		int64_t neigh_sum = 0;
		for (int j = tk.j_begin; j < tk.j_end; j++)
			neigh_sum += struc.m_neighbor_counts[ tk.s ][ j ];
		tk.weight = (int64_t)tk.ib * std::max<int64_t>( 1, neigh_sum );
	}

	std::sort( sched.tasks.begin(), sched.tasks.end(), []( const EnvsStrucTask & x, const EnvsStrucTask & y ) {
			return x.weight > y.weight;
		} );

	const int n_pack_atoms = (int)pack_sbfd_atoms.size();
	const int n_tasks      = (int)sched.tasks.size();
	const int n_strips     = (int)sched.strips.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( { 1, n_pack_atoms, n_tasks } ) );
	#elif defined(CXF_PROFILE_ENVS_STRUC)
		constexpr int use_threads = 1;
	#endif

	const int stress_base = 1 + 3 * struc.m_n_atoms;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
	#else
		const double vol_inv = 0.0;
	#endif

	const double *dot_ptr = slot.dot_buf.m_ptr;

	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t1 = omp_get_wtime();
		double t2 = t1, t3_mid = t1;
		std::vector<double> prof_unp(      use_threads, 0.0 );
		std::vector<double> prof_s1(       use_threads, 0.0 );
		std::vector<double> prof_s2(       use_threads, 0.0 );
		std::vector<double> prof_scat(     use_threads, 0.0 );
		std::vector<double> prof_s1_flops( use_threads, 0.0 );
		std::vector<double> prof_s2_flops( use_threads, 0.0 );
		std::vector<int64_t> prof_nk_tot(  use_threads, 0 );
		std::vector<int64_t> prof_nk_le2(  use_threads, 0 );
	#endif

	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		#ifdef CXF_PROFILE_ENVS_STRUC
			const int tid = omp_get_thread_num();
			double my_unp = 0.0, my_s1 = 0.0, my_s2 = 0.0, my_scat = 0.0;
			double my_s1_fl = 0.0, my_s2_fl = 0.0;
			int64_t my_nk_tot = 0, my_nk_le2 = 0;
		#endif

		thread_local std::vector<double> E_all_l;
		thread_local std::vector<double> sbv_l_buf;
		thread_local std::vector<double> G_atom_buf;
		thread_local std::vector<double> sbfd_local_buf;
		thread_local std::vector<double> fd_sp_buf;
		thread_local std::vector<std::vector<double>> G_sp_l;
		thread_local std::vector<int> valid_j;
		thread_local std::vector<int> sp_a;
		thread_local std::vector<int> active_so, active_b, active_mode, active_r0, active_mr, act_col_off;
		thread_local std::vector<double> task_c1, task_c2;
		thread_local std::vector<double> task_a0, task_a1, task_a2;

		if ((int)G_sp_l.size() < n_l)
			G_sp_l.resize( n_l );


		// 1. Optional parallel SBFD pre-packing
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 4)" )
		for (int t = 0; t < n_pack_atoms; t++) {

			const int s        = pack_sbfd_atoms[ t ].s;
			const int j        = pack_sbfd_atoms[ t ].j;
			const int atom     = struc.m_atom_indices[ s ][ j ];
			const size_t fbase = (size_t)force_start[ atom ];
			const size_t base  = (size_t)(sp_idx.c_struc[ s ] + j) * (size_t)nos;

			for (int sp = 0; sp < nos; sp++) {
				const int n_k  = sp_idx.count( s, j, sp );
				const int N_sp = pred_cache.nbas_rad[ sp ];
				if ((n_k == 0) || (N_sp == 0))
					continue;
				double *dst_sp = sbfd_packed + sbfd_slot_off[ base + (size_t)sp ];
				pack_b2_sbfd_atom_sp(
					sbfd, sbfd_y, fbase, pred_cache.bond_off[ sp ], N_sp, n_harmonics,
					sp_idx.data( s, j, sp ), n_k, dst_sp
				);
			}
		}


		#ifdef CXF_PROFILE_ENVS_STRUC
			PK_PRAGMA_OMP_PRIMARY
			{
				t2 = omp_get_wtime();
			}
		#endif


		// 2. 100% Lock-Free Bond-Space DGEMMs + Scatter
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_tasks; t++) {

			const EnvsStrucTask & tk = sched.tasks[ t ];
			const int s    = tk.s;
			const int i0   = tk.i0;
			const int ib   = tk.ib;
			const int g_i0 = sched.c_sparse[ s ] + i0;
			const B2PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
			const int n_sp = slot.cached_n_sparse[ s ];

			if (sc.blocks.empty())
				continue;

			const double *ini_ptr  = sched.inv_ni[ s ].data() + i0;
			const double *dot_s    = dot_ptr + slot.cached_dot_off[ s ];
			const bool packed_sbfd = (use_packed_sbfd[ s ] != 0);
			const bool use_pre_E   = sc.has_pre_E;

			// jc == 0 writes directly into kern_ptr; jc > 0 writes into its dedicated partial slot
			double *dst_kern = kern_ptr;
			size_t dst_ld    = ld_K;
			int dst_i0       = g_i0;

			if (tk.partial_slot >= 0) {
				dst_kern = partial_ptr + sched.partial_off[ tk.partial_slot ];
				dst_ld   = (size_t)ib;
				dst_i0   = 0;
				std::memset( dst_kern, 0, (size_t)ib * (size_t)n_out * sizeof(double) );
			}

			valid_j.clear();

			for (int j = tk.j_begin; j < tk.j_end; j++)
				if (slot.cached_valid_atom[ s ][ j ])
					valid_j.push_back( j );

			const int n_valid = (int)valid_j.size();

			if (n_valid == 0)
				continue;

			const size_t valid_ib = (size_t)n_valid * (size_t)ib;
			if (task_c1.size() < valid_ib) {
				task_c1.resize( valid_ib );
				task_c2.resize( valid_ib );
				task_a0.resize( valid_ib );
				task_a1.resize( valid_ib );
				task_a2.resize( valid_ib );
			}

			std::memset( task_a0.data(), 0, valid_ib * sizeof(double) );
			std::memset( task_a1.data(), 0, valid_ib * sizeof(double) );
			std::memset( task_a2.data(), 0, valid_ib * sizeof(double) );

			alignas(64) double e_acc[ kEnvsStrucMaxIB ];
			alignas(64) double s_acc[ 6 * kEnvsStrucMaxIB ];
			std::memset( e_acc, 0, (size_t)ib * sizeof(double) );

			#ifdef PK_XFLARE_STRESS
				std::memset( s_acc, 0, sizeof(s_acc) );
			#endif

			for (int a = 0; a < n_valid; a++) {
				const int ja = valid_j[ a ];
				compute_atom_c1_c2_and_energy(
					ini_ptr, dot_s + (size_t)ja * n_sp + i0,
					sched.inv_nj[ s ][ ja ], sig_sq, power, ib,
					task_c1.data() + (size_t)a * ib,
					task_c2.data() + (size_t)a * ib,
					e_acc
				);
			}

			for (int sp = 0; sp < nos; sp++) {

				sp_a.clear();
				uint64_t sp_sbv_or = 0;
				for (int a = 0; a < n_valid; a++) {
					const int ja = valid_j[ a ];
					if (sp_idx.count( s, ja, sp ) > 0) {
						sp_a.push_back( a );
						if (use_bitmask)
							sp_sbv_or |= slot.cached_sbv_mask[ s ][ ja ];
					}
				}

				const int n_sp_atoms = (int)sp_a.size();

				if (n_sp_atoms == 0)
					continue;

				const int N_sp      = pred_cache.nbas_rad[ sp ];
				const int nbv_sp    = N_sp * n_harmonics;
				const size_t ibN_sp = (size_t)ib * (size_t)N_sp;

				active_so.clear();
				active_b.clear();
				active_mode.clear();
				active_r0.clear();
				active_mr.clear();
				act_col_off.clear();

				int K_act = 0;

				if (N_sp > 0) {
					for (int s_other = 0; s_other < nos; s_other++) {

						const int N_so = pred_cache.nbas_rad[ s_other ];
						if (N_so == 0)
							continue;

						if (use_bitmask && !(sp_sbv_or & (uint64_t{1} << s_other)))
							continue;

						int b = 0, mode = 0;
						if (s_other == sp)     { b = b2_pair_block_id( sp, sp, nos );      mode = 0; }
						else if (sp < s_other) { b = b2_pair_block_id( sp, s_other, nos ); mode = 1; }
						else                   { b = b2_pair_block_id( s_other, sp, nos ); mode = 2; }

						const B2PredCache::PairBlock & pb = sc.blocks[ b ];
						const int mb = (int)pb.e_rows.size();

						if (mb == 0)
							continue;

						int r0 = i0, mr = ib;
						if (mb < n_sp) {
							const auto it0 = std::lower_bound( pb.e_rows.begin(), pb.e_rows.end(), i0 );
							const auto it1 = std::lower_bound( it0, pb.e_rows.end(), i0 + ib );
							r0 = (int)(it0 - pb.e_rows.begin());
							mr = (int)(it1 - it0);
							if (mr == 0)
								continue;
						}

						active_so.push_back( s_other );
						active_b.push_back( b );
						active_mode.push_back( mode );
						active_r0.push_back( r0 );
						active_mr.push_back( mr );
						act_col_off.push_back( K_act );
						K_act += N_so;
					}
				}

				const int n_act         = (int)active_so.size();
				const bool has_G        = (n_act > 0);
				const size_t E_l_stride = ibN_sp * (size_t)K_act;
				const bool zero_copy_E  = (use_pre_E && has_G && (K_act == n_radial));

				if (has_G) {
					const size_t g_atom_need = (size_t)ib * (size_t)nbv_sp;
					if (G_atom_buf.size() < g_atom_need)
						G_atom_buf.resize( g_atom_need );
				}

				if (has_G && !zero_copy_E) {

					#ifdef CXF_PROFILE_ENVS_STRUC
						const double pu0 = omp_get_wtime();
					#endif

					const size_t E_all_need = (size_t)n_l * E_l_stride;

					if (E_all_l.size() < E_all_need)
						E_all_l.resize( E_all_need );

					if (use_pre_E) {

						// Fast contiguous column gather from pre-unpacked E_pre (Regime 2 when K_act < n_radial)
						const size_t row_off    = (size_t)i0 * N_sp;
						const size_t ibN_bytes  = ibN_sp * sizeof(double);
						for (int l = 0; l < n_l; l++) {
							const Eigen::MatrixXd & M_pre = sc.E_pre[ (size_t)sp * n_l + l ];
							double *dst_l = E_all_l.data() + (size_t)l * E_l_stride;
							for (int ai = 0; ai < n_act; ai++) {
								const int s_other = active_so[ ai ];
								const int N_so    = pred_cache.nbas_rad[ s_other ];
								const int c0_pre  = pred_cache.rad_off[ s_other ];
								const int c0_dst  = act_col_off[ ai ];
								for (int n_in = 0; n_in < N_so; n_in++)
									std::memcpy(
										dst_l + (size_t)(c0_dst + n_in) * ibN_sp,
										M_pre.col( c0_pre + n_in ).data() + row_off,
										ibN_bytes
									);
							}
						}

					} else {

						// Regime 1: unpack once per (strip, sp) in zero-transpose [n_out * ib + r] layout
						std::memset( E_all_l.data(), 0, E_all_need * sizeof(double) );
						for (int ai = 0; ai < n_act; ai++) {
							const B2PredCache::PairBlock & pb = sc.blocks[ active_b[ ai ] ];
							const int N_so = pred_cache.nbas_rad[ active_so[ ai ] ];
							const int mb   = (int)pb.e_rows.size();
							const int r0   = active_r0[ ai ];
							const int mr   = active_mr[ ai ];
							const int mode = active_mode[ ai ];
							const bool dense_r = (mb == n_sp);
							const size_t col_base_ai = (size_t)act_col_off[ ai ];

							if (mode == 0) {
								for (int rr = 0; rr < mr; rr++) {
									const int r = dense_r ? rr : (pb.e_rows[ r0 + rr ] - i0);
									const double *col = pb.E_sub_T.col( r0 + rr ).data();
									int ci = 0;
									for (int n1 = 0; n1 < N_sp; n1++) {
										for (int n2 = n1; n2 < N_sp; n2++) {
											if (n1 == n2) {
												const size_t off_d = (col_base_ai + n1) * ibN_sp + (size_t)n1 * ib + r;
												for (int l = 0; l < n_l; l++)
													E_all_l[ (size_t)l * E_l_stride + off_d ] = 2.0 * col[ ci++ ];
											} else {
												const size_t off12 = (col_base_ai + n2) * ibN_sp + (size_t)n1 * ib + r;
												const size_t off21 = (col_base_ai + n1) * ibN_sp + (size_t)n2 * ib + r;
												for (int l = 0; l < n_l; l++) {
													const double val = col[ ci++ ];
													E_all_l[ (size_t)l * E_l_stride + off12 ] = val;
													E_all_l[ (size_t)l * E_l_stride + off21 ] = val;
												}
											}
										}
									}
								}
							} else if (mode == 1) {
								for (int rr = 0; rr < mr; rr++) {
									const int r = dense_r ? rr : (pb.e_rows[ r0 + rr ] - i0);
									const double *col = pb.E_sub_T.col( r0 + rr ).data();
									int ci = 0;
									for (int n1 = 0; n1 < N_sp; n1++) {
										for (int n2 = 0; n2 < N_so; n2++) {
											const size_t off12 = (col_base_ai + n2) * ibN_sp + (size_t)n1 * ib + r;
											for (int l = 0; l < n_l; l++)
												E_all_l[ (size_t)l * E_l_stride + off12 ] = col[ ci++ ];
										}
									}
								}
							} else {
								for (int rr = 0; rr < mr; rr++) {
									const int r = dense_r ? rr : (pb.e_rows[ r0 + rr ] - i0);
									const double *col = pb.E_sub_T.col( r0 + rr ).data();
									int ci = 0;
									for (int n1 = 0; n1 < N_so; n1++) {
										for (int n2 = 0; n2 < N_sp; n2++) {
											const size_t off21 = (col_base_ai + n1) * ibN_sp + (size_t)n2 * ib + r;
											for (int l = 0; l < n_l; l++)
												E_all_l[ (size_t)l * E_l_stride + off21 ] = col[ ci++ ];
										}
									}
								}
							}
						}
					}

					#ifdef CXF_PROFILE_ENVS_STRUC
						my_unp += (omp_get_wtime() - pu0);
					#endif
				}

				const int JB = has_G
					? std::max( 8, std::min( 48, (256 * 1024) / std::max( 1, ib * nbv_sp ) ) )
					: 48;

				for (int pos0 = 0; pos0 < n_sp_atoms; pos0 += JB) {

					const int n_b = std::min( JB, n_sp_atoms - pos0 );

					// Stage 1: ONE wide K_act DGEMM per l
					if (has_G) {

						#ifdef CXF_PROFILE_ENVS_STRUC
							const double ps1 = omp_get_wtime();
						#endif

						for (int l = 0; l < n_l; l++) {

							const int n_m   = 2 * l + 1;
							const int lm0   = l * l;
							const int n_rhs = n_m * n_b;

							const size_t sbv_need = (size_t)K_act * (size_t)n_rhs;

							if (sbv_l_buf.size() < sbv_need)
								sbv_l_buf.resize( sbv_need );

							for (int u = 0; u < n_b; u++) {
								const int ja   = valid_j[ sp_a[ pos0 + u ] ];
								const int atom = struc.m_atom_indices[ s ][ ja ];
								const double *sbv_atom = sbv + (size_t)atom * sbv_y;
								double *dst_u = sbv_l_buf.data() + (size_t)(u * n_m) * (size_t)K_act;
								for (int ai = 0; ai < n_act; ai++) {
									const int s_other = active_so[ ai ];
									const int N_so    = pred_cache.nbas_rad[ s_other ];
									const double *src_sp = sbv_atom + (size_t)pred_cache.bond_off[ s_other ];
									const int row_base = act_col_off[ ai ];
									for (int n_in = 0; n_in < N_so; n_in++) {
										const double *src_l = src_sp + n_in * n_harmonics + lm0;
										const int row = row_base + n_in;
										for (int m = 0; m < n_m; m++)
											dst_u[ (size_t)m * K_act + row ] = src_l[ m ];
									}
								}
							}

							const size_t need_gl = ibN_sp * (size_t)n_rhs;

							if (G_sp_l[ l ].size() < need_gl)
								G_sp_l[ l ].resize( need_gl );

							Eigen::Map<const Eigen::MatrixXd> SBV_l_map( sbv_l_buf.data(), K_act, n_rhs );
							Eigen::Map<Eigen::MatrixXd> G_l_map( G_sp_l[ l ].data(), ib * N_sp, n_rhs );

							if (zero_copy_E) {
								const Eigen::MatrixXd & M_pre = sc.E_pre[ (size_t)sp * n_l + l ];
								Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> E_l_map(
									M_pre.data() + (size_t)i0 * N_sp,
									ib * N_sp, K_act, Eigen::OuterStride<>( n_sp * N_sp )
								);
								G_l_map.noalias() = E_l_map * SBV_l_map;
							} else {
								Eigen::Map<const Eigen::MatrixXd> E_l_map(
									E_all_l.data() + (size_t)l * E_l_stride,
									ib * N_sp, K_act
								);
								G_l_map.noalias() = E_l_map * SBV_l_map;
							}

							#ifdef CXF_PROFILE_ENVS_STRUC
								my_s1_fl += 2.0 * (double)(ib * N_sp)
										  * (double)K_act * (double)n_rhs;
							#endif
						}

						#ifdef CXF_PROFILE_ENVS_STRUC
							my_s1 += (omp_get_wtime() - ps1);
						#endif
					}


					// Stage 2: G_atom * SBFD_atom_sp -> fd_sp + lock-free scatter
					for (int u = 0; u < n_b; u++) {

						const int a          = sp_a[ pos0 + u ];
						const int ja         = valid_j[ a ];
						const int n_k        = sp_idx.count( s, ja, sp );
						const int *neigh_k   = sp_idx.data( s, ja, sp );
						const int n_cols_fd  = 3 * n_k;
						const size_t fd_need = (size_t)ib * (size_t)n_cols_fd;

						if (fd_sp_buf.size() < fd_need)
							fd_sp_buf.resize( fd_need );

						#ifdef CXF_PROFILE_ENVS_STRUC
							my_nk_tot++;
							if (n_k <= 2)
								my_nk_le2++;
						#endif

						if (has_G) {

							#ifdef CXF_PROFILE_ENVS_STRUC
								const double ps2 = omp_get_wtime();
							#endif

							if (use_pre_E) {

								// Transpose tiny (N_sp x ib) -> (ib x N_sp) in L1D while filling G_atom_buf
								for (int l = 0; l < n_l; l++) {
									const int n_m = 2 * l + 1;
									const int lm0 = l * l;
									const double *src_u = G_sp_l[ l ].data() + (size_t)(u * n_m) * ibN_sp;
									for (int m = 0; m < n_m; m++) {
										const double *src_m = src_u + (size_t)m * ibN_sp;
										double *dst_h = G_atom_buf.data() + (size_t)(lm0 + m) * ibN_sp;
										for (int r = 0; r < ib; r++) {
											const double *sr = src_m + (size_t)r * N_sp;
											for (int n_out2 = 0; n_out2 < N_sp; n_out2++)
												dst_h[ (size_t)n_out2 * ib + r ] = sr[ n_out2 ];
										}
									}
								}

							} else {

								for (int l = 0; l < n_l; l++) {
									const int n_m      = 2 * l + 1;
									const size_t chunk = ibN_sp * (size_t)n_m;
									const double *src  = G_sp_l[ l ].data() + (size_t)u * chunk;
									double *dst        = G_atom_buf.data() + (size_t)(l * l) * ibN_sp;
									std::memcpy( dst, src, chunk * sizeof(double) );
								}
							}

							const double *sbfd_sp_ptr = nullptr;

							if (packed_sbfd) {
								const size_t slot_idx = (size_t)(sp_idx.c_struc[ s ] + ja) * (size_t)nos + (size_t)sp;
								sbfd_sp_ptr = sbfd_packed + sbfd_slot_off[ slot_idx ];
							} else {
								const size_t loc_need = (size_t)nbv_sp * (size_t)n_cols_fd;
								if (sbfd_local_buf.size() < loc_need)
									sbfd_local_buf.resize( loc_need );
								const int atom = struc.m_atom_indices[ s ][ ja ];
								pack_b2_sbfd_atom_sp(
									sbfd, sbfd_y, (size_t)force_start[ atom ],
									pred_cache.bond_off[ sp ], N_sp, n_harmonics,
									neigh_k, n_k, sbfd_local_buf.data()
								);
								sbfd_sp_ptr = sbfd_local_buf.data();
							}

							Eigen::Map<const Eigen::MatrixXd> G_atom_map( G_atom_buf.data(), ib, nbv_sp );
							Eigen::Map<const Eigen::MatrixXd> SBFD_map( sbfd_sp_ptr, nbv_sp, n_cols_fd );
							Eigen::Map<Eigen::MatrixXd> fd_map( fd_sp_buf.data(), ib, n_cols_fd );
							fd_map.noalias() = G_atom_map * SBFD_map;

							#ifdef CXF_PROFILE_ENVS_STRUC
								my_s2_fl += 2.0 * (double)ib * (double)nbv_sp * (double)n_cols_fd;
								my_s2 += (omp_get_wtime() - ps2);
							#endif
						}

						#ifdef CXF_PROFILE_ENVS_STRUC
							const double psc = omp_get_wtime();
						#endif

						scatter_atom_sp_fd_strip(
							fd_sp_buf.data(), has_G,
							task_c1.data() + (size_t)a * ib,
							task_c2.data() + (size_t)a * ib,
							struc, s, ja, neigh_k, n_k, dst_i0, ib,
							dst_kern, dst_ld,
							task_a0.data() + (size_t)a * ib,
							task_a1.data() + (size_t)a * ib,
							task_a2.data() + (size_t)a * ib,
							s_acc, nullptr
						);

						#ifdef CXF_PROFILE_ENVS_STRUC
							my_scat += (omp_get_wtime() - psc);
						#endif
					}
				}
			} // end sp loop

			#ifdef CXF_PROFILE_ENVS_STRUC
				const double psc_end = omp_get_wtime();
			#endif

			commit_batch_central_forces(
				valid_j.data(), n_valid, struc, s, dst_i0, ib,
				task_a0.data(), task_a1.data(), task_a2.data(),
				dst_kern, dst_ld, nullptr
			);

			commit_energy_and_stress_strip(
				e_acc, s_acc, dst_i0, ib, stress_base, vol_inv, dst_kern, dst_ld, nullptr
			);

			#ifdef CXF_PROFILE_ENVS_STRUC
				my_scat += (omp_get_wtime() - psc_end);
			#endif

		} // implicit barrier: all tasks finished


		#ifdef CXF_PROFILE_ENVS_STRUC
			PK_PRAGMA_OMP_PRIMARY
			{
				t3_mid = omp_get_wtime();
			}
		#endif


		// 3. 100% Lock-Free parallel column-wise reduction (Regime 2 only)
		if (sched.n_partial_slots > 0) {
			PK_PRAGMA_OMP( "omp for schedule(static)" )
			for (int c = 0; c < n_out; c++) {
				double * __restrict col_dst_base = kern_ptr + (size_t)c * ld_K;
				for (int sid = 0; sid < n_strips; sid++) {
					const std::vector<int> & pslots = sched.strip_partial_slots[ sid ];
					if (pslots.empty())
						continue;
					const EnvsStrucStrip & st = sched.strips[ sid ];
					const int ib = st.ib;
					double * __restrict dst = col_dst_base + sched.c_sparse[ st.s ] + st.i0;
					for (int ps : pslots) {
						const double * __restrict src = partial_ptr + sched.partial_off[ ps ] + (size_t)c * ib;
						for (int r = 0; r < ib; r++)
							dst[ r ] += src[ r ];
					}
				}
			}
		}


		#ifdef CXF_PROFILE_ENVS_STRUC
			prof_unp[ tid ]      = my_unp;
			prof_s1[ tid ]       = my_s1;
			prof_s2[ tid ]       = my_s2;
			prof_scat[ tid ]     = my_scat;
			prof_s1_flops[ tid ] = my_s1_fl;
			prof_s2_flops[ tid ] = my_s2_fl;
			prof_nk_tot[ tid ]   = my_nk_tot;
			prof_nk_le2[ tid ]   = my_nk_le2;
		#endif
	}


	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t3 = omp_get_wtime();
		double s_unp = 0.0, s_s1 = 0.0, s_s2 = 0.0, s_scat = 0.0;
		double fl_s1 = 0.0, fl_s2 = 0.0;
		double min_tot = 1e30, max_tot = 0.0;
		int64_t nk_tot = 0, nk_le2 = 0;
		for (int tid = 0; tid < use_threads; tid++) {
			s_unp  += prof_unp[ tid ];
			s_s1   += prof_s1[ tid ];
			s_s2   += prof_s2[ tid ];
			s_scat += prof_scat[ tid ];
			fl_s1  += prof_s1_flops[ tid ];
			fl_s2  += prof_s2_flops[ tid ];
			nk_tot += prof_nk_tot[ tid ];
			nk_le2 += prof_nk_le2[ tid ];
			const double tot = prof_unp[ tid ] + prof_s1[ tid ] + prof_s2[ tid ] + prof_scat[ tid ];
			if (tot < min_tot)
				min_tot = tot;
			if (tot > max_tot)
				max_tot = tot;
		}
		const double avg_s1 = s_s1 / use_threads;
		const double avg_s2 = s_s2 / use_threads;
		const double s1_tf  = (avg_s1 > 0.0) ? (fl_s1 / avg_s1 * 1e-12) : 0.0;
		const double s2_tf  = (avg_s2 > 0.0) ? (fl_s2 / avg_s2 * 1e-12) : 0.0;
		const double pct_le2 = (nk_tot > 0) ? (100.0 * (double)nk_le2 / nk_tot) : 0.0;
		std::printf( "  B2EnvsStruc: setup=%.2f  packSBFD=%.2f  bond+scat=%.2f  red=%.2f ms (strips=%d, tasks=%d, jsplit=%d)\n",
			(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3_mid - t2) * 1e3, (t3 - t3_mid) * 1e3, n_strips, n_tasks, sched.uses_j_split ? 1 : 0 );
		std::printf( "    B2 split (thr=%d): avg[ unpE=%.2f  s1=%.2f (%.2f TF/s)  s2=%.2f (%.2f TF/s)  scat=%.2f ]  thr[ min=%.2f  max=%.2f ]  nk<=2=%.1f%%\n",
			use_threads, (s_unp / use_threads) * 1e3, avg_s1 * 1e3, s1_tf,
			avg_s2 * 1e3, s2_tf, (s_scat / use_threads) * 1e3, min_tot * 1e3, max_tot * 1e3, pct_le2 );
	#endif
}






// =============================================================================
// SECTION D3: envs_struc_b3 (4-body complex descriptor, Condon-Shortley folded
//             bond-space factorization for high-dimensional B3)
// =============================================================================






// Accumulates stacked R ((mr*N) x (n_ch*n_sub)) into G_l ((ib*N) x (n_ch*n_sp_atoms))
static inline void b3_accum_stacked_R_to_Gl(
		const double * __restrict R_ptr,
		const int mr,
		const int ib,
		const int N,
		const int n_ch,
		const int * __restrict sub_pos,
		const int n_sub,
		const int * __restrict local_rows,
		double * __restrict G_l
) {

	const size_t mrN = (size_t)mr * (size_t)N;
	const size_t ibN = (size_t)ib * (size_t)N;
	const size_t chunk_ib = ibN * (size_t)n_ch;
	const size_t chunk_mr = mrN * (size_t)n_ch;

	if (mr == ib) {
		for (int u = 0; u < n_sub; u++) {
			const double * __restrict src = R_ptr + (size_t)u * chunk_ib;
			double * __restrict dst       = G_l   + (size_t)sub_pos[ u ] * chunk_ib;
			for (size_t z = 0; z < chunk_ib; z++)
				dst[ z ] += src[ z ];
		}
	} else {
		for (int u = 0; u < n_sub; u++) {
			const double * __restrict src_u = R_ptr + (size_t)u * chunk_mr;
			double * __restrict dst_u       = G_l   + (size_t)sub_pos[ u ] * chunk_ib;
			for (int q = 0; q < n_ch; q++) {
				const double * __restrict src_q = src_u + (size_t)q * mrN;
				double * __restrict dst_q       = dst_u + (size_t)q * ibN;
				for (int n_out = 0; n_out < N; n_out++) {
					const double * __restrict s_n = src_q + (size_t)n_out * mr;
					double * __restrict d_n       = dst_q + (size_t)n_out * ib;
					for (int rr = 0; rr < mr; rr++)
						d_n[ local_rows[ rr ] ] += s_n[ rr ];
				}
			}
		}
	}
}





// Packs complex SBFD for one atom's neighbors of species `sp` into REAL (nbv_sp x 3*n_k),
// column-major, with row = folded_ch * N_sp + n_loc (negating Im parts so Re(G*z) is a pure real DGEMM).
static inline void pack_b3_sbfd_atom_sp(
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
			const CPKCustomComplex<CPKCustomFloat_ForceDervs> * __restrict sbfd,
		#else
			const std::complex<double> * __restrict sbfd,
		#endif
		const size_t sbfd_y,
		const size_t fstart_a,
		const int sp_col_base,
		const int N_sp,
		const int lmax,
		const int * __restrict neigh_k,
		const int n_k,
		double * __restrict dst
) {

	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int nbv_sp      = N_sp * n_harmonics;

	for (int n_loc = 0; n_loc < N_sp; n_loc++) {

		const int col_n = sp_col_base + n_loc * n_harmonics;

		for (int l = 0; l <= lmax; l++) {

			const int l2 = l * l;

			// m == 0: purely real (h = l^2 + l -> folded channel l^2)
			{
				#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
					const CPKCustomComplex<CPKCustomFloat_ForceDervs> * __restrict src_col =
						sbfd + (size_t)(col_n + l2 + l) * sbfd_y + fstart_a;
				#else
					const std::complex<double> * __restrict src_col =
						sbfd + (size_t)(col_n + l2 + l) * sbfd_y + fstart_a;
				#endif
				const int row_re = l2 * N_sp + n_loc;
				for (int kk = 0; kk < n_k; kk++) {
					const size_t k3 = (size_t)neigh_k[ kk ] * 3;
					const size_t c0 = (size_t)(3 * kk) * nbv_sp + row_re;
					#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
						dst[ c0 + 0 * nbv_sp ] = (double)src_col[ k3     ].real();
						dst[ c0 + 1 * nbv_sp ] = (double)src_col[ k3 + 1 ].real();
						dst[ c0 + 2 * nbv_sp ] = (double)src_col[ k3 + 2 ].real();
					#else
						dst[ c0 + 0 * nbv_sp ] = src_col[ k3     ].real();
						dst[ c0 + 1 * nbv_sp ] = src_col[ k3 + 1 ].real();
						dst[ c0 + 2 * nbv_sp ] = src_col[ k3 + 2 ].real();
					#endif
				}
			}

			// m > 0: h = l^2 + l + m -> folded channels (l^2 + 2m - 1) [Re], (l^2 + 2m) [-Im]
			for (int m = 1; m <= l; m++) {
				#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
					const CPKCustomComplex<CPKCustomFloat_ForceDervs> * __restrict src_col =
						sbfd + (size_t)(col_n + l2 + l + m) * sbfd_y + fstart_a;
				#else
					const std::complex<double> * __restrict src_col =
						sbfd + (size_t)(col_n + l2 + l + m) * sbfd_y + fstart_a;
				#endif
				const int row_re = (l2 + 2 * m - 1) * N_sp + n_loc;
				const int row_im = (l2 + 2 * m)     * N_sp + n_loc;
				for (int kk = 0; kk < n_k; kk++) {
					const size_t k3   = (size_t)neigh_k[ kk ] * 3;
					const size_t c_re = (size_t)(3 * kk) * nbv_sp + row_re;
					const size_t c_im = (size_t)(3 * kk) * nbv_sp + row_im;
					#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
						const CPKCustomComplex<CPKCustomFloat_ForceDervs> & z0 = src_col[ k3     ];
						const CPKCustomComplex<CPKCustomFloat_ForceDervs> & z1 = src_col[ k3 + 1 ];
						const CPKCustomComplex<CPKCustomFloat_ForceDervs> & z2 = src_col[ k3 + 2 ];
						dst[ c_re + 0 * nbv_sp ] =  (double)z0.real();
						dst[ c_re + 1 * nbv_sp ] =  (double)z1.real();
						dst[ c_re + 2 * nbv_sp ] =  (double)z2.real();
						dst[ c_im + 0 * nbv_sp ] = -(double)z0.imag();
						dst[ c_im + 1 * nbv_sp ] = -(double)z1.imag();
						dst[ c_im + 2 * nbv_sp ] = -(double)z2.imag();
					#else
						const std::complex<double> & z0 = src_col[ k3     ];
						const std::complex<double> & z1 = src_col[ k3 + 1 ];
						const std::complex<double> & z2 = src_col[ k3 + 2 ];
						dst[ c_re + 0 * nbv_sp ] =  z0.real();
						dst[ c_re + 1 * nbv_sp ] =  z1.real();
						dst[ c_re + 2 * nbv_sp ] =  z2.real();
						dst[ c_im + 0 * nbv_sp ] = -z0.imag();
						dst[ c_im + 1 * nbv_sp ] = -z1.imag();
						dst[ c_im + 2 * nbv_sp ] = -z2.imag();
					#endif
				}
			}
		}
	}
}






// S3-canonical folded 2-bond plan grouped by l_out (99 unique channels vs 297).
struct B3CanonPlan {

	struct Entry {
		int h_a   = 0;
		int h_b   = 0;
		int q_re  = 0;
		int q_im  = -1; // -1 for m_out == 0 (purely real)
		double w  = 0.0;
	};


	struct LOutGroup {
		int l_out = 0;
		int n_ch  = 0; // 2 * l_out + 1
		int n_g   = 0; // number of valid (l_a, l_b) pairs for this l_out
		std::vector<int> l_idx_for_term[ 3 ];
		std::vector<std::vector<Entry>> entries;
	};


	explicit B3CanonPlan( CPKInstance & inst ) : m_IN( inst ) {
	}


	void build( const B3AngularBasis & ang ) {

		lmax        = ang.lmax;
		n_l         = lmax + 1;
		n_harmonics = ang.n_harmonics;

		std::vector<int> l_lookup( (size_t)n_l * n_l * n_l, -1 );

		for (int l_idx = 0; l_idx < ang.n_ls; l_idx++) {
			const B3AngularBasis::LBlock & lb = ang.l_blocks[ l_idx ];
			l_lookup[ (lb.l1 * n_l + lb.l2) * n_l + lb.l3 ] = l_idx;
		}

		groups.clear();
		groups.resize( n_l );

		for (int l_out = 0; l_out <= lmax; l_out++) {

			B3CanonPlan::LOutGroup & grp = groups[ l_out ];
			grp.l_out = l_out;
			grp.n_ch  = 2 * l_out + 1;

			for (int l_a = 0; l_a <= lmax; l_a++) {

				for (int l_b = 0; l_b <= lmax; l_b++) {

					const int i0 = l_lookup[ (l_out * n_l + l_a) * n_l + l_b ];

					if (i0 < 0)
						continue;

					const int i1 = l_lookup[ (l_a * n_l + l_out) * n_l + l_b ];
					const int i2 = l_lookup[ (l_a * n_l + l_b) * n_l + l_out ];

					if ((i1 < 0) || (i2 < 0)) {
						m_IN.pkiprintf( "\nB3CanonPlan::build(): Error: Angular basis is not closed under S3 permutations.\n\n" );
						PKABORT;
					}

					grp.l_idx_for_term[ 0 ].push_back( i0 );
					grp.l_idx_for_term[ 1 ].push_back( i1 );
					grp.l_idx_for_term[ 2 ].push_back( i2 );

					std::vector<Entry> ent;

					for (int ma = 0; ma <= l_a; ma++) {
						const int mb = -ma;
						if (std::abs( mb ) > l_b)
							continue;
						const double wt  = (ma == 0) ? 1.0 : 2.0;
						const double w3j = wt * compute_wigner3j( l_out, l_a, l_b, 0, ma, mb );
						if (w3j == 0.0)
							continue;
						ent.push_back( {
								l_a * l_a + (ma + l_a),
								l_b * l_b + (mb + l_b),
								0, -1, w3j
							} );
					}

					for (int m = 1; m <= l_out; m++) {
						const int q_re = 2 * m - 1;
						const int q_im = 2 * m;
						for (int ma = -l_a; ma <= l_a; ma++) {
							const int mb = -m - ma;
							if (std::abs( mb ) > l_b)
								continue;
							const double w3j = 2.0 * compute_wigner3j( l_out, l_a, l_b, m, ma, mb );
							if (w3j == 0.0)
								continue;
							ent.push_back( {
								l_a * l_a + (ma + l_a),
								l_b * l_b + (mb + l_b),
								q_re, q_im, w3j
							} );
						}
					}

					grp.entries.push_back( std::move( ent ) );
				}
			}

			grp.n_g = (int)grp.entries.size();
		}
	}


	/*******************************************************************************/


	CPKInstance & m_IN;
	int lmax        = 0;
	int n_l         = 0;
	int n_harmonics = 0;
	std::vector<LOutGroup> groups;
};




// Builds ONE atom's (n_g * K_pair) x n_ch slice directly inside contiguous M_pair[ pid ][ lo ].
// tri_only == true (sa == sb): K_pair = Na*(Na+1)/2 (0 <= ia <= ib < Na).
// tri_only == false (sa < sb): K_pair = Na * Nb     (ia * Nb + ib).
static inline void build_b3_canon_m_atom_lo(
		const B3CanonPlan::LOutGroup & grp,
		const int Na,
		const int Nb,
		const bool tri_only,
		const double * __restrict va_re,
		const double * __restrict va_im,
		const double * __restrict vb_re,
		const double * __restrict vb_im,
		double * __restrict dst
) {

	const int K_pair = tri_only ? (Na * (Na + 1) / 2) : (Na * Nb);
	const size_t col_stride = (size_t)grp.n_g * (size_t)K_pair;
	std::memset( dst, 0, col_stride * (size_t)grp.n_ch * sizeof(double) );

	for (int g = 0; g < grp.n_g; g++) {

		const size_t g_off = (size_t)g * (size_t)K_pair;

		for (const auto & e : grp.entries[ g ]) {

			const double * __restrict ar = va_re + (size_t)e.h_a * Na;
			const double * __restrict ai = va_im + (size_t)e.h_a * Na;
			const double * __restrict br = vb_re + (size_t)e.h_b * Nb;
			const double * __restrict bi = vb_im + (size_t)e.h_b * Nb;
			const double w = e.w;
			double * __restrict dst_re = dst + (size_t)e.q_re * col_stride + g_off;

			if (e.q_im < 0) {
				if (tri_only) {
					int p = 0;
					for (int ia = 0; ia < Na; ia++) {
						const double war = w * ar[ ia ];
						const double wai = w * ai[ ia ];
						for (int ib_ = ia; ib_ < Na; ib_++, p++)
							dst_re[ p ] += war * br[ ib_ ] - wai * bi[ ib_ ];
					}
				} else {
					for (int ia = 0; ia < Na; ia++) {
						const double war = w * ar[ ia ];
						const double wai = w * ai[ ia ];
						double * __restrict dr = dst_re + (size_t)ia * Nb;
						for (int ib_ = 0; ib_ < Nb; ib_++)
							dr[ ib_ ] += war * br[ ib_ ] - wai * bi[ ib_ ];
					}
				}
			} else {
				double * __restrict dst_im = dst + (size_t)e.q_im * col_stride + g_off;
				if (tri_only) {
					int p = 0;
					for (int ia = 0; ia < Na; ia++) {
						const double war = w * ar[ ia ];
						const double wai = w * ai[ ia ];
						for (int ib_ = ia; ib_ < Na; ib_++, p++) {
							const double bbr = br[ ib_ ];
							const double bbi = bi[ ib_ ];
							dst_re[ p ] += war * bbr - wai * bbi;
							dst_im[ p ] += war * bbi + wai * bbr;
						}
					}
				} else {
					for (int ia = 0; ia < Na; ia++) {
						const double war = w * ar[ ia ];
						const double wai = w * ai[ ia ];
						double * __restrict dr = dst_re + (size_t)ia * Nb;
						double * __restrict di = dst_im + (size_t)ia * Nb;
						for (int ib_ = 0; ib_ < Nb; ib_++) {
							const double bbr = br[ ib_ ];
							const double bbi = bi[ ib_ ];
							dr[ ib_ ] += war * bbr - wai * bbi;
							di[ ib_ ] += war * bbi + wai * bbr;
						}
					}
				}
			}
		}
	}
}




static void envs_struc_b3(
		CPKInstance & inst,
		const CXF_ClusterDescriptor & envs,
		const B3PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		const KernelDotSlot & slot,
		const double sig_sq,
		const int power,
		double *kern_ptr,
		const size_t ld_K,
		UninitializedAlignedBuffer & sbfd_pack_buf,
		UninitializedAlignedBuffer & partial_kern_buf,
		UninitializedAlignedBuffer & m_pair_buf
) {

	UNUSED( partial_kern_buf );

	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t0 = omp_get_wtime();
	#endif

	const int nos         = pred_cache.nos;
	const int n_pairs     = nos * (nos + 1) / 2;
	const int lmax        = pred_cache.lmax;
	const int n_l         = lmax + 1;
	const int n_harmonics = pred_cache.n_harmonics;
	const int n_radial    = pred_cache.n_radial;
	const int n_rad_harm  = n_radial * n_harmonics;
	const int n_blocks    = pred_cache.n_blocks;
	const int n_types     = (int)pred_cache.by_species.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads = omp_get_max_threads();
	#else
		constexpr int max_threads = 1;
	#endif

	const bool use_bitmask = (nos <= 64);

	const std::complex<double> *sbv = struc.m_complex_single_bond_vals.GetRawPointer_CM_Const();

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
		const CPKCustomComplex<CPKCustomFloat_ForceDervs> *sbfd = struc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const std::complex<double> *sbfd = struc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif

	const size_t sbv_y  = (size_t)struc.m_complex_single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)struc.m_complex_single_bond_force_dervs.GetRows();

	if (struc.m_complex_single_bond_force_dervs.GetCols() < n_rad_harm) {
		inst.pkiprintf_err( "\nenvs_struc_b3(): Error: B3 m_complex_single_bond_force_dervs column count smaller than n_radial * n_harmonics.\n\n" );
		PKABORT;
	}

	// Compute total active sparse environments and per-species scaling vectors

	std::vector<std::vector<double>> inv_ni( n_types );
	std::vector<std::vector<double>> inv_nj( n_types );
	std::vector<int> c_sparse( n_types, 0 );
	int total_active_sparse = 0;

	for (int s = 0; s < n_types; s++) {

		c_sparse[ s ] = envs.m_cumulative_type_count[ s ];
		const int n_sp = slot.cached_n_sparse[ s ];
		const int n_st = slot.cached_n_struc[ s ];

		if ((n_sp == 0) || (n_st == 0) || pred_cache.by_species[ s ].blocks.empty())
			continue;

		total_active_sparse += n_sp;
		inv_ni[ s ].resize( n_sp );
		const double *en = envs.m_descriptor_norms[ s ].GetRawPointer_Const();

		for (int i = 0; i < n_sp; i++) {
			const double ni = en[ i ];
			inv_ni[ s ][ i ] = (ni < kEmptyThresh) ? 0.0 : (1.0 / ni);
		}

		inv_nj[ s ].assign( n_st, 0.0 );
		const double *sn = struc.m_descriptor_norms[ s ].GetRawPointer_Const();

		for (int j = 0; j < n_st; j++)
			if (slot.cached_valid_atom[ s ][ j ])
				inv_nj[ s ][ j ] = 1.0 / sn[ j ];
	}

	if (total_active_sparse == 0)
		return;

	B3CanonPlan cplan( inst );
	cplan.build( pred_cache.ang );

	// Lookup table: (s1 <= s2 <= s3) -> block id
	std::vector<int> blk_lookup( (size_t)nos * nos * nos, -1 );
	for (int b = 0; b < n_blocks; b++) {
		const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ b ];
		blk_lookup[ ((size_t)bm.s1 * nos + bm.s2) * nos + bm.s3 ] = b;
	}

	// Precompute (sp_out, pid) -> (block b, unified merge case 0..7)
	// Case 0: Shape 0 merged T0+T1+T2   (K_tri_a)  sp_out == sa == sb
	// Case 1: Shape 2 T0                (K_tri_a)  sp_out <  sa == sb
	// Case 2: Shape 1 T2                (K_tri_a)  sa == sb <  sp_out
	// Case 3: Shape 1 merged T0+T1      (Na * Nb)  sp_out == sa <  sb
	// Case 4: Shape 2 merged T1+T2      (Na * Nb)  sa <  sb == sp_out
	// Case 5: Shape 3 T0                (Na * Nb)  sp_out <  sa <  sb
	// Case 6: Shape 3 T1                (Na * Nb)  sa <  sp_out <  sb
	// Case 7: Shape 3 T2                (Na * Nb)  sa <  sb <  sp_out


	struct PairDispatch {
		int b = -1;
		int mcase = -1;
		int sa = 0;
		int sb = 0;
		bool is_diag = false;
	};


	std::vector<PairDispatch> pair_disp( (size_t)nos * (size_t)n_pairs );

	for (int sp_out = 0; sp_out < nos; sp_out++) {

		for (int sa = 0; sa < nos; sa++) {

			for (int sb = sa; sb < nos; sb++) {

				const int pid = b2_pair_block_id( sa, sb, nos );
				PairDispatch & pd = pair_disp[ (size_t)sp_out * n_pairs + pid ];
				pd.sa = sa;
				pd.sb = sb;
				pd.is_diag = (sa == sb);
				if (sa == sb) {
					if (sp_out == sa) {
						pd.b = blk_lookup[ ((size_t)sa * nos + sa) * nos + sa ];
						pd.mcase = 0;
					} else if (sp_out < sa) {
						pd.b = blk_lookup[ ((size_t)sp_out * nos + sa) * nos + sa ];
						pd.mcase = 1;
					} else {
						pd.b = blk_lookup[ ((size_t)sa * nos + sa) * nos + sp_out ];
						pd.mcase = 2;
					}
				} else {
					if (sp_out == sa) {
						pd.b = blk_lookup[ ((size_t)sa * nos + sa) * nos + sb ];
						pd.mcase = 3;
					} else if (sp_out == sb) {
						pd.b = blk_lookup[ ((size_t)sa * nos + sb) * nos + sb ];
						pd.mcase = 4;
					} else if (sp_out < sa) {
						pd.b = blk_lookup[ ((size_t)sp_out * nos + sa) * nos + sb ];
						pd.mcase = 5;
					} else if (sp_out < sb) {
						pd.b = blk_lookup[ ((size_t)sa * nos + sp_out) * nos + sb ];
						pd.mcase = 6;
					} else {
						pd.b = blk_lookup[ ((size_t)sa * nos + sb) * nos + sp_out ];
						pd.mcase = 7;
					}
				}
			}
		}
	}

	std::vector<int> atom_species, force_start;
	build_atom_species_and_force_start( struc, atom_species, force_start );

	AtomSpNeighIndex sp_idx;
	sp_idx.build( struc, atom_species, nos );

	std::vector<size_t> sbfd_slot_off( (size_t)sp_idx.total_struc * (size_t)nos, 0 );

	// Regime 1 (large n_sp): run one central species at a time so M_pair (~150 MB) fits in Zen 4 L3.
	// Regime 2 (small n_sp): run all central species together in one parallel region to saturate 64 cores.
	const bool per_species_pass = (total_active_sparse >= max_threads * 16);


	struct StripDef {
		int s;
		int i0;
		int ib;
	};


	struct SpTask {
		int strip_id;
		int s;
		int i0;
		int ib;
		int sp_out;
		int64_t weight;
	};


	struct MBuildAtom {
		int s;
		int j;
	};


	const int stress_base = 1 + 3 * struc.m_n_atoms;

	#ifdef PK_XFLARE_STRESS
		const double vol_inv = (struc.m_volume > 0.0) ? 1.0 / struc.m_volume : 0.0;
	#else
		const double vol_inv = 0.0;
	#endif

	const double *dot_ptr = slot.dot_buf.m_ptr;

	#ifdef CXF_PROFILE_ENVS_STRUC
		double tot_setup = 0.0, tot_buildM = 0.0, tot_packSBFD = 0.0, tot_work = 0.0;
		double tot_pe = 0.0, tot_gm = 0.0, tot_s1 = 0.0, tot_ag = 0.0, tot_s2 = 0.0, tot_sc = 0.0;
		double tot_fl_s1 = 0.0, tot_fl_s2 = 0.0;
		double tot_min = 0.0, tot_max = 0.0;
		int tot_strips = 0, tot_tasks = 0, tot_zc_h = 0, tot_zc_t = 0;
		const double t_setup_base = omp_get_wtime();
		tot_setup += (t_setup_base - t0);
	#endif

	const int n_passes = per_species_pass ? n_types : 1;

	for (int pass = 0; pass < n_passes; pass++) {

		const int s_begin = per_species_pass ? pass : 0;
		const int s_end   = per_species_pass ? (pass + 1) : n_types;

		#ifdef CXF_PROFILE_ENVS_STRUC
			const double tp0 = omp_get_wtime();
		#endif


		// 1. Build work-proportional strips (abundant species get finer ib >= 4, ~5-6 waves/pass)
		int64_t pass_work = 0;

		for (int s = s_begin; s < s_end; s++) {
			if ((slot.cached_n_sparse[ s ] > 0) && (slot.cached_n_struc[ s ] > 0) &&
				!pred_cache.by_species[ s ].blocks.empty()) {
				pass_work += (int64_t)slot.cached_n_sparse[ s ] * (int64_t)slot.cached_n_struc[ s ];
			}
		}

		if (pass_work == 0)
			continue;

		const int target_waves  = per_species_pass ? 5 : 6;
		const int target_strips = std::max( 1, (max_threads * target_waves + nos - 1) / nos );

		std::vector<StripDef> strips;
		std::vector<int> strips_per_s( n_types, 0 );

		for (int s = s_begin; s < s_end; s++) {

			const int n_sp = slot.cached_n_sparse[ s ];
			const int n_st = slot.cached_n_struc[ s ];

			if ((n_sp == 0) || (n_st == 0) || pred_cache.by_species[ s ].blocks.empty())
				continue;

			const double frac = ((double)n_sp * (double)n_st) / (double)pass_work;
			const int min_st  = std::max( 1, (n_sp + kEnvsStrucMaxIB - 1) / kEnvsStrucMaxIB );
			const int max_st  = std::max( 1, (n_sp + 3) / 4 ); // keep ib >= 4
			int n_st_strips   = (int)std::llround( target_strips * frac );
			n_st_strips       = std::max( min_st, std::min( max_st, n_st_strips ) );
			strips_per_s[ s ] = n_st_strips;

			int i0 = 0;

			for (int st = 0; st < n_st_strips; st++) {
				const int rem    = n_sp - i0;
				const int rem_st = n_st_strips - st;
				const int ib = (rem_st == 1)
					? rem
					: std::min( rem, std::min( kEnvsStrucMaxIB, (rem + rem_st - 1) / rem_st ) );
				if (ib <= 0)
					break;
				strips.push_back( { s, i0, ib } );
				i0 += ib;
			}
		}

		if (strips.empty())
			continue;


		// 2. Enumerate active atoms per (s, pair) and offsets inside contiguous M_pair[ s ][ pid ][ lo ]
		const int n_s_pass = s_end - s_begin;
		std::vector<MBuildAtom> m_build_atoms;
		std::vector<std::vector<int>> pair_atoms( (size_t)n_s_pass * n_pairs );
		std::vector<std::vector<int>> pair_atom_pos( (size_t)n_s_pass * n_pairs );
		std::vector<size_t> m_pair_off( (size_t)n_s_pass * n_pairs * n_l, 0 );
		size_t total_m_pair = 0;

		std::vector<uint8_t> use_packed_sbfd( n_types, 0 );
		std::vector<MBuildAtom> pack_sbfd_atoms;
		size_t total_sbfd_pack = 0;
		constexpr size_t kMaxPrepackDoubles = 64ULL * 1024ULL * 1024ULL;

		for (int s = s_begin; s < s_end; s++) {

			const int n_sp = slot.cached_n_sparse[ s ];
			const int n_st = slot.cached_n_struc[ s ];

			if ((n_sp == 0) || (n_st == 0) || pred_cache.by_species[ s ].blocks.empty())
				continue;

			const int sl = s - s_begin;
			for (int pid = 0; pid < n_pairs; pid++)
				pair_atom_pos[ (size_t)sl * n_pairs + pid ].assign( n_st, -1 );

			for (int j = 0; j < n_st; j++) {

				if (!slot.cached_valid_atom[ s ][ j ] || (struc.m_neighbor_counts[ s ][ j ] == 0))
					continue;

				m_build_atoms.push_back( { s, j } );
				const uint64_t bmask = use_bitmask ? slot.cached_sbv_mask[ s ][ j ] : ~uint64_t{0};
				for (int sa = 0; sa < nos; sa++) {
					if ((pred_cache.nbas_rad[ sa ] == 0) || (use_bitmask && !(bmask & (uint64_t{1} << sa))))
						continue;
					for (int sb = sa; sb < nos; sb++) {
						if ((pred_cache.nbas_rad[ sb ] == 0) || (use_bitmask && !(bmask & (uint64_t{1} << sb))))
							continue;
						const int pid = b2_pair_block_id( sa, sb, nos );
						std::vector<int> & pa  = pair_atoms[ (size_t)sl * n_pairs + pid ];
						std::vector<int> & pos = pair_atom_pos[ (size_t)sl * n_pairs + pid ];
						pos[ j ] = (int)pa.size();
						pa.push_back( j );
					}
				}
			}

			for (int sa = 0; sa < nos; sa++) {
				const int Na = pred_cache.nbas_rad[ sa ];
				if (Na == 0)
					continue;
				for (int sb = sa; sb < nos; sb++) {
					const int Nb = pred_cache.nbas_rad[ sb ];
					if (Nb == 0)
						continue;
					const int pid  = b2_pair_block_id( sa, sb, nos );
					const int n_pa = (int)pair_atoms[ (size_t)sl * n_pairs + pid ].size();
					if (n_pa == 0)
						continue;
					const int K_pair = (sa == sb) ? (Na * (Na + 1) / 2) : (Na * Nb);
					for (int lo = 0; lo < n_l; lo++) {
						const B3CanonPlan::LOutGroup & grp = cplan.groups[ lo ];
						const size_t idx = ((size_t)sl * n_pairs + pid) * n_l + lo;
						m_pair_off[ idx ] = total_m_pair;
						total_m_pair += (size_t)grp.n_g * (size_t)K_pair * (size_t)grp.n_ch * (size_t)n_pa;
					}
				}
			}

			if (strips_per_s[ s ] >= 2) {
				size_t need_s = 0;
				for (int j = 0; j < n_st; j++) {
					if (!slot.cached_valid_atom[ s ][ j ] || (struc.m_neighbor_counts[ s ][ j ] == 0))
						continue;
					for (int sp = 0; sp < nos; sp++) {
						const int n_k  = sp_idx.count( s, j, sp );
						const int N_sp = pred_cache.nbas_rad[ sp ];
						if ((n_k > 0) && (N_sp > 0))
							need_s += (size_t)n_k * 3 * (size_t)N_sp * (size_t)n_harmonics;
					}
				}
				if ((need_s > 0) && (total_sbfd_pack + need_s <= kMaxPrepackDoubles)) {
					use_packed_sbfd[ s ] = 1;
					for (int j = 0; j < n_st; j++) {
						if (!slot.cached_valid_atom[ s ][ j ] || (struc.m_neighbor_counts[ s ][ j ] == 0))
							continue;
						bool has_any = false;
						const size_t base = (size_t)(sp_idx.c_struc[ s ] + j) * (size_t)nos;
						for (int sp = 0; sp < nos; sp++) {
							const int n_k  = sp_idx.count( s, j, sp );
							const int N_sp = pred_cache.nbas_rad[ sp ];
							if ((n_k > 0) && (N_sp > 0)) {
								sbfd_slot_off[ base + (size_t)sp ] = total_sbfd_pack;
								total_sbfd_pack += (size_t)n_k * 3 * (size_t)N_sp * (size_t)n_harmonics;
								has_any = true;
							}
						}
						if (has_any)
							pack_sbfd_atoms.push_back( { s, j } );
					}
				}
			}
		}


		// 3. Build (strip, sp_out) tasks weighted by exact Stage-1 FLOPs (true LPT order)
		std::vector<std::vector<int>> sp_valid_atoms( (size_t)n_s_pass * nos );
		std::vector<int> sp_pair_nsub( (size_t)n_s_pass * nos * n_pairs, 0 );

		for (int s = s_begin; s < s_end; s++) {
			const int n_st = slot.cached_n_struc[ s ];
			// Same skip as above, pair_atom_pos is sized only for these species
			if ((slot.cached_n_sparse[ s ] == 0) || (n_st == 0) || pred_cache.by_species[ s ].blocks.empty())
				continue;
			const int sl = s - s_begin;
			for (int sp = 0; sp < nos; sp++) {
				std::vector<int> & va = sp_valid_atoms[ (size_t)sl * nos + sp ];
				va.reserve( n_st );
				for (int j = 0; j < n_st; j++)
					if (slot.cached_valid_atom[ s ][ j ] && (sp_idx.count( s, j, sp ) > 0))
						va.push_back( j );
				for (int pid = 0; pid < n_pairs; pid++) {
					const std::vector<int> & ppos_map = pair_atom_pos[ (size_t)sl * n_pairs + pid ];
					int cnt = 0;
					for (int j : va)
						if (ppos_map[ j ] >= 0)
							cnt++;
					sp_pair_nsub[ ((size_t)sl * nos + sp) * n_pairs + pid ] = cnt;
				}
			}
		}

		std::vector<SpTask> tasks;
		tasks.reserve( strips.size() * (size_t)nos );

		for (int sid = 0; sid < (int)strips.size(); sid++) {

			const StripDef & st = strips[ sid ];
			const int sl = st.s - s_begin;
			const B3PredCache::SpeciesCache & sc = pred_cache.by_species[ st.s ];
			const int n_sp = slot.cached_n_sparse[ st.s ];

			for (int sp_out = 0; sp_out < nos; sp_out++) {

				const int n_spa = (int)sp_valid_atoms[ (size_t)sl * nos + sp_out ].size();

				if ((n_spa == 0) && (sp_out != 0))
					continue;

				const int N_out = pred_cache.nbas_rad[ sp_out ];
				int64_t flops = 0;

				if (N_out > 0) {
					for (int pid = 0; pid < n_pairs; pid++) {

						const int n_sub = sp_pair_nsub[ ((size_t)sl * nos + sp_out) * n_pairs + pid ];

						if (n_sub == 0)
							continue;

						const PairDispatch & pd = pair_disp[ (size_t)sp_out * n_pairs + pid ];
						const B3PredCache::TripletBlock & tb = sc.blocks[ pd.b ];
						const int mb = (int)tb.e_rows.size();

						if (mb == 0)
							continue;

						int mr = st.ib;
						if (mb < n_sp) {
							const auto it0 = std::lower_bound( tb.e_rows.begin(), tb.e_rows.end(), st.i0 );
							const auto it1 = std::lower_bound( it0, tb.e_rows.end(), st.i0 + st.ib );
							mr = (int)(it1 - it0);
							if (mr == 0)
								continue;
						}

						const int Na     = pred_cache.nbas_rad[ pd.sa ];
						const int Nb     = pred_cache.nbas_rad[ pd.sb ];
						const int K_pair = pd.is_diag ? (Na * (Na + 1) / 2) : (Na * Nb);
						flops += (int64_t)mr * (int64_t)N_out * (int64_t)K_pair * (int64_t)n_sub;
					}
				}

				tasks.push_back( { sid, st.s, st.i0, st.ib, sp_out, std::max<int64_t>( 1, flops ) } );
			}
		}

		// True Longest-Processing-Time-first across the pass (eliminates late-species tails)
		std::sort( tasks.begin(), tasks.end(), []( const SpTask & x, const SpTask & y ) {
				return x.weight > y.weight;
			} );

		double *M_pair_ptr  = (total_m_pair > 0) ? m_pair_buf.ensure( total_m_pair ) : nullptr;
		double *sbfd_packed = (total_sbfd_pack > 0) ? sbfd_pack_buf.ensure( total_sbfd_pack ) : nullptr;
		std::unique_ptr<PaddedSpinLock[]> strip_locks( new PaddedSpinLock[ strips.size() ] );

		const int n_m_atoms    = (int)m_build_atoms.size();
		const int n_pack_atoms = (int)pack_sbfd_atoms.size();
		const int n_tasks      = (int)tasks.size();

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int use_threads = std::min( max_threads, std::max( { 1, n_m_atoms, n_pack_atoms, n_tasks } ) );
		#elif defined(CXF_PROFILE_ENVS_STRUC)
			constexpr int use_threads = 1;
		#endif

		#ifdef CXF_PROFILE_ENVS_STRUC
			const double tp1 = omp_get_wtime();
			double tp_mc = tp1, tp2 = tp1;
			std::vector<double> prof_pe(  use_threads, 0.0 ), prof_gm(   use_threads, 0.0 );
			std::vector<double> prof_s1(  use_threads, 0.0 ), prof_ag(   use_threads, 0.0 );
			std::vector<double> prof_s2(  use_threads, 0.0 ), prof_sc(   use_threads, 0.0 );
			std::vector<double> prof_fl1( use_threads, 0.0 ), prof_fl2(  use_threads, 0.0 );
			std::vector<int> prof_zc_h(   use_threads, 0 ),   prof_zc_t( use_threads, 0 );
		#endif

		PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
		{

			#ifdef CXF_PROFILE_ENVS_STRUC
				const int tid = omp_get_thread_num();
				double my_pe = 0.0, my_gm = 0.0, my_s1 = 0.0, my_ag = 0.0, my_s2 = 0.0, my_sc = 0.0;
				double my_fl1 = 0.0, my_fl2 = 0.0;
				int my_zc_h = 0, my_zc_t = 0;
			#endif

			thread_local std::vector<double> sbv_re_atom, sbv_im_atom;
			thread_local std::vector<double> E_grp_buf;
			thread_local std::vector<double> M_buf;
			thread_local std::vector<double> R_buf;
			thread_local std::vector<double> G_atom_buf;
			thread_local std::vector<double> sbfd_local_buf;
			thread_local std::vector<double> fd_sp_buf;
			thread_local std::vector<std::vector<double>> G_lo_buf;
			thread_local std::vector<int> local_rows;
			thread_local std::vector<int> sub_ppos, sub_spos;
			thread_local std::vector<double> sp_c1, sp_c2, sp_a0, sp_a1, sp_a2;

			const size_t sbv_one_need = (size_t)n_rad_harm;

			if (sbv_re_atom.size() < sbv_one_need) {
				sbv_re_atom.resize( sbv_one_need );
				sbv_im_atom.resize( sbv_one_need );
			}

			if ((int)G_lo_buf.size() < n_l)
				G_lo_buf.resize( n_l );


			// Step 1: Build contiguous M_pair[ s ][ pid ][ lo ] across all 64 cores
			PK_PRAGMA_OMP( "omp for schedule(dynamic, 2)" )
			for (int t = 0; t < n_m_atoms; t++) {

				const int s          = m_build_atoms[ t ].s;
				const int j          = m_build_atoms[ t ].j;
				const int sl         = s - s_begin;
				const int atom       = struc.m_atom_indices[ s ][ j ];
				const uint64_t bmask = use_bitmask ? slot.cached_sbv_mask[ s ][ j ] : ~uint64_t{0};
				const std::complex<double> *sbv_atom = sbv + (size_t)atom * sbv_y;

				for (int sp = 0; sp < nos; sp++) {
					const int N_sp = pred_cache.nbas_rad[ sp ];
					if ((N_sp == 0) || (use_bitmask && !(bmask & (uint64_t{1} << sp))))
						continue;
					const size_t boff = (size_t)pred_cache.bond_off[ sp ];
					const std::complex<double> *src = sbv_atom + boff;
					double *dst_re = sbv_re_atom.data() + boff;
					double *dst_im = sbv_im_atom.data() + boff;
					for (int n_loc = 0; n_loc < N_sp; n_loc++) {
						for (int h = 0; h < n_harmonics; h++) {
							const std::complex<double> & z = src[ n_loc * n_harmonics + h ];
							dst_re[ h * N_sp + n_loc ] = z.real();
							dst_im[ h * N_sp + n_loc ] = z.imag();
						}
					}
				}

				for (int sa = 0; sa < nos; sa++) {

					const int Na = pred_cache.nbas_rad[ sa ];
					if ((Na == 0) || (use_bitmask && !(bmask & (uint64_t{1} << sa))))
						continue;

					const double *va_re = sbv_re_atom.data() + (size_t)pred_cache.bond_off[ sa ];
					const double *va_im = sbv_im_atom.data() + (size_t)pred_cache.bond_off[ sa ];

					for (int sb = sa; sb < nos; sb++) {

						const int Nb = pred_cache.nbas_rad[ sb ];
						if ((Nb == 0) || (use_bitmask && !(bmask & (uint64_t{1} << sb))))
							continue;

						const int pid    = b2_pair_block_id( sa, sb, nos );
						const int ppos   = pair_atom_pos[ (size_t)sl * n_pairs + pid ][ j ];
						const bool is_d  = (sa == sb);
						const int K_pair = is_d ? (Na * (Na + 1) / 2) : (Na * Nb);
						const double *vb_re = sbv_re_atom.data() + (size_t)pred_cache.bond_off[ sb ];
						const double *vb_im = sbv_im_atom.data() + (size_t)pred_cache.bond_off[ sb ];

						for (int lo = 0; lo < n_l; lo++) {

							const B3CanonPlan::LOutGroup & grp = cplan.groups[ lo ];
							const size_t idx = ((size_t)sl * n_pairs + pid) * n_l + lo;
							const size_t atom_stride = (size_t)grp.n_g * (size_t)K_pair * (size_t)grp.n_ch;

							build_b3_canon_m_atom_lo(
								grp, Na, Nb, is_d, va_re, va_im, vb_re, vb_im,
								M_pair_ptr + m_pair_off[ idx ] + (size_t)ppos * atom_stride
							);
						}
					}
				}
			}


			#ifdef CXF_PROFILE_ENVS_STRUC
				PK_PRAGMA_OMP_PRIMARY
				{
					tp_mc = omp_get_wtime();
				}
			#endif


			// Step 2: Parallel real-folded SBFD pre-packing
			PK_PRAGMA_OMP( "omp for schedule(dynamic, 4)" )
			for (int t = 0; t < n_pack_atoms; t++) {

				const int s        = pack_sbfd_atoms[ t ].s;
				const int j        = pack_sbfd_atoms[ t ].j;
				const int atom     = struc.m_atom_indices[ s ][ j ];
				const size_t fbase = (size_t)force_start[ atom ];
				const size_t base  = (size_t)(sp_idx.c_struc[ s ] + j) * (size_t)nos;

				for (int sp = 0; sp < nos; sp++) {
					const int n_k  = sp_idx.count( s, j, sp );
					const int N_sp = pred_cache.nbas_rad[ sp ];
					if ((n_k == 0) || (N_sp == 0))
						continue;
					double *dst_sp = sbfd_packed + sbfd_slot_off[ base + (size_t)sp ];
					pack_b3_sbfd_atom_sp(
						sbfd, sbfd_y, fbase, pred_cache.bond_off[ sp ], N_sp, lmax,
						sp_idx.data( s, j, sp ), n_k, dst_sp
					);
				}
			}


			#ifdef CXF_PROFILE_ENVS_STRUC
				PK_PRAGMA_OMP_PRIMARY
				{
					tp2 = omp_get_wtime();
				}
			#endif


			// Step 3: Unified (strip, sp_out) tasks — zero-copy M_pair, 100% stacked BLAS-3
			PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
			for (int t = 0; t < n_tasks; t++) {

				const SpTask & tk = tasks[ t ];
				const int s       = tk.s;
				const int sl      = s - s_begin;
				const int i0      = tk.i0;
				const int ib      = tk.ib;
				const int sp_out  = tk.sp_out;
				const int g_i0    = c_sparse[ s ] + i0;
				const B3PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
				const int n_sp    = slot.cached_n_sparse[ s ];
				const int n_st    = slot.cached_n_struc[ s ];
				const int N_out   = pred_cache.nbas_rad[ sp_out ];
				const int nbv_out = N_out * n_harmonics;
				const size_t ibN_out = (size_t)ib * (size_t)N_out;

				const double *ini_ptr = inv_ni[ s ].data() + i0;
				const double *dot_s   = dot_ptr + slot.cached_dot_off[ s ];

				// Commit energy exactly once per strip (in the sp_out == 0 task)
				if (sp_out == 0) {
					alignas(64) double e_acc[ kEnvsStrucMaxIB ];
					std::memset( e_acc, 0, (size_t)ib * sizeof(double) );
					for (int j = 0; j < n_st; j++) {
						if (!slot.cached_valid_atom[ s ][ j ])
							continue;
						const double *dcol = dot_s + (size_t)j * n_sp + i0;
						accum_atom_energy_strip( ini_ptr, dcol, inv_nj[ s ][ j ], sig_sq, power, ib, e_acc );
					}
					double *dst_e = kern_ptr + g_i0;
					for (int r = 0; r < ib; r++)
						dst_e[ r ] += e_acc[ r ];
				}

				const std::vector<int> & sp_atoms = sp_valid_atoms[ (size_t)sl * nos + sp_out ];
				const int n_sp_atoms = (int)sp_atoms.size();

				if (n_sp_atoms == 0)
					continue;

				bool has_G = false;


				// Stage 1: Loop over partner pairs (sa <= sb) — 1 unified stacked DGEMM per (pid, lo)
				if (N_out > 0) {

					int tri_off_out[ 64 ];
					for (int a = 0; a < N_out; a++)
						tri_off_out[ a ] = a * N_out - (a * (a - 1)) / 2;

					for (int pid = 0; pid < n_pairs; pid++) {

						const PairDispatch & pd = pair_disp[ (size_t)sp_out * n_pairs + pid ];
						const B3PredCache::TripletBlock & tb = sc.blocks[ pd.b ];
						const int mb = (int)tb.e_rows.size();

						if (mb == 0)
							continue;

						const std::vector<int> & pa_vec = pair_atoms[ (size_t)sl * n_pairs + pid ];
						const int n_pa = (int)pa_vec.size();

						if (n_pa == 0)
							continue;

						int r0 = i0, mr = ib;
						if (mb < n_sp) {
							const auto it0 = std::lower_bound( tb.e_rows.begin(), tb.e_rows.end(), i0 );
							const auto it1 = std::lower_bound( it0, tb.e_rows.end(), i0 + ib );
							r0 = (int)(it0 - tb.e_rows.begin());
							mr = (int)(it1 - it0);
							if (mr == 0)
								continue;
						}

						// Intersect sp_atoms with pair_atoms[ s ][ pid ]
						const std::vector<int> & ppos_map = pair_atom_pos[ (size_t)sl * n_pairs + pid ];
						sub_ppos.clear();
						sub_spos.clear();
						for (int spos = 0; spos < n_sp_atoms; spos++) {
							const int pp = ppos_map[ sp_atoms[ spos ] ];
							if (pp >= 0) {
								sub_ppos.push_back( pp );
								sub_spos.push_back( spos );
							}
						}

						const int n_sub = (int)sub_spos.size();

						if (n_sub == 0)
							continue;

						if (!has_G) {
							for (int lo = 0; lo < n_l; lo++) {
								const size_t need_gl = ibN_out * (size_t)(2 * lo + 1) * (size_t)n_sp_atoms;
								if (G_lo_buf[ lo ].size() < need_gl)
									G_lo_buf[ lo ].resize( need_gl );
								std::memset( G_lo_buf[ lo ].data(), 0, need_gl * sizeof(double) );
							}
							has_G = true;
						}

						if (mr < ib) {
							local_rows.resize( mr );
							for (int rr = 0; rr < mr; rr++)
								local_rows[ rr ] = tb.e_rows[ r0 + rr ] - i0;
						}

						const int *loc_r = (mr < ib) ? local_rows.data() : nullptr;

						const B3PredCache::BlockMeta & bm = pred_cache.block_meta[ pd.b ];
						const int n_tri    = bm.n_tri;
						const int Na       = pred_cache.nbas_rad[ pd.sa ];
						const int Nb       = pred_cache.nbas_rad[ pd.sb ];
						const int K_tri_a  = Na * (Na + 1) / 2;
						const int K_tri_b  = Nb * (Nb + 1) / 2;
						const int K_pair   = pd.is_diag ? K_tri_a : (Na * Nb);
						const size_t mrN   = (size_t)mr * (size_t)N_out;
						const bool zero_copy_M = (n_sub == n_pa);
						const bool direct_G    = ((mr == ib) && (n_sub == n_sp_atoms));

						for (int lo = 0; lo < n_l; lo++) {

							const B3CanonPlan::LOutGroup & grp = cplan.groups[ lo ];
							const int n_g  = grp.n_g;
							const int n_ch = grp.n_ch;

							if (n_g == 0)
								continue;

							const int K_grp     = n_g * K_pair;
							const int n_rhs     = n_ch * n_sub;
							const size_t e_need = mrN * (size_t)K_grp;
							if (E_grp_buf.size() < e_need)
								E_grp_buf.resize( e_need );

							#ifdef CXF_PROFILE_ENVS_STRUC
								const double q0 = omp_get_wtime();
							#endif

							// Pack merged E_grp ((mr*N_out) x (n_g*K_pair)) directly from E_sub_T
							if (pd.mcase == 0) {
								// Shape 0: merged T0 + T1 + T2 (K_pair = K_tri_a, Na = Nb = N_out)
								std::memset( E_grp_buf.data(), 0, e_need * sizeof(double) );
								const std::vector<int> & l0 = grp.l_idx_for_term[ 0 ];
								const std::vector<int> & l1 = grp.l_idx_for_term[ 1 ];
								const std::vector<int> & l2 = grp.l_idx_for_term[ 2 ];
								for (int g = 0; g < n_g; g++) {
									const int cb0 = l0[ g ] * n_tri;
									const int cb1 = l1[ g ] * n_tri;
									const int cb2 = l2[ g ] * n_tri;
									double *dst_g = E_grp_buf.data() + (size_t)(g * K_tri_a) * mrN;
									for (int rr0 = 0; rr0 < mr; rr0 += 8) {
										const int rb = std::min( 8, mr - rr0 );
										const double *s0[ 8 ], *s1[ 8 ], *s2[ 8 ];
										for (int k = 0; k < rb; k++) {
											const double *col = tb.E_sub_T.col( r0 + rr0 + k ).data();
											s0[ k ] = col + cb0;
											s1[ k ] = col + cb1;
											s2[ k ] = col + cb2;
										}
										int u = 0;
										for (int a = 0; a < N_out; a++) {
											for (int b_ = a; b_ < N_out; b_++) {
												for (int c = b_; c < N_out; c++, u++) {
													double *d0 = dst_g + (size_t)(tri_off_out[ b_ ] + (c - b_)) * mrN
															   + (size_t)a * mr + rr0;
													double *d1 = dst_g + (size_t)(tri_off_out[ a ] + (c - a)) * mrN
															   + (size_t)b_ * mr + rr0;
													double *d2 = dst_g + (size_t)(tri_off_out[ a ] + (b_ - a)) * mrN
															   + (size_t)c * mr + rr0;
													for (int k = 0; k < rb; k++) {
														d0[ k ] += s0[ k ][ u ];
														d1[ k ] += s1[ k ][ u ];
														d2[ k ] += s2[ k ][ u ];
													}
												}
											}
										}
									}
								}
							} else if (pd.mcase == 1) {
								// Shape 2 Term 0 (K_pair = K_tri_a, s1 = sp_out < s2 = s3 = sa)
								const std::vector<int> & l0 = grp.l_idx_for_term[ 0 ];
								for (int g = 0; g < n_g; g++) {
									const int cb0 = l0[ g ] * n_tri;
									double *dst_g = E_grp_buf.data() + (size_t)(g * K_tri_a) * mrN;
									for (int rr0 = 0; rr0 < mr; rr0 += 8) {
										const int rb = std::min( 8, mr - rr0 );
										const double *s0[ 8 ];
										for (int k = 0; k < rb; k++)
											s0[ k ] = tb.E_sub_T.col( r0 + rr0 + k ).data() + cb0;
										for (int a = 0; a < N_out; a++) {
											const int u_base  = a * K_tri_a;
											const size_t roff = (size_t)a * mr + rr0;
											for (int p = 0; p < K_tri_a; p++) {
												double *d   = dst_g + (size_t)p * mrN + roff;
												const int u = u_base + p;
												for (int k = 0; k < rb; k++)
													d[ k ] = s0[ k ][ u ];
											}
										}
									}
								}
							} else if (pd.mcase == 2) {
								// Shape 1 Term 2 (K_pair = K_tri_a, s1 = s2 = sa < s3 = sp_out)
								const std::vector<int> & l2 = grp.l_idx_for_term[ 2 ];
								for (int g = 0; g < n_g; g++) {
									const int cb2 = l2[ g ] * n_tri;
									double *dst_g = E_grp_buf.data() + (size_t)(g * K_tri_a) * mrN;
									for (int rr0 = 0; rr0 < mr; rr0 += 8) {
										const int rb = std::min( 8, mr - rr0 );
										const double *s2[ 8 ];
										for (int k = 0; k < rb; k++)
											s2[ k ] = tb.E_sub_T.col( r0 + rr0 + k ).data() + cb2;
										for (int p = 0; p < K_tri_a; p++) {
											const int u_base = p * N_out;
											double *dp = dst_g + (size_t)p * mrN + rr0;
											for (int c = 0; c < N_out; c++) {
												double *d   = dp + (size_t)c * mr;
												const int u = u_base + c;
												for (int k = 0; k < rb; k++)
													d[ k ] = s2[ k ][ u ];
											}
										}
									}
								}
							} else if (pd.mcase == 3) {
								// Shape 1 merged T0 + T1 (K_pair = Na * Nb, Na = N_out, zero memset)
								const std::vector<int> & l0 = grp.l_idx_for_term[ 0 ];
								const std::vector<int> & l1 = grp.l_idx_for_term[ 1 ];
								for (int g = 0; g < n_g; g++) {
									const int cb0 = l0[ g ] * n_tri;
									const int cb1 = l1[ g ] * n_tri;
									double *dst_g = E_grp_buf.data() + (size_t)(g * K_pair) * mrN;
									for (int rr0 = 0; rr0 < mr; rr0 += 8) {
										const int rb = std::min( 8, mr - rr0 );
										const double *s0[ 8 ], *s1[ 8 ];
										for (int k = 0; k < rb; k++) {
											const double *col = tb.E_sub_T.col( r0 + rr0 + k ).data();
											s0[ k ] = col + cb0;
											s1[ k ] = col + cb1;
										}
										int p_ab = 0;
										for (int a = 0; a < N_out; a++) {
											const size_t roff_a = (size_t)a * mr + rr0;
											for (int b_ = a; b_ < N_out; b_++, p_ab++) {
												const int u_base = p_ab * Nb;
												if (a == b_) {
													for (int c = 0; c < Nb; c++) {
														double *d   = dst_g + (size_t)(a * Nb + c) * mrN + roff_a;
														const int u = u_base + c;
														for (int k = 0; k < rb; k++)
															d[ k ] = s0[ k ][ u ] + s1[ k ][ u ];
													}
												} else {
													const size_t roff_b = (size_t)b_ * mr + rr0;
													for (int c = 0; c < Nb; c++) {
														double *d0  = dst_g + (size_t)(b_ * Nb + c) * mrN + roff_a;
														double *d1  = dst_g + (size_t)(a * Nb + c) * mrN + roff_b;
														const int u = u_base + c;
														for (int k = 0; k < rb; k++) {
															d0[ k ] = s0[ k ][ u ];
															d1[ k ] = s1[ k ][ u ];
														}
													}
												}
											}
										}
									}
								}
							} else if (pd.mcase == 4) {
								// Shape 2 merged T1 + T2 (K_pair = Na * Nb, Nb = N_out, zero memset)
								const std::vector<int> & l1 = grp.l_idx_for_term[ 1 ];
								const std::vector<int> & l2 = grp.l_idx_for_term[ 2 ];
								for (int g = 0; g < n_g; g++) {
									const int cb1 = l1[ g ] * n_tri;
									const int cb2 = l2[ g ] * n_tri;
									double *dst_g = E_grp_buf.data() + (size_t)(g * K_pair) * mrN;
									for (int rr0 = 0; rr0 < mr; rr0 += 8) {
										const int rb = std::min( 8, mr - rr0 );
										const double *s1[ 8 ], *s2[ 8 ];
										for (int k = 0; k < rb; k++) {
											const double *col = tb.E_sub_T.col( r0 + rr0 + k ).data();
											s1[ k ] = col + cb1;
											s2[ k ] = col + cb2;
										}
										for (int a = 0; a < Na; a++) {
											const int u_base = a * K_tri_b;
											const int aNb    = a * N_out;
											int p_bc = 0;
											for (int b_ = 0; b_ < N_out; b_++) {
												const size_t roff_b = (size_t)b_ * mr + rr0;
												for (int c = b_; c < N_out; c++, p_bc++) {
													const int u = u_base + p_bc;
													if (b_ == c) {
														double *d = dst_g + (size_t)(aNb + b_) * mrN + roff_b;
														for (int k = 0; k < rb; k++)
															d[ k ] = s1[ k ][ u ] + s2[ k ][ u ];
													} else {
														double *d1 = dst_g + (size_t)(aNb + c) * mrN + roff_b;
														double *d2 = dst_g + (size_t)(aNb + b_) * mrN
																   + (size_t)c * mr + rr0;
														for (int k = 0; k < rb; k++) {
															d1[ k ] = s1[ k ][ u ];
															d2[ k ] = s2[ k ][ u ];
														}
													}
												}
											}
										}
									}
								}
							} else if (pd.mcase == 5) {
								// Shape 3 Term 0 (K_pair = Na * Nb, s1 = sp_out < s2 = sa < s3 = sb)
								const std::vector<int> & l0 = grp.l_idx_for_term[ 0 ];
								for (int g = 0; g < n_g; g++) {
									const int cb0 = l0[ g ] * n_tri;
									double *dst_g = E_grp_buf.data() + (size_t)(g * K_pair) * mrN;
									for (int rr0 = 0; rr0 < mr; rr0 += 8) {
										const int rb = std::min( 8, mr - rr0 );
										const double *s0[ 8 ];
										for (int k = 0; k < rb; k++)
											s0[ k ] = tb.E_sub_T.col( r0 + rr0 + k ).data() + cb0;
										for (int a = 0; a < N_out; a++) {
											const int u_base  = a * K_pair;
											const size_t roff = (size_t)a * mr + rr0;
											for (int p = 0; p < K_pair; p++) {
												double *d   = dst_g + (size_t)p * mrN + roff;
												const int u = u_base + p;
												for (int k = 0; k < rb; k++)
													d[ k ] = s0[ k ][ u ];
											}
										}
									}
								}
							} else if (pd.mcase == 6) {
								// Shape 3 Term 1 (K_pair = Na * Nb, s1 = sa < s2 = sp_out < s3 = sb)
								const std::vector<int> & l1 = grp.l_idx_for_term[ 1 ];
								for (int g = 0; g < n_g; g++) {
									const int cb1 = l1[ g ] * n_tri;
									double *dst_g = E_grp_buf.data() + (size_t)(g * K_pair) * mrN;
									for (int rr0 = 0; rr0 < mr; rr0 += 8) {
										const int rb = std::min( 8, mr - rr0 );
										const double *s1[ 8 ];
										for (int k = 0; k < rb; k++)
											s1[ k ] = tb.E_sub_T.col( r0 + rr0 + k ).data() + cb1;
										for (int a = 0; a < Na; a++) {
											for (int b_ = 0; b_ < N_out; b_++) {
												const int u_base  = (a * N_out + b_) * Nb;
												const size_t roff = (size_t)b_ * mr + rr0;
												for (int c = 0; c < Nb; c++) {
													double *d   = dst_g + (size_t)(a * Nb + c) * mrN + roff;
													const int u = u_base + c;
													for (int k = 0; k < rb; k++)
														d[ k ] = s1[ k ][ u ];
												}
											}
										}
									}
								}
							} else {
								// Shape 3 Term 2 (K_pair = Na * Nb, s1 = sa < s2 = sb < s3 = sp_out)
								const std::vector<int> & l2 = grp.l_idx_for_term[ 2 ];
								for (int g = 0; g < n_g; g++) {
									const int cb2 = l2[ g ] * n_tri;
									double *dst_g = E_grp_buf.data() + (size_t)(g * K_pair) * mrN;
									for (int rr0 = 0; rr0 < mr; rr0 += 8) {
										const int rb = std::min( 8, mr - rr0 );
										const double *s2[ 8 ];
										for (int k = 0; k < rb; k++)
											s2[ k ] = tb.E_sub_T.col( r0 + rr0 + k ).data() + cb2;
										for (int p = 0; p < K_pair; p++) {
											const int u_base = p * N_out;
											double *dp = dst_g + (size_t)p * mrN + rr0;
											for (int c = 0; c < N_out; c++) {
												double *d   = dp + (size_t)c * mr;
												const int u = u_base + c;
												for (int k = 0; k < rb; k++)
													d[ k ] = s2[ k ][ u ];
											}
										}
									}
								}
							}

							#ifdef CXF_PROFILE_ENVS_STRUC
								const double q1 = omp_get_wtime();
								my_pe += (q1 - q0);
								my_zc_t++;
							#endif

							// Zero-copy M_pair when n_sub == n_pa; else contiguous L3 memcpy of matching atoms
							const size_t mp_idx  = ((size_t)sl * n_pairs + pid) * n_l + lo;
							const double *mp_src = M_pair_ptr + m_pair_off[ mp_idx ];
							const double *M_ptr  = mp_src;

							if (!zero_copy_M) {
								const size_t atom_stride = (size_t)K_grp * (size_t)n_ch;
								const size_t m_need      = atom_stride * (size_t)n_sub;
								if (M_buf.size() < m_need)
									M_buf.resize( m_need );
								const size_t atom_bytes = atom_stride * sizeof(double);
								for (int u = 0; u < n_sub; u++)
									std::memcpy(
										M_buf.data() + (size_t)u * atom_stride,
										mp_src + (size_t)sub_ppos[ u ] * atom_stride,
										atom_bytes
									);
								M_ptr = M_buf.data();
							}
							#ifdef CXF_PROFILE_ENVS_STRUC
								else
									my_zc_h++;
								const double q2 = omp_get_wtime();
								my_gm += (q2 - q1);
							#endif

							Eigen::Map<const Eigen::MatrixXd> Em( E_grp_buf.data(), mr * N_out, K_grp );
							Eigen::Map<const Eigen::MatrixXd> Mm( M_ptr, K_grp, n_rhs );
							double *Gl_ptr = G_lo_buf[ lo ].data();

							if (direct_G) {

								Eigen::Map<Eigen::MatrixXd> Gl_map( Gl_ptr, ib * N_out, n_rhs );
								Gl_map.noalias() += Em * Mm;

								#ifdef CXF_PROFILE_ENVS_STRUC
									const double q3 = omp_get_wtime();
									my_s1  += (q3 - q2);
									my_fl1 += 2.0 * (double)(mr * N_out) * K_grp * n_rhs;
								#endif

							} else {

								const size_t r_need = mrN * (size_t)n_rhs;
								if (R_buf.size() < r_need)
									R_buf.resize( r_need );
								Eigen::Map<Eigen::MatrixXd> Rm( R_buf.data(), mr * N_out, n_rhs );
								Rm.noalias() = Em * Mm;

								#ifdef CXF_PROFILE_ENVS_STRUC
									const double q3 = omp_get_wtime();
									my_s1  += (q3 - q2);
									my_fl1 += 2.0 * (double)(mr * N_out) * K_grp * n_rhs;
								#endif

								b3_accum_stacked_R_to_Gl(
									R_buf.data(), mr, ib, N_out, n_ch,
									sub_spos.data(), n_sub, loc_r, Gl_ptr
								);

								#ifdef CXF_PROFILE_ENVS_STRUC
									my_ag += (omp_get_wtime() - q3);
								#endif
							}
						} // end lo loop
					} // end pid loop
				} // end if (N_out > 0)


				// Stage 2: G_atom * SBFD -> lock-free neighbor scatter + single tiny central/stress commit
				const size_t sp_ib = (size_t)n_sp_atoms * (size_t)ib;

				if (sp_c1.size() < sp_ib) {
					sp_c1.resize( sp_ib );
					sp_c2.resize( sp_ib );
					sp_a0.resize( sp_ib );
					sp_a1.resize( sp_ib );
					sp_a2.resize( sp_ib );
				}

				std::memset( sp_a0.data(), 0, sp_ib * sizeof(double) );
				std::memset( sp_a1.data(), 0, sp_ib * sizeof(double) );
				std::memset( sp_a2.data(), 0, sp_ib * sizeof(double) );

				alignas(64) double s_acc[ 6 * kEnvsStrucMaxIB ];

				#ifdef PK_XFLARE_STRESS
					std::memset( s_acc, 0, sizeof(s_acc) );
				#endif

				if (has_G) {
					const size_t g_atom_need = (size_t)ib * (size_t)nbv_out;
					if (G_atom_buf.size() < g_atom_need)
						G_atom_buf.resize( g_atom_need );
				}

				const bool packed_sbfd = (use_packed_sbfd[ s ] != 0);

				for (int pos = 0; pos < n_sp_atoms; pos++) {

					const int ja         = sp_atoms[ pos ];
					const int n_k        = sp_idx.count( s, ja, sp_out );
					const int *neigh_k   = sp_idx.data( s, ja, sp_out );
					const int n_cols_fd  = 3 * n_k;
					const size_t fd_need = (size_t)ib * (size_t)n_cols_fd;

					if (fd_sp_buf.size() < fd_need)
						fd_sp_buf.resize( fd_need );

					// c1, c2 for atom ja (energy already handled by sp_out == 0)
					const double *dcol = dot_s + (size_t)ja * n_sp + i0;
					double *c1p        = sp_c1.data() + (size_t)pos * ib;
					double *c2p        = sp_c2.data() + (size_t)pos * ib;

					compute_atom_c1_c2( ini_ptr, dcol, inv_nj[ s ][ ja ], sig_sq, power, ib, c1p, c2p );

					if (has_G) {

						#ifdef CXF_PROFILE_ENVS_STRUC
							const double ps2 = omp_get_wtime();
						#endif

						for (int lo = 0; lo < n_l; lo++) {
							const int n_ch     = 2 * lo + 1;
							const size_t chunk = ibN_out * (size_t)n_ch;
							const double *src  = G_lo_buf[ lo ].data() + (size_t)pos * chunk;
							double *dst        = G_atom_buf.data() + (size_t)(lo * lo) * ibN_out;
							std::memcpy( dst, src, chunk * sizeof(double) );
						}

						const double *sbfd_sp_ptr = nullptr;

						if (packed_sbfd) {
							const size_t slot_idx = (size_t)(sp_idx.c_struc[ s ] + ja) * (size_t)nos + (size_t)sp_out;
							sbfd_sp_ptr = sbfd_packed + sbfd_slot_off[ slot_idx ];
						} else {
							const size_t loc_need = (size_t)nbv_out * (size_t)n_cols_fd;
							if (sbfd_local_buf.size() < loc_need)
								sbfd_local_buf.resize( loc_need );
							const int atom = struc.m_atom_indices[ s ][ ja ];
							pack_b3_sbfd_atom_sp(
								sbfd, sbfd_y, (size_t)force_start[ atom ],
								pred_cache.bond_off[ sp_out ], N_out, lmax,
								neigh_k, n_k, sbfd_local_buf.data()
							);
							sbfd_sp_ptr = sbfd_local_buf.data();
						}

						Eigen::Map<const Eigen::MatrixXd> G_atom_map( G_atom_buf.data(), ib, nbv_out );
						Eigen::Map<const Eigen::MatrixXd> SBFD_map( sbfd_sp_ptr, nbv_out, n_cols_fd );
						Eigen::Map<Eigen::MatrixXd> fd_map( fd_sp_buf.data(), ib, n_cols_fd );

						fd_map.noalias() = G_atom_map * SBFD_map;

						#ifdef CXF_PROFILE_ENVS_STRUC
							my_s2  += (omp_get_wtime() - ps2);
							my_fl2 += 2.0 * (double)ib * nbv_out * n_cols_fd;
						#endif
					}

					#ifdef CXF_PROFILE_ENVS_STRUC
						const double psc = omp_get_wtime();
					#endif

					// Neighbor forces for sp_out != s are disjoint from central-atom (species s) commits;
					// only sp_out == s shares species-s columns with commit_batch_central_forces().
					PaddedSpinLock *neigh_lock = (sp_out == s) ? &strip_locks[ tk.strip_id ] : nullptr;

					scatter_atom_sp_fd_strip(
						fd_sp_buf.data(), has_G, c1p, c2p,
						struc, s, ja, neigh_k, n_k, g_i0, ib,
						kern_ptr, ld_K,
						sp_a0.data() + (size_t)pos * ib,
						sp_a1.data() + (size_t)pos * ib,
						sp_a2.data() + (size_t)pos * ib,
						s_acc, neigh_lock
					);

					#ifdef CXF_PROFILE_ENVS_STRUC
						my_sc += (omp_get_wtime() - psc);
					#endif
				}

				// Single ~3 us locked commit of central-atom forces & stress for this strip
				#ifdef CXF_PROFILE_ENVS_STRUC
					const double psc_e = omp_get_wtime();
				#endif

				strip_locks[ tk.strip_id ].lock();

				commit_batch_central_forces(
					sp_atoms.data(), n_sp_atoms, struc, s, g_i0, ib,
					sp_a0.data(), sp_a1.data(), sp_a2.data(),
					kern_ptr, ld_K, nullptr
				);

				#ifdef PK_XFLARE_STRESS
					for (int c = 0; c < 6; c++) {
						const double * __restrict sc_p = s_acc + (size_t)c * kEnvsStrucMaxIB;
						double * __restrict dst_s = kern_ptr + (size_t)(stress_base + c) * ld_K + g_i0;
						for (int r = 0; r < ib; r++)
							dst_s[ r ] -= sc_p[ r ] * vol_inv;
					}
				#else
					UNUSED( stress_base );
					UNUSED( vol_inv );
				#endif

				strip_locks[ tk.strip_id ].unlock();

				#ifdef CXF_PROFILE_ENVS_STRUC
					my_sc += (omp_get_wtime() - psc_e);
				#endif
			}

			#ifdef CXF_PROFILE_ENVS_STRUC
				prof_pe[ tid ]   = my_pe;
				prof_gm[ tid ]   = my_gm;
				prof_s1[ tid ]   = my_s1;
				prof_ag[ tid ]   = my_ag;
				prof_s2[ tid ]   = my_s2;
				prof_sc[ tid ]   = my_sc;
				prof_fl1[ tid ]  = my_fl1;
				prof_fl2[ tid ]  = my_fl2;
				prof_zc_h[ tid ] = my_zc_h;
				prof_zc_t[ tid ] = my_zc_t;
			#endif
		}


		#ifdef CXF_PROFILE_ENVS_STRUC
			const double tp3 = omp_get_wtime();
			tot_setup    += (tp1 - tp0);
			tot_buildM   += (tp_mc - tp1);
			tot_packSBFD += (tp2 - tp_mc);
			tot_work     += (tp3 - tp2);
			tot_strips   += (int)strips.size();
			tot_tasks    += n_tasks;

			double p_pe = 0.0, p_gm = 0.0, p_s1 = 0.0, p_ag = 0.0, p_s2 = 0.0, p_sc = 0.0;
			double p_min = 1e30, p_max = 0.0;
			for (int tid = 0; tid < use_threads; tid++) {
				p_pe      += prof_pe[ tid ];
				p_gm      += prof_gm[ tid ];
				p_s1      += prof_s1[ tid ];
				p_ag      += prof_ag[ tid ];
				p_s2      += prof_s2[ tid ];
				p_sc      += prof_sc[ tid ];
				tot_fl_s1 += prof_fl1[ tid ];
				tot_fl_s2 += prof_fl2[ tid ];
				tot_zc_h  += prof_zc_h[ tid ];
				tot_zc_t  += prof_zc_t[ tid ];
				const double thr_t = prof_pe[ tid ] + prof_gm[ tid ] + prof_s1[ tid ]
								   + prof_ag[ tid ] + prof_s2[ tid ] + prof_sc[ tid ];
				if (thr_t < p_min)
					p_min = thr_t;
				if (thr_t > p_max)
					p_max = thr_t;
			}
			tot_pe  += p_pe / use_threads;
			tot_gm  += p_gm / use_threads;
			tot_s1  += p_s1 / use_threads;
			tot_ag  += p_ag / use_threads;
			tot_s2  += p_s2 / use_threads;
			tot_sc  += p_sc / use_threads;
			tot_min += p_min;
			tot_max += p_max;
		#endif

	} // end pass loop


	#ifdef CXF_PROFILE_ENVS_STRUC
		const double s1_tf  = (tot_s1 > 0.0) ? (tot_fl_s1 / tot_s1 * 1e-12) : 0.0;
		const double s2_tf  = (tot_s2 > 0.0) ? (tot_fl_s2 / tot_s2 * 1e-12) : 0.0;
		const double zc_pct = (tot_zc_t > 0) ? (100.0 * (double)tot_zc_h / tot_zc_t) : 0.0;
		std::printf( "  B3EnvsStruc: setup=%.2f  buildM=%.2f  packSBFD=%.2f  bond+scat=%.2f ms (passes=%d, strips=%d, tasks=%d)\n",
			tot_setup * 1e3, tot_buildM * 1e3, tot_packSBFD * 1e3, tot_work * 1e3, n_passes, tot_strips, tot_tasks );
		std::printf( "    B3 split: avg[ prepE=%.2f  gathM=%.2f (zc=%.0f%%)  s1=%.2f (%.2f TF/s, %.0f GF)  accG=%.2f  s2=%.2f (%.2f TF/s)  scat=%.2f ]  thr[ min=%.2f  max=%.2f ] ms\n",
			tot_pe * 1e3, tot_gm * 1e3, zc_pct, tot_s1 * 1e3, s1_tf, tot_fl_s1 * 1e-9,
			tot_ag * 1e3, tot_s2 * 1e3, s2_tf, tot_sc * 1e3, tot_min * 1e3, tot_max * 1e3 );
	#endif
}





// -----------------------------------------------------------------------------
// 4. Shared NormalizedDotProduct envs_struc() dispatcher (Regimes 1 & 2)
// -----------------------------------------------------------------------------


// Validate per-species radial basis counts (m_nbas_rad[sp] >= 0; <= 64 for B3)
static bool has_valid_nbas_rad( const CXF_Descriptor *desc ) {

	const DescKind kind = parse_desc_kind( desc->m_descriptor_name );
	const std::vector<int> *pnbas     = nullptr;
	const std::vector<int> *psettings = nullptr;

	switch (kind) {
		case DescKind::B1: pnbas = &((const CXF_B1*)desc)->m_nbas_rad; psettings = &((const CXF_B1*)desc)->m_descriptor_settings; break;
		case DescKind::B2: pnbas = &((const CXF_B2*)desc)->m_nbas_rad; psettings = &((const CXF_B2*)desc)->m_descriptor_settings; break;
		case DescKind::B3: pnbas = &((const CXF_B3*)desc)->m_nbas_rad; psettings = &((const CXF_B3*)desc)->m_descriptor_settings; break;
		default: return false;
	}

	if (psettings->empty())
		return false;

	const int nos = (*psettings)[ 0 ];

	if ((nos <= 0) || ((int)pnbas->size() != nos))
		return false;

	for (int n : *pnbas) {
		if (n < 0)
			return false;
		if ((kind == DescKind::B3) && (n > 64))
			return false;
	}

	return true;
}




static bool is_single_kernel_supported( const CXF_SparseGP & gp, const int k ) {

	const int n_kernels = gp.m_n_kernels;

	if ((k < 0) || (k >= n_kernels))
		return false;

	if (((int)gp.m_kernels.size() < n_kernels) ||
		((int)gp.m_oaDescriptors.size() < n_kernels) ||
		((int)gp.m_sparse_descriptors.size() < n_kernels))
		return false;

	if ((gp.m_kernels[ k ] == nullptr) ||
		(strcmp_nocase( gp.m_kernels[ k ]->m_kernel_name.c_str(), "NormalizedDotProduct" ) != 0)) {
		return false;
	}

	if (get_ndp_power( gp.m_kernels[ k ] ) < 1)
		return false;

	if ((gp.m_oaDescriptors[ k ] == nullptr) ||
		(parse_desc_kind( gp.m_oaDescriptors[ k ]->m_descriptor_name ) == DescKind::Unknown)) {
		return false;
	}

	if (!has_valid_nbas_rad( gp.m_oaDescriptors[ k ] ))
		return false;

	return true;
}





static CPKLAMatrixD compute_ndp_envs_struc(
		const int kernel_idx,
		const CXF_ClusterDescriptor & envs,
		const DescCacheBase & cache,
		const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps,
		const int power,
		KernelDotSlot & slot,
		PredWorkspace & ws,
		const bool reuse_dot,
		CPKInstance & inst,
		const char *tag
) {

	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t0 = omp_get_wtime();
	#endif

	if (hyps.empty()) {
		inst.pkiprintf_err( "\ncompute_ndp_envs_struc(): Error: NormalizedDotProduct kernel has empty hyperparameter vector.\n\n" );
		PKABORT;
	}

	const int n_sparse_tot = envs.m_n_clusters;
	const int n_out        = 1 + 3 * struc.m_n_atoms + 6;
	CPKLAMatrixD kern_mat  = CPKLAMatrixD::Zero( inst, n_sparse_tot, n_out );

	const double sig_sq = hyps[ 0 ] * hyps[ 0 ];

	if ((n_sparse_tot == 0) || (struc.m_n_atoms == 0) || (sig_sq <= 0.0))
		return kern_mat;

	// Verify both structure and sparse counts before reusing cached dot_vals
	bool did_reuse = reuse_dot && slot.matches_structure( struc )
					&& (slot.cached_n_types == envs.m_n_types);

	if (did_reuse) {
		for (int s = 0; s < envs.m_n_types; s++) {
			if (slot.cached_n_sparse[ s ] != envs.m_n_clusters_by_type[ s ]) {
				did_reuse = false;
				break;
			}
		}
	}

	if (!did_reuse)
		dispatch_compute_dot_vals( inst, cache, struc, slot, ws );

	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t1 = omp_get_wtime();
	#endif

	if (slot.cached_total_dot == 0)
		return kern_mat;

	double *kern_ptr  = kern_mat.GetRawPointer_CM_RW();
	const size_t ld_K = (size_t)n_sparse_tot;

	switch (cache.kind) {

		case DescKind::B1:
			envs_struc_b1(
				inst, envs, static_cast<const B1PredCache &>( cache ), struc,
				slot, sig_sq, power, kern_ptr, ld_K, ws.V_buf, ws.W_buf
			);
			break;

		case DescKind::B2:
			envs_struc_b2(
				inst, envs, static_cast<const B2PredCache &>( cache ), struc,
				slot, sig_sq, power, kern_ptr, ld_K, ws.V_buf, ws.W_buf
			);
			break;

		case DescKind::B3:
			envs_struc_b3(
				inst, envs, static_cast<const B3PredCache &>( cache ), struc,
				slot, sig_sq, power, kern_ptr, ld_K, ws.V_buf, ws.W_buf, ws.S_buf
			);
			break;

		default:
			inst.pkiprintf_err( "\ncompute_ndp_envs_struc(): Error: Invalid DescKind in compute_ndp_envs_struc.\n\n" );
			PKABORT;
	}

	#ifdef CXF_PROFILE_ENVS_STRUC
		const double t2 = omp_get_wtime();
		std::printf( "EnvsStruc[ %s, k=%d, reuse=%d, n_sp=%d ]: total=%.2f ms | dot=%.2f  kern=%.2f\n",
			tag, kernel_idx, did_reuse ? 1 : 0, n_sparse_tot, (t2 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3 );
	#else
		UNUSED( kernel_idx );
		UNUSED( tag );
	#endif

	return kern_mat;
}




} // anonymous namespace





// =============================================================================
// 4. CXF_FastPredContext::Impl and Public Methods
// =============================================================================

struct CXF_FastPredContext::Impl {


	explicit Impl( CPKInstance & inst ) : m_IN( inst ), linv_cache( inst ), ws( inst ),
		adhoc_dot_slot( inst ) {
	}




	void clear_adhoc_envs( int k = -1 ) {

		if ((k >= 0) && (k < (int)adhoc_caches.size())) {
			adhoc_caches[ k ].reset();
			adhoc_envs_ptr[ k ]   = nullptr;
			adhoc_n_clusters[ k ] = 0;
		} else {
			adhoc_caches.clear();
			adhoc_envs_ptr.clear();
			adhoc_n_clusters.clear();
		}
		adhoc_dot_slot.invalidate();
	}




	void invalidate_sparse_cache( int k ) {

		if ((k >= 0) && (k < (int)desc_dirty.size())) {
			desc_dirty[ k ] = 1;
			ws.invalidate_dots( k );
		} else {
			std::fill( desc_dirty.begin(), desc_dirty.end(), uint8_t{ 1 } );
			ws.invalidate_dots( -1 );
		}
		linv_dirty = true;
	}




	void invalidate_linv_cache() {

		linv_dirty = true;
	}




	void invalidate_all() {

		std::fill( desc_dirty.begin(), desc_dirty.end(), uint8_t{ 1 } );
		linv_dirty = true;
		ws.invalidate_dots( -1 );
		clear_adhoc_envs( -1 );
	}




	void clear_caches() {

		linv_cache.clear();
		desc_caches.clear();
		desc_dirty.clear();
		linv_dirty = true;
		ws.invalidate_dots( -1 );
		clear_adhoc_envs( -1 );
	}




	void ensure_desc_cache_k( const CXF_SparseGP & gp, const int k ) {

		const int n_kernels = gp.m_n_kernels;
		ws.ensure_kernels( n_kernels );

		if ((int)desc_caches.size() != n_kernels) {
			desc_caches.clear();
			desc_caches.resize( n_kernels );
			desc_dirty.assign( n_kernels, 1 );
			desc_counts.assign( n_kernels, {} );
			linv_dirty = true;
		}

		// The counts catch sparse-set changes made without InvalidateEnvCaches()
		const DescKind want = parse_desc_kind( gp.m_oaDescriptors[ k ]->m_descriptor_name );
		if (!desc_dirty[ k ] && desc_caches[ k ] && (desc_caches[ k ]->kind == want) &&
			(desc_counts[ k ] == gp.m_sparse_descriptors[ k ].m_n_clusters_by_type))
			return;

		desc_caches[ k ] = nullptr; // Call destructor of old cache first to avoid memory peak
		desc_caches[ k ] = build_desc_cache( m_IN, gp.m_oaDescriptors[ k ], gp.m_sparse_descriptors[ k ] );
		desc_dirty[ k ]  = 0;
		desc_counts[ k ] = gp.m_sparse_descriptors[ k ].m_n_clusters_by_type;
		ws.invalidate_dots( k );
	}




	void ensure_desc_caches( const CXF_SparseGP & gp ) {

		const int n_kernels = gp.m_n_kernels;
		for (int k = 0; k < n_kernels; k++)
			ensure_desc_cache_k( gp, k );
	}




	void prepare_adhoc_envs(
			const CXF_SparseGP & gp,
			const int k,
			const CXF_ClusterDescriptor & new_envs
	) {

		#ifdef CXF_PROFILE_ENVS_STRUC
			const double t0 = omp_get_wtime();
		#endif

		const int n_kernels = gp.m_n_kernels;
		ws.ensure_kernels( n_kernels );

		if ((int)adhoc_caches.size() != n_kernels) {
			adhoc_caches.clear();
			adhoc_caches.resize( n_kernels );
			adhoc_envs_ptr.assign( n_kernels, nullptr );
			adhoc_n_clusters.assign( n_kernels, 0 );
		}

		adhoc_caches[ k ]     = nullptr; // Call destructor of old cache first to avoid memory peak
		adhoc_caches[ k ]     = build_desc_cache( m_IN, gp.m_oaDescriptors[ k ], new_envs );
		adhoc_envs_ptr[ k ]   = &new_envs;
		adhoc_n_clusters[ k ] = new_envs.m_n_clusters;
		adhoc_dot_slot.invalidate();

		#ifdef CXF_PROFILE_ENVS_STRUC
			const double t1 = omp_get_wtime();
			std::printf( "PrepareAdhoc[ k=%d, n_sp=%d ]: %.2f ms\n",
						k, new_envs.m_n_clusters, (t1 - t0) * 1e3 );
		#endif
	}




	void ensure_adhoc_cache(
			const CXF_SparseGP & gp,
			const int k,
			const CXF_ClusterDescriptor & new_envs
	) {

		const DescKind want = parse_desc_kind( gp.m_oaDescriptors[ k ]->m_descriptor_name );
		if ((k < (int)adhoc_caches.size()) &&
			adhoc_caches[ k ] &&
			(adhoc_caches[ k ]->kind == want) &&
			(adhoc_envs_ptr[ k ] == &new_envs) &&
			(adhoc_n_clusters[ k ] == new_envs.m_n_clusters)) {
			return;
		}
		prepare_adhoc_envs( gp, k, new_envs );
	}




	void ensure_linv_cache( const CXF_SparseGP & gp ) {

		const int n_kernels = gp.m_n_kernels;
		if (!linv_dirty && ((int)linv_cache.by_kernel.size() == n_kernels))
			return;
		linv_cache.build( gp.m_L_inv, gp.m_sparse_descriptors );
		linv_dirty = false;
	}


	/****************************************************************************/


	CPKInstance & m_IN;
	LInvSpeciesCache linv_cache;
	std::vector<std::unique_ptr<DescCacheBase>> desc_caches;
	PredWorkspace ws;

	std::vector<uint8_t> desc_dirty;
	std::vector<std::vector<int>> desc_counts; // per-species sparse counts each cache was built for
	bool linv_dirty = true;

	// Regime 2 ad-hoc caches (one slot per kernel) + isolated dot slot
	std::vector<std::unique_ptr<DescCacheBase>> adhoc_caches;
	std::vector<const CXF_ClusterDescriptor *> adhoc_envs_ptr;
	std::vector<int> adhoc_n_clusters;
	KernelDotSlot adhoc_dot_slot;
};







CXF_FastPredContext::CXF_FastPredContext( CPKInstance & inst ) : m_IN( inst ),
		m_impl( std::make_unique<Impl>( inst )) {
}




CXF_FastPredContext::~CXF_FastPredContext() = default;




// Copying creates a fresh, empty/dirty context (never deep-copies multi-GB caches)
CXF_FastPredContext::CXF_FastPredContext( const CXF_FastPredContext & other )
		: m_IN( other.m_IN ), m_impl( std::make_unique<Impl>( other.m_IN )) {
}




CXF_FastPredContext::CXF_FastPredContext( CXF_FastPredContext && other ) noexcept = default;




bool CXF_FastPredContext::is_supported( const CXF_SparseGP & gp ) {

	const int n_kernels = gp.m_n_kernels;

	if (n_kernels <= 0)
		return false;

	if (((int)gp.m_kernels.size() < n_kernels) ||
		((int)gp.m_oaDescriptors.size() < n_kernels) ||
		((int)gp.m_sparse_descriptors.size() < n_kernels))
		return false;

	for (int k = 0; k < n_kernels; k++) {

		if ((gp.m_kernels[ k ] == nullptr) || (strcmp_nocase( gp.m_kernels[ k ]->m_kernel_name.c_str(), "NormalizedDotProduct") != 0))
			return false;

		if (get_ndp_power( gp.m_kernels[ k ] ) < 1)
			return false;

		if ((gp.m_oaDescriptors[ k ] == nullptr) || (parse_desc_kind( gp.m_oaDescriptors[ k ]->m_descriptor_name ) == DescKind::Unknown))
			return false;

		if (!has_valid_nbas_rad( gp.m_oaDescriptors[ k ] ))
			return false;
	}

	return true;
}




void CXF_FastPredContext::invalidate_sparse_cache( int k ) {

	if (m_impl)
		m_impl->invalidate_sparse_cache( k );
}




void CXF_FastPredContext::invalidate_linv_cache() {

	if (m_impl)
		m_impl->invalidate_linv_cache();
}




void CXF_FastPredContext::invalidate_all() {

	if (m_impl)
		m_impl->invalidate_all();
}




void CXF_FastPredContext::clear_caches() {

	if (m_impl)
		m_impl->clear_caches();
}





std::vector<CPKLAVectorD> CXF_FastPredContext::compute_cluster_uncertainties(
		const CXF_SparseGP & gp,
		const CXF_Structure & structure
) {

	PK_TIMER_START_3( XFLARE_FNDP_CompUncertainties );

	if (!is_supported( gp )) {
		m_IN.pkiprintf_err( "\nCXF_FastPredContext::compute_cluster_uncertainties(): Error: Called on unsupported kernel/descriptor combination.\n\n" );
		PKABORT;
	}

	if (!m_impl)
		m_impl = std::make_unique<Impl>( m_IN );

	const int n_kernels = gp.m_n_kernels;

	if ((int)structure.m_descriptors.size() < n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_FastPredContext::compute_cluster_uncertainties(): Error: structure.m_descriptors has fewer entries than gp.m_n_kernels.\n\n" );
		PKABORT;
	}

	m_impl->ensure_desc_caches( gp );
	m_impl->ensure_linv_cache( gp );

	std::vector<CPKLAVectorD> variances;
	variances.reserve( n_kernels );

	for (int k = 0; k < n_kernels; k++) {

		#ifdef CXF_PROFILE_UNCERT
			const double t0 = omp_get_wtime();
		#endif

		const CXF_ClusterDescriptor & envs = gp.m_sparse_descriptors[ k ];
		const CXF_DescriptorValues & struc = structure.m_descriptors[ k ];
		const std::vector<double> & hyps = gp.m_kernels[ k ]->m_kernel_hyperparameters;

		if (hyps.empty()) {
			m_IN.pkiprintf_err( "\nCXF_FastPredContext::compute_cluster_uncertainties(): Error: NormalizedDotProduct kernel has empty hyperparameter vector.\n\n" );
			PKABORT;
		}

		const double sig_sq = hyps[ 0 ] * hyps[ 0 ];
		const int power = get_ndp_power( gp.m_kernels[ k ] );

		KernelDotSlot & slot = m_impl->ws.dot_slots[ k ];

		dispatch_compute_dot_vals( m_IN, *m_impl->desc_caches[ k ], struc, slot, m_impl->ws );

		#ifdef CXF_PROFILE_UNCERT
			const double t1 = omp_get_wtime();
		#endif

		variances.push_back( compute_uncertainties_from_dots(
			envs, struc, sig_sq, power, m_impl->linv_cache.by_kernel[ k ], slot, m_impl->ws, m_IN
		) );

		#ifdef CXF_PROFILE_UNCERT
			const double t2 = omp_get_wtime();
			std::printf( "Uncert[ k=%d ]: dot=%.2f ms  L_inv*K=%.2f ms  total=%.2f ms\n",
				k, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3 );
		#endif
	}

	PK_TIMER_STOP_3( XFLARE_FNDP_CompUncertainties );

	return variances;
}




void CXF_FastPredContext::predict_mean(
		const CXF_SparseGP & gp,
		CXF_Structure & test_structure,
		const bool reuse_dot
) {

	PK_TIMER_START_3( XFLARE_FNDP_EnvsStrucPredMean );

	if (!is_supported( gp )) {
		m_IN.pkiprintf_err( "\nCXF_FastPredContext::predict_mean(): Error: Called on unsupported kernel/descriptor combination.\n\n" );
		PKABORT;
	}

	if (!m_impl)
		m_impl = std::make_unique<Impl>( m_IN );

	const int n_kernels = gp.m_n_kernels;

	if ((int)test_structure.m_descriptors.size() < n_kernels) {
		m_IN.pkiprintf_err( "\nCXF_FastPredContext::predict_mean(): Error: test_structure.m_descriptors has fewer entries than gp.m_n_kernels.\n\n" );
		PKABORT;
	}

	m_impl->ensure_desc_caches( gp );

	const int n_atoms   = test_structure.m_noa;
	const int pred_size = 1 + 3 * n_atoms + 6;
	test_structure.m_mean_efs = CPKLAVectorD::Zero( m_IN, pred_size );

	double *pred_acc        = test_structure.m_mean_efs.GetRawPointer_RW();
	const double *alpha_ptr = gp.m_alpha.GetRawPointer_Const();
	const int alpha_len     = gp.m_alpha.GetDim();

	int alpha_offset = 0;

	for (int k = 0; k < n_kernels; k++) {

		const CXF_ClusterDescriptor & envs = gp.m_sparse_descriptors[ k ];
		const CXF_DescriptorValues & struc = test_structure.m_descriptors[ k ];

		if (struc.m_n_atoms != n_atoms) {
			m_IN.pkiprintf_err( "\nCXF_FastPredContext::predict_mean(): Error: Descriptor atom count mismatch with test_structure.m_noa.\n\n" );
			PKABORT;
		}

		if (alpha_offset + envs.m_n_clusters > alpha_len) {
			m_IN.pkiprintf_err( "\nCXF_FastPredContext::predict_mean(): Error: gp.m_alpha is smaller than total sparse cluster count.\n\n" );
			PKABORT;
		}

		accumulate_ndp_predict_mean(
			m_IN,
			k, envs, *m_impl->desc_caches[ k ], struc,
			gp.m_kernels[ k ]->m_kernel_hyperparameters,
			get_ndp_power( gp.m_kernels[ k ] ),
			alpha_ptr + alpha_offset,
			m_impl->ws.dot_slots[ k ], m_impl->ws,
			reuse_dot, pred_acc, pred_size
		);

		alpha_offset += envs.m_n_clusters;
	}

	PK_TIMER_STOP_3( XFLARE_FNDP_EnvsStrucPredMean );
}




CPKLAMatrixD CXF_FastPredContext::envs_struc_cached(
		const CXF_SparseGP & gp,
		const int k,
		const CXF_DescriptorValues & struc,
		const bool reuse_dot
) {

	PK_TIMER_START_3( XFLARE_FNDP_EnvsStruc );

	if (!is_single_kernel_supported( gp, k )) {
		m_IN.pkiprintf_err( "\nCXF_FastPredContext::envs_struc_cached(): Error: Called on unsupported kernel/descriptor index.\n\n" );
		PKABORT;
	}

	if (!m_impl)
		m_impl = std::make_unique<Impl>( m_IN );

	m_impl->ensure_desc_cache_k( gp, k );

	CPKLAMatrixD result = compute_ndp_envs_struc(
		k,
		gp.m_sparse_descriptors[ k ],
		*m_impl->desc_caches[ k ],
		struc,
		gp.m_kernels[ k ]->m_kernel_hyperparameters,
		get_ndp_power( gp.m_kernels[ k ] ),
		m_impl->ws.dot_slots[ k ],
		m_impl->ws,
		reuse_dot,
		m_IN,
		"cached"
	);

	PK_TIMER_STOP_3( XFLARE_FNDP_EnvsStruc );

	return result;
}




void CXF_FastPredContext::prepare_adhoc_envs(
		const CXF_SparseGP & gp,
		const int k,
		const CXF_ClusterDescriptor & new_envs
) {

	PK_TIMER_START_3( XFLARE_FNDP_EnvsStrucAdhoc_Prep );

	if (!is_single_kernel_supported( gp, k )) {
		m_IN.pkiprintf_err( "\nCXF_FastPredContext::prepare_adhoc_envs(): Error: Called on unsupported kernel/descriptor index.\n\n" );
		PKABORT;
	}

	if (!m_impl)
		m_impl = std::make_unique<Impl>( m_IN );

	m_impl->prepare_adhoc_envs( gp, k, new_envs );

	PK_TIMER_STOP_3( XFLARE_FNDP_EnvsStrucAdhoc_Prep );
}




CPKLAMatrixD CXF_FastPredContext::envs_struc_adhoc(
		const CXF_SparseGP & gp,
		const int k,
		const CXF_ClusterDescriptor & new_envs,
		const CXF_DescriptorValues & struc
) {

	PK_TIMER_START_3( XFLARE_FNDP_EnvsStrucAdhoc );

	if (!is_single_kernel_supported( gp, k )) {
		m_IN.pkiprintf_err( "\nCXF_FastPredContext::envs_struc_adhoc(): Error: Called on unsupported kernel/descriptor index.\n\n" );
		PKABORT;
	}

	if (!m_impl)
		m_impl = std::make_unique<Impl>( m_IN );

	m_impl->ensure_adhoc_cache( gp, k, new_envs );

	CPKLAMatrixD result = compute_ndp_envs_struc(
		k,
		new_envs,
		*m_impl->adhoc_caches[ k ],
		struc,
		gp.m_kernels[ k ]->m_kernel_hyperparameters,
		get_ndp_power( gp.m_kernels[ k ] ),
		m_impl->adhoc_dot_slot,
		m_impl->ws,
		/*reuse_dot=*/false,
		m_IN,
		"adhoc"
	);

	PK_TIMER_STOP_3( XFLARE_FNDP_EnvsStrucAdhoc );

	return result;
}




void CXF_FastPredContext::clear_adhoc_envs( const int k ) {

	if (m_impl)
		m_impl->clear_adhoc_envs( k );
}







#if 0

// A debug code which was used to gather data during optimization.
// Please keep it here for now as it does not hurt.

void verify_b3_sparsity_invariants( const CXF_DescriptorValues & desc, int n_ls ) {

	const int nos = desc.m_descriptor_settings[ 0 ];
	const int N   = desc.m_descriptor_settings[ 1 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * n_harmonics;

	std::vector<int> atom_species( desc.m_n_atoms, 0 );
	std::vector<int> force_start( desc.m_n_atoms + 1, 0 );

	for (int s = 0; s < nos; s++) {
		for (size_t i = 0; i < desc.m_atom_indices[ s ].size(); i++) {
			atom_species[ desc.m_atom_indices[ s ][ i ] ] = s;
			force_start[ desc.m_atom_indices[ s ][ i ] + 1 ] = desc.m_neighbor_counts[ s ][ i ] * 3;
		}
	}

	for (int a = 0; a < desc.m_n_atoms; a++)
		force_start[ a + 1 ] += force_start[ a ];

	const auto *sbv     = desc.m_complex_single_bond_vals.GetRawPointer_CM_Const();
	const auto *sbfd    = desc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
	const size_t sbv_y  = (size_t)desc.m_complex_single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)desc.m_complex_single_bond_force_dervs.GetRows();

	double max_desc_viol = 0.0;
	double max_sbfd_viol = 0.0;

	for (int s = 0; s < nos; s++) {
		const auto & S = desc.m_descriptors[ s ];
		for (int j = 0; j < desc.m_n_clusters_by_type[ s ]; j++) {
			const int atom = desc.m_atom_indices[ s ][ j ];
			const auto *sbv_a = sbv + (size_t)atom * sbv_y;

			std::vector<bool> has_sp( nos, false );
			for (int sp = 0; sp < nos; sp++)
				for (int p = 0; p < no_bond_vals; p++)
					if (sbv_a[ sp * no_bond_vals + p ] != std::complex<double>(0.0, 0.0)) {
						has_sp[ sp ] = true;
						break;
					}

			// Invariant 1: descriptor value zero if any of s1, s2, s3 absent in sbv
			int col = 0;
			for (int n1 = 0; n1 < n_radial; n1++) {
				const bool ok1 = has_sp[ n1 / N ];
				for (int n2 = n1; n2 < n_radial; n2++) {
					const bool ok12 = ok1 && has_sp[ n2 / N ];
					for (int n3 = n2; n3 < n_radial; n3++) {
						const bool ok123 = ok12 && has_sp[ n3 / N ];
						if (!ok123) {
							for (int l = 0; l < n_ls; l++)
								max_desc_viol = std::max( max_desc_viol, std::abs( S( j, col + l ) ) );
						}
						col += n_ls;
					}
				}
			}

			// Invariant 2: sbfd zero for all sp != neighbor species
			const int c_neigh = desc.m_cumulative_neighbor_counts[ s ][ j ];
			for (int k = 0; k < desc.m_neighbor_counts[ s ][ j ]; k++) {
				const int nsp = atom_species[ desc.m_neighbor_indices[ s ][ c_neigh + k ] ];
				const size_t frow = (size_t)force_start[ atom ] + (size_t)k * 3;
				for (int sp = 0; sp < nos; sp++) {
					if (sp == nsp)
						continue;
					for (int p = 0; p < no_bond_vals; p++) {
						const auto *cptr = sbfd + (size_t)(sp * no_bond_vals + p) * sbfd_y + frow;
						for (int c = 0; c < 3; c++)
							max_sbfd_viol = std::max( max_sbfd_viol, std::abs( cptr[ c ] ) );
					}
				}
			}
		}
	}
	std::printf( "B3 invariant check: max_desc_viol=%.3e  max_sbfd_viol=%.3e\n", max_desc_viol, max_sbfd_viol );
}

#endif








#if 0

// A debug code which was used to gather data during optimization.
// Please keep it here for now as it does not hurt.


#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <vector>


void diagnose_b3_sparsity(
		const CXF_ClusterDescriptor & envs,
		const CXF_DescriptorValues & struc
) {

	const int nos  = struc.m_descriptor_settings[ 0 ];
	const int N    = struc.m_descriptor_settings[ 1 ];
	const int lmax = struc.m_descriptor_settings[ 2 ];
	const int n_radial    = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * n_harmonics;
	const int n_rad_triplets = n_radial * (n_radial + 1) * (n_radial + 2) / 6;

	// Infer n_ls from descriptor column count
	int n_d = 0;
	for (int s = 0; s < envs.m_n_types; s++) {
		if (envs.m_descriptors[ s ].GetCols() > 0) {
			n_d = envs.m_descriptors[ s ].GetCols();
			break;
		}
	}

	if ((n_d == 0) || (n_d % n_rad_triplets != 0)) {
		std::printf( "B3 diag: empty or unexpected n_d=%d (n_rad_triplets=%d)\n", n_d, n_rad_triplets );
		return;
	}
	const int n_ls = n_d / n_rad_triplets;

	// Build species-triplet blocks (s1 <= s2 <= s3)
	const int n_blocks = nos * (nos + 1) * (nos + 2) / 6;
	std::vector<int> blk_s1( n_blocks ), blk_s2( n_blocks ), blk_s3( n_blocks );
	std::vector<std::vector<int>> blk_cols( n_blocks );
	std::vector<int> blk_lookup( nos * nos * nos, -1 );

	int bid = 0;
	for (int s1 = 0; s1 < nos; s1++)
		for (int s2 = s1; s2 < nos; s2++)
			for (int s3 = s2; s3 < nos; s3++) {
				blk_s1[ bid ] = s1;
				blk_s2[ bid ] = s2;
				blk_s3[ bid ] = s3;
				blk_lookup[ (s1 * nos + s2) * nos + s3 ] = bid++;
			}

	int col = 0;
	for (int n1 = 0; n1 < n_radial; n1++) {
		const int s1 = n1 / N;
		for (int n2 = n1; n2 < n_radial; n2++) {
			const int s2 = n2 / N;
			for (int n3 = n2; n3 < n_radial; n3++) {
				const int b = blk_lookup[ (s1 * nos + s2) * nos + (n3 / N) ];
				for (int l = 0; l < n_ls; l++)
					blk_cols[ b ].push_back( col++ );
			}
		}
	}

	// 1. Sparse-set (E_sub_T) compressed size & element sparsity
	size_t total_dense_elems = 0;
	size_t total_blk_elems   = 0;
	size_t total_nz_elems    = 0;
	std::vector<std::vector<int>> mb_by_sb( envs.m_n_types, std::vector<int>( n_blocks, 0 ) );

	for (int s = 0; s < envs.m_n_types; s++) {

		const auto & E = envs.m_descriptors[ s ];
		const int n_sp = E.GetRows();

		if ((n_sp == 0) || (E.GetCols() == 0))
			continue;

		total_dense_elems += (size_t)n_sp * n_d;
		const double *Ep  = E.GetRawPointer_CM_Const();
		const size_t ld_E = (size_t)n_sp;

		size_t s_blk_elems = 0, s_nz_elems = 0;
		PK_PRAGMA_OMP( "omp parallel for reduction(+:s_blk_elems, s_nz_elems) schedule(dynamic, 1)" )
		for (int b = 0; b < n_blocks; b++) {
			const auto & cols = blk_cols[ b ];
			const int nc = (int)cols.size();
			std::vector<uint8_t> row_nz( n_sp, 0 );
			size_t b_nz = 0;
			for (int c = 0; c < nc; c++) {
				const double *src = Ep + (size_t)cols[ c ] * ld_E;
				for (int i = 0; i < n_sp; i++) {
					if (src[ i ] != 0.0) {
						row_nz[ i ] = 1;
						b_nz++;
					}
				}
			}
			int mb = 0;
			for (int i = 0; i < n_sp; i++)
				mb += row_nz[ i ];
			mb_by_sb[ s ][ b ] = mb;
			s_blk_elems += (size_t)mb * nc;
			s_nz_elems  += b_nz;
		}
		total_blk_elems += s_blk_elems;
		total_nz_elems  += s_nz_elems;
	}

	// 2. Test-structure active species, active blocks, and GEMM FLOPs
	std::vector<int> atom_species( struc.m_n_atoms, 0 );
	for (int s = 0; s < nos; s++)
		for (int a : struc.m_atom_indices[ s ])
			atom_species[ a ] = s;

	const auto *sbv    = struc.m_complex_single_bond_vals.GetRawPointer_CM_Const();
	const size_t sbv_y = (size_t)struc.m_complex_single_bond_vals.GetRows();

	double sum_sbv_sp = 0.0, sum_dot_blks = 0.0, sum_v_blks = 0.0;
	double dot_flops = 0.0, v_flops = 0.0;
	int valid_atoms = 0;

	for (int s = 0; s < envs.m_n_types; s++) {
		const int n_st = struc.m_n_clusters_by_type[ s ];
		for (int j = 0; j < n_st; j++) {
			if (struc.m_descriptor_norms[ s ](j) < 1.0e-8)
				continue;
			valid_atoms++;

			const int atom = struc.m_atom_indices[ s ][ j ];
			const auto *sbv_a = sbv + (size_t)atom * sbv_y;
			uint64_t bm = 0;
			for (int sp = 0; sp < nos; sp++) {
				const auto *blk = sbv_a + (size_t)sp * no_bond_vals;
				for (int p = 0; p < no_bond_vals; p++)
					if (blk[ p ] != std::complex<double>(0.0, 0.0)) {
						bm |= (uint64_t{1} << sp);
						break;
					}
			}
			uint64_t nm = 0;
			const int c_n = struc.m_cumulative_neighbor_counts[ s ][ j ];
			for (int k = 0; k < struc.m_neighbor_counts[ s ][ j ]; k++)
				nm |= (uint64_t{1} << atom_species[ struc.m_neighbor_indices[ s ][ c_n + k ] ]);

			sum_sbv_sp += __builtin_popcountll( bm );

			for (int b = 0; b < n_blocks; b++) {
				const int mb = mb_by_sb[ s ][ b ];
				if (mb == 0)
					continue;
				const uint64_t b1 = uint64_t{1} << blk_s1[ b ];
				const uint64_t b2 = uint64_t{1} << blk_s2[ b ];
				const uint64_t b3 = uint64_t{1} << blk_s3[ b ];
				const bool s_ok = (bm & b1) && (bm & b2) && (bm & b3);
				const bool v_ok = ((nm & b1) && (bm & b2) && (bm & b3))
							   || ((nm & b2) && (bm & b1) && (bm & b3))
							   || ((nm & b3) && (bm & b1) && (bm & b2));
				const double blk_f = 2.0 * (double)mb * blk_cols[ b ].size();
				if (s_ok) {
					sum_dot_blks += 1.0;
					dot_flops += blk_f;
				}
				if (v_ok) {
					sum_v_blks += 1.0;
					v_flops += blk_f;
				}
			}
		}
	}

	const double to_gib = 8.0 / (1024.0 * 1024.0 * 1024.0);
	std::printf(
		"B3 Sparsity Diagnostics (n_sparse=%d, n_d=%d, n_ls=%d, n_blocks=%d):\n"
		"  Dense E size       : %.3f GiB\n"
		"  Block-comp E_sub_T : %.3f GiB (%.2f%% of dense)\n"
		"  Exact nonzeros     : %.2f%% of dense (%.2f%% inside compressed blocks)\n"
		"  Valid struc atoms  : %d | avg active species/atom: %.2f\n"
		"  Avg active blks/at : dot=%.2f  V=%.2f (out of %d)\n"
		"  Sparse GEMM work   : dot=%.2f GFLOPs  V=%.2f GFLOPs\n",
		envs.m_n_clusters, n_d, n_ls, n_blocks,
		total_dense_elems * to_gib,
		total_blk_elems * to_gib,
		100.0 * total_blk_elems / std::max<size_t>( 1, total_dense_elems ),
		100.0 * total_nz_elems / std::max<size_t>( 1, total_dense_elems ),
		100.0 * total_nz_elems / std::max<size_t>( 1, total_blk_elems ),
		valid_atoms,
		(valid_atoms > 0) ? (sum_sbv_sp / valid_atoms) : 0.0,
		(valid_atoms > 0) ? (sum_dot_blks / valid_atoms) : 0.0,
		(valid_atoms > 0) ? (sum_v_blks / valid_atoms) : 0.0,
		n_blocks,
		dot_flops * 1e-9, v_flops * 1e-9
	);
}


#endif








#endif





#endif





