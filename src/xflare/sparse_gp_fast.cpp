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



#ifdef PK_MB_FAST_PREDICT_B2_NDP



#include "sparse_gp.h"
#include "kernels/normalized_dot_product.h"

#include "../core/pk_tools.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <math.h>
#include <vector>








// The Eigen include needs to go away here... Work in progress

#ifdef PK_USE_BLAS
	#define EIGEN_USE_BLAS
	#define EIGEN_USE_LAPACKE
#endif

#define EIGEN_MPL2_ONLY

#include "../../contrib/Eigen/Dense"



//#define CXF_PROFILE_PRED




static inline int pair_block_id( int s1, int s2, int nos ) {
	return s1 * nos - (s1 * (s1 - 1)) / 2 + (s2 - s1);
}




static inline size_t orig_desc_col( int n1, int n2, int l, int n_radial, int n_l ) {
	const int pair_idx = n1 * n_radial - (n1 * (n1 - 1)) / 2 + (n2 - n1);
	return (size_t)pair_idx * n_l + l;
}






void CXF_LInvSpeciesCache::build(
		const CPKLAMatrixD & L_inv,
		const std::vector<CXF_ClusterDescriptor> & sparse_descriptors
) {

	PK_TIMER_START_3( XFLARE_NDP_BuildLInvCache );

	const int n_kernels = (int)sparse_descriptors.size();
	by_kernel.clear();
	//by_kernel.resize(n_kernels);
	for (int z=0;z<n_kernels;z++)
		by_kernel.push_back( CXF_LInvSpeciesCache::KernelBlock( m_IN ) );

	int sparse_offset = 0;
	for (int k = 0; k < n_kernels; k++) {
		CXF_LInvSpeciesCache::KernelBlock & kb = by_kernel[ k ];
		const CXF_ClusterDescriptor & envs = sparse_descriptors[ k ];
		kb.n_types    = envs.m_n_types;
		kb.n_clusters = envs.m_n_clusters;
		kb.c_sparse.resize(   kb.n_types );
		kb.by_species.resize( kb.n_types );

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
		//#pragma omp parallel for reduction(max:max_outside) schedule(static)
		PK_PRAGMA_OMP( "omp parallel for reduction(max:max_outside) schedule(static)" )
		for (int col = 0; col < kb.n_clusters; col++) {
			const int sp_c = row_species[ col ];
			//const double *col_ptr = L_inv.col(sparse_offset + col).data() + sparse_offset;
			const double *col_ptr = L_inv.GetRawPointer_Column_CM_Const( sparse_offset + col ) + sparse_offset;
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
			//kb.dense_fallback = ((Eigen::MatrixXd*)L_inv.m_pMatrix)->block(sparse_offset, sparse_offset, kb.n_clusters, kb.n_clusters);
			kb.dense_fallback = L_inv.GetBlock( sparse_offset, sparse_offset, kb.n_clusters, kb.n_clusters );
			sparse_offset += kb.n_clusters;
			continue;
		}

		kb.is_block_lower_tri = true;
		for (int s = 0; s < kb.n_types; s++) {

			CXF_LInvSpeciesCache::SpeciesBlock & sb = kb.by_species[ s ];
			const int ns = sb.n_sparse;
			if (ns == 0)
				continue;

			const int g0 = sparse_offset + kb.c_sparse[ s ];
			const int n_strips = (ns + MB - 1) / MB;

			//sb.strips.resize(n_strips);
			for (int z=0;z<n_strips;z++)
				sb.strips.push_back( CXF_LInvSpeciesCache::RowStrip( m_IN ) );

			//#pragma omp parallel for schedule(dynamic, 1)
			PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
			for (int st = 0; st < n_strips; st++) {
				RowStrip & rs = sb.strips[ st ];
				rs.r0    = st * MB;
				rs.mr    = std::min( MB, ns - rs.r0 );
				rs.k_len = rs.r0 + rs.mr;
				//rs.L_strip.setZero(rs.mr, rs.k_len);
				((Eigen::MatrixXd*)rs.L_strip.m_pMatrix)->setZero( rs.mr, rs.k_len );

				for (int c = 0; c < rs.k_len; c++) {
					const int r_start = std::max( 0, c - rs.r0 );
					//const double * src = L_inv.col(g0 + c).data() + g0 + rs.r0 + r_start;
					const double * src = L_inv.GetRawPointer_Column_CM_Const( g0 + c ) + g0 + rs.r0 + r_start;
					//double * dst       = rs.L_strip.col(c).data() + r_start;
					double * dst       = rs.L_strip.GetRawPointer_Column_CM_RW( c ) + r_start;
					std::memcpy( dst, src, (size_t)(rs.mr - r_start) * sizeof(double) );
				}
			}
		}

		sparse_offset += kb.n_clusters;
	}

	// On the example of Omid's DEE 800 atom system, the buffer size is 65 MiB
	//PrintBufferSize();

	PK_TIMER_STOP_3( XFLARE_NDP_BuildLInvCache );
}




void CXF_LInvSpeciesCache::PrintBufferSize() const {

	int z, z2, z3;
	double sum = 0.0;

	for (z=0;z<(int)by_kernel.size();z++) {
		const CXF_LInvSpeciesCache::KernelBlock & kb = by_kernel[ z ];
		sum += kb.dense_fallback.GetRows() * kb.dense_fallback.GetCols() * sizeof(double);
		for (z2=0;z2<(int)kb.by_species.size();z2++) {
			const CXF_LInvSpeciesCache::SpeciesBlock & sb = kb.by_species[ z2 ];
			for (z3=0;z3<(int)sb.strips.size();z3++) {
				const CXF_LInvSpeciesCache::RowStrip & rs = sb.strips[ z3 ];
				sum += rs.L_strip.GetRows() * rs.L_strip.GetCols() * sizeof(double);
			}
		}
	}
	m_IN.pkiprintf( "CXF_LInvSpeciesCache Buffer size: %s\n", FormatBytes( sum ).c_str() );
}




void CXF_PredCache::build( const CXF_ClusterDescriptor & envs, int nos_, int N_, int lmax_ ) {

	PK_TIMER_START_3( XFLARE_NDP_BuildPredCache );

	nos      = nos_;
	N        = N_;
	lmax     = lmax_;
	n_l      = lmax + 1;
	n_radial = nos * N;
	n_blocks = nos * (nos + 1) / 2;

	const int n_types = envs.m_n_types;
	by_species.clear();
	by_species.resize( n_types );

	std::vector<int> blk_s1( n_blocks ), blk_s2( n_blocks );
	std::vector<std::vector<int>> blk_orig_cols( n_blocks );
	for (int s1 = 0; s1 < nos; s1++) {
		for (int s2 = s1; s2 < nos; s2++) {
			const int b = pair_block_id( s1, s2, nos );
			blk_s1[ b ] = s1;
			blk_s2[ b ] = s2;
			std::vector<int> & cols = blk_orig_cols[ b ];
			if (s1 == s2) {
				cols.reserve( (N * (N + 1) / 2) * n_l );
				for (int n1_loc = 0; n1_loc < N; n1_loc++) {
					const int n1 = s1 * N + n1_loc;
					for (int n2_loc = n1_loc; n2_loc < N; n2_loc++) {
						const int n2 = s2 * N + n2_loc;
						for (int l = 0; l < n_l; l++)
							cols.push_back( (int)orig_desc_col( n1, n2, l, n_radial, n_l ) );
					}
				}
			} else {
				cols.reserve( N * N * n_l );
				for (int n1_loc = 0; n1_loc < N; n1_loc++) {
					const int n1 = s1 * N + n1_loc;
					for (int n2_loc = 0; n2_loc < N; n2_loc++) {
						const int n2 = s2 * N + n2_loc;
						for (int l = 0; l < n_l; l++)
							cols.push_back( (int)orig_desc_col( n1, n2, l, n_radial, n_l ) );
					}
				}
			}
		}
	}

	for (int s = 0; s < n_types; s++) {
		CXF_PredCache::SpeciesCache & sc = by_species[ s ];
		const CPKLAMatrixD & E = envs.m_descriptors[ s ];
		sc.n_sparse = E.GetRows();
		if ((E.GetRows() == 0) || (E.GetCols() == 0))
			continue;

		//sc.blocks.resize(n_blocks);
		for (int z=0;z<n_blocks;z++)
			sc.blocks.push_back( CXF_PredCache::PairBlock( m_IN ) );

		const double *E_ptr = E.GetRawPointer_CM_Const();
		const size_t ld_E   = (size_t)E.GetRows();

		//#pragma omp parallel for schedule(dynamic, 1)
		PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
		for (int b = 0; b < n_blocks; b++) {
			PairBlock & pb = sc.blocks[ b ];
			pb.s1          = blk_s1[ b ];
			pb.s2          = blk_s2[ b ];
			pb.orig_cols   = blk_orig_cols[ b ];
			pb.n_cols      = (int)pb.orig_cols.size();

			std::vector<uint8_t> row_nz( sc.n_sparse, 0 );
			for (int c = 0; c < pb.n_cols; c++) {
				const double *src = E_ptr + (size_t)pb.orig_cols[c] * ld_E;
				for (int i = 0; i < sc.n_sparse; i++) {
					if (src[ i ] != 0.0)
						row_nz[ i ] = 1;
				}
			}
			pb.e_rows.reserve( sc.n_sparse );
			for (int i = 0; i < sc.n_sparse; i++)
				if (row_nz[ i ])
					pb.e_rows.push_back( i );

			const int mb = (int)pb.e_rows.size();
			pb.E_sub_T.Resize( pb.n_cols, mb );
			if (mb == 0)
				continue;

			//double * dst_base = pb.E_sub_T.data();
			double *dst_base = pb.E_sub_T.GetRawPointer_CM_RW();
			for (int r0 = 0; r0 < mb; r0 += 64) {
				const int rb = std::min( 64, mb - r0 );
				for (int c = 0; c < pb.n_cols; c++) {
					const double *src = E_ptr + (size_t)pb.orig_cols[ c ] * ld_E;
					if (mb == sc.n_sparse) {
						for (int r = 0; r < rb; r++)
							dst_base[ (size_t)(r0 + r) * pb.n_cols + c ] = src[ r0 + r ];
					} else {
						for (int r = 0; r < rb; r++)
							dst_base[ (size_t)(r0 + r) * pb.n_cols + c ] = src[ pb.e_rows[ r0 + r ] ];
					}
				}
			}
		}
	}

	// On the example of Omid's DEE 800 atom system, the buffer size is 74 MiB
	//PrintBufferSize();

	PK_TIMER_STOP_3( XFLARE_NDP_BuildPredCache );
}




void CXF_PredCache::PrintBufferSize() const {

	int z, z2;
	double sum = 0.0;

	for (z=0;z<(int)by_species.size();z++) {
		const CXF_PredCache::SpeciesCache & sc = by_species[ z ];
		for (z2=0;z2<(int)sc.blocks.size();z2++) {
			const CXF_PredCache::PairBlock & pb = sc.blocks[ z2 ];
			sum += pb.E_sub_T.GetRows() * pb.E_sub_T.GetCols() + sizeof(double);
			sum += pb.e_rows.size() * sizeof(int);
			sum += pb.orig_cols.size() * sizeof(int);
		}
	}

	m_IN.pkiprintf( "CXF_PredCache Buffer size: %s\n", FormatBytes( sum ).c_str() );
}




void CXF_PredWorkspace::PrintBufferSize() const {

	double sum = 0.0;

	sum += dot_buf.m_cap * sizeof(double);
	sum += extra_dot_buf.m_cap * sizeof(double);
	sum += W_buf.m_cap * sizeof(double);
	sum += S_buf.m_cap * sizeof(double);
	sum += W_sub_buf.m_cap * sizeof(double);
	sum += V_buf.m_cap * sizeof(double);
	sum += thr_pred_buf.m_cap * sizeof(double);
	sum += thr_q_buf.m_cap * sizeof(double);

	m_IN.pkiprintf( "CXF_PredWorkspace Buffer size: %s\n", FormatBytes( sum ).c_str() );
}







void CXF_SparseGP::compute_b2_dot_vals(
		const CXF_PredCache & pred_cache,
		const CXF_DescriptorValues & struc,
		bool use_extra_dot_buf
) {

	PK_TIMER_START_2( XFLARE_NDP_ComputeDotCache );

	const double empty_thresh = 1.0e-8;
	const int nos          = pred_cache.nos;
	const int N            = pred_cache.N;
	const int n_l          = pred_cache.n_l;
	const int n_harmonics  = n_l * n_l;
	const int no_bond_vals = N * n_harmonics;
	const int n_blocks     = pred_cache.n_blocks;
	const int n_types      = (int)pred_cache.by_species.size();

	const double *sbv   = struc.m_single_bond_vals.GetRawPointer_CM_Const();
	const size_t  sbv_y = (size_t)struc.m_single_bond_vals.GetRows();

	const bool use_bitmask   = (nos <= 64);
	const uint64_t full_mask = (nos == 64) ? ~uint64_t{0} : ((uint64_t{1} << nos) - 1);

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads    = omp_get_max_threads();
	#endif

	m_oPredWorkspace.cached_n_types = n_types;
	m_oPredWorkspace.cached_n_sparse.assign( n_types, 0 );
	m_oPredWorkspace.cached_n_struc.assign( n_types, 0 );
	m_oPredWorkspace.cached_dot_off.assign( n_types, 0 );
	m_oPredWorkspace.cached_valid_atom.assign( n_types, {} );
	m_oPredWorkspace.cached_sbv_mask.assign( n_types, {} );

	struct PackSTask {
		int s;
		int b;
		int jj0;
		int jjb;
	};

	struct DotTask {
		int s;
		int i0;
		int ni;
		int j0;
		int nj;
		int64_t weight;
	};

	std::vector<std::vector<std::vector<int>>> s_atoms( n_types );
	std::vector<std::vector<size_t>> s_off( n_types );
	std::vector<PackSTask> packS_tasks;
	std::vector<DotTask>   dot_tasks;

	size_t total_dot = 0, total_S = 0;

	for (int s = 0; s < n_types; s++) {
		const CXF_PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
		const int n_sparse = sc.n_sparse;
		const int n_struc  = struc.m_n_clusters_by_type[ s ];
		m_oPredWorkspace.cached_n_sparse[ s ] = n_sparse;
		m_oPredWorkspace.cached_n_struc[ s ]  = n_struc;

		m_oPredWorkspace.cached_valid_atom[ s ].assign( n_struc, 0 );
		m_oPredWorkspace.cached_sbv_mask[ s ].assign( n_struc, full_mask );

		for (int j = 0; j < n_struc; j++) {
			if (struc.m_descriptor_norms[ s ]( j ) < empty_thresh)
				continue;
			m_oPredWorkspace.cached_valid_atom[ s ][ j ] = 1;
			if (!use_bitmask)
				continue;

			const int atom = struc.m_atom_indices[ s ][ j ];
			const double *sbv_atom = sbv + (size_t)atom * sbv_y;
			uint64_t bm = 0;
			for (int sp = 0; sp < nos; sp++) {
				const double *blk = sbv_atom + (size_t)sp * no_bond_vals;
				for (int p = 0; p < no_bond_vals; p++) {
					if (blk[ p ] != 0.0) {
						bm |= (uint64_t{1} << sp);
						break;
					}
				}
			}
			m_oPredWorkspace.cached_sbv_mask[ s ][ j ] = bm;
		}

		if ((n_sparse == 0) || (n_struc == 0 ) || sc.blocks.empty())
			continue;

		m_oPredWorkspace.cached_dot_off[ s ] = total_dot;
		total_dot += (size_t)n_sparse * n_struc;

		s_atoms[ s ].resize( n_blocks );
		s_off[ s ].assign( n_blocks, 0 );

		int64_t active_s_cols = 0;
		for (int b = 0; b < n_blocks; b++) {
			const CXF_PredCache::PairBlock & pb = sc.blocks[ b ];
			const int mb = (int)pb.e_rows.size();
			if (mb == 0)
				continue;

			const uint64_t bit1 = uint64_t{1} << pb.s1;
			const uint64_t bit2 = uint64_t{1} << pb.s2;
			s_atoms[ s ][ b ].reserve( n_struc );

			for (int j = 0; j < n_struc; j++) {
				if (!m_oPredWorkspace.cached_valid_atom[ s ][ j ])
					continue;
				const uint64_t bm = m_oPredWorkspace.cached_sbv_mask[ s ][ j ];
				if ((bm & bit1) && (bm & bit2))
					s_atoms[ s ][ b ].push_back( j );
			}

			const int ns = (int)s_atoms[ s ][ b ].size();
			if (ns > 0) {
				s_off[ s ][ b ] = total_S;
				total_S += (size_t)pb.n_cols * ns;
				active_s_cols += (int64_t)pb.n_cols * mb / n_sparse;
				for (int jj0 = 0; jj0 < ns; jj0 += 32)
					packS_tasks.push_back( { s, b, jj0, std::min( 32, ns - jj0 ) } );
			}
		}

		// Tuned Zen 4 tile sizes from Stage 3 (streams E_sub_T once)
		const int ni_target = 48;
		const int nj_target = 320;
		const int n_j_tiles = std::max( 1, (n_struc + nj_target - 1) / nj_target );
		const int nj_step   = (n_struc + n_j_tiles - 1) / n_j_tiles;
		const int n_i_tiles = std::max( 1, (n_sparse + ni_target - 1) / ni_target );
		const int ni_step   = (((n_sparse + n_i_tiles - 1) / n_i_tiles) + 7) / 8 * 8;

		for (int i0 = 0; i0 < n_sparse; i0 += ni_step) {
			const int ni = std::min( ni_step, n_sparse - i0 );
			for (int j0 = 0; j0 < n_struc; j0 += nj_step) {
				const int nj = std::min( nj_step, n_struc - j0 );
				dot_tasks.push_back( { s, i0, ni, j0, nj, (int64_t)ni * nj * std::max<int64_t>( 1, active_s_cols ) } );
			}
		}
	}

	m_oPredWorkspace.cached_total_dot = total_dot;
	if (total_dot == 0)
		return;

	std::sort( dot_tasks.begin(), dot_tasks.end(), []( const DotTask & x, const DotTask & y ) {
			return x.weight > y.weight;
		} );

	const int n_packS = (int)packS_tasks.size();
	const int n_dot   = (int)dot_tasks.size();

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( max_threads, std::max( { 1, n_packS, n_dot } ) );
	#endif

	double *dot_ptr  = use_extra_dot_buf ? m_oPredWorkspace.extra_dot_buf.ensure( total_dot )
									     : m_oPredWorkspace.dot_buf.ensure( total_dot );
	double *S_packed = m_oPredWorkspace.S_buf.ensure( std::max<size_t>( 1, total_S ) );

	//#pragma omp parallel num_threads(use_threads)
	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		thread_local std::vector<double> tmp_dot_buf;

		//#pragma omp for schedule(dynamic, 1)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_packS; t++) {
			const PackSTask & pt = packS_tasks[t];
			const CXF_PredCache::PairBlock & pb = pred_cache.by_species[ pt.s ].blocks[ pt.b ];
			const std::vector<int> & satom = s_atoms[ pt.s ][ pt.b ];
			const int ns                   = (int)satom.size();
			const int n_struc              = m_oPredWorkspace.cached_n_struc[ pt.s ];
			const CPKLAMatrixD & S         = struc.m_descriptors[ pt.s ];
			const double *Sp               = S.GetRawPointer_CM_Const();
			const size_t ld_S              = (size_t)S.GetRows();
			double *dst_base               = S_packed + s_off[ pt.s ][ pt.b ];

			for (int c = 0; c < pb.n_cols; c++) {
				const double *src = Sp + (size_t)pb.orig_cols[ c ] * ld_S;
				if (ns == n_struc) {
					for (int k = 0; k < pt.jjb; k++)
						dst_base[ (size_t)(pt.jj0 + k) * pb.n_cols + c ] = src[ pt.jj0 + k ];
				} else {
					for (int k = 0; k < pt.jjb; k++)
						dst_base[ (size_t)(pt.jj0 + k) * pb.n_cols + c ] = src[ satom[ pt.jj0 + k ] ];
				}
			}
		}

		//#pragma omp for schedule(dynamic, 1)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_dot; t++) {
			const DotTask & dt                     = dot_tasks[ t ];
			const int s                            = dt.s;
			const CXF_PredCache::SpeciesCache & sc = pred_cache.by_species[ s ];
			const int n_sp                         = m_oPredWorkspace.cached_n_sparse[ s ];
			const int n_st                         = m_oPredWorkspace.cached_n_struc[ s ];

			Eigen::Map<Eigen::MatrixXd> dot_vals( dot_ptr + m_oPredWorkspace.cached_dot_off[ s ], n_sp, n_st );
			auto dot_tile = dot_vals.block( dt.i0, dt.j0, dt.ni, dt.nj );
			dot_tile.setZero();

			for (int b = 0; b < n_blocks; b++) {

				const std::vector<int> & satom      = s_atoms[ s ][ b ];
				const int ns                        = (int)satom.size();
				const CXF_PredCache::PairBlock & pb = sc.blocks[ b ];
				const int mb                        = (int)pb.e_rows.size();

				if ((ns == 0) || (mb == 0))
					continue;

				int r0 = dt.i0, mr = dt.ni;
				if (mb < n_sp) {
					const auto it0 = std::lower_bound( pb.e_rows.begin(), pb.e_rows.end(), dt.i0 );
					const auto it1 = std::lower_bound( it0, pb.e_rows.end(), dt.i0 + dt.ni );
					r0 = (int)(it0 - pb.e_rows.begin());
					mr = (int)(it1 - it0);
					if (mr == 0)
						continue;
				}

				int c0 = dt.j0, nc = dt.nj;
				if (ns < n_st) {
					const auto jt0 = std::lower_bound( satom.begin(), satom.end(), dt.j0 );
					const auto jt1 = std::lower_bound( jt0, satom.end(), dt.j0 + dt.nj );
					c0 = (int)(jt0 - satom.begin());
					nc = (int)(jt1 - jt0);
					if (nc == 0)
						continue;
				}

				//const auto E_slice = pb.E_sub_T.middleCols(r0, mr);
				const auto E_slice = ((Eigen::MatrixXd*)pb.E_sub_T.m_pMatrix)->middleCols( r0, mr );
				Eigen::Map<const Eigen::MatrixXd> S_slice(
					S_packed + s_off[ s ][ b ] + (size_t)c0 * pb.n_cols, pb.n_cols, nc );

				if ((mr == dt.ni) && (nc == dt.nj)) {
					dot_tile.noalias() += E_slice.transpose() * S_slice;
				} else {
					if (tmp_dot_buf.size() < (size_t)mr * nc)
						tmp_dot_buf.resize( (size_t)mr * nc );
					Eigen::Map<Eigen::MatrixXd> tmp_dot( tmp_dot_buf.data(), mr, nc );
					tmp_dot.noalias() = E_slice.transpose() * S_slice;

					for (int cc = 0; cc < nc; cc++) {
						const int j = satom[ c0 + cc ];
						double *dst_col       = dot_vals.col( j ).data();
						const double *src_col = tmp_dot.col( cc ).data();
						if (mr == dt.ni) {
							for (int rr = 0; rr < dt.ni; rr++)
								dst_col[ dt.i0 + rr ] += src_col[ rr ];
						} else {
							for (int rr = 0; rr < mr; rr++)
								dst_col[ pb.e_rows[ r0 + rr ] ] += src_col[ rr ];
						}
					}
				}
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_NDP_ComputeDotCache );
}








CPKLAVectorD CXF_SparseGP::compute_uncertainties_from_dots(
		CPKInstance & inst,
		const CXF_ClusterDescriptor & envs,
		const CXF_DescriptorValues & struc,
		const double sig_sq,
		const CXF_LInvSpeciesCache::KernelBlock & kb,
		const double * dot_ptr,
		const std::vector<size_t> & dot_off,
		const size_t total_dot
) {

	PK_TIMER_START_2( XFLARE_NDP_CompUncFromDots );

	const double empty_thresh = 1.0e-8;
	const int n_types = envs.m_n_types;

	std::vector<int> c_struc( n_types, 0 );
	int total_clusters = 0;
	for (int s = 0; s < n_types; s++) {
		c_struc[ s ] = total_clusters;
		total_clusters += struc.m_n_clusters_by_type[ s ];
	}

	CPKLAVectorD rho = CPKLAVectorD::Zero( inst, total_clusters );

	if ((total_clusters == 0) || (sig_sq <= 0.0)) {
		PK_TIMER_STOP_2( XFLARE_NDP_CompUncFromDots );
		return rho;
	}

	// Precompute inv_nr2[s][i] = sig_sq / norm_i^2 (0 if norm_i < empty_thresh)
	std::vector<std::vector<double>> inv_nr2( n_types );
	for (int s = 0; s < n_types; ++s) {
		const int n_sp = envs.m_n_clusters_by_type[ s ];
		inv_nr2[ s ].resize( n_sp );
		for (int i = 0; i < n_sp; i++) {
			const double ni = envs.m_descriptor_norms[ s ]( i );
			inv_nr2[ s ][ i ] = (ni < empty_thresh) ? 0.0 : (sig_sq / (ni * ni));
		}
	}

	// Rare fallback if m_L_inv was not species-block lower-triangular
	if (!kb.is_block_lower_tri) {
		m_IN.pkiprintf_err( PK_COL_PINK, "\nCXF_SparseGP::compute_uncertainties_from_dots(): Warning: m_L_inv has cross-species terms.\n\n" );
		Eigen::MatrixXd K_T = Eigen::MatrixXd::Zero( kb.n_clusters, total_clusters );
		for (int s = 0; s < n_types; s++) {
			const int n_sp = envs.m_n_clusters_by_type[ s ];
			const int n_st = struc.m_n_clusters_by_type[ s ];
			if ((n_sp == 0) || (n_st == 0))
				continue;
			const int cs_env = envs.m_cumulative_type_count[ s ];
			const int cs_st  = c_struc[ s ];

			//#pragma omp parallel for schedule(static)
			PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
			for (int j = 0; j < n_st; j++) {
				const double nj = struc.m_descriptor_norms[ s ]( j );
				if (nj < empty_thresh)
					continue;
				const double inv_nj2 = 1.0 / (nj * nj);
				const double *d_col  = dot_ptr + dot_off[ s ] + (size_t)j * n_sp;
				double *k_col        = K_T.col( cs_st + j ).data() + cs_env;
				for (int i = 0; i < n_sp; i++) {
					const double d = d_col[ i ];
					k_col[ i ] = (inv_nr2[ s ][ i ] * inv_nj2) * (d * d);
				}
			}
		}
		//const Eigen::MatrixXd Q1 = kb.dense_fallback * K_T;
		const Eigen::MatrixXd Q1 = *((Eigen::MatrixXd*)kb.dense_fallback.m_pMatrix) * K_T;
		const Eigen::VectorXd Q_self = Q1.cwiseProduct( Q1 ).colwise().sum().transpose();
		for (int s = 0; s < n_types; s++) {
			const int n_st = struc.m_n_clusters_by_type[ s ];
			for (int j = 0; j < n_st; j++) {
				if (struc.m_descriptor_norms[ s ]( j ) >= empty_thresh) {
					const int idx = c_struc[ s ] + j;
					rho( idx ) = (sig_sq - Q_self( idx )) / sig_sq;
				}
			}
		}
		PK_TIMER_STOP_2( XFLARE_NDP_CompUncFromDots );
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

		const std::vector<CXF_LInvSpeciesCache::RowStrip> & strips = kb.by_species[ s ].strips;
		for (int st = 0; st < (int)strips.size(); st++) {
			const CXF_LInvSpeciesCache::RowStrip & rs = strips[ st ];
			strip_refs.push_back( { s, st, (int64_t)rs.mr * rs.k_len * n_st } );
		}
	}

	// Heaviest strips first; sibling j-blocks consecutive so adjacent cores share L_strip in L3
	std::sort( strip_refs.begin(), strip_refs.end(), []( const StripRef & a, const StripRef & b ) {
			return a.weight > b.weight;
		} );

	const int JB = 48; // K_sub <= 2316*48*8 = 889 KB (fits in Zen 4 1 MB L2)
	std::vector<QTask> q_tasks;
	q_tasks.reserve( strip_refs.size() * 4 );
	for (const auto & sr : strip_refs) {
		const int n_st = struc.m_n_clusters_by_type[ sr.s ];
		const int n_jb = std::max( 1, (n_st + JB - 1) / JB );
		int j0 = 0;
		for (int b = 0; b < n_jb; b++) {
			const int rem   = n_st - j0;
			const int rem_b = n_jb - b;
			const int jb = (rem_b == 1) ? rem : std::min( rem, (((rem + rem_b - 1) / rem_b + 7) / 8) * 8 );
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
		const int use_threads = 1;
	#endif

	// Reuse ws.W_buf for K_s^T so ws.dot_buf remains untouched for predict_mean()
	double *K_ptr     = (total_dot > 0) ? m_oPredWorkspace.W_buf.ensure( total_dot ) : nullptr;
	double *thr_q_all = m_oPredWorkspace.thr_q_buf.ensure( (size_t)use_threads * total_clusters );

	//#pragma omp parallel num_threads(use_threads)
	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int tid = omp_get_thread_num();
		#else
			const int tid = 0;
		#endif
		thread_local std::vector<double> q_strip_buf;
		double *my_q = thr_q_all + (size_t)tid * total_clusters;
		std::memset( my_q, 0, (size_t)total_clusters * sizeof(double) );

		// 1. Build K_s^T(i, j) = (sig_sq / norm_i^2) * (1 / norm_j^2) * dot(i, j)^2
		//#pragma omp for schedule(static)
		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int idx = 0; idx < n_k_atoms; idx++) {
			const int s    = k_atoms[ idx ].s;
			const int j    = k_atoms[ idx ].j;
			const int n_sp = kb.by_species[ s ].n_sparse;
			double *k_col  = K_ptr + dot_off[ s ] + (size_t)j * n_sp;

			const double nj = struc.m_descriptor_norms[ s ]( j );
			if (nj < empty_thresh) {
				std::memset( k_col, 0, (size_t)n_sp * sizeof(double) );
				continue;
			}
			const double inv_nj2 = 1.0 / (nj * nj);
			const double *d_col  = dot_ptr + dot_off[ s ] + (size_t)j * n_sp;
			const double *nr2    = inv_nr2[ s ].data();
			for (int i = 0; i < n_sp; i++) {
				const double d = d_col[ i ];
				k_col[ i ] = (nr2[ i ] * inv_nj2) * (d * d);
			}
		} // implicit barrier: K_ptr ready

		// 2. Lower-triangular row-strip DGEMM + on-the-fly column-wise sum of squares
		//#pragma omp for schedule(dynamic, 1)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_q_tasks; t++) {
			const QTask & qt = q_tasks[ t ];
			const int s      = qt.s;
			const int n_sp   = kb.by_species[ s ].n_sparse;
			const CXF_LInvSpeciesCache::RowStrip & rs = kb.by_species[ s ].strips[ qt.st ];

			if (q_strip_buf.size() < (size_t)rs.mr * qt.jb)
				q_strip_buf.resize(  (size_t)rs.mr * qt.jb );

			Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> K_sub(
					K_ptr + dot_off[ s ] + (size_t)qt.j0 * n_sp,
					rs.k_len, qt.jb, Eigen::OuterStride<>( n_sp )
				);
			Eigen::Map<Eigen::MatrixXd> Q_strip( q_strip_buf.data(), rs.mr, qt.jb );
			//Q_strip.noalias() = rs.L_strip * K_sub;
			Q_strip.noalias() = *((Eigen::MatrixXd*)rs.L_strip.m_pMatrix) * K_sub;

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
		//#pragma omp for schedule(static)
		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int s = 0; s < n_types; s++) {
			const int n_st = struc.m_n_clusters_by_type[ s ];
			const int base = c_struc[ s ];
			for (int j = 0; j < n_st; j++) {
				if (struc.m_descriptor_norms[ s ]( j ) < empty_thresh)
					continue; // rho stays 0.0
				const int idx = base + j;
				double q_sum = 0.0;
				for (int t = 0; t < use_threads; t++)
					q_sum += thr_q_all[ (size_t)t * total_clusters + idx ];
				rho( idx ) = (sig_sq - q_sum) * inv_sig_sq;
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_NDP_CompUncFromDots );

	return rho;
}




std::vector<CPKLAVectorD> CXF_SparseGP::compute_cluster_uncertainties_fast_ndp(
		const CXF_Structure & structure
	) {

	PK_TIMER_START_2( XFLARE_NDP_CompUncertaintiesFast );

	std::vector<CPKLAVectorD> variances;
	variances.reserve( m_n_kernels );


	if (m_bPredCacheInvalid)
		if ((int)m_oaPredCache.size() != m_n_kernels)
			for (int z=0;z<m_n_kernels;z++)
				m_oaPredCache.push_back( new CXF_PredCache( m_IN ) );

	if (m_bLInvCacheInvalid) {
		m_oLInvCache.build( m_L_inv, m_sparse_descriptors );
		m_bLInvCacheInvalid = false;
	}


	for (int k = 0; k < m_n_kernels; k++) {

		if (m_bPredCacheInvalid) {
			const int src_nos  = structure.m_descriptors[ k ].m_descriptor_settings[ 0 ];
			const int src_N    = structure.m_descriptors[ k ].m_descriptor_settings[ 1 ];
			const int src_lmax = structure.m_descriptors[ k ].m_descriptor_settings[ 2 ];
			m_oaPredCache[ k ]->build( m_sparse_descriptors[ k ], src_nos, src_N, src_lmax );
		}

		#ifdef CXF_PROFILE_UNCERT
			const double t0 = omp_get_wtime();
		#endif

		const CXF_ClusterDescriptor & envs = m_sparse_descriptors[ k ];
		const CXF_DescriptorValues & struc = structure.m_descriptors[ k ];
		const double sig_sq = m_kernels[ k ]->m_kernel_hyperparameters[ 0 ] *
							  m_kernels[ k ]->m_kernel_hyperparameters[ 0 ];

		const double *dot_ptr = nullptr;
		std::vector<size_t> local_dot_off;
		size_t total_dot = 0;
		const std::vector<size_t> *dot_off_ptr = nullptr;

		if ((k < (int)m_oaPredCache.size()) && (m_oaPredCache[ k ] != nullptr)) {
			// Fast B2 path: kernel 0 writes ws.dot_buf (preserved for predict_mean(reuse_dot=true));
			// any additional B2 kernels write ws.extra_dot_buf so kernel 0 is never clobbered.
			const bool use_extra = (k > 0);
			compute_b2_dot_vals( *m_oaPredCache[ k ], struc, use_extra );
			total_dot   = m_oPredWorkspace.cached_total_dot;
			dot_ptr     = (total_dot > 0) ? (use_extra ? m_oPredWorkspace.extra_dot_buf.m_ptr : m_oPredWorkspace.dot_buf.m_ptr) : nullptr;
			dot_off_ptr = &m_oPredWorkspace.cached_dot_off;
		} else {
			// General NormalizedDotProduct path for non-B2 descriptors (multi-threaded OpenBLAS)
			const int n_types = envs.m_n_types;
			local_dot_off.assign( n_types, 0 );
			for (int s = 0; s < n_types; s++) {
				const int n_sp = envs.m_n_clusters_by_type[ s ];
				const int n_st = struc.m_n_clusters_by_type[ s ];
				if ((n_sp == 0) || (n_st == 0))
					continue;
				local_dot_off[ s ] = total_dot;
				total_dot += (size_t)n_sp * n_st;
			}
			double *buf = (total_dot > 0)
				? ((k == 0) ? m_oPredWorkspace.dot_buf.ensure( total_dot ) : m_oPredWorkspace.extra_dot_buf.ensure( total_dot ))
				: nullptr;
			for (int s = 0; s < n_types; s++) {
				const int n_sp = envs.m_n_clusters_by_type[ s ];
				const int n_st = struc.m_n_clusters_by_type[ s ];
				if ((n_sp == 0) || (n_st == 0))
					continue;
				Eigen::Map<Eigen::MatrixXd> dst( buf + local_dot_off[ s ], n_sp, n_st );
				dst.noalias() = *((Eigen::MatrixXd*)envs.m_descriptors[ s ].m_pMatrix) *
					((Eigen::MatrixXd*)struc.m_descriptors[ s ].m_pMatrix)->transpose();
			}
			dot_ptr     = buf;
			dot_off_ptr = &local_dot_off;
		}

		#ifdef CXF_PROFILE_UNCERT
			const double t1 = omp_get_wtime();
		#endif

		variances.push_back( compute_uncertainties_from_dots(
				m_IN, envs, struc, sig_sq, m_oLInvCache.by_kernel[ k ],
				dot_ptr, *dot_off_ptr, total_dot ) );

		#ifdef CXF_PROFILE_UNCERT
			const double t2 = omp_get_wtime();
			m_IN.pkiprintf( "Uncert[k=%d]: dot=%.2f ms  L_inv*K=%.2f ms  total=%.2f ms\n",
						k, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3 );
		#endif
	}

	m_bPredCacheInvalid = false;

	PK_TIMER_STOP_2( XFLARE_NDP_CompUncertaintiesFast );

	return variances;
}










// -----------------------------------------------------------------------------
// 3. Stage 2 Fused Mean Prediction (double sparsity + optional stress hook)
// -----------------------------------------------------------------------------
CPKLAVectorD CXF_SparseGP::envs_struc_predict_mean_ndp_b2(
		const CXF_ClusterDescriptor & envs,
		const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps,
		const CPKLAVectorD & alpha,
		bool reuse_dot /* = false */
) {

	PK_TIMER_START_2( XFLARE_NDP_B2_EnvsStrucPredMean );

	#ifdef CXF_PROFILE_PRED
		const double t0 = omp_get_wtime();
	#endif


	if (m_bPredCacheInvalid) {
		const int src_nos  = struc.m_descriptor_settings[ 0 ];
		const int src_N    = struc.m_descriptor_settings[ 1 ];
		const int src_lmax = struc.m_descriptor_settings[ 2 ];
		// We need to find some solution for a multi-kernel case...
		if (m_oaPredCache.size() == 0)
			m_oaPredCache.push_back( new CXF_PredCache( m_IN ) );
		m_oaPredCache[ 0 ]->build( envs, src_nos, src_N, src_lmax );
		m_bPredCacheInvalid = false;
	}


	// 1. Reuse dot_vals from compute_cluster_uncertainties(), or compute them now
	if (!reuse_dot)
		compute_b2_dot_vals( *m_oaPredCache[ 0 ], struc, false /*use_extra_dot_buf*/ );

	#ifdef CXF_PROFILE_PRED
		const double t1 = omp_get_wtime();
	#endif

	const double sig_sq       = hyps[ 0 ] * hyps[ 0 ];
	const int    n_types      = envs.m_n_types;
	const double empty_thresh = 1.0e-8;

	const int nos          = m_oaPredCache[ 0 ]->nos;
	const int N            = m_oaPredCache[ 0 ]->N;
	const int n_l          = m_oaPredCache[ 0 ]->n_l;
	const int n_radial     = m_oaPredCache[ 0 ]->n_radial;
	const int n_harmonics  = n_l * n_l;
	const int no_bond_vals = N * n_harmonics;
	const int n_blocks     = m_oaPredCache[ 0 ]->n_blocks;

	const int pred_size = 1 + struc.m_n_atoms * 3 + 6;
	CPKLAVectorD pred = CPKLAVectorD::Zero( m_IN, pred_size );

	const size_t total_dot = m_oPredWorkspace.cached_total_dot;

	if (total_dot == 0) {
		PK_TIMER_STOP_2( XFLARE_NDP_B2_EnvsStrucPredMean );
		return pred;
	}

	// Precompute atom_species and force_start once across all species
	std::vector<int> atom_species( struc.m_n_atoms, 0 );
	std::vector<int> force_start( struc.m_n_atoms + 1, 0 );
	for (int ts = 0; ts < nos; ++ts) {
		const std::vector<int> & idx = struc.m_atom_indices[ ts ];
		const std::vector<int> & cnt = struc.m_neighbor_counts[ ts ];
		for (size_t ti = 0; ti < idx.size(); ti++) {
			atom_species[ idx[ ti ] ] = ts;
			force_start[ idx[ ti ] + 1 ] = cnt[ ti ] * 3;
		}
	}
	for (int i = 0; i < struc.m_n_atoms; i++)
		force_start[ i + 1 ] += force_start[ i ];

	const double *sbv    = struc.m_single_bond_vals.GetRawPointer_CM_Const();
	const double *sbfd   = struc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	const size_t  sbv_y  = (size_t)struc.m_single_bond_vals.GetRows();
	const size_t  sbfd_y = (size_t)struc.m_single_bond_force_dervs.GetRows();

	const bool use_bitmask   = (nos <= 64);
	const uint64_t full_mask = (nos == 64) ? ~uint64_t{0} : ((uint64_t{1} << nos) - 1);

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int max_threads    = omp_get_max_threads();
	#endif

	// Per-species metadata needed for W, packW, V, and contr
	struct SpeciesWork {
		int n_sparse = 0, n_struc = 0;
		size_t dot_off = 0;
		std::vector<uint64_t> neigh_mask;
		std::vector<double> a, f2_coeff;
		std::vector<std::vector<int>> v_atoms;
		std::vector<size_t> v_off, wsub_off;
		std::vector<int> v_pos; // [b * n_struc + j]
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

	size_t total_Wsub = 0, total_V = 0;
	all_atoms.reserve( struc.m_n_atoms );

	// Setup for Steps 2–4 (reuses ws.cached_valid_atom and ws.cached_sbv_mask)
	for (int s = 0; s < n_types; s++) {

		const CXF_PredCache::SpeciesCache & sc = m_oaPredCache[ 0 ]->by_species[ s ];
		const int n_sparse = m_oPredWorkspace.cached_n_sparse[ s ];
		const int n_struc  = m_oPredWorkspace.cached_n_struc[ s ];

		if ((n_sparse == 0) || (n_struc == 0 )|| sc.blocks.empty())
			continue;

		SpeciesWork & w = sw[ s ];
		w.n_sparse = n_sparse;
		w.n_struc  = n_struc;
		w.dot_off  = m_oPredWorkspace.cached_dot_off[ s ];

		const std::vector<uint8_t> & valid_atom = m_oPredWorkspace.cached_valid_atom[ s ];
		const std::vector<size_t>  & sbv_mask   = m_oPredWorkspace.cached_sbv_mask[ s ];

		w.neigh_mask.assign( n_struc, full_mask );
		w.f2_coeff.assign( n_struc, 0.0 );

		for (int j = 0; j < n_struc; j++) {

			all_atoms.push_back( { s, j } );
			if (!valid_atom[ j ] || !use_bitmask)
				continue;

			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
			uint64_t nm = 0;
			for (int k = 0; k < n_neigh; k++)
				nm |= (uint64_t{1} << atom_species[ struc.m_neighbor_indices[ s ][ c_neigh + k ] ] );
			w.neigh_mask[ j ] = nm;
		}

		const int c_sparse = envs.m_cumulative_type_count[ s ];
		w.a.resize( n_sparse );
		for (int i = 0; i < n_sparse; i++) {
			const double ni = envs.m_descriptor_norms[ s ]( i );
			w.a[ i ] = (ni < empty_thresh) ? 0.0 : (2.0 * sig_sq * alpha( c_sparse + i ) / (ni * ni));
		}

		w.v_atoms.resize( n_blocks );
		w.v_off.assign( n_blocks, 0 );
		w.wsub_off.assign( n_blocks, 0 );
		w.v_pos.assign( (size_t)n_blocks * n_struc, -1 );

		for (int b = 0; b < n_blocks; b++) {

			const CXF_PredCache::PairBlock & pb = sc.blocks[ b ];
			const int mb = (int)pb.e_rows.size();

			if (mb == 0)
				continue;

			const uint64_t bit1 = uint64_t{ 1 } << pb.s1;
			const uint64_t bit2 = uint64_t{ 1 } << pb.s2;
			w.v_atoms[ b ].reserve( n_struc );

			for (int j = 0; j < n_struc; j++) {
				if (!valid_atom[ j ])
					continue;
				const bool b1 = (sbv_mask[ j ] & bit1) != 0;
				const bool b2 = (sbv_mask[ j ] & bit2) != 0;
				const bool n1 = (w.neigh_mask[ j ] & bit1) != 0;
				const bool n2 = (w.neigh_mask[ j ] & bit2) != 0;

				if ((n1 && b2) || (n2 && b1)) {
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

	// Heaviest blocks first for V, with sibling j-strips consecutive for L3 reuse of E_sub_T
	std::sort( v_blocks.begin(), v_blocks.end(), []( const VBlockRef & x, const VBlockRef & y ) {
			return x.weight > y.weight;
		} );
	const int jb_target = 48;
	v_tasks.reserve( v_blocks.size() * 4 );
	for (const auto & vb : v_blocks) {
		const int nv = (int)sw[ vb.s ].v_atoms[ vb.b ].size();
		const int n_strips = std::max( 1, (nv + jb_target - 1) / jb_target );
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
	#else
		const int use_threads = 1;
	#endif

	const double *dot_ptr = m_oPredWorkspace.dot_buf.m_ptr; // read-only: preserved from Step 1 / uncertainties
	double *W_ptr         = m_oPredWorkspace.W_buf.ensure( total_dot );
	double *Wsub_ptr      = m_oPredWorkspace.W_sub_buf.ensure( std::max<size_t>( 1, total_Wsub ) );
	double *V_packed      = m_oPredWorkspace.V_buf.ensure( std::max<size_t>( 1, total_V ) );
	double *thr_pred_all  = m_oPredWorkspace.thr_pred_buf.ensure( (size_t)use_threads * pred_size );

	double energy_total = 0.0;

	#ifdef CXF_PROFILE_PRED
		const double t2 = omp_get_wtime();
		double t3 = 0.0, t4 = 0.0, t5 = 0.0;
	#endif

	// Single parallel region for W(2) -> packW(3a) -> V(3b) -> contr(4)
	//#pragma omp parallel num_threads(use_threads)
	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int tid = omp_get_thread_num();
		#else
			const int tid = 0;
		#endif
		thread_local std::vector<double> w_bond;
		if (w_bond.size() < (size_t)n_radial * n_harmonics)
			w_bond.resize(  (size_t)n_radial * n_harmonics );

		// 2. Build W(i, j), energy_total, and f2_coeff[j] across all atoms
		//#pragma omp for reduction(+:energy_total) schedule(static)
		PK_PRAGMA_OMP( "omp for reduction(+:energy_total) schedule(static)" )
		for (int idx = 0; idx < n_atoms; idx++) {

			const int s     = all_atoms[ idx ].s;
			const int j     = all_atoms[ idx ].j;
			SpeciesWork & w = sw[ s ];
			const int n_sp  = w.n_sparse;

			double *w_col = W_ptr + w.dot_off + (size_t)j * n_sp;
			if (!m_oPredWorkspace.cached_valid_atom[ s ][ j ]) {
				std::memset( w_col, 0, (size_t)n_sp * sizeof(double) );
				continue;
			}
			const double nj      = struc.m_descriptor_norms[ s ]( j );
			const double inv_nj2 = 1.0 / (nj * nj);
			const double *d_col  = dot_ptr + w.dot_off + (size_t)j * n_sp;
			const double *a_ptr  = w.a.data();

			double sum_ad2 = 0.0;
			for (int i = 0; i < n_sp; i++) {
				const double d  = d_col[ i ];
				const double ad = a_ptr[ i ] * d;
				w_col[ i ] = ad * inv_nj2;
				sum_ad2 += ad * d;
			}
			energy_total += 0.5 * sum_ad2 * inv_nj2;
			w.f2_coeff[ j ] = sum_ad2 * inv_nj2 * inv_nj2;
		}

		#ifdef CXF_PROFILE_PRED
			#pragma omp master
			{ t3 = omp_get_wtime(); }
		#endif

		// 3a. Pack W_sub in 32-atom chunks across all sparse blocks of all species
		//#pragma omp for schedule(dynamic, 1)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_packW; t++) {
			const PackWTask & pt = packW_tasks[ t ];
			const CXF_PredCache::PairBlock & pb = m_oaPredCache[ 0 ]->by_species[ pt.s ].blocks[ pt.b ];
			const SpeciesWork & w = sw[ pt.s ];
			const int n_sp = w.n_sparse;
			const int mb = (int)pb.e_rows.size();
			const std::vector<int> & va = w.v_atoms[ pt.b ];
			double *dst_blk = Wsub_ptr + w.wsub_off[ pt.b ];

			for (int k = 0; k < pt.jjb; k++) {
				const int jj = pt.jj0 + k;
				const double *src = W_ptr + w.dot_off + (size_t)va[ jj ] * n_sp;
				double *dst       = dst_blk + (size_t)jj * mb;
				if (mb == n_sp) {
					std::memcpy( dst, src, (size_t)mb * sizeof(double) );
				} else {
					for (int r = 0; r < mb; r++)
						dst[ r ] = src[ pb.e_rows[ r ] ];
				}
			}
		}

		#ifdef CXF_PROFILE_PRED
			#pragma omp master
			{ t4 = omp_get_wtime(); }
		#endif

		// 3b. Contiguous NN DGEMM: V_strip = E_sub_T * W_strip across all species
		//#pragma omp for schedule(dynamic, 1)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int t = 0; t < n_v; t++) {
			const VTask & vt = v_tasks[ t ];
			const CXF_PredCache::PairBlock & pb = m_oaPredCache[ 0 ]->by_species[ vt.s ].blocks[ vt.b ];
			const SpeciesWork & w = sw[ vt.s ];
			const int mb = (int)pb.e_rows.size();
			const int nv = (int)w.v_atoms[ vt.b ].size();
			const double *Wb_p = ((mb == w.n_sparse) && (nv == w.n_struc))
									  ? (W_ptr + w.dot_off)
									  : (Wsub_ptr + w.wsub_off[ vt.b ]);

			Eigen::Map<const Eigen::MatrixXd> W_strip( Wb_p + (size_t)vt.j0 * mb, mb, vt.jb );
			Eigen::Map<Eigen::MatrixXd> V_strip(
				V_packed + w.v_off[vt.b] + (size_t)vt.j0 * pb.n_cols, pb.n_cols, vt.jb );
			//V_strip.noalias() = pb.E_sub_T * W_strip;
			V_strip.noalias() = *((Eigen::MatrixXd*)pb.E_sub_T.m_pMatrix) * W_strip;
		}

		#ifdef CXF_PROFILE_PRED
			#pragma omp master
			{ t5 = omp_get_wtime(); }
		#endif

		// 4. Lock-free bond contraction + force (and optional stress) accumulation across all atoms
		double *my_pred = thr_pred_all + (size_t)tid * pred_size;
		std::memset( my_pred, 0, (size_t)pred_size * sizeof(double) );

		//#pragma omp for schedule(dynamic, 2)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 2)" )
		for (int idx = 0; idx < n_atoms; idx++) {

			const int s = all_atoms[ idx ].s;
			const int j = all_atoms[ idx ].j;

			if (!m_oPredWorkspace.cached_valid_atom[ s ][ j ])
				continue;

			const SpeciesWork & w = sw[ s ];
			const CXF_PredCache::SpeciesCache & sc = m_oaPredCache[ 0 ]->by_species[ s ];
			const int atom    = struc.m_atom_indices[ s ][ j ];
			const int n_neigh = struc.m_neighbor_counts[ s ][ j ];
			const int c_neigh = struc.m_cumulative_neighbor_counts[ s ][ j ];
			const double *sbv_atom = sbv + (size_t)atom * sbv_y;
			const uint64_t nm = w.neigh_mask[ j ];
			const uint64_t bm = m_oPredWorkspace.cached_sbv_mask[ s ][ j ];

			for (int sp = 0; sp < nos; sp++)
				if (nm & (uint64_t{1} << sp))
					std::memset( &w_bond[ (size_t)sp * no_bond_vals ], 0, (size_t)no_bond_vals * sizeof(double) );

			for (int b = 0; b < n_blocks; b++) {

				const int jj = w.v_pos[ (size_t)b * w.n_struc + j ];
				if (jj < 0)
					continue;

				const CXF_PredCache::PairBlock & pb = sc.blocks[ b ];
				const double *vcol = V_packed + w.v_off[ b ] + (size_t)jj * pb.n_cols;
				const int s1 = pb.s1, s2 = pb.s2;
				int ci = 0;

				if (s1 == s2) {
					for (int n1_loc = 0; n1_loc < N; n1_loc++) {
						const int n1 = s1 * N + n1_loc;
						for (int n2_loc = n1_loc; n2_loc < N; n2_loc++) {
							const int n2 = s2 * N + n2_loc;
							for (int l = 0; l < n_l; l++) {
								const double v  = vcol[ ci++ ];
								const int lm0   = l * l;
								const int n_m   = 2 * l + 1;
								const int base1 = n1 * n_harmonics + lm0;
								const int base2 = n2 * n_harmonics + lm0;
								if (n1_loc == n2_loc) {
									const double v2 = 2.0 * v;
									for (int m = 0; m < n_m; ++m)
										w_bond[ base1 + m ] += v2 * sbv_atom[ base1 + m ];
								} else {
									for (int m = 0; m < n_m; ++m) {
										w_bond[ base1 + m ] += v * sbv_atom[ base2 + m ];
										w_bond[ base2 + m ] += v * sbv_atom[ base1 + m ];
									}
								}
							}
						}
					}
				} else {
					const bool do1 = ((nm & (uint64_t{1} << s1)) != 0) && ((bm & (uint64_t{1} << s2)) != 0);
					const bool do2 = ((nm & (uint64_t{1} << s2)) != 0) && ((bm & (uint64_t{1} << s1)) != 0);
					for (int n1_loc = 0; n1_loc < N; n1_loc++) {
						const int n1 = s1 * N + n1_loc;
						for (int n2_loc = 0; n2_loc < N; n2_loc++) {
							const int n2 = s2 * N + n2_loc;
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

			const double f2_c     = w.f2_coeff[ j ];
			const int atom_idx3   = 1 + 3 * atom;
			const size_t fstart_a = (size_t)force_start[ atom ];
			const CPKLAVectorD & struc_force_dot = struc.m_descriptor_force_dots[ s ];

			#ifdef CXF_COMPUTE_STRESS
				const int stress_base = 1 + 3 * struc.m_n_atoms;
			#endif

			for (int k = 0; k < n_neigh; k++) {
				const int neigh_idx = struc.m_neighbor_indices[ s ][ c_neigh + k ];
				const int k0        = atom_species[ neigh_idx ] * no_bond_vals;
				const size_t frow   = fstart_a + (size_t)k * 3;

				double f1_0 = 0.0, f1_1 = 0.0, f1_2 = 0.0;
				for (int p = 0; p < no_bond_vals; p++) {
					const double wp   = w_bond[ k0 + p ];
					const double *col = sbfd + (size_t)(k0 + p) * sbfd_y + frow;
					f1_0 += wp * col[ 0 ];
					f1_1 += wp * col[ 1 ];
					f1_2 += wp * col[ 2 ];
				}

				const int ind3       = 3 * (c_neigh + k);
				const int neigh_idx3 = 1 + 3 * neigh_idx;
				const double fv0 = f1_0 - f2_c * struc_force_dot( ind3     );
				const double fv1 = f1_1 - f2_c * struc_force_dot( ind3 + 1 );
				const double fv2 = f1_2 - f2_c * struc_force_dot( ind3 + 2 );

				my_pred[ atom_idx3      ] += fv0;
				my_pred[ atom_idx3  + 1 ] += fv1;
				my_pred[ atom_idx3  + 2 ] += fv2;
				my_pred[ neigh_idx3     ] -= fv0;
				my_pred[ neigh_idx3 + 1 ] -= fv1;
				my_pred[ neigh_idx3 + 2 ] -= fv2;

				#ifdef CXF_COMPUTE_STRESS
					// const double rx = struc.m_neighbor_coords[s](c_neigh + k, 0);
					// const double ry = struc.m_neighbor_coords[s](c_neigh + k, 1);
					// const double rz = struc.m_neighbor_coords[s](c_neigh + k, 2);
					// my_pred[stress_base + 0] += rx * fv0;
					// my_pred[stress_base + 1] += ry * fv1;
					// my_pred[stress_base + 2] += rz * fv2;
					// my_pred[stress_base + 3] += 0.5 * (ry * fv2 + rz * fv1);
					// my_pred[stress_base + 4] += 0.5 * (rx * fv2 + rz * fv0);
					// my_pred[stress_base + 5] += 0.5 * (rx * fv1 + ry * fv0);
				#endif
			}
		} // implicit barrier: all thread-local predictions ready

		// Lock-free parallel reduction into pred
		//#pragma omp for schedule(static)
		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int p = 0; p < pred_size; p++) {
			double sum = 0.0;
			for (int t = 0; t < use_threads; t++)
				sum += thr_pred_all[ (size_t)t * pred_size + p ];
			pred( p ) = sum;
		}
	}

	pred( 0 ) += energy_total;

	#ifdef CXF_COMPUTE_STRESS
		// pred.tail<6>() *= (-1.0 / struc.m_volume);
	#endif

	#ifdef CXF_PROFILE_PRED
		const double t6 = omp_get_wtime();
		m_IN.pkiprintf( "PredMean(reuse=%d) total=%.2f ms | dot=%.2f setup2=%.2f W=%.2f packW=%.2f V=%.2f contr=%.2f\n",
					reuse_dot ? 1 : 0, (t6 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3,
					(t3 - t2) * 1e3, (t4 - t3) * 1e3, (t5 - t4) * 1e3, (t6 - t5) * 1e3 );
	#endif

	// On the example of Omid's DEE 800 atom system, the workspace size is 210 MiB
	//m_oPredWorkspace.PrintBufferSize();

	PK_TIMER_STOP_2( XFLARE_NDP_B2_EnvsStrucPredMean );

	return pred;
}





#endif





#endif





