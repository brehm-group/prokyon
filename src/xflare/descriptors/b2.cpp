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
#include "../../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE


#include "b2.h"

#include "../cutoffs.h"
#include "descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "../y_grad.h"
#include "../../core/pk_tools.h"

#include <algorithm> // std::fill_n
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <numeric>
#include <vector>




#ifdef PK_NDP_FAST_BRANCH

	static void compute_b2_by_species(
			CPKInstance & inst,
			CXF_DescriptorValues & desc,
			const CPKLAMatrixD & single_bond_vals,
			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
			#else
				const CPKLAMatrixD & single_bond_force_dervs,
			#endif
			const std::vector<int> & unique_neighbor_count,
			const std::vector<int> & cumulative_neighbor_count,
			int nos, int N, int lmax
		);

#endif




CXF_B2::CXF_B2( CPKInstance & inst ) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default )
	#ifdef PK_MB_FAST_B2_FORCE_DOT
		, m_bEnvCacheChanged( true )
	#endif
	{

	m_descriptor_name = "B2";
}




CXF_B2::CXF_B2(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default )
	#ifdef PK_MB_FAST_B2_FORCE_DOT
		, m_bEnvCacheChanged( true )
	#endif
	{

	m_descriptor_name = "B2";

	m_radial_basis = radial_basis;
	m_cutoff_function = cutoff_function;
	m_radial_hyps = radial_hyps;
	m_cutoff_hyps = cutoff_hyps;
	m_descriptor_settings = descriptor_settings;

	set_radial_basis( radial_basis, m_radial_pointer );
	set_cutoff( cutoff_function, m_cutoff_pointer );

	// Create cutoff matrix.
	const int n_species = descriptor_settings[ 0 ];
	const double cutoff_val = radial_hyps[ 1 ];
	m_cutoffs = CPKLAMatrixD::Constant( m_IN, n_species, n_species, cutoff_val );
}




CXF_B2::CXF_B2(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKLAMatrixD & cutoffs
	) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default )
	#ifdef PK_MB_FAST_B2_FORCE_DOT
		, m_bEnvCacheChanged( true )
	#endif
	{

	m_descriptor_name = "B2";

	m_radial_basis = radial_basis;
	m_cutoff_function = cutoff_function;
	m_radial_hyps = radial_hyps;
	m_cutoff_hyps = cutoff_hyps;
	m_descriptor_settings = descriptor_settings;

	set_radial_basis( radial_basis, m_radial_pointer );
	set_cutoff( cutoff_function, m_cutoff_pointer );

	// Assign cutoff matrix.
	validate_cutoff_matrix( cutoffs, descriptor_settings[ 0 ], m_descriptor_name.c_str() );
	m_cutoffs = cutoffs;
}




double CXF_B2::max_cutoff() const {

	return ::max_cutoff( m_cutoffs );
}




void CXF_B2::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// Report radial basis set.
	coeff_file << m_radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = m_descriptor_settings[ 0 ];
	const int n_max     = m_descriptor_settings[ 1 ];
	const int l_max     = m_descriptor_settings[ 2 ];

	coeff_file << n_species << " " << n_max << " " << l_max << " ";
	coeff_file << coeff_size << "\n";
	coeff_file << m_cutoff_function << "\n";

	// Report cutoffs to 2 decimal places.
	coeff_file << std::fixed << std::setprecision( 2 );
	for (int i = 0; i < n_species; i ++)
		for (int j = 0; j < n_species; j ++)
			coeff_file << m_cutoffs( i, j ) << " ";

	coeff_file << "\n";
}




CXF_DescriptorValues CXF_B2::compute_struc( CXF_Structure & structure ) {

	PK_TIMER_START_2( XFLARE_B2_compute_struc );

	// Initialize descriptor values.
	CXF_DescriptorValues desc = CXF_DescriptorValues( m_IN, this );

	#ifdef PK_XFLARE_LOWMEM
		desc.m_descriptor_settings = m_descriptor_settings;
	#endif


	CPKLAMatrixD neighbor_coords( m_IN );
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos  = m_descriptor_settings[ 0 ];
	const int N    = m_descriptor_settings[ 1 ];
	const int lmax = m_descriptor_settings[ 2 ];

	#ifdef PK_XFLARE_LOWMEM

		single_bond_multiple_cutoffs(
			m_IN, desc.m_single_bond_vals, desc.m_single_bond_force_dervs, neighbor_coords,
			unique_neighbor_count, cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
			m_cutoff_pointer, nos, N, lmax, m_radial_hyps, m_cutoff_hyps, structure,
			m_cutoffs
		);

	#else

		CPKLAMatrixD single_bond_vals( m_IN );

		CPKLAMatrixD force_dervs( m_IN );

		single_bond_multiple_cutoffs(
			m_IN, single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
			m_cutoff_pointer, nos, N, lmax, m_radial_hyps, m_cutoff_hyps, structure,
			m_cutoffs
		);

	#endif


	// Compute descriptor values.
	// These variables are all unused in the fast code branch.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> B2_vals( m_IN );
	#else
		CPKLAMatrixD B2_vals( m_IN );
	#endif
	CPKLAVectorD B2_norms( m_IN ), B2_force_dots( m_IN );
	#ifndef PK_XFLARE_LOWMEM
		CPKLAMatrixD B2_force_dervs( m_IN );
	#endif


	#ifdef PK_NDP_FAST_BRANCH
		if (!m_bFastBranch) {
	#endif

		#ifdef PK_XFLARE_LOWMEM

			compute_b2(
				m_IN, B2_vals, B2_norms, B2_force_dots, desc.m_single_bond_vals,
				desc.m_single_bond_force_dervs, unique_neighbor_count, cumulative_neighbor_count,
				descriptor_indices, nos, N, lmax
			);

		#else

			compute_b2(
				m_IN, B2_vals, B2_force_dervs, B2_norms, B2_force_dots, single_bond_vals,
				force_dervs, unique_neighbor_count, cumulative_neighbor_count,
				descriptor_indices, nos, N, lmax
			);

		#endif

	#ifdef PK_NDP_FAST_BRANCH
		}
	#endif


	// Gather species information.
	const int noa = structure.m_noa;
	std::vector<int> species_count( nos, 0 );
	std::vector<int> neighbor_count( nos, 0 );
	for (int i = 0; i < noa; i++) {
		const int s = structure.m_species[ i ];
		const int n_neigh = unique_neighbor_count[ i ];
		species_count[ s ]++;
		neighbor_count[ s ] += n_neigh;
	}

	// Initialize arrays.
	//const int n_d = B2_vals.GetCols();
	const int n_radial = nos * N;
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);
	desc.m_n_descriptors = n_d;
	desc.m_n_types = nos;
	desc.m_n_atoms = noa;
	desc.m_volume = structure.m_volume;
	desc.m_cumulative_type_count.push_back( 0 );


	for (int s = 0; s < nos; s++) {

		const int n_s = species_count[ s ];
		const int n_neigh = neighbor_count[ s ];

		// Record species and neighbor count.
		desc.m_n_clusters_by_type.push_back( n_s );
		desc.m_cumulative_type_count.push_back( desc.m_cumulative_type_count[ s ] + n_s );
		desc.m_n_clusters += n_s;
		desc.m_n_neighbors_by_type.push_back( n_neigh );


		#ifdef PK_NDP_FAST_BRANCH
			if (m_bFastBranch)
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
					desc.m_descriptors.push_back( CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Unset( m_IN, n_s, n_d,
						(CPKMemLogID)PK_MEMLOG_LPMAT_DESCVALS_descriptors ) );
				#else
					desc.m_descriptors.push_back( CPKLAMatrixD::Unset( m_IN, n_s, n_d,
						(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_descriptors ) );
				#endif
			else
		#endif
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				desc.m_descriptors.push_back( CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Zero( m_IN, n_s, n_d,
					(CPKMemLogID)PK_MEMLOG_LPMAT_DESCVALS_descriptors ) );
		#else
				desc.m_descriptors.push_back( CPKLAMatrixD::Zero( m_IN, n_s, n_d,
					(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_descriptors ) );
		#endif


		#ifndef PK_XFLARE_LOWMEM
			// Unset rather than Zero: the assignment loop below covers every row of this matrix
			// (the per-atom blocks tile [0, n_neigh*3) exactly) and all n_d columns.
			desc.m_descriptor_force_dervs.push_back( CPKLAMatrixD::Unset( m_IN, n_neigh * 3, n_d,
				(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_desc_force_dervs ) );
		#endif


		desc.m_neighbor_coordinates.push_back( CPKLAMatrixD::Zero( m_IN, n_neigh, 3,
			(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_neighbor_coordinates ) );

		desc.m_cutoff_values.push_back( CPKLAVectorD::Ones( m_IN, n_s ) );
		desc.m_cutoff_dervs.push_back( CPKLAVectorD::Zero( m_IN, n_neigh * 3 ) );
		desc.m_descriptor_norms.push_back( CPKLAVectorD::Zero( m_IN, n_s ) );
		desc.m_descriptor_force_dots.push_back( CPKLAVectorD::Zero( m_IN, n_neigh * 3 ) );

		desc.m_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.m_cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.m_atom_indices.push_back( std::vector<int>( n_s, 0 ) );
		desc.m_neighbor_indices.push_back( std::vector<int>( n_neigh, 0 ) );
	}

	// Assign to structure.
	// The per-species running counts are prefix sums, which is the only thing that made this
	// loop sequential. Resolve them up front in one cheap pass, after which every iteration
	// writes to locations belonging solely to its own atom and the loop parallelizes.
	std::vector<int> atom_s_count( noa, 0 ); // index of atom i within its own species
	std::vector<int> atom_n_count( noa, 0 ); // neighbor offset of atom i within its own species


	{
		std::vector<int> species_counter( nos, 0 );
		std::vector<int> neighbor_counter( nos, 0 );

		for (int i = 0; i < noa; i++) {
			const int s = structure.m_species[ i ];
			atom_s_count[ i ] = species_counter[ s ]++;
			atom_n_count[ i ] = neighbor_counter[ s ];
			neighbor_counter[ s ] += unique_neighbor_count[ i ];
		}
	}

	// Total over all atoms, which cumulative_neighbor_count already accumulated.
	desc.m_n_neighbor_total = cumulative_neighbor_count[ noa ];


	PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < noa; i++) {

		const int s = structure.m_species[ i ];
		const int s_count = atom_s_count[ i ];
		const int n_neigh = unique_neighbor_count[ i ];
		const int n_count = atom_n_count[ i ];
		const int cum_neigh = cumulative_neighbor_count[ i ];


		#ifdef PK_NDP_FAST_BRANCH
			if (!m_bFastBranch) {
		#endif

				desc.m_descriptors[ s ].AssignRow( B2_vals, i, s_count );
				desc.m_descriptor_norms[ s ]( s_count ) = B2_norms( i );
				desc.m_descriptor_force_dots[ s ].AssignSegment( B2_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		#ifdef PK_NDP_FAST_BRANCH
			}
		#endif


		#ifndef PK_XFLARE_LOWMEM
			desc.m_descriptor_force_dervs[ s ].AssignBlock( B2_force_dervs, n_neigh * 3, n_d,
				cum_neigh * 3, 0, n_count * 3, 0 );
		#endif

		desc.m_neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );

		desc.m_neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.m_cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.m_atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.m_neighbor_indices[ s ][ n_count+z ] = descriptor_indices[ cum_neigh+z ];
	}


	#ifdef PK_NDP_FAST_BRANCH

		if (m_bFastBranch) {

			// Compute B2 descriptors, norms, and force dot products directly into species-grouped arrays.
			compute_b2_by_species(
				m_IN,
				desc,
				desc.m_single_bond_vals,
				desc.m_single_bond_force_dervs,
				unique_neighbor_count,
				cumulative_neighbor_count,
				nos, N, lmax
			);
		}

	#endif


	PK_TIMER_STOP_2( XFLARE_B2_compute_struc );

	return desc;
}




#ifdef PK_NDP_FAST_BRANCH


	// Measure detailed timing data
	//#define CXF_PROFILE_B2



	struct B2GroupDesc {
		int n_rows;
		const int *atom_indices; // nullptr => identity mapping r -> r
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
			CPKCustomFloat_DescVals *b2_ptr;          // column-major (n_rows x n_d)
		#else
			double *b2_ptr;          // column-major (n_rows x n_d)
		#endif
		CPKLAVectorD *norms;     // length n_rows
	};



	static void compute_b2_core(
			const std::vector<B2GroupDesc> & groups,
			const int *atom_group,   // length n_atoms (nullptr if single identity group)
			const int *atom_row,     // length n_atoms (nullptr if single identity group)
			CPKLAVectorD * const *group_force_dots, // per-group force_dots vectors
			const int * const *group_cum_neigh,     // per-group local cumulative neighbor counts (nullptr => global)
			const CPKLAMatrixD & single_bond_vals,
			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
			#else
				const CPKLAMatrixD & single_bond_force_dervs,
			#endif
			const std::vector<int> & unique_neighbor_count,
			const std::vector<int> & cumulative_neighbor_count,
			int nos, int N, int lmax,
			bool with_force_dervs
		) {

		#ifdef CXF_PROFILE_B2
			const double t0_wall = omp_get_wtime();
		#endif

		const int n_atoms     = single_bond_vals.GetCols();
		const int n_radial    = nos * N;
		const int n_harmonics = (lmax + 1) * (lmax + 1);
		const int n_bond      = n_radial * n_harmonics;
		const int n_l         = lmax + 1;
		const int n_pairs     = n_radial * (n_radial + 1) / 2;
		const int n_d         = n_pairs * n_l;

		if ((n_atoms == 0) || (n_d == 0) || groups.empty())
			return;

		int max_n_rows = 0;
		for (const auto & gr : groups)
			max_n_rows = std::max( max_n_rows, gr.n_rows );
		if (max_n_rows == 0)
			return;

		const double *sbv   = single_bond_vals.GetRawPointer_CM_Const();
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKCustomFloat_ForceDervs *sbfd  = single_bond_force_dervs.GetRawPointer_CM_Const();
		#else
			const double *sbfd  = single_bond_force_dervs.GetRawPointer_CM_Const();
		#endif
		const size_t sbv_y  = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();
		const size_t n_atoms_sz = (size_t)n_atoms;

		// Precompute pair index tables: pair(n1, n2) for 0 <= n1 <= n2 < n_radial
		std::vector<int> row_start( n_radial, 0 );
		std::vector<int> pair_n1( n_pairs );
		std::vector<int> pair_n2( n_pairs );
		{
			int p = 0;
			for (int n1 = 0; n1 < n_radial; n1++) {
				row_start[ n1 ] = p;
				for (int n2 = n1; n2 < n_radial; n2++) {
					pair_n1[ p ] = n1;
					pair_n2[ p ] = n2;
					++p;
				}
			}
		}

		const int max_stride_r = (max_n_rows + 7) & ~7;

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int use_threads = std::min( omp_get_max_threads(), std::max( 1, n_pairs ) );
		#else
			constexpr int use_threads = 1;
		#endif

		std::vector<double> V_blk( (size_t)n_bond * (size_t)max_stride_r );
		std::vector<int>    rad_active( n_radial, 0 );
		std::vector<double> norm_thr( (size_t)use_threads * (size_t)max_stride_r, 0.0 );
		std::vector<double> G_all( with_force_dervs ? (size_t)n_bond * n_atoms_sz : 0 );

		constexpr int RB      = 128; // L1 tile over atoms in Pass 2
		constexpr int CHUNK_A = 4;   // Contiguous global atoms per task in Pass 3
		const int n_chunks    = (n_atoms + CHUNK_A - 1) / CHUNK_A;
		const int n_nl_tasks  = n_radial * n_l;

		#ifdef CXF_PROFILE_B2
			double t_pack = 0.0, t_pass1 = 0.0, t_pass2 = 0.0, t_pass3 = 0.0;
			double t_mark = omp_get_wtime();
		#endif

		PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
		{
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				const int tid = omp_get_thread_num();
			#else
				constexpr int tid = 0;
			#endif
			double *my_normsq = norm_thr.data() + (size_t)tid * (size_t)max_stride_r;
			std::vector<double> gt_gen;
			std::vector<double> fdot_buf;
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
				std::vector<double> acc_gen; // Full-precision sums of the general l branch
			#endif

			if (with_force_dervs) {
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int p = 0; p < n_bond; p++)
					std::memset( G_all.data() + (size_t)p * n_atoms_sz, 0, n_atoms_sz * sizeof(double) );
			}

			for (size_t g = 0; g < groups.size(); g++) {

				const int n_rows = groups[ g ].n_rows;

				if (n_rows == 0)
					continue;

				const int stride_r       = (n_rows + 7) & ~7;
				const size_t n_rows_sz   = (size_t)n_rows;
				const int *atom_idx      = groups[ g ].atom_indices;
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
					CPKCustomFloat_DescVals *b2_ptr = groups[ g ].b2_ptr;
				#else
					double *b2_ptr           = groups[ g ].b2_ptr;
				#endif
				CPKLAVectorD & norms_vec = *groups[ g ].norms;

				std::memset( my_normsq, 0, n_rows_sz * sizeof(double) );

				#ifdef CXF_PROFILE_B2
					PK_PRAGMA_OMP( "omp master" )
					{ t_mark = omp_get_wtime(); }
				#endif

				// Pass 0: Pack sbv for this group into V_blk[p * stride_r + r]
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int n_rad = 0; n_rad < n_radial; n_rad++) {
					const int p_base = n_rad * n_harmonics;
					bool any_nz = false;
					for (int r = 0; r < n_rows; r++) {
						const int atom = atom_idx ? atom_idx[ r ] : r;
						const double *src = sbv + (size_t)atom * sbv_y + p_base;
						for (int h = 0; h < n_harmonics; h++) {
							const double val = src[ h ];
							V_blk[ (size_t)(p_base + h) * (size_t)(stride_r) + r ] = val;
							if (val != 0.0)
								any_nz = true;
						}
					}
					rad_active[ n_rad ] = any_nz ? 1 : 0;
				}

				#ifdef CXF_PROFILE_B2
					PK_PRAGMA_OMP( "omp master" )
					{ const double now = omp_get_wtime(); t_pack += now - t_mark; t_mark = now; }
				#endif

				// Pass 1: Column-parallel B2_vals (contiguous unit-stride writes per thread) + norm_sq
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int p = 0; p < n_pairs; p++) {
					const int n1 = pair_n1[ p ];
					const int n2 = pair_n2[ p ];
					const size_t col0 = (size_t)p * (size_t)n_l;

					if (!rad_active[ n1 ] || !rad_active[ n2 ]) {
						#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
							std::memset(
								(void*)(b2_ptr + col0 * n_rows_sz),
								0,
								(size_t)n_l * n_rows_sz * sizeof(CPKCustomFloat_DescVals)
							);
						#else
							std::memset(
								b2_ptr + col0 * n_rows_sz,
								0,
								(size_t)n_l * n_rows_sz * sizeof(double)
							);
						#endif
						continue;
					}

					const double *v1_base = V_blk.data() + (size_t)(n1 * n_harmonics) * (size_t)stride_r;
					const double *v2_base = V_blk.data() + (size_t)(n2 * n_harmonics) * (size_t)stride_r;

					for (int l = 0; l < n_l; l++) {
						#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
							CPKCustomFloat_DescVals * __restrict dst = b2_ptr + (col0 + (size_t)l) * n_rows_sz;
						#else
							double * __restrict dst = b2_ptr + (col0 + (size_t)l) * n_rows_sz;
						#endif
						const int h0 = l * l;

						if (l == 0) {
							const double * __restrict v1_0 = v1_base;
							const double * __restrict v2_0 = v2_base;
							for (int r = 0; r < n_rows; r++) {
								const double a = v1_0[ r ] * v2_0[ r ];
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
									dst[ r ].store( a );
								#else
									dst[ r ] = a;
								#endif
								my_normsq[ r ] += a * a;
							}
						} else if (l == 1) {
							const double * __restrict v1_0 = v1_base + (size_t)1 * stride_r;
							const double * __restrict v1_1 = v1_base + (size_t)2 * stride_r;
							const double * __restrict v1_2 = v1_base + (size_t)3 * stride_r;
							const double * __restrict v2_0 = v2_base + (size_t)1 * stride_r;
							const double * __restrict v2_1 = v2_base + (size_t)2 * stride_r;
							const double * __restrict v2_2 = v2_base + (size_t)3 * stride_r;
							for (int r = 0; r < n_rows; r++) {
								const double a = v1_0[ r ] * v2_0[ r ]
											   + v1_1[ r ] * v2_1[ r ]
											   + v1_2[ r ] * v2_2[ r ];
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
									dst[ r ].store( a );
								#else
									dst[ r ] = a;
								#endif
								my_normsq[ r ] += a * a;
							}
						} else if (l == 2) {
							const double * __restrict v1_0 = v1_base + (size_t)4 * stride_r;
							const double * __restrict v1_1 = v1_base + (size_t)5 * stride_r;
							const double * __restrict v1_2 = v1_base + (size_t)6 * stride_r;
							const double * __restrict v1_3 = v1_base + (size_t)7 * stride_r;
							const double * __restrict v1_4 = v1_base + (size_t)8 * stride_r;
							const double * __restrict v2_0 = v2_base + (size_t)4 * stride_r;
							const double * __restrict v2_1 = v2_base + (size_t)5 * stride_r;
							const double * __restrict v2_2 = v2_base + (size_t)6 * stride_r;
							const double * __restrict v2_3 = v2_base + (size_t)7 * stride_r;
							const double * __restrict v2_4 = v2_base + (size_t)8 * stride_r;
							for (int r = 0; r < n_rows; r++) {
								const double a = v1_0[ r ] * v2_0[ r ]
											   + v1_1[ r ] * v2_1[ r ]
											   + v1_2[ r ] * v2_2[ r ]
											   + v1_3[ r ] * v2_3[ r ]
											   + v1_4[ r ] * v2_4[ r ];
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
									dst[ r ].store( a );
								#else
									dst[ r ] = a;
								#endif
								my_normsq[ r ] += a * a;
							}
						} else if (l == 3) {
							const double * __restrict v1_0 = v1_base + (size_t)9  * stride_r;
							const double * __restrict v1_1 = v1_base + (size_t)10 * stride_r;
							const double * __restrict v1_2 = v1_base + (size_t)11 * stride_r;
							const double * __restrict v1_3 = v1_base + (size_t)12 * stride_r;
							const double * __restrict v1_4 = v1_base + (size_t)13 * stride_r;
							const double * __restrict v1_5 = v1_base + (size_t)14 * stride_r;
							const double * __restrict v1_6 = v1_base + (size_t)15 * stride_r;
							const double * __restrict v2_0 = v2_base + (size_t)9  * stride_r;
							const double * __restrict v2_1 = v2_base + (size_t)10 * stride_r;
							const double * __restrict v2_2 = v2_base + (size_t)11 * stride_r;
							const double * __restrict v2_3 = v2_base + (size_t)12 * stride_r;
							const double * __restrict v2_4 = v2_base + (size_t)13 * stride_r;
							const double * __restrict v2_5 = v2_base + (size_t)14 * stride_r;
							const double * __restrict v2_6 = v2_base + (size_t)15 * stride_r;
							for (int r = 0; r < n_rows; r++) {
								const double a = v1_0[ r ] * v2_0[ r ]
											   + v1_1[ r ] * v2_1[ r ]
											   + v1_2[ r ] * v2_2[ r ]
											   + v1_3[ r ] * v2_3[ r ]
											   + v1_4[ r ] * v2_4[ r ]
											   + v1_5[ r ] * v2_5[ r ]
											   + v1_6[ r ] * v2_6[ r ];
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
									dst[ r ].store( a );
								#else
									dst[ r ] = a;
								#endif
								my_normsq[ r ] += a * a;
							}
						} else {
							const int nm = 2 * l + 1;
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
								// Sum in full precision, round once at the end
								if (acc_gen.size() < n_rows_sz)
									acc_gen.resize( n_rows_sz );
								double * __restrict acc = acc_gen.data();
								std::memset( acc, 0, n_rows_sz * sizeof(double) );
							#else
								double * __restrict acc = dst;
								std::memset( acc, 0, n_rows_sz * sizeof(double) );
							#endif
							for (int m = 0; m < nm; m++) {
								const double * __restrict v1_m = v1_base + (size_t)(h0 + m) * stride_r;
								const double * __restrict v2_m = v2_base + (size_t)(h0 + m) * stride_r;
								for (int r = 0; r < n_rows; r++)
									acc[ r ] += v1_m[ r ] * v2_m[ r ];
							}
							for (int r = 0; r < n_rows; r++) {
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
									dst[ r ].store( acc[ r ] );
								#endif
								my_normsq[ r ] += acc[ r ] * acc[ r ];
							}
						}
					}
				}

				// Reduce per-thread norm_sq for this group
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int r = 0; r < n_rows; r++) {
					double nsq = 0.0;
					for (int th = 0; th < use_threads; th++)
						nsq += norm_thr[ (size_t)th * (size_t)max_stride_r + r ];
					norms_vec( r ) = std::sqrt( nsq );
				}

				#ifdef CXF_PROFILE_B2
					PK_PRAGMA_OMP( "omp master" )
					{ const double now = omp_get_wtime(); t_pass1 += now - t_mark; t_mark = now; }
				#endif

				if (!with_force_dervs)
					continue;

				// Pass 2: Compute G_all[p * n_atoms + atom] via independent (n, l) tasks (zero G reduction)
				PK_PRAGMA_OMP( "omp for schedule(dynamic, 2)" )
				for (int nl = 0; nl < n_nl_tasks; nl++) {
					const int n = nl / n_l;
					const int l = nl % n_l;
					if (!rad_active[ n ])
						continue;

					const int h0 = l * l;
					const int nm = 2 * l + 1;
					alignas(64) double gt[ 7 ][ RB ];

					for (int r0 = 0; r0 < n_rows; r0 += RB) {
						const int rb = std::min( RB, n_rows - r0 );

						if (l <= 3) {
							for (int m = 0; m < nm; m++)
								std::memset( gt[ m ], 0, (size_t)rb * sizeof(double) );

							for (int n2 = 0; n2 < n_radial; ++n2) {
								if (!rad_active[ n2 ])
									continue;

								const int p_idx = (n2 < n)
									? (row_start[ n2 ] + (n - n2))
									: (row_start[ n ]  + (n2 - n));
								const size_t col = (size_t)p_idx * (size_t)n_l + (size_t)l;
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
									const CPKCustomFloat_DescVals * __restrict a_ptr  = b2_ptr + col * n_rows_sz + r0;
								#else
									const double * __restrict a_ptr  = b2_ptr + col * n_rows_sz + r0;
								#endif
								const double *v2_base = V_blk.data()
									+ (size_t)(n2 * n_harmonics + h0) * (size_t)stride_r + r0;
								const double scale = (n2 == n) ? 2.0 : 1.0;

								if (l == 0) {
									const double * __restrict v0 = v2_base;
									double * __restrict g0 = gt[ 0 ];
									for (int u = 0; u < rb; u++)
										#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
											g0[ u ] += (scale * (double)a_ptr[ u ]) * v0[ u ];
										#else
											g0[ u ] += (scale * a_ptr[ u ]) * v0[ u ];
										#endif
								} else if (l == 1) {
									const double * __restrict v0 = v2_base;
									const double * __restrict v1 = v2_base + (size_t)1 * stride_r;
									const double * __restrict v2 = v2_base + (size_t)2 * stride_r;
									double * __restrict g0 = gt[ 0 ];
									double * __restrict g1 = gt[ 1 ];
									double * __restrict g2 = gt[ 2 ];
									for (int u = 0; u < rb; u++) {
										#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
											const double au = scale * (double)a_ptr[ u ];
										#else
											const double au = scale * a_ptr[ u ];
										#endif
										g0[ u ] += au * v0[ u ];
										g1[ u ] += au * v1[ u ];
										g2[ u ] += au * v2[ u ];
									}
								} else if (l == 2) {
									const double * __restrict v0 = v2_base;
									const double * __restrict v1 = v2_base + (size_t)1 * stride_r;
									const double * __restrict v2 = v2_base + (size_t)2 * stride_r;
									const double * __restrict v3 = v2_base + (size_t)3 * stride_r;
									const double * __restrict v4 = v2_base + (size_t)4 * stride_r;
									double * __restrict g0 = gt[ 0 ];
									double * __restrict g1 = gt[ 1 ];
									double * __restrict g2 = gt[ 2 ];
									double * __restrict g3 = gt[ 3 ];
									double * __restrict g4 = gt[ 4 ];
									for (int u = 0; u < rb; u++) {
										#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
											const double au = scale * (double)a_ptr[ u ];
										#else
											const double au = scale * a_ptr[ u ];
										#endif
										g0[ u ] += au * v0[ u ];
										g1[ u ] += au * v1[ u ];
										g2[ u ] += au * v2[ u ];
										g3[ u ] += au * v3[ u ];
										g4[ u ] += au * v4[ u ];
									}
								} else {
									const double * __restrict v0 = v2_base;
									const double * __restrict v1 = v2_base + (size_t)1 * stride_r;
									const double * __restrict v2 = v2_base + (size_t)2 * stride_r;
									const double * __restrict v3 = v2_base + (size_t)3 * stride_r;
									const double * __restrict v4 = v2_base + (size_t)4 * stride_r;
									const double * __restrict v5 = v2_base + (size_t)5 * stride_r;
									const double * __restrict v6 = v2_base + (size_t)6 * stride_r;
									double * __restrict g0 = gt[ 0 ];
									double * __restrict g1 = gt[ 1 ];
									double * __restrict g2 = gt[ 2 ];
									double * __restrict g3 = gt[ 3 ];
									double * __restrict g4 = gt[ 4 ];
									double * __restrict g5 = gt[ 5 ];
									double * __restrict g6 = gt[ 6 ];
									for (int u = 0; u < rb; u++) {
										#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
											const double au = scale * (double)a_ptr[ u ];
										#else
											const double au = scale * a_ptr[ u ];
										#endif
										g0[ u ] += au * v0[ u ];
										g1[ u ] += au * v1[ u ];
										g2[ u ] += au * v2[ u ];
										g3[ u ] += au * v3[ u ];
										g4[ u ] += au * v4[ u ];
										g5[ u ] += au * v5[ u ];
										g6[ u ] += au * v6[ u ];
									}
								}
							}

							for (int m = 0; m < nm; m++) {
								double * __restrict g_row = G_all.data() + (size_t)(n * n_harmonics + h0 + m) * n_atoms_sz;
								if (!atom_idx)
									std::memcpy( g_row + r0, gt[ m ], (size_t)rb * sizeof(double) );
								else for (int u = 0; u < rb; u++)
									g_row[ atom_idx[ r0 + u ] ] = gt[ m ][ u ];
							}
						} else {
							const size_t need = (size_t)nm * RB;
							if (gt_gen.size() < need)
								gt_gen.resize( need );
							std::memset( gt_gen.data(), 0, need * sizeof(double) );

							for (int n2 = 0; n2 < n_radial; n2++) {
								if (!rad_active[ n2 ])
									continue;

								const int p_idx = (n2 < n)
									? (row_start[ n2 ] + (n - n2))
									: (row_start[ n ]  + (n2 - n));
								const size_t col = (size_t)p_idx * (size_t)n_l + (size_t)l;
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
									const CPKCustomFloat_DescVals * __restrict a_ptr = b2_ptr + col * n_rows_sz + r0;
								#else
									const double * __restrict a_ptr = b2_ptr + col * n_rows_sz + r0;
								#endif
								const double *v2_base = V_blk.data() + (size_t)(n2 * n_harmonics + h0) * (size_t)stride_r + r0;
								const double scale = (n2 == n) ? 2.0 : 1.0;

								for (int m = 0; m < nm; m++) {
									const double * __restrict vm = v2_base + (size_t)m * stride_r;
									double * __restrict gm = gt_gen.data() + (size_t)m * RB;
									for (int u = 0; u < rb; u++)
										#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
											gm[ u ] += (scale * (double)a_ptr[ u ]) * vm[ u ];
										#else
											gm[ u ] += (scale * a_ptr[ u ]) * vm[ u ];
										#endif
								}
							}

							for (int m = 0; m < nm; m++) {
								double * __restrict g_row = G_all.data() + (size_t)(n * n_harmonics + h0 + m) * n_atoms_sz;
								const double * __restrict gm = gt_gen.data() + (size_t)m * RB;
								if (!atom_idx)
									std::memcpy( g_row + r0, gm, (size_t)rb * sizeof(double) );
								else for (int u = 0; u < rb; u++)
									g_row[ atom_idx[ r0 + u ] ] = gm[ u ];
							}
						}
					}
				}

				#ifdef CXF_PROFILE_B2
					PK_PRAGMA_OMP( "omp master" )
					{ const double now = omp_get_wtime(); t_pass2 += now - t_mark; t_mark = now; }
				#endif
			}

			// Pass 3: Contract G_all with sbfd across all global atoms in contiguous chunks
			if (with_force_dervs) {

				#ifdef CXF_PROFILE_B2
					PK_PRAGMA_OMP( "omp master" )
					{ t_mark = omp_get_wtime(); }
				#endif

				PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
				for (int ch = 0; ch < n_chunks; ch++) {
					const int a0 = ch * CHUNK_A;
					const int a1 = std::min( n_atoms, a0 + CHUNK_A );
					const int cb = a1 - a0;

					const int f_base  = cumulative_neighbor_count[ a0 ] * 3;
					const int f_end   = cumulative_neighbor_count[ a1 ] * 3;
					const int n_f_tot = f_end - f_base;
					if (n_f_tot == 0)
						continue;

					if ((int)fdot_buf.size() < n_f_tot)
						fdot_buf.resize( n_f_tot );
					std::memset( fdot_buf.data(), 0, (size_t)n_f_tot * sizeof(double) );

					for (int p = 0; p < n_bond; p++) {
						const double *g_row = G_all.data() + (size_t)p * n_atoms_sz + a0;
						bool any_nz = false;
						for (int u = 0; u < cb; u++) {
							if (g_row[ u ] != 0.0) {
								any_nz = true;
								break;
							}
						}
						if (!any_nz)
							continue;

						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
							const CPKCustomFloat_ForceDervs *s_col = sbfd + (size_t)p * sbfd_y;
						#else
							const double *s_col = sbfd + (size_t)p * sbfd_y;
						#endif
						for (int u = 0; u < cb; u++) {
							const double gp = g_row[ u ];
							if (gp == 0.0)
								continue;
							const int atom = a0 + u;
							const int nf   = unique_neighbor_count[ atom ] * 3;
							if (nf == 0)
								continue;
							const int f0 = cumulative_neighbor_count[ atom ] * 3;
							double * __restrict dst       = fdot_buf.data() + (f0 - f_base);
							#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
								const CPKCustomFloat_ForceDervs * __restrict src = s_col + f0;
							#else
								const double * __restrict src = s_col + f0;
							#endif
							for (int k = 0; k < nf; k++)
								#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
									dst[ k ] += (double)src[ k ] * gp;
								#else
									dst[ k ] += src[ k ] * gp;
								#endif
						}
					}

					for (int u = 0; u < cb; u++) {
						const int atom = a0 + u;
						const int nf   = unique_neighbor_count[ atom ] * 3;
						if (nf == 0)
							continue;
						const int f0 = cumulative_neighbor_count[ atom ] * 3;
						const double *src = fdot_buf.data() + (f0 - f_base);
						if (!atom_group) {
							CPKLAVectorD & fd = *group_force_dots[ 0 ];
							for (int k = 0; k < nf; k++)
								fd( f0 + k ) = src[ k ];
						} else {
							const int g_id     = atom_group[ atom ];
							const int g_r      = atom_row[ atom ];
							const int f_local  = group_cum_neigh[ g_id ][ g_r ] * 3;
							CPKLAVectorD & fd  = *group_force_dots[ g_id ];
							for (int k = 0; k < nf; k++)
								fd( f_local + k ) = src[ k ];
						}
					}
				}

				#ifdef CXF_PROFILE_B2
					PK_PRAGMA_OMP( "omp master" )
					{ t_pass3 = omp_get_wtime() - t_mark; }
				#endif
			}
		}

		#ifdef CXF_PROFILE_B2
			const double t_tot = omp_get_wtime() - t0_wall;
			std::printf(
				"  compute_b2_core (thr=%d, groups=%zu): wall=%.2f ms | packV=%.2f  pass1_B2=%.2f  pass2_G=%.2f  pass3_fdot=%.2f ms\n",
				use_threads, groups.size(),
				t_tot * 1e3, t_pack * 1e3, t_pass1 * 1e3, t_pass2 * 1e3, t_pass3 * 1e3
			);
		#endif
	}




	void compute_b2_fast(
			CPKInstance & inst,
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
				CPKLAMatrixCustom<CPKCustomFloat_DescVals> & B2_vals,
			#else
				CPKLAMatrixD & B2_vals,
			#endif
			CPKLAVectorD & B2_norms,
			CPKLAVectorD & B2_force_dots,
			const CPKLAMatrixD & single_bond_vals,
			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
			#else
				const CPKLAMatrixD & single_bond_force_dervs,
			#endif
			const std::vector<int> & unique_neighbor_count,
			const std::vector<int> & cumulative_neighbor_count,
			const std::vector<int> & descriptor_indices,
			int nos, int N, int lmax,
			bool with_force_dervs
		) {

		UNUSED(descriptor_indices);

		PK_TIMER_START_2B( inst, XFLARE_B2_compute_b2 );

		const int n_atoms     = single_bond_vals.GetCols();
		const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
		const int n_radial    = nos * N;
		const int n_d         = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
			B2_vals       = CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Unset( inst, n_atoms, n_d );
		#else
			B2_vals       = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
		#endif
		B2_norms      = CPKLAVectorD::Zero(  inst, n_atoms );
		B2_force_dots = CPKLAVectorD::Zero(  inst, n_neighbors * 3 );

		if ((n_atoms == 0) || (n_d == 0)) {
			PK_TIMER_STOP_2B( inst, XFLARE_B2_compute_b2 );
			return;
		}

		std::vector<B2GroupDesc> groups( 1 );
		groups[ 0 ] = { n_atoms, nullptr, B2_vals.GetRawPointer_CM_RW(), &B2_norms };
		CPKLAVectorD *fd_ptrs[ 1 ] = { &B2_force_dots };

		compute_b2_core(
			groups, nullptr, nullptr, fd_ptrs, nullptr,
			single_bond_vals, single_bond_force_dervs,
			unique_neighbor_count, cumulative_neighbor_count,
			nos, N, lmax, with_force_dervs
		);

		PK_TIMER_STOP_2B( inst, XFLARE_B2_compute_b2 );
	}




	static void compute_b2_by_species(
			CPKInstance & inst,
			CXF_DescriptorValues & desc,
			const CPKLAMatrixD & single_bond_vals,
			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
			#else
				const CPKLAMatrixD & single_bond_force_dervs,
			#endif
			const std::vector<int> & unique_neighbor_count,
			const std::vector<int> & cumulative_neighbor_count,
			int nos, int N, int lmax
		) {

		PK_TIMER_START_2B( inst, XFLARE_B2_compute_b2 );

		const int n_atoms = desc.m_n_atoms;

		if ((n_atoms == 0) || (desc.m_n_descriptors == 0)) {
			PK_TIMER_STOP_2B( inst, XFLARE_B2_compute_b2 );
			return;
		}

		std::vector<B2GroupDesc> groups( nos );
		std::vector<CPKLAVectorD *> fd_ptrs( nos, nullptr );
		std::vector<const int *> cum_neigh_ptrs( nos, nullptr );
		std::vector<int> atom_group( n_atoms, 0 );
		std::vector<int> atom_row( n_atoms, 0 );

		for (int s = 0; s < nos; s++) {
			const int n_s = desc.m_n_clusters_by_type[ s ];
			groups[ s ] = {
				n_s,
				n_s > 0 ? desc.m_atom_indices[ s ].data() : nullptr,
				n_s > 0 ? desc.m_descriptors[ s ].GetRawPointer_CM_RW() : nullptr,
				&desc.m_descriptor_norms[ s ]
			};
			fd_ptrs[ s ]        = &desc.m_descriptor_force_dots[ s ];
			cum_neigh_ptrs[ s ] = n_s > 0 ? desc.m_cumulative_neighbor_counts[ s ].data() : nullptr;

			for (int r = 0; r < n_s; r++) {
				const int a     = desc.m_atom_indices[ s ][ r ];
				atom_group[ a ] = s;
				atom_row[ a ]   = r;
			}
		}

		compute_b2_core(
			groups, atom_group.data(), atom_row.data(),
			fd_ptrs.data(), cum_neigh_ptrs.data(),
			single_bond_vals, single_bond_force_dervs,
			unique_neighbor_count, cumulative_neighbor_count,
			nos, N, lmax, true
		);

		PK_TIMER_STOP_2B( inst, XFLARE_B2_compute_b2 );
	}


#endif




void compute_b2(
		CPKInstance & inst,
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			CPKLAMatrixCustom<CPKCustomFloat_DescVals> & B2_vals,
		#else
			CPKLAMatrixD & B2_vals,
		#endif
		#ifndef PK_XFLARE_LOWMEM
			CPKLAMatrixD & B2_force_dervs,
		#endif
		CPKLAVectorD & B2_norms,
		CPKLAVectorD & B2_force_dots,
		const CPKLAMatrixD & single_bond_vals,
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
		#else
			const CPKLAMatrixD & single_bond_force_dervs,
		#endif
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		int nos, int N, int lmax,
		bool with_force_dervs
	) {

	UNUSED(descriptor_indices);

	PK_TIMER_START_2B( inst, XFLARE_B2_compute_b2 );

	#ifdef PK_OPT_RS // Matrix has been transposed to optimize access
		const int n_atoms = single_bond_vals.GetCols();
	#else
		const int n_atoms = single_bond_vals.GetRows();
	#endif
	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	// Initialize arrays.
	#ifdef PK_OPT_RS
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			B2_vals = CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Unset( inst, n_atoms, n_d );
		#else
			B2_vals = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
		#endif
	#else
		B2_vals = CPKLAMatrixD::Zero( inst, n_atoms, n_d );
	#endif
	B2_norms = CPKLAVectorD::Zero( inst, n_atoms );
	B2_force_dots = CPKLAVectorD::Zero( inst, n_neighbors * 3 );

	#ifndef PK_XFLARE_LOWMEM
		if (with_force_dervs)
			B2_force_dervs = CPKLAMatrixD::Zero( inst, n_neighbors * 3, n_d );
		// Cannot use "Unset" here, because it is nowhere initialized below...
		//B2_force_dervs = CPKLAMatrixD::Unset( inst, n_neighbors * 3, n_d );
	#endif

	#ifdef PK_OPT_RS
		// Moved raw pointer access into the interface
		//double *sbv = ((Eigen::MatrixXd*)single_bond_vals.m_pMatrix)->data();
		//double *sbfd = ((Eigen::MatrixXd*)single_bond_force_dervs.m_pMatrix)->data();
		const double *sbv = single_bond_vals.GetRawPointer_CM_Const();
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKCustomFloat_ForceDervs *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#else
			const double *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#endif
		const size_t sbv_y = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];

		// Callers that only need the descriptor values and their norms (e.g. compute_b2_norm, which recomputes
		// the derivatives on demand) skip the force derivative loops below by zeroing their upper bound.
		const int n_derv_neighbors = with_force_dervs ? n_atom_neighbors : 0;

		#ifdef PK_XFLARE_LOWMEM

			CPKLAMatrixD force_dervs_block( inst );
			if (with_force_dervs) {
				#ifdef PK_OPT_RS
					force_dervs_block = CPKLAMatrixD::Unset( inst, n_atom_neighbors * 3, n_d );
				#else
					force_dervs_block = CPKLAMatrixD::Zero( inst, n_atom_neighbors * 3, n_d );
				#endif
			}

		#endif

		#if defined(PK_OPT_RS) && defined(PK_XFLARE_LOWPREC_DESC_VALS)
			// Full-precision row of this atom, one per thread
			CPKLAVectorD B2_row = CPKLAVectorD::Unset( inst, n_d );
		#endif

		const int force_start = cumulative_neighbor_count[ atom ] * 3;
		int counter = 0; // n_d

		for (int n1 = 0; n1 < n_radial; n1++) {
			for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
				for (int l = 0; l < (lmax + 1); l++) {

					#ifdef PK_OPT_RS

						double a = 0;
						const int n1_l = n1 * n_harmonics + l * l;
						const int n2_l = n2 * n_harmonics + l * l;

						for (int m = 0; m < (2 * l + 1); m++)
							a += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbv[ (n2_l+m)+(atom)*sbv_y ];
							//single_bond_vals( n1_l+m,atom ) * single_bond_vals( n2_l+m,atom);

						#ifdef PK_XFLARE_LOWPREC_DESC_VALS
							//B2_vals( atom, counter ).store( a );
							B2_row( counter ) = a;
						#else
							B2_vals( atom, counter ) = a;
						#endif

						// Store force derivatives.
						for (int n = 0; n < n_derv_neighbors; n++) {
							for (int comp = 0; comp < 3; comp++) {
								double b = 0;
								const int ind = force_start + n * 3 + comp;

								for (int m = 0; m < (2 * l + 1); m++)
									#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
										b += sbv[ (n1_l+m)+(atom)*sbv_y ] * (double)sbfd[ ind+(n2_l+m)*sbfd_y ] +
												sbv[ (n2_l+m)+(atom)*sbv_y ] * (double)sbfd[ ind+(n1_l+m)*sbfd_y ];
									#else
										b += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
												sbv[ (n2_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];
									#endif

								#ifdef PK_XFLARE_LOWMEM
									// For LOWMEM we only fleetingly store the block required to compute the force_dot vector
									//force_dervs_block( n * 3 + comp, counter ) +=
									//	single_bond_vals( n1_l+m,atom ) * single_bond_force_dervs( ind, n2_l+m ) +
									//	single_bond_vals( n2_l+m,atom ) * single_bond_force_dervs( ind, n1_l+m );
									force_dervs_block( n * 3 + comp, counter ) = b;
								#else
									//B2_force_dervs( ind, counter ) +=
									//	single_bond_vals( n1_l+m,atom ) * single_bond_force_dervs( ind, n2_l+m ) +
									//	single_bond_vals( n2_l+m,atom ) * single_bond_force_dervs( ind, n1_l+m );
									B2_force_dervs( ind, counter ) = b;
								#endif

							} // comp
						} // n

					#else // Not PK_OPT_RS

						for (int m = 0; m < (2 * l + 1); m++) {

							const int n1_l = n1 * n_harmonics + l * l + m;
							const int n2_l = n2 * n_harmonics + l * l + m;

							B2_vals( atom, counter ) += single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n2_l );

							// Store force derivatives.
							for (int n = 0; n < n_derv_neighbors; n++) {
								for (int comp = 0; comp < 3; comp++) {

									const int ind = force_start + n * 3 + comp;

									#ifdef PK_XFLARE_LOWMEM
										// For LOWMEM we only fleetingly store the block required to compute the force_dot vector
										force_dervs_block( n * 3 + comp, counter ) +=
											single_bond_vals( atom, n1_l ) * single_bond_force_dervs( ind, n2_l ) +
											single_bond_vals( atom, n2_l ) * single_bond_force_dervs( ind, n1_l );
									#else
										B2_force_dervs( ind, counter ) +=
											single_bond_vals( atom, n1_l ) * single_bond_force_dervs( ind, n2_l ) +
											single_bond_vals( atom, n2_l ) * single_bond_force_dervs( ind, n1_l );
									#endif
								}
							} // neighbors
						} // m

					#endif

					counter++;
				} // l
			} // n2
		} // n1


		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			// Pack the full-precision row into the lower-precision matrix
			for (int k=0;k<n_d;k++)
				B2_vals( atom, k ).store( B2_row( k ) );
		#endif


		// Compute descriptor norm and force dot products.
		//B2_norms( atom ) = sqrt( inst.m_LA.DotP( B2_vals.GetRowVector( atom ), B2_vals.GetRowVector( atom ) ) );
		// MB 18.11.2026: Maybe slightly more efficient
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			B2_norms( atom ) = B2_row.GetNorm();
		#else
			B2_norms( atom ) = B2_vals.GetRowNorm( atom );
		#endif

		if (with_force_dervs && (n_atom_neighbors > 0)) {

			#ifdef PK_XFLARE_LOWMEM
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					B2_force_dots.AssignSegment( inst.m_LA.MatVecMul( force_dervs_block, B2_row ),
						n_atom_neighbors * 3, 0, force_start );
				#else
					B2_force_dots.AssignSegment( inst.m_LA.MatVecMul( force_dervs_block, B2_vals.GetRowVector( atom ) ),
						n_atom_neighbors * 3, 0, force_start );
				#endif
			#else
				B2_force_dots.AssignSegment(
					inst.m_LA.MatVecMul(
						B2_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ),
						B2_vals.GetRowVector( atom )
					),
					n_atom_neighbors * 3, 0, force_start
				);
			#endif
		}

	} // atom

	PK_TIMER_STOP_2B( inst, XFLARE_B2_compute_b2 );
}




void single_bond_multiple_cutoffs(
		CPKInstance & inst,
		CPKLAMatrixD & single_bond_vals,
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & force_dervs,
		#else
			CPKLAMatrixD & force_dervs,
		#endif
		CPKLAMatrixD & neighbor_coordinates,
		std::vector<int> & neighbor_count,
		std::vector<int> & cumulative_neighbor_count,
		std::vector<int> & neighbor_indices,
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
		std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
		int nos, int N, int lmax, const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps, /*const*/ CXF_Structure & structure,
		const CPKLAMatrixD & cutoffs
	) {

	PK_TIMER_START_2B( inst, XFLARE_B2_single_bond_mul_cut );

	const int n_atoms = structure.m_noa;
	const int n_neighbors = structure.m_n_neighbors;

	// Count atoms inside the descriptor cutoff.
	neighbor_count = std::vector<int>( n_atoms, 0 );
	std::vector<int> store_neighbors( n_neighbors, 0 );

	PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		const int central_species = structure.m_species[ i ];
		for (int j = 0; j < i_neighbors; j++) {
			const int current_count = neighbor_count[ i ];
			const int neigh_index = rel_index + j;
			const int neighbor_species = structure.m_neighbor_species[ neigh_index ];
			const double rcut = cutoffs( central_species, neighbor_species );
			const double r = structure.m_relative_positions( neigh_index, 0 );
			// Check that atom is within descriptor cutoff.
			if (r <= rcut) {
				const int struc_index = structure.m_structure_indices[ neigh_index ];
				// Update neighbor list.
				store_neighbors[ rel_index + current_count ] = struc_index;
				neighbor_count[ i ]++;
			}
		}
	}

	// Count cumulative number of unique neighbors.
	cumulative_neighbor_count = std::vector<int>( n_atoms + 1, 0 );

	for (int i = 1; i < n_atoms + 1; i++)
		cumulative_neighbor_count[ i ] += cumulative_neighbor_count[ i - 1 ] + neighbor_count[ i - 1 ];

	// Record neighbor indices.
	const int bond_neighbors = cumulative_neighbor_count[ n_atoms ];
	neighbor_indices = std::vector<int>( bond_neighbors, 0 );

	PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = neighbor_count[ i ];
		const int ind1 = cumulative_neighbor_count[ i ];
		const int ind2 = structure.m_cumulative_neighbor_count[ i ];
		for (int j = 0; j < i_neighbors; j++)
			neighbor_indices[ ind1 + j ] = store_neighbors[ ind2 + j ];
	}

	// Initialize single bond arrays.
	const int number_of_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * number_of_harmonics;
	const int single_bond_size = no_bond_vals * nos;

	#ifdef PK_OPT_RS
		single_bond_vals = CPKLAMatrixD::Zero( inst, single_bond_size, n_atoms );
	#else
		single_bond_vals = CPKLAMatrixD::Zero( inst, n_atoms, single_bond_size );
	#endif

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		force_dervs = CPKLAMatrixCustom<CPKCustomFloat_ForceDervs>::Unset( inst, bond_neighbors * 3, single_bond_size );
	#else
		force_dervs = CPKLAMatrixD::Zero( inst, bond_neighbors * 3, single_bond_size );
	#endif

	neighbor_coordinates = CPKLAMatrixD::Zero( inst, bond_neighbors, 3 );

	PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {

		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		const int central_species = structure.m_species[ i ];
		int neighbor_index = cumulative_neighbor_count[ i ];

		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			// Full-precision rows of the current neighbor, one per thread
			CPKLAMatrixD force_dervs_rows = CPKLAMatrixD::Unset( inst, 3, single_bond_size );
		#endif

		// Initialize radial hyperparameters.
		std::vector<double> new_radial_hyps = radial_hyps;

		// Initialize radial and spherical harmonic vectors.
		std::vector<double> g  = std::vector<double>( N, 0 );
		std::vector<double> gx = std::vector<double>( N, 0 );
		std::vector<double> gy = std::vector<double>( N, 0 );
		std::vector<double> gz = std::vector<double>( N, 0 );

		std::vector<double> h  = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hx = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hy = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hz = std::vector<double>( number_of_harmonics, 0 );

		int descriptor_counter;

		for (int j = 0; j < i_neighbors; j++) {

			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				force_dervs_rows.ZeroFill();
			#endif

			const int neigh_index = rel_index + j;
			const int neighbor_species = structure.m_neighbor_species[ neigh_index ];
			const double rcut = cutoffs( central_species, neighbor_species );
			const double r = structure.m_relative_positions( neigh_index, 0 );

			if (r > rcut)
				continue; // Skip if outside cutoff.

			const double x = structure.m_relative_positions( neigh_index, 1 );
			const double y = structure.m_relative_positions( neigh_index, 2 );
			const double z = structure.m_relative_positions( neigh_index, 3 );
			const int s = structure.m_neighbor_species[ neigh_index ];

			// Reset the endpoint of the radial basis set.
			new_radial_hyps[ 1 ] = rcut;

			// Store neighbor coordinates.
			neighbor_coordinates( neighbor_index, 0 ) = x;
			neighbor_coordinates( neighbor_index, 1 ) = y;
			neighbor_coordinates( neighbor_index, 2 ) = z;

			// Compute radial basis values and spherical harmonics.
			calculate_radial( inst, g, gx, gy, gz, radial_function, cutoff_function, x, y, z, r,
				rcut, N, new_radial_hyps, cutoff_hyps );

			get_Y( inst, h, hx, hy, hz, x, y, z, lmax );

			// Store the products and their derivatives.
			descriptor_counter = s * no_bond_vals;

			for (int radial_counter = 0; radial_counter < N; radial_counter++) {

				// Retrieve radial values.
				const double g_val  = g [ radial_counter ];
				const double gx_val = gx[ radial_counter ];
				const double gy_val = gy[ radial_counter ];
				const double gz_val = gz[ radial_counter ];

				for (int angular_counter = 0; angular_counter < number_of_harmonics; angular_counter++) {

					// Compute single bond value.
					const double h_val = h[ angular_counter ];
					const double bond = g_val * h_val;

					// Calculate derivatives with the product rule.
					const double bond_x = gx_val * h_val + g_val * hx[ angular_counter ];
					const double bond_y = gy_val * h_val + g_val * hy[ angular_counter ];
					const double bond_z = gz_val * h_val + g_val * hz[ angular_counter ];

					// Update single bond arrays.
					#ifdef PK_OPT_RS
						single_bond_vals( descriptor_counter, i ) += bond;
					#else
						single_bond_vals( i, descriptor_counter ) += bond;
					#endif

					#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
						// First, accumulate three rows in full precision
						force_dervs_rows( 0, descriptor_counter ) += bond_x;
						force_dervs_rows( 1, descriptor_counter ) += bond_y;
						force_dervs_rows( 2, descriptor_counter ) += bond_z;
					#else
						force_dervs( neighbor_index * 3,     descriptor_counter ) += bond_x;
						force_dervs( neighbor_index * 3 + 1, descriptor_counter ) += bond_y;
						force_dervs( neighbor_index * 3 + 2, descriptor_counter ) += bond_z;
					#endif

					descriptor_counter++;
				}
			}


			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?

				// Transfer the three full-precision rows to the lower-precision output matrix
				for (int k=0;k<single_bond_size;k++) {
					force_dervs( neighbor_index * 3,     k ).store( force_dervs_rows( 0, k ) );
					force_dervs( neighbor_index * 3 + 1, k ).store( force_dervs_rows( 1, k ) );
					force_dervs( neighbor_index * 3 + 2, k ).store( force_dervs_rows( 2, k ) );
				}

			#endif


			neighbor_index++;

		} // END for j < i_neighbors

	} // END for i < n_atoms


	if (structure.m_bStoreClusters) {

		structure.m_iaaaClusters.push_back( std::vector<std::vector<int> >( n_atoms ) );

		for (int i = 0; i < n_atoms; i++) {

			structure.m_iaaaClusters.back()[ i ].push_back( i );

			for (int j = 0; j < structure.m_neighbor_count[ i ]; j++) {

				const int neigh_index = structure.m_cumulative_neighbor_count[ i ] + j;
				const int neighbor_species = structure.m_neighbor_species[ neigh_index ];
				const double rcut = cutoffs( structure.m_species[ i ], neighbor_species );
				const double r = structure.m_relative_positions( neigh_index, 0 );

				if (r > rcut)
					continue; // Skip if outside cutoff.

				structure.m_iaaaClusters.back()[ i ].push_back( structure.m_structure_indices[ neigh_index ] );
			}
		}
	}


	PK_TIMER_STOP_2B( inst, XFLARE_B2_single_bond_mul_cut );
}




#ifdef UNUSED_CODE

// This function is deprecated and not used anymore !!
void compute_single_bond(
		CPKInstance & inst,
		CPKLAMatrixD & single_bond_vals, CPKLAMatrixD & force_dervs,
		CPKLAMatrixD & neighbor_coordinates,
		std::vector<int> & neighbor_count,
		std::vector<int> & cumulative_neighbor_count,
		std::vector<int> & neighbor_indices,
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
		std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
		int nos, int N, int lmax, const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps, const CXF_Structure & structure
	) {

	const int n_atoms = structure.m_noa;
	const int n_neighbors = structure.m_n_neighbors;

	// TODO: Make rcut an attribute of the descriptor calculator.
	const double rcut = radial_hyps[ 1 ];

	// Count atoms inside the descriptor cutoff.
	neighbor_count = std::vector<int>( n_atoms, 0 );
	std::vector<int> store_neighbors( n_neighbors, 0 );

	PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		for (int j = 0; j < i_neighbors; j++) {
			const int current_count = neighbor_count[ i ];
			const int neigh_index = rel_index + j;
			const double r = structure.m_relative_positions( neigh_index, 0 );
			// Check that atom is within descriptor cutoff.
			if (r <= rcut) {
				const int struc_index = structure.m_structure_indices[ neigh_index ];
				// Update neighbor list.
				store_neighbors[ rel_index + current_count ] = struc_index;
				neighbor_count[ i ]++;
			}
		}
	}

	// Count cumulative number of unique neighbors.
	cumulative_neighbor_count = std::vector<int>( n_atoms + 1, 0 );
	for (int i = 1; i < n_atoms + 1; i++)
		cumulative_neighbor_count[ i ] += cumulative_neighbor_count[ i - 1 ] + neighbor_count[ i - 1 ];

	// Record neighbor indices.
	const int bond_neighbors = cumulative_neighbor_count[ n_atoms ];
	neighbor_indices = std::vector<int>( bond_neighbors, 0 );

	PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = neighbor_count[ i ];
		const int ind1 = cumulative_neighbor_count[ i ];
		const int ind2 = structure.m_cumulative_neighbor_count[ i ];
		for (int j = 0; j < i_neighbors; j++)
			neighbor_indices[ ind1 + j ] = store_neighbors[ ind2 + j ];
	}

	// Initialize single bond arrays.
	const int number_of_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * number_of_harmonics;
	const int single_bond_size = no_bond_vals * nos;

	#ifdef PK_OPT_RS
		single_bond_vals = CPKLAMatrixD::Zero( inst, single_bond_size, n_atoms );
	#else
		single_bond_vals = CPKLAMatrixD::Zero( inst, n_atoms, single_bond_size );
	#endif
	force_dervs = CPKLAMatrixD::Zero( inst, bond_neighbors * 3, single_bond_size );
	neighbor_coordinates = CPKLAMatrixD::Zero( inst, bond_neighbors, 3 );

	PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {

		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		int neighbor_index = cumulative_neighbor_count[ i ];

		// Initialize radial and spherical harmonic vectors.
		std::vector<double> g  = std::vector<double>( N, 0 );
		std::vector<double> gx = std::vector<double>( N, 0 );
		std::vector<double> gy = std::vector<double>( N, 0 );
		std::vector<double> gz = std::vector<double>( N, 0 );

		std::vector<double> h  = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hx = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hy = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hz = std::vector<double>( number_of_harmonics, 0 );

		int descriptor_counter;

		for (int j = 0; j < i_neighbors; j++) {

			const int neigh_index = rel_index + j;
			const double r = structure.m_relative_positions( neigh_index, 0 );

			if (r > rcut)
				continue; // Skip if outside cutoff.

			const double x = structure.m_relative_positions( neigh_index, 1 );
			const double y = structure.m_relative_positions( neigh_index, 2 );
			const double z = structure.m_relative_positions( neigh_index, 3 );
			const int s = structure.m_neighbor_species[ neigh_index ];

			// Store neighbor coordinates.
			neighbor_coordinates( neighbor_index, 0 ) = x;
			neighbor_coordinates( neighbor_index, 1 ) = y;
			neighbor_coordinates( neighbor_index, 2 ) = z;

			// Compute radial basis values and spherical harmonics.
			calculate_radial( inst, g, gx, gy, gz, radial_function, cutoff_function, x, y, z, r,
				rcut, N, radial_hyps, cutoff_hyps );

			get_Y( inst, h, hx, hy, hz, x, y, z, lmax );

			// Store the products and their derivatives.
			descriptor_counter = s * no_bond_vals;

			for (int radial_counter = 0; radial_counter < N; radial_counter++) {

				// Retrieve radial values.
				const double g_val  =  g[ radial_counter ];
				const double gx_val = gx[ radial_counter ];
				const double gy_val = gy[ radial_counter ];
				const double gz_val = gz[ radial_counter ];

				for (int angular_counter = 0; angular_counter < number_of_harmonics; angular_counter++) {

					// Compute single bond value.
					const double h_val = h[ angular_counter ];
					const double bond = g_val * h_val;

					// Calculate derivatives with the product rule.
					const double bond_x = gx_val * h_val + g_val * hx[ angular_counter ];
					const double bond_y = gy_val * h_val + g_val * hy[ angular_counter ];
					const double bond_z = gz_val * h_val + g_val * hz[ angular_counter ];

					// Update single bond arrays.
					#ifdef PK_OPT_RS
						single_bond_vals( descriptor_counter, i ) += bond;
					#else
						single_bond_vals( i, descriptor_counter ) += bond;
					#endif

					force_dervs( neighbor_index * 3,     descriptor_counter ) += bond_x;
					force_dervs( neighbor_index * 3 + 1, descriptor_counter ) += bond_y;
					force_dervs( neighbor_index * 3 + 2, descriptor_counter ) += bond_z;

					descriptor_counter++;
				}
			}

			neighbor_index++;
		}
	}
}

#endif // UNUSED_CODE




#ifdef PK_XFLARE_LOWMEM


#ifdef PK_OPT_RS
	#define MB_OPT_261102 // A further optimization on top of Robert's,
                          // it saves a few percent runtime in compute_force_dot()
	#define PK_OPT_OS     // OS 12.11.2026: Contract the env descriptors with the
                          // single bond values first in compute_force_dot()
#endif



#ifdef PK_OPT_OS


// OS 12.11.2026: Each B2 term is a product of two single bond values, so the env descriptors
// are contracted with the single bond values first and then with their force dervs, in chunks
// of atom environments that keep the work array small enough for the cache.
// The (n_d x n_neighbors*3) descriptor_force_dervs is never built.
CPKLAMatrixD CXF_B2::compute_force_dot(
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
		#else
			const CPKLAMatrixD & env_descriptors,
		#endif
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dot );

	//const double t0 = PKGetTime();

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int N    = desc.m_descriptor_settings[ 1 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * n_harmonics;  // single bond values of one neighbor species
	const int n_envs = env_descriptors.GetRows();
	// Size of the work array per thread: half of one L2 cache was fastest, 256K if unknown
	static const int l2_bytes = GetL2CacheSize();  // read once per process
	const int chunk_bytes = (l2_bytes > 0) ? l2_bytes / 2 : 256 * 1024;

	// Environments per pass, a multiple of 8 for the vectorized loops
	int chunk = chunk_bytes / (n_radial * n_harmonics * (int)sizeof( double )) / 8 * 8;
	if (chunk < 8)
		chunk = 8;

	const int n_chunks = (n_envs + chunk - 1) / chunk;
	const int n_clusters = (int)desc.m_atom_indices[ species ].size();

	CPKLAMatrixD force_dot = CPKLAMatrixD::Unset( m_IN, n_envs, n_neighbors*3 );

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		const CPKCustomFloat_DescVals *envd = env_descriptors.GetRawPointer_CM_Const();
	#else
		const double *envd = env_descriptors.GetRawPointer_CM_Const();
	#endif
	const double *sbv = desc.m_single_bond_vals.GetRawPointer_CM_Const();
	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		const CPKCustomFloat_ForceDervs *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif
	const size_t sbv_y = (size_t)desc.m_single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
	double *fd = force_dot.GetRawPointer_CM_RW();

	// Species and first row in force_dervs of every atom
	std::vector<int> atom_species( desc.m_n_atoms, 0 );
	std::vector<int> force_start( desc.m_n_atoms + 1, 0 );

	for (int ts = 0; ts < nos; ts++) {
		for (int ti = 0; ti < (int)desc.m_atom_indices[ ts ].size(); ti++) {
			atom_species[ desc.m_atom_indices[ ts ][ ti ] ] = ts;
			force_start[ desc.m_atom_indices[ ts ][ ti ] + 1 ] = desc.m_neighbor_counts[ ts ][ ti ] * 3;
		}
	}

	for (int i = 0; i < desc.m_n_atoms; i++)
		force_start[ i + 1 ] += force_start[ i ];

	PK_PRAGMA_OMP( "omp parallel" )
	{
		std::vector<double> work( (size_t)n_radial * n_harmonics * chunk );  // single bond values x chunk

		// Chunk-major, so the threads share a chunk of env_descriptors,
		// and species with fewer atoms than threads still keep all threads busy
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int it = 0; it < n_chunks * n_clusters; it++) {

			const int e0 = (it / n_clusters) * chunk;
			const int ne = (n_envs - e0 < chunk) ? (n_envs - e0) : chunk;
			const int cluster = it % n_clusters;
			const int atom = desc.m_atom_indices[ species ][ cluster ];
			const int col_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
			const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];
			const double *sbv_atom = sbv + (size_t)atom * sbv_y;

			if (col_counter + (n_atom_neighbors - 1) * 3 + 2 >= force_dot.GetCols()) {
				m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (n_atom_neighbors - 1) * 3 + 2, force_dot.GetCols() );
				PKABORT;
			}

			// std::fill() compiles to memset(), which is expected to be faster than loop-based initialization
			std::fill_n( work.begin(), (size_t)n_radial * n_harmonics * ne, 0.0 );

			// MB: Optimized the nested loop structure via Gemini 4 Pro
			//     Gave around 5% faster execution in this routine in my tests...
			#define PK_FORCE_DOT_LOOP_OPT

			#ifdef PK_FORCE_DOT_LOOP_OPT

				// OS: The results are identical to the original loop,
				//     but it is only about 2% faster in my tests...

				// MB: Re-introduced __restrict, as it helps the compiler and does not hurt.
				//     We should use this in all places in the code where applicable to help optimization.
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					const CPKCustomFloat_DescVals * __restrict col = envd + e0;
				#else
					const double * __restrict col = envd + e0;
				#endif

				for (int n1 = 0; n1 < n_radial; n1++) {

					const size_t base1 = (size_t)n1 * n_harmonics;

					// Diagonal case (n2 == n1)
					size_t lm = 0;
					for (int l = 0; l <= lmax; l++, col += n_envs) {
						for (int m = 0; m < 2 * l + 1; m++, lm++) {
							const size_t n1_l = base1 + lm;
							double * __restrict w1 = &work[ n1_l * ne ];
							const double a = 2.0 * sbv_atom[ n1_l ];
							for (int e = 0; e < ne; e++)
								#ifdef PK_XFLARE_LOWPREC_DESC_VALS
									w1[ e ] += a * (double)col[ e ];
								#else
									w1[ e ] += a * col[ e ];
								#endif
						} // for m
					} // for l

					// Off-diagonal cases (n2 > n1): w1 and w2 never alias
					for (int n2 = n1 + 1; n2 < n_radial; n2++) {
						const size_t base2 = (size_t)n2 * n_harmonics;
						lm = 0;
						for (int l = 0; l <= lmax; l++, col += n_envs) {
							for (int m = 0; m < 2 * l + 1; m++, lm++) {
								const size_t n1_l = base1 + lm;
								const size_t n2_l = base2 + lm;
								double * __restrict w1 = &work[ n1_l * ne ];
								double * __restrict w2 = &work[ n2_l * ne ];
								const double a1 = sbv_atom[ n1_l ];
								const double a2 = sbv_atom[ n2_l ];
								for (int e = 0; e < ne; e++) {
									#ifdef PK_XFLARE_LOWPREC_DESC_VALS
										w1[ e ] += a2 * (double)col[ e ];
										w2[ e ] += a1 * (double)col[ e ];
									#else
										w1[ e ] += a2 * col[ e ];
										w2[ e ] += a1 * col[ e ];
									#endif
								}
							} // for m
						} // for l
					} // for n2

				} // for n1

			#else // Omid's original code - definitely keep for the readability

				// work( n2_l, e ) = sum_n1 env_descriptors( e, counter ) * single_bond_vals( atom, n1_l )
				// References to equations from Drautz PRB 99 014104 2019
				int counter = 0;  // descriptor, column of env_descriptors
				for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42
					for (int n2 = n1; n2 < n_radial; n2++) {
						for (int l = 0; l < (lmax + 1); l++) {
							const double * col = envd + (size_t)counter * n_envs + e0;
							for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
								const int n1_l = n1 * n_harmonics + l * l + m;
								const int n2_l = n2 * n_harmonics + l * l + m;
								double * w1 = &work[ (size_t)n1_l * ne ];
								if (n1 == n2) {
									const double a = 2.0 * sbv_atom[ n1_l ];
									for (int e = 0; e < ne; e++)
										w1[ e ] += a * col[ e ];
								} else {
									double * w2 = &work[ (size_t)n2_l * ne ];
									const double a1 = sbv_atom[ n1_l ];
									const double a2 = sbv_atom[ n2_l ];
									for (int e = 0; e < ne; e++) {
										w1[ e ] += a2 * col[ e ];
										w2[ e ] += a1 * col[ e ];
									}
								}
							}
							counter++;
						} // l
					} // n2
				} // n1

			#endif


			// force_dot( e, tcol ) = sum_k single_bond_force_dervs( ind, k ) * work( k, e )
			// force_dervs of a neighbor are zero outside the block of its species
			for (int n = 0; n < n_atom_neighbors; n++) {

				const int k0 = atom_species[ desc.m_neighbor_indices[ species ][ col_counter / 3 + n ] ] * no_bond_vals;
				const size_t ind = (size_t)force_start[ atom ] + n * 3;  // row of force_dervs

				for (int comp = 0; comp < 3; comp++) {

					const int tcol = col_counter + n * 3 + comp;  // column of force_dot
					double * out = fd + (size_t)tcol * n_envs + e0;

					for (int e = 0; e < ne; e++)
						out[ e ] = 0;

					for (int k = 0; k < no_bond_vals; k++) {
						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
							const double c = (double)sbfd[ ind + comp + (k0 + k) * sbfd_y ];
						#else
							const double c = sbfd[ ind + comp + (k0 + k) * sbfd_y ];
						#endif
						const double * w = &work[ (size_t)(k0 + k) * ne ];
						for (int e = 0; e < ne; e++)
							out[ e ] += c * w[ e ];
					}
				} // force component
			} // neighbor
		} // chunk and cluster
	}

	PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

	//m_IN.pkiprintf( "@ spc=%d, nos=%d, N=%2d, lmax=%d, n_nb=%4d, n_envs=%4d, n_clusters=%4d, chunk=%3d, n_chunks=%3d, time=%8.6f s\n",
	//	species, nos, N, lmax, n_neighbors, n_envs, n_clusters, chunk, n_chunks, PKGetTime()-t0 );

	return force_dot;
}


#else // not PK_OPT_OS


CPKLAMatrixD CXF_B2::compute_force_dot(
		const CPKLAMatrixD & env_descriptors, const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dot );

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int N    = desc.m_descriptor_settings[ 1 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	#ifdef LOWMEM_MATRIX

		// MB 18.09.2025: Replace many Matrix-Vector products by one Matrix-Matrix product.
		// Faster, but slightly more (local) memory usage.

		#ifdef PK_OPT_RS // GetRawPointer_CM_Const
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_d, n_neighbors*3 );
			//double *sbv = ((Eigen::MatrixXd*)desc.single_bond_vals.m_pMatrix)->data();
			//double *sbfd = ((Eigen::MatrixXd*)desc.single_bond_force_dervs.m_pMatrix)->data();
			const double *sbv = desc.m_single_bond_vals.GetRawPointer_CM_Const();
			const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			const size_t sbv_y = (size_t)desc.m_single_bond_vals.GetRows();
			const size_t sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
			//double *dfd = ((Eigen::MatrixXd*)descriptor_force_dervs.m_pMatrix)->data();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();
		#else
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( m_IN, n_d, n_neighbors*3 );
		#endif

		//if (static_cast<size_t>( n_d ) * n_neighbors * 3 > static_cast<size_t>( m_IN.m_iLowMemMaxLocal ))
		//	m_IN.m_iLowMemMaxLocal = static_cast<int>( static_cast<size_t>( n_d ) * n_neighbors * 3 );

		//m_IN.pkiprintf( "@ n_radial = %d, lmax = %d, cluster_count = %d\n", n_radial, lmax, (int)desc.m_atom_indices[ species ].size() );

		//m_IN.pkiprintf( "@ n_envs = %d\n", env_descriptors.GetRows() );
		// Typical values n_radial = 100, lmax = 3, cluster_count = 800, n_atom_neighbors = 30
		// Typical runtime of up to 250 ms

		PK_PRAGMA_OMP( "omp parallel for" )
		for (int cluster = 0; cluster < (int)desc.m_atom_indices[ species ].size(); cluster++) {

			const int atom = desc.m_atom_indices[ species ][ cluster ];
			const int col_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
			const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];

			#if defined(PK_OPT_RS) && defined(MB_OPT_261102) // MB 02.11.2026: A further optimization try
				const int atom_sbv_y = atom * (int)sbv_y;
			#endif

			int force_start = 0;
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.m_atom_indices[ ts ].size();ti++)
					if (desc.m_atom_indices[ ts ][ ti ] < atom)
						force_start += desc.m_neighbor_counts[ ts ][ ti ] * 3;

			if (col_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetCols()) {
				m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetCols() );
				PKABORT;
			}

			//m_IN.pkiprintf( "  @ n_atom_neighbors = %d\n", n_atom_neighbors );

			for (int n = 0; n < n_atom_neighbors; n++) {
				for (int comp = 0; comp < 3; comp++) {

					const int ind = force_start + n * 3 + comp;  // row of force_dervs
					//m_IN.pkiprintf( "XFLARE_B2_compute_force_dot %d %d %d %d\n",species,cluster,atom,ind);
					const int tcol = col_counter + n * 3 + comp;  // column of descriptor_force_dervs

					#if defined(PK_OPT_RS) && defined(MB_OPT_261102) // MB 02.11.2026: A further optimization try
						int counter = tcol*(int)dfd_y;  // descriptor, column of force_dervs
					#else 
						int counter = 0;  // descriptor, column of force_dervs
					#endif

					// References to equations from Drautz PRB 99 014104 2019
					for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
						for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
							for (int l = 0; l < (lmax + 1); l++) {
								#ifdef PK_OPT_RS
									const int n1_l = n1 * n_harmonics + l * l;
									const int n2_l = n2 * n_harmonics + l * l;
									#ifdef MB_OPT_261102 // MB 02.11.2026: A further optimization try
										dfd[ counter ] = 0;
										const int mmax = 2 * l + 1;
										int tidx1 = n1_l+atom_sbv_y;
										int tidx2 = n2_l+atom_sbv_y;
										int tidx3 = ind+n2_l*(int)sbfd_y;
										int tidx4 = ind+n1_l*(int)sbfd_y;
										for (int m = 0; m < mmax; m++) {  // Eq. 41
											dfd[ counter ] += sbv[ tidx1 ] * sbfd[ tidx3 ] + sbv[ tidx2 ] * sbfd[ tidx4 ];
											tidx1++;
											tidx2++;
											tidx3 += (int)sbfd_y;
											tidx4 += (int)sbfd_y;
										}
									#else // Robert's original optimized code
										double a = 0;  //descriptor_force_dervs( counter, tcol );
										for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
											//a += desc.single_bond_vals( atom, n1_l+m ) * desc.single_bond_force_dervs( ind, n2_l+m ) +
											//     desc.single_bond_vals( atom, n2_l+m ) * desc.single_bond_force_dervs( ind, n1_l+m );
											//a += sbv[ atom+(n1_l+m)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
											//     sbv[ atom+(n2_l+m)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];
											a += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
												 sbv[ (n2_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];
										}
										//descriptor_force_dervs( counter, tcol ) = a;
										dfd[ counter+tcol*dfd_y ] = a;
									#endif
								#else // Not PK_OPT_RS
									int n1_l = n1 * n_harmonics + l * l;
									int n2_l = n2 * n_harmonics + l * l;
									for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
										descriptor_force_dervs( counter, tcol ) +=
											desc.m_single_bond_vals( atom, n1_l ) * desc.m_single_bond_force_dervs( ind, n2_l ) +
											desc.m_single_bond_vals( atom, n2_l ) * desc.m_single_bond_force_dervs( ind, n1_l );
										n1_l++;
										n2_l++;
									} // descriptor
								#endif
								counter++;
							} // l
						} // n2
					} // n1
				} // force component
			} // neighbor

			//m_IN.pkiprintf( "XFLARE_B2_compute_force_dot end %d %d %f\n",species, cluster,omp_get_wtime()-t0);

		} // cluster

		const CPKLAMatrixD force_dot = LA_MatMatMul( env_descriptors, descriptor_force_dervs );

		//usage.Report();

		PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

		return force_dot;

	#else // not LOWMEM_MATRIX *********************************************************************************************************

		#define MB_NEXT_TRY

		#ifdef MB_NEXT_TRY

			CPKLAMatrixD force_dot = CPKLAMatrixD::Zero( m_IN, env_descriptors.GetRows(), n_neighbors*3 );

			PK_PRAGMA_OMP( "omp parallel for" )
			for (int cluster = 0; cluster < (int)desc.m_atom_indices[ species ].size(); cluster++) {

				const int atom = desc.m_atom_indices[ species ][ cluster ];
				int col_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;

				int force_start = 0;
				for (int ts=0;ts<nos;ts++)
					for (int ti=0;ti<(int)desc.m_atom_indices[ ts ].size();ti++)
						if (desc.m_atom_indices[ ts ][ ti ] < atom)
							force_start += desc.m_neighbor_counts[ ts ][ ti ] * 3;

				for (int n = 0; n < desc.m_neighbor_counts[ species ][ cluster ]; n++) {

					for (int comp = 0; comp < 3; comp++) {

						const int ind = force_start + n * 3 + comp;  // row of force_dervs
						int counter = 0;  // descriptor, column of force_dervs
						CPKLAVectorD descriptor_force_dervs_row = CPKLAVectorD::Zero( m_IN, n_d );

						// References to equations from Drautz PRB 99 014104 2019
						for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
							for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
								for (int l = 0; l < (lmax + 1); l++) {
									for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
										const int n1_l = n1 * n_harmonics + l * l + m;
										const int n2_l = n2 * n_harmonics + l * l + m;
										descriptor_force_dervs_row( counter ) +=
											desc.m_single_bond_vals( atom, n1_l ) * desc.m_single_bond_force_dervs( ind, n2_l ) +
											desc.m_single_bond_vals( atom, n2_l ) * desc.m_single_bond_force_dervs( ind, n1_l );
									} // descriptor
									counter++;
								} // l
							} // n2
						} // n1

						force_dot.AssignColumn( LA_MatVecMul( env_descriptors, descriptor_force_dervs_row ),
							col_counter + n * 3 + comp );

					} // force component

				} // neighbor

			} // cluster

			PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

			return force_dot;

		#else

			// Hossam's original LOWMEM implementation

			const int n_atoms = desc.n_atoms;

			CPKLAMatrixD force_dot = CPKLAMatrixD::Zero( env_descriptors.GetRows(), n_neighbors*3 );

			PK_PRAGMA_OMP( "omp parallel for" )
			for (int atom = 0; atom < n_atoms; atom++) {

				if (species != str.species[ atom ])
					continue;

				int col_counter = 0;

				for (int atom_i=0; atom_i < atom; atom_i++)
					if (str.species[ atom_i ] == species)
						col_counter += str.neighbor_count[ atom_i ] * 3;

				const int force_start = str.cumulative_neighbor_count[ atom ] * 3;

				if (col_counter + (str.neighbor_count[ atom ]-1)*3 + 2 >= force_dot.GetCols()) {
					m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
						col_counter + (str.neighbor_count[ atom ]-1)*3 + 2, force_dot.GetCols() );
					PKABORT;
				}

				for (int n = 0; n < str.neighbor_count[ atom ]; n++) {

					for (int comp = 0; comp < 3; comp++) {

						const int ind = force_start + n * 3 + comp;  // row of force_dervs
						int counter = 0;  // descriptor, column of force_dervs
						CPKLAVectorD descriptor_force_dervs_row = CPKLAVectorD::Zero( n_d );

						// References to equations from Drautz PRB 99 014104 2019
						for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
							for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
								for (int l = 0; l < (lmax + 1); l++) {
									for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
										const int n1_l = n1 * n_harmonics + l * l + m;
										const int n2_l = n2 * n_harmonics + l * l + m;
										descriptor_force_dervs_row( counter ) +=
											desc.single_bond_vals( atom, n1_l ) * desc.single_bond_force_dervs( ind, n2_l ) +
											desc.single_bond_vals( atom, n2_l ) * desc.single_bond_force_dervs( ind, n1_l );
									} // descriptor
									counter++;
								} // l
							} // n2
						} // n1

						force_dot.AssignColumn( PK_MatVecMul( env_descriptors, descriptor_force_dervs_row ),
							col_counter + n * 3 + comp );

					} // force component

				} // neighbor

			} // cluster

			PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

			return force_dot;

		#endif

	#endif
}


#endif // PK_OPT_OS




/**
 * @brief Reconstructs the local force derivative matrix for a specific atomic species.
 *
 * Generates a temporary matrix containing the spatial derivatives of the B2 descriptors
 * with respect to the coordinates of all neighboring atoms.
 *
 * @param desc    The DescriptorValues object.
 * @param species The central atom species currently being evaluated.
 *
 * @return CPKLAMatrixD The force derivative matrix for the specified species as
 * (Forces [n_neighbors * 3] x Descriptors [n_d]).
 */
#ifdef PK_OPT_OS


// OS 19.11.2026: As in compute_force_dot(), the force dervs of a neighbor are zero outside
// the block of its species, so only the terms with force dervs in that block are summed.
CPKLAMatrixD CXF_B2::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dervs );

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int N    = desc.m_descriptor_settings[ 1 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);
	const int n_clusters = (int)desc.m_atom_indices[ species ].size();

	CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_neighbors*3, n_d ); // (forces x features)

	const double *sbv = desc.m_single_bond_vals.GetRawPointer_CM_Const();
	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		const CPKCustomFloat_ForceDervs *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif
	const size_t sbv_y = (size_t)desc.m_single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
	double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
	const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();

	// Species and first row in force_dervs of every atom
	std::vector<int> atom_species( desc.m_n_atoms, 0 );
	std::vector<int> force_start( desc.m_n_atoms + 1, 0 );

	for (int ts = 0; ts < nos; ts++) {
		for (int ti = 0; ti < (int)desc.m_atom_indices[ ts ].size(); ti++) {
			atom_species[ desc.m_atom_indices[ ts ][ ti ] ] = ts;
			force_start[ desc.m_atom_indices[ ts ][ ti ] + 1 ] = desc.m_neighbor_counts[ ts ][ ti ] * 3;
		}
	}

	for (int i = 0; i < desc.m_n_atoms; i++)
		force_start[ i + 1 ] += force_start[ i ];

	// One item per cluster and n1: its columns of descriptor_force_dervs stay in cache,
	// and species with fewer atoms than threads still keep all threads busy
	PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
	for (int it = 0; it < n_clusters * n_radial; it++) {

		const int cluster = it / n_radial;
		const int n1 = it % n_radial;
		const int atom = desc.m_atom_indices[ species ][ cluster ];
		const int row_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
		const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];
		const double *sbv_atom = sbv + (size_t)atom * sbv_y;

		if (row_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetRows()) {
			m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dervs(): Error: Row index out of range (%d/%d).\n\n",
				row_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetRows() );
			PKABORT;
		}

		// Columns (n1, n2 >= n1, l) of this item, the first one is counter0
		const int counter0 = (n1 * n_radial - n1 * (n1 - 1) / 2) * (lmax + 1);
		const int n_cols = (n_radial - n1) * (lmax + 1);

		for (int c = 0; c < n_cols; c++)
			std::fill_n( dfd + (size_t)(counter0 + c) * dfd_y + row_counter, n_atom_neighbors * 3, 0.0 );

		for (int n = 0; n < n_atom_neighbors; n++) {

			const int t = atom_species[ desc.m_neighbor_indices[ species ][ row_counter / 3 + n ] ];
			const bool f1 = (n1 / N == t);  // force dervs at n1 are nonzero
			const size_t ind = (size_t)force_start[ atom ] + n * 3;  // row of force_dervs

			for (int n2 = n1; n2 < n_radial; n2++) {

				const bool f2 = (n2 / N == t);  // force dervs at n2 are nonzero
				if (!f1 && !f2)
					continue;

				for (int l = 0; l < (lmax + 1); l++) {

					const int n1_l = n1 * n_harmonics + l * l;
					const int n2_l = n2 * n_harmonics + l * l;
					const int n_m  = 2 * l + 1;
					const int counter = counter0 + (n2 - n1) * (lmax + 1) + l;  // column of descriptor_force_dervs
					double *out = dfd + (size_t)counter * dfd_y + row_counter + n * 3;

					for (int comp = 0; comp < 3; comp++) {

						double a = 0;

						if (f1 && f2) {
							for (int m = 0; m < n_m; m++)
								#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
									a += sbv_atom[ n1_l + m ] * (double)sbfd[ ind + comp + (n2_l + m) * sbfd_y ] +
										 sbv_atom[ n2_l + m ] * (double)sbfd[ ind + comp + (n1_l + m) * sbfd_y ];
								#else
									a += sbv_atom[ n1_l + m ] * sbfd[ ind + comp + (n2_l + m) * sbfd_y ] +
										 sbv_atom[ n2_l + m ] * sbfd[ ind + comp + (n1_l + m) * sbfd_y ];
								#endif
						} else if (f2) {
							for (int m = 0; m < n_m; m++)
								#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
									a += sbv_atom[ n1_l + m ] * (double)sbfd[ ind + comp + (n2_l + m) * sbfd_y ];
								#else
									a += sbv_atom[ n1_l + m ] * sbfd[ ind + comp + (n2_l + m) * sbfd_y ];
								#endif
						} else {
							for (int m = 0; m < n_m; m++)
								#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
									a += sbv_atom[ n2_l + m ] * (double)sbfd[ ind + comp + (n1_l + m) * sbfd_y ];
								#else
									a += sbv_atom[ n2_l + m ] * sbfd[ ind + comp + (n1_l + m) * sbfd_y ];
								#endif
						}

						out[ comp ] = a;
					} // force component
				} // l
			} // n2
		} // neighbor
	} // cluster and n1

	PK_TIMER_STOP_2( XFLARE_B2_compute_force_dervs );

	return descriptor_force_dervs;
}


#else // not PK_OPT_OS


CPKLAMatrixD CXF_B2::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	#ifdef LOWMEM_MATRIX

		PK_TIMER_START_2( XFLARE_B2_compute_force_dervs );

		const int nos  = desc.m_descriptor_settings[ 0 ];
		const int N    = desc.m_descriptor_settings[ 1 ];
		const int lmax = desc.m_descriptor_settings[ 2 ];
		const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
		const int n_radial = nos * N;
		const int n_harmonics = (lmax + 1) * (lmax + 1);
		const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

		#ifdef PK_OPT_RS
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_neighbors*3, n_d ); // (forces x features)
			const double *sbv = desc.m_single_bond_vals.GetRawPointer_CM_Const();
			const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			const size_t sbv_y = (size_t)desc.m_single_bond_vals.GetRows();
			const size_t sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();
		#else
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( m_IN, n_neighbors*3, n_d );
		#endif

		//if (static_cast<size_t>( n_d ) * n_neighbors * 3 > static_cast<size_t>( m_IN.m_iLowMemMaxLocal ))
		//	m_IN.m_iLowMemMaxLocal = static_cast<int>( static_cast<size_t>( n_d ) * n_neighbors * 3 );

		PK_PRAGMA_OMP( "omp parallel for" )
		for (int cluster = 0; cluster < (int)desc.m_atom_indices[ species ].size(); cluster++) {

			const int atom = desc.m_atom_indices[ species ][ cluster ];
			const int row_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
			const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];

			int force_start = 0;
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.m_atom_indices[ ts ].size();ti++)
					if (desc.m_atom_indices[ ts ][ ti ] < atom)
						force_start += desc.m_neighbor_counts[ ts ][ ti ] * 3;

			if (row_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetRows()) {
				m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dervs(): Error: Row index out of range (%d/%d).\n\n",
					row_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetRows() );
				PKABORT;
			}

			int counter = 0;

			for (int n1 = 0; n1 < n_radial; n1++) {
				for (int n2 = n1; n2 < n_radial; n2++) {
					for (int l = 0; l < (lmax + 1); l++) {

						const int n1_l = n1 * n_harmonics + l * l;
						const int n2_l = n2 * n_harmonics + l * l;
						const int n_m  = 2 * l + 1;

						#ifdef PK_OPT_RS
							const double *sbv1 = sbv + n1_l + atom * sbv_y;
							const double *sbv2 = sbv + n2_l + atom * sbv_y;
						#endif

						for (int n = 0; n < n_atom_neighbors; n++) {
							for (int comp = 0; comp < 3; comp++) {

								const int ind  = force_start + n * 3 + comp;  // row of force_dervs
								const int trow = row_counter + n * 3 + comp;  // row of descriptor_force_dervs

								double a = 0;

								#ifdef PK_OPT_RS
									for (int m = 0; m < n_m; m++)
										a += sbv1[ m ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
											 sbv2[ m ] * sbfd[ ind+(n1_l+m)*sbfd_y ];

									dfd[ trow + counter * dfd_y ] = a;
								#else
									for (int m = 0; m < n_m; m++)
										a += desc.m_single_bond_vals( atom, n1_l + m ) * desc.m_single_bond_force_dervs( ind, n2_l + m ) +
											 desc.m_single_bond_vals( atom, n2_l + m ) * desc.m_single_bond_force_dervs( ind, n1_l + m );

									descriptor_force_dervs( trow, counter ) = a;
								#endif

							} // force component
						} // neighbor

						counter++;
					} // l
				} // n2
			} // n1

		} // cluster

		PK_TIMER_STOP_2( XFLARE_B2_compute_force_dervs );

		return descriptor_force_dervs;

	#else // not LOWMEM_MATRIX

		UNUSED( desc ); UNUSED( species );

		m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dervs: Error: The non-LOWMEM_MATRIX path is not implemented.\n\n" );
		PKABORT;

	#endif
}


#endif // PK_OPT_OS


#endif






#ifdef PK_MB_FAST_B2_FORCE_DOT






// The Eigen include needs to go away here... Work in progress

#ifdef PK_USE_BLAS
	#define EIGEN_USE_BLAS
	#define EIGEN_USE_LAPACKE
#endif

#define EIGEN_MPL2_ONLY

#include "../../../contrib/Eigen/Dense"






inline static int popcount64( uint64_t x ) {

	#if defined(__GNUC__) || defined(__clang__)
		return __builtin_popcountll( x );
	#else
		int c = 0;
		while (x) {
			x &= (x - 1);
			c++;
		}
		return c;
	#endif
}




inline static size_t desc_col_index( int a, int b, int l, int n_radial, int n_l ) {

	const int lo = (a <= b) ? a : b;
	const int hi = (a <= b) ? b : a;
	const int pair_idx = lo * n_radial - (lo * (lo - 1)) / 2 + (hi - lo);

	return (size_t)pair_idx * n_l + l;
}




// Register-blocked Phase 2 kernel for a single neighbor (3 contiguous components).
// Eliminates tiny OpenBLAS dgemm_ dispatches; writes directly into force_dot.
inline static void phase2_direct_3cols(
		const double * __restrict W_c,
		const double * __restrict D_neigh,
		double * __restrict out0,
		double * __restrict out1,
		double * __restrict out2,
		int ne, int k_p2, bool overwrite
	) {

	const double * __restrict d0 = D_neigh;
	const double * __restrict d1 = D_neigh + k_p2;
	const double * __restrict d2 = D_neigh + 2 * k_p2;

	const int EB = 16;
	int eb = 0;
	for (; eb + EB <= ne; eb += EB) {
		alignas(64) double acc0[ EB ], acc1[ EB ], acc2[ EB ];
		if (overwrite) {
			for (int e = 0; e < EB; e++) {
				acc0[ e ] = 0.0;
				acc1[ e ] = 0.0;
				acc2[ e ] = 0.0;
			}
		} else {
			for (int e = 0; e < EB; e++) {
				acc0[ e ] = out0[ eb + e ];
				acc1[ e ] = out1[ eb + e ];
				acc2[ e ] = out2[ eb + e ];
			}
		}
		for (int k = 0; k < k_p2; k++) {
			const double * __restrict wk = W_c + (size_t)k * ne + eb;
			const double c0 = d0[ k ], c1 = d1[ k ], c2 = d2[ k ];
			for (int e = 0; e < EB; e++) {
				const double wv = wk[ e ];
				acc0[ e ] += c0 * wv;
				acc1[ e ] += c1 * wv;
				acc2[ e ] += c2 * wv;
			}
		}
		for (int e = 0; e < EB; e++) {
			out0[ eb + e ] = acc0[ e ];
			out1[ eb + e ] = acc1[ e ];
			out2[ eb + e ] = acc2[ e ];
		}
	}
	const int rem = ne - eb;
	if (rem > 0) {
		alignas(64) double acc0[ EB ], acc1[ EB ], acc2[ EB ];
		if (overwrite) {
			for (int e = 0; e < rem; e++) {
				acc0[ e ] = 0.0;
				acc1[ e ] = 0.0;
				acc2[ e ] = 0.0;
			}
		} else {
			for (int e = 0; e < rem; e++) {
				acc0[ e ] = out0[ eb + e ];
				acc1[ e ] = out1[ eb + e ];
				acc2[ e ] = out2[ eb + e ];
			}
		}
		for (int k = 0; k < k_p2; ++k) {
			const double * __restrict wk = W_c + (size_t)k * ne + eb;
			const double c0 = d0[ k ], c1 = d1[ k ], c2 = d2[ k ];
			for (int e = 0; e < rem; e++) {
				const double wv = wk[ e ];
				acc0[ e ] += c0 * wv;
				acc1[ e ] += c1 * wv;
				acc2[ e ] += c2 * wv;
			}
		}
		for (int e = 0; e < rem; e++) {
			out0[ eb + e ] = acc0[ e ];
			out1[ eb + e ] = acc1[ e ];
			out2[ eb + e ] = acc2[ e ];
		}
	}
}




void CXF_B2_EnvCache::build(
		const CPKLAMatrixD & env_descriptors,
		int nos_, int N_, int lmax_,
		const std::vector<int> & species_counts
	) {

	PK_TIMER_START_3( XFLARE_B2_BuildEnvCache );

	nos      = nos_;
	N        = N_;
	lmax     = lmax_;
	n_l      = lmax + 1;
	n_radial = nos * N;
	n_envs   = (int)env_descriptors.GetRows();

	s1_perm.resize( nos );
	std::iota( s1_perm.begin(), s1_perm.end(), 0 );
	if ((int)species_counts.size() == nos) {
		std::stable_sort( s1_perm.begin(), s1_perm.end(), [&]( int a, int b ) {
				return species_counts[ a ] > species_counts[ b ];
			} );
	}

	if (n_envs == 0) {
		n_chunks = 0;
		data.clear();
		tile_offsets.clear();
		PK_TIMER_STOP_3( XFLARE_B2_BuildEnvCache );
		return;
	}

	// Target E_tile + W (target_cols_W=128) <= 95% of Zen 4's 1 MB L2 -> ne_chunk = 48
	const int target_cols_W = 128;
	const int target_l2     = 1024 * 1024;
	const int bytes_per_e = N * (n_radial + target_cols_W) * (int)sizeof(double);
	int l2_ne  = std::max( 16, (target_l2 * 95 / 100) / std::max( 1, bytes_per_e ) / 16 * 16 );
	int par_ne = std::max( 16, (n_envs / 24) / 8 * 8 );
	ne_chunk   = std::min( { l2_ne, par_ne, n_envs } );
	n_chunks   = (n_envs + ne_chunk - 1) / ne_chunk;

	tile_offsets.resize( (size_t)n_chunks * nos * n_l + 1, 0 );
	size_t total_doubles = 0;
	for (int ch = 0; ch < n_chunks; ch++) {
		const int ne = std::min( ne_chunk, n_envs - ch * ne_chunk );
		const size_t tile_sz = (size_t)ne * N * n_radial;
		for (int s2 = 0; s2 < nos; s2++) {
			for (int l = 0; l < n_l; l++) {
				const size_t idx = ((size_t)ch * nos + s2) * n_l + l;
				tile_offsets[ idx ] = total_doubles;
				total_doubles += tile_sz;
			}
		}
	}
	tile_offsets.back() = total_doubles;
	data.resize( total_doubles );

	const double* envd = env_descriptors.GetRawPointer_CM_Const();
	const int total_tiles = n_chunks * nos * n_l;

	//#pragma omp parallel for schedule(static)
	PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
	for (int t = 0; t < total_tiles; t++) {
		const int l  = t % n_l;
		const int s2 = (t /  n_l) % nos;
		const int ch =  t / (n_l  * nos);
		const int e0 = ch * ne_chunk;
		const int ne = std::min( ne_chunk, n_envs - e0 );
		const size_t rows_A = (size_t)ne * N;
		double *dst_tile = data.data() + tile_offsets[ t ];

		for (int p = 0; p < nos; p++) {
			const int s1 = s1_perm[ p ];
			for (int n1_loc = 0; n1_loc < N; n1_loc++) {
				const int n1_orig = s1 * N + n1_loc;
				double *dst_col = dst_tile + (size_t)(p * N + n1_loc) * rows_A;
				for (int n2_loc = 0; n2_loc < N; n2_loc++) {
					const int n2_orig = s2 * N + n2_loc;
					const double *src = envd + desc_col_index( n1_orig, n2_orig, l, n_radial, n_l ) * n_envs + e0;
					double *dst = dst_col + (size_t)n2_loc * ne;
					if (n1_orig == n2_orig) {
						for (int e = 0; e < ne; e++)
							dst[ e ] = 2.0 * src[ e ];
					} else {
						std::memcpy( dst, src, (size_t)ne * sizeof(double) );
					}
				}
			}
		}
	}

	PK_TIMER_STOP_3( XFLARE_B2_BuildEnvCache );
}





//#define MEASURE_THREAD_TIMING




void CXF_B2::compute_force_dot_fast(
		const CPKLAMatrixD & env_descriptors,
		const CXF_DescriptorValues & desc,
		const int species,
		CPKLAMatrixD_Workspace & force_dot
) {

	PK_TIMER_START_2( XFLARE_B2_ComputeForceDotFast );

	//const double tx = PKGetTime();

	#ifdef MEASURE_THREAD_TIMING
		const double t_func_start = omp_get_wtime();
	#endif

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int N    = desc.m_descriptor_settings[ 1 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];

	if (m_bEnvCacheChanged) {
		if ((int)m_oaEnvCache.size() == 0)
			for (int z=0;z<nos;z++)
				m_oaEnvCache.push_back( CXF_B2_EnvCache( m_IN ) );
		if ((int)m_baEnvCacheChanged.size() != nos)
			m_baEnvCacheChanged.resize( nos );
		for (int z=0;z<(int)m_baEnvCacheChanged.size();z++)
			m_baEnvCacheChanged[ z ] = true;
		m_bEnvCacheChanged = false;
	}

	if (m_baEnvCacheChanged[ species ]) {
		m_oaEnvCache[ species ].build( env_descriptors, nos, N, lmax );
		m_baEnvCacheChanged[ species ] = false;
		//m_IN.pkiprintf( "@ species=%d cache build time=%8.6f s\n", species, PKGetTime()-tx );
	}

	//const double t0 = PKGetTime();

	const int n_l          = lmax + 1;
	const int n_neighbors  = desc.m_n_neighbors_by_type[ species ];
	const int n_harmonics  = n_l * n_l;
	const int no_bond_vals = N * n_harmonics;
	const int n_envs       = m_oaEnvCache[ species ].n_envs;
	const int n_clusters   = (int)desc.m_atom_indices[species].size();

	//auto force_dot = ws.acquire_output(n_envs, n_neighbors * 3);
	//if (n_envs == 0 || n_neighbors == 0)
	//    return force_dot;

	force_dot.Resize( n_envs, n_neighbors * 3 );

	if (n_envs == 0 || n_neighbors == 0) {
		PK_TIMER_STOP_2( XFLARE_B2_ComputeForceDotFast );
		return;
	}

	const double *sbv    = desc.m_single_bond_vals.GetRawPointer_CM_Const();
	const double *sbfd   = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	const size_t  sbv_y  = (size_t)desc.m_single_bond_vals.GetRows();
	const size_t  sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
	double       *fd     = force_dot.GetRawPointer_CM_RW();

	// 1. Atom species & force_start offsets
	std::vector<int> atom_species( desc.m_n_atoms, 0 );
	std::vector<int> force_start( desc.m_n_atoms + 1, 0 );
	for (int ts = 0; ts < nos; ++ts) {
		const std::vector<int> & idx = desc.m_atom_indices[ ts ];
		const std::vector<int> & cnt = desc.m_neighbor_counts[ ts ];
		for (size_t ti = 0; ti < idx.size(); ti++) {
			atom_species[ idx[ ti ] ] = ts;
			force_start[ idx[ ti ] + 1 ] = cnt[ ti ] * 3;
		}
	}
	for (int i = 0; i < desc.m_n_atoms; i++)
		force_start[ i + 1 ] += force_start[ i ];

	// 2. Runtime s1 sparsity bitmask in cache's packed slot order p
	const bool use_bitmask = (nos <= 64);
	const uint64_t full_mask = (nos == 64) ? ~uint64_t{0} : ((uint64_t{1} << nos) - 1);
	std::vector<uint64_t> cluster_p_mask( n_clusters, full_mask );

	if (use_bitmask) {
		for (int c = 0; c < n_clusters; c++) {
			const int atom = desc.m_atom_indices[ species ][ c ];
			const double *sbv_atom = sbv + (size_t)atom * sbv_y;
			uint64_t mask = 0;
			for (int p = 0; p < nos; p++) {
				const int s1 = m_oaEnvCache[ species ].s1_perm[ p ];
				const double *blk = sbv_atom + (size_t)s1 * no_bond_vals;
				for (int k = 0; k < no_bond_vals; k++) {
					if (blk[ k ] != 0.0) {
						mask |= (uint64_t{1} << p);
						break;
					}
				}
			}
			cluster_p_mask[ c ] = mask;
		}
	}

	// 3. Bucket each cluster's neighbors by neighbor species s2 (no tier split!)
	struct ClusterS2 {
		int atom;
		uint64_t p_mask;
		size_t d_base; // base offset in flat ws.D_buf
		std::vector<int> n_local;
		std::vector<int> tcol_bases;
		int batch_col_offset = 0;
	};

	std::vector<std::vector<ClusterS2>> s2_clusters( nos );
	for (int s2 = 0; s2 < nos; s2++)
		s2_clusters[ s2 ].reserve( n_clusters );

	std::vector<std::vector<int>> tmp_n( nos );
	size_t total_D_doubles = 0;
	for (int c = 0; c < n_clusters; c++) {
		const int atom = desc.m_atom_indices[ species ][ c ];
		const int col_base_neigh = desc.m_cumulative_neighbor_counts[ species ][ c ];
		const int n_atom_neigh = desc.m_neighbor_counts[ species ][ c ];

		for (int s2 = 0; s2 < nos; s2++)
			tmp_n[ s2 ].clear();
		for (int n = 0; n < n_atom_neigh; n++) {
			const int s2 = atom_species[ desc.m_neighbor_indices[ species ][ col_base_neigh + n ] ];
			tmp_n[ s2 ].push_back( n );
		}
		for (int s2 = 0; s2 < nos; s2++) {
			if (tmp_n[ s2 ].empty())
				continue;
			const int nn = (int)tmp_n[ s2 ].size();
			ClusterS2 entry;
			entry.atom    = atom;
			entry.p_mask  = cluster_p_mask[ c ];
			entry.d_base  = total_D_doubles;
			entry.n_local = tmp_n[ s2 ];
			entry.tcol_bases.resize( nn );
			for (int i = 0; i < nn; i++)
				entry.tcol_bases[ i ] = (col_base_neigh + tmp_n[ s2 ][ i ]) * 3;
			total_D_doubles += (size_t)(3 * nn) * no_bond_vals;
			s2_clusters[ s2 ].push_back( std::move( entry ) );
		}
	}
	//g_oB2Workspace.ensure_D(total_D_doubles);

	// 4. Form p_mask-grouped batches (up to nc_block = 64 -> keeps E_tile hot in L2)
	struct PRun {
		int p_start;
		int si_start;
		int len;
	};

	struct ClusterBatch {
		int s2;
		int start_idx;
		int count;
		int weight;
		uint64_t p_mask;
		size_t b_base; // base offset in flat ws.B_buf
		std::vector<int> p_list;
		std::vector<PRun> p_runs;
		int total_cols = 0;
	};

	const int nc_block = 64;
	std::vector<ClusterBatch> batches;
	batches.reserve( nos * ((n_clusters + nc_block - 1) / nc_block) );
	size_t total_B_doubles = 0;

	for (int s2 = 0; s2 < nos; s2++) {

		std::vector<ClusterS2> & clist = s2_clusters[ s2 ];
		if (clist.empty())
			continue;

		std::sort( clist.begin(), clist.end(), []( const ClusterS2 & a, const ClusterS2 & b ) {
				const int pa = popcount64( a.p_mask ), pb = popcount64( b.p_mask );
				return (pa != pb) ? (pa < pb) : (a.p_mask < b.p_mask);
			} );


		int i = 0;
		const int nc = (int)clist.size();
		while (i < nc) {
			uint64_t bmask = clist[ i ].p_mask;
			int j = i + 1;
			while ((j < nc) && ((j - i) < nc_block)) {
				const uint64_t next_mask = clist[ j ].p_mask;
				if (next_mask == bmask) {
					j++;
				} else if ((bmask != 0) && (next_mask != 0) &&
						   ((j - i) < 8) &&
						   (popcount64( bmask | next_mask ) <= popcount64( bmask ) + 1)) {
					bmask |= next_mask;
					j++;
				} else
					break;
			}
			ClusterBatch batch;
			batch.s2        = s2;
			batch.start_idx = i;
			batch.count     = j - i;
			batch.p_mask    = bmask;
			for (int p = 0; p < nos; p++) {
				if (bmask & (uint64_t{1} << p))
					batch.p_list.push_back( p );
			}
			for (int si = 0; si < (int)batch.p_list.size(); ) {
				int len = 1;
				while ((si + len < (int)batch.p_list.size()) &&
					   (batch.p_list [si + len ] == batch.p_list[ si ] + len)) {
					len++;
				}
				batch.p_runs.push_back( { batch.p_list[ si ], si, len } );
				si += len;
			}
			const int k_s1 = (int)batch.p_list.size();
			batch.b_base   = total_B_doubles;
			total_B_doubles += (size_t)(k_s1 * N) * batch.count * n_harmonics;
			batch.weight   = batch.count * std::max( 1, k_s1 );

			batch.total_cols = 0;
			for (int k = i; k < j; k++) {
				clist[ k ].batch_col_offset = batch.total_cols;
				batch.total_cols += 3 * (int)clist[ k ].tcol_bases.size();
			}

			batches.push_back( std::move( batch ) );
			i = j;
		}
	}
	//g_oB2Workspace.ensure_B(total_B_doubles);

	std::sort( batches.begin(), batches.end(), []( const ClusterBatch & a, const ClusterBatch & b ) {
			return a.weight > b.weight;
		} );

	const int n_batches   = (int)batches.size();
	const int n_chunks    = m_oaEnvCache[ species ].n_chunks;
	const int total_tasks = n_chunks * n_batches;
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		const int use_threads = std::min( omp_get_max_threads(), std::max( 1, total_tasks ) );
	#endif
	double *B_all_ptr = m_oForceDotWorkspace.ensure_B( total_B_doubles );
	double *D_all_ptr = m_oForceDotWorkspace.ensure_D( total_D_doubles );

	const int target_cols_W = 128;

	#ifdef MEASURE_THREAD_TIMING

		const double t_after_serial = omp_get_wtime();

		// Per-thread timing arrays (written once per thread -> zero contention)
		std::vector<double> thr_prep( use_threads, 0.0 );
		std::vector<double> thr_p1( use_threads, 0.0 );
		std::vector<double> thr_p2( use_threads, 0.0 );
		std::vector<double> thr_comp_total( use_threads, 0.0 );
		double t_after_prep_wall = 0.0;

	#endif


	//#pragma omp parallel num_threads(use_threads)
	PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
	{

		#ifdef MEASURE_THREAD_TIMING
			const int tid = omp_get_thread_num();

			// --- Step 5: Parallel prep ---
			const double t_prep_start = omp_get_wtime();  
		#endif

		// 5. Parallel pre-pack into flat ws.B_buf and ws.D_buf (zero heap allocations)
		//#pragma omp for schedule(dynamic, 1)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int bi = 0; bi < n_batches; bi++) {
			const ClusterBatch & batch = batches[ bi ];
			const int s2     = batch.s2;
			const int k_s1   = (int)batch.p_list.size();
			const int rows_B = k_s1 * N;

			if (k_s1 > 0) {
				for (int l = 0; l < n_l; l++) {
					const int n_m = 2 * l + 1;
					double *Bptr  = B_all_ptr + batch.b_base +
									(size_t)rows_B * batch.count * (l * l);
					for (int ci = 0; ci < batch.count; ci++) {
						const int atom = s2_clusters[ s2 ][ batch.start_idx + ci ].atom;
						const double *sbv_atom = sbv + (size_t)atom * sbv_y;
						for (int m = 0; m < n_m; m++) {
							double *col = Bptr + (size_t)(ci * n_m + m) * rows_B;
							const int lm = l * l + m;
							for (int si = 0; si < k_s1; si++) {
								const int s1 = m_oaEnvCache[ species ].s1_perm[ batch.p_list[ si ] ];
								for (int n1_loc = 0; n1_loc < N; n1_loc++) {
									const int n1 = s1 * N + n1_loc;
									col[ si * N + n1_loc ] = sbv_atom[ n1 * n_harmonics + lm ];
								}
							}
						}
					}
				}
			}

			for (int ci = 0; ci < batch.count; ci++) {
				const ClusterS2 & cs = s2_clusters[ s2 ][ batch.start_idx + ci ];
				const size_t fstart  = (size_t)force_start[ cs.atom ];
				const int n_neigh    = (int)cs.n_local.size();

				for (int l = 0; l < n_l; l++) {
					const int n_m    = 2 * l + 1;
					const int rows_D = N * n_m;
					double *Dptr = D_all_ptr + cs.d_base + (size_t)(3 * n_neigh * N) * (l * l);

					for (int m = 0; m < n_m; m++) {
						for (int n2_loc = 0; n2_loc < N; n2_loc++) {
							const int n2_l = (s2 * N + n2_loc) * n_harmonics + l * l + m;
							const double *sbfd_col = sbfd + (size_t)n2_l * sbfd_y + fstart;
							const int row_D = n2_loc + m * N;
							for (int i = 0; i < n_neigh; i++) {
								const size_t r = (size_t)cs.n_local[ i ] * 3;
								double *dst = Dptr + (size_t)(3 * i) * rows_D + row_D;
								dst[ 0 ]          = sbfd_col[ r     ];
								dst[ rows_D ]     = sbfd_col[ r + 1 ];
								dst[ 2 * rows_D ] = sbfd_col[ r + 2 ];
							}
						}
					}
				}
			}
		} // implicit barrier

		#ifdef MEASURE_THREAD_TIMING
			thr_prep[ tid ] = omp_get_wtime() - t_prep_start;

			// Explicit barrier: Step 6 requires Step 5 to finish across all threads
			#pragma omp barrier
			#pragma omp master
			{
				t_after_prep_wall = omp_get_wtime();
			}
		#endif

		// 6. Main compute: zero-copy p_runs + L2-accumulated buf_out (1 DRAM write per col)

		#ifdef MEASURE_THREAD_TIMING
			double local_p1 = 0.0;
			double local_p2 = 0.0;
			const double t_comp_start = omp_get_wtime();
		#endif

		thread_local std::vector<double> buf_W, buf_out;

		//#pragma omp for schedule(dynamic, 1)
		PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int task = 0; task < total_tasks; task++) {
			const int ch = task / n_batches;
			const int bi = task % n_batches;
			const ClusterBatch & batch = batches[ bi ];
			const int s2   = batch.s2;
			const int e0   = ch * m_oaEnvCache[ species ].ne_chunk;
			const int ne   = std::min( m_oaEnvCache[ species ].ne_chunk, n_envs - e0 );
			const int k_s1 = (int)batch.p_list.size();

			if (k_s1 == 0) {
				for (int ci = 0; ci < batch.count; ci++) {
					const ClusterS2 & cs = s2_clusters[ s2 ][ batch.start_idx + ci ];
					for (int tcol : cs.tcol_bases)
						for (int comp = 0; comp < 3; comp++)
							std::memset( fd + (size_t)(tcol + comp) * n_envs + e0, 0, (size_t)ne * sizeof(double) );
				}
				continue;
			}

			const int rows_A = ne * N;
			const int k_act  = k_s1 * N;

			if (buf_out.size() < (size_t)ne * batch.total_cols)
				buf_out.resize(  (size_t)ne * batch.total_cols );

			for (int l = 0; l < n_l; l++) {

				const int n_m       = 2 * l + 1;
				const int k_p2      = N * n_m;
				const double *E_ptr = m_oaEnvCache[ species ].tile_ptr( ch, s2, l );
				const double *B_l   = B_all_ptr + batch.b_base +
								      (size_t)k_act * batch.count * (l * l);

				const int cb_max  = std::max( 1, target_cols_W / n_m );
				const int n_sub   = (batch.count + cb_max - 1) / cb_max;
				const int cb_step = (batch.count + n_sub - 1) / n_sub;

				for (int c0 = 0; c0 < batch.count; c0 += cb_step) {

					#ifdef MEASURE_THREAD_TIMING
						const double t1 = omp_get_wtime();
					#endif

					const int cb     = std::min( cb_step, batch.count - c0 );
					const int cols_W = cb * n_m;

					if (buf_W.size() < (size_t)rows_A * cols_W)
						buf_W.resize(  (size_t)rows_A * cols_W );
					Eigen::Map<Eigen::MatrixXd> W( buf_W.data(), rows_A, cols_W );
					Eigen::Map<const Eigen::MatrixXd> B_sub(
							B_l + (size_t)(c0 * n_m) * k_act, k_act, cols_W
						);

					// Phase 1 DGEMM: always zero-copy across contiguous p_runs
					for (size_t ri = 0; ri < batch.p_runs.size(); ri++) {
						const PRun & r = batch.p_runs[ ri ];
						Eigen::Map<const Eigen::MatrixXd> A_run(
								E_ptr + (size_t)(r.p_start * N) * rows_A,
								rows_A, r.len * N
							);
						const auto B_run = B_sub.middleRows( r.si_start * N, r.len * N );
						if (ri == 0)
							W.noalias() = A_run * B_run;
						else
							W.noalias() += A_run * B_run;
					}

					#ifdef MEASURE_THREAD_TIMING
						const double t2 = omp_get_wtime();
					#endif

					// Phase 2: accumulate into contiguous L2-resident buf_out
					for (int ci = 0; ci < cb; ci++) {
						const ClusterS2 & cs  = s2_clusters[ s2 ][ batch.start_idx + c0 + ci ];
						const int n_neigh     = (int)cs.tcol_bases.size();
						const double *W_c_ptr = buf_W.data() + (size_t)(ci * n_m) * rows_A;
						const double *D_l_ptr = D_all_ptr + cs.d_base +
												(size_t)(3 * n_neigh * N) * (l * l);
						double *out_c_ptr     = buf_out.data() + (size_t)cs.batch_col_offset * ne;

						if (n_neigh < 4) {
							for (int i = 0; i < n_neigh; i++) {
								// Efficient small matrix multiplication
								phase2_direct_3cols(
									W_c_ptr,
									D_l_ptr + (size_t)(3 * i) * k_p2,
									out_c_ptr + (size_t)(3 * i + 0) * ne,
									out_c_ptr + (size_t)(3 * i + 1) * ne,
									out_c_ptr + (size_t)(3 * i + 2) * ne,
									ne, k_p2, (l == 0)
								);
							}
						} else {
							const int cols_D = 3 * n_neigh;
							Eigen::Map<const Eigen::MatrixXd> W_c( W_c_ptr, ne, k_p2 );
							Eigen::Map<const Eigen::MatrixXd> D_mat( D_l_ptr, k_p2, cols_D );
							Eigen::Map<Eigen::MatrixXd> out_c( out_c_ptr, ne, cols_D );
							if (l == 0)
								out_c.noalias() = W_c * D_mat;
							else
								out_c.noalias() += W_c * D_mat;
						}
					}

					#ifdef MEASURE_THREAD_TIMING
						const double t3 = omp_get_wtime();
						local_p1 += (t2 - t1);
						local_p2 += (t3 - t2);    
					#endif
				}
			}

			// Single write-out to force_dot per (chunk, batch)
			for (int ci = 0; ci < batch.count; ci++) {
				const ClusterS2 & cs = s2_clusters[ s2 ][ batch.start_idx + ci ];
				const int n_neigh    = (int)cs.tcol_bases.size();
				const double *src_c  = buf_out.data() + (size_t)cs.batch_col_offset * ne;
				for (int i = 0; i < n_neigh; i++) {
					const int tcol = cs.tcol_bases[ i ];
					for (int comp = 0; comp < 3; comp++)
						std::memcpy(
							fd + (size_t)(tcol + comp) * n_envs + e0,
							src_c + (size_t)(3 * i + comp) * ne,
							(size_t)ne * sizeof(double)
						);
				}
			}
		}

		#ifdef MEASURE_THREAD_TIMING
			thr_comp_total[ tid ] = omp_get_wtime() - t_comp_start;
			thr_p1[ tid ] = local_p1;
			thr_p2[ tid ] = local_p2;   
		#endif
	}


	#ifdef MEASURE_THREAD_TIMING

		const double t_func_end = omp_get_wtime();

		// Print min / avg / max across threads in milliseconds
		auto print_stats = []( const char * label, const std::vector<double> & v ) {
			double mn = v[ 0 ], mx = v[ 0 ], sum = 0.0;
			for (double x : v) {
				if (x < mn)
					mn = x;
				if (x > mx)
					mx = x;
				sum += x;
			}
			std::printf( "  %-14s min=%6.2f ms  avg=%6.2f ms  max=%6.2f ms\n",
						label, mn * 1e3, (sum / v.size()) * 1e3, mx * 1e3 );
		};

		std::printf( "### compute_force_dot (species=%d, threads=%d, total=%.2f ms):\n",
					 species, use_threads, (t_func_end - t_func_start) * 1e3 );
		std::printf( "  %-14s %6.2f ms\n", "serial(1-4)", (t_after_serial - t_func_start) * 1e3 );
		std::printf( "  %-14s %6.2f ms\n", "prep_wall(5)", (t_after_prep_wall - t_after_serial) * 1e3 );
		std::printf( "  %-14s %6.2f ms\n", "comp_wall(6)", (t_func_end - t_after_prep_wall) * 1e3 );
		print_stats( "thr_prep",       thr_prep );
		print_stats( "thr_comp_total", thr_comp_total );
		print_stats( "thr_phase1",     thr_p1 );
		print_stats( "thr_phase2",     thr_p2 );

	#endif

	//m_IN.pkiprintf( "@ spc=%d, nos=%d, N=%2d, lmax=%d, n_nb=%4d, n_envs=%4d, n_clusters=%4d, time=%8.6f s\n",
	//	species, nos, N, lmax, n_neighbors, n_envs, n_clusters, PKGetTime()-t0 );

	PK_TIMER_STOP_2( XFLARE_B2_ComputeForceDotFast );
}





#endif







// END  #ifdef PK_BUILD_xxx
#endif


