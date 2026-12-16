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
#include <cstdio>
#include <cstring>
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <memory> // for std::unique_ptr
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
			int nos, int n_radial, int lmax
		);

#endif




CXF_B2::CXF_B2( CPKInstance & inst ) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default ),
		m_agnesi_params( inst ) {

	m_descriptor_name = "B2";
}




CXF_B2::CXF_B2(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default ), m_agnesi_params( inst ) {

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

	m_nbas_rad.assign( n_species, descriptor_settings[ 1 ] );
}




CXF_B2::CXF_B2(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKLAMatrixD & cutoffs,
		const std::vector<int> & nbas_rad
	) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default ), m_agnesi_params( inst ) {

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

	if (nbas_rad.empty())
		m_nbas_rad.assign( descriptor_settings[ 0 ], descriptor_settings[ 1 ] );
	else {
		validate_nbas_rad( nbas_rad, descriptor_settings[ 0 ], m_descriptor_name.c_str() );
		m_nbas_rad = nbas_rad;
	}
}




double CXF_B2::max_cutoff() const {

	return ::max_cutoff( m_cutoffs );
}




void CXF_B2::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// The file format has no place for r0, p, and q
	if (m_agnesi_params.enabled) {
		m_IN.pkiprintf_err( "\nCXF_B2::write_to_file(): Error: Mapping is not implemented for the Agnesi radial basis.\n\n" );
		PKABORT;
	}

	// The file format has one radial basis size for all species
	for (int s = 0; s < (int)m_nbas_rad.size(); s++) {
		if (m_nbas_rad[ s ] != m_descriptor_settings[ 1 ]) {
			m_IN.pkiprintf_err( "\nCXF_B2::write_to_file(): Error: Mapping is not implemented for per-species radial basis sizes.\n\n" );
			PKABORT;
		}
	}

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
	const int lmax = m_descriptor_settings[ 2 ];
	const int n_radial = std::accumulate( m_nbas_rad.begin(), m_nbas_rad.end(), 0 );

	#ifdef PK_XFLARE_LOWMEM

		single_bond_multiple_cutoffs(
			m_IN, desc.m_single_bond_vals, desc.m_single_bond_force_dervs, neighbor_coords,
			unique_neighbor_count, cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
			m_cutoff_pointer, nos, m_nbas_rad, lmax, m_radial_hyps, m_cutoff_hyps, structure,
			m_cutoffs, m_agnesi_params
		);

	#else

		CPKLAMatrixD single_bond_vals( m_IN );

		CPKLAMatrixD force_dervs( m_IN );

		single_bond_multiple_cutoffs(
			m_IN, single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
			m_cutoff_pointer, nos, m_nbas_rad, lmax, m_radial_hyps, m_cutoff_hyps, structure,
			m_cutoffs, m_agnesi_params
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
				descriptor_indices, n_radial, lmax
			);

		#else

			compute_b2(
				m_IN, B2_vals, B2_force_dervs, B2_norms, B2_force_dots, single_bond_vals,
				force_dervs, unique_neighbor_count, cumulative_neighbor_count,
				descriptor_indices, n_radial, lmax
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
				nos, n_radial, lmax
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
			int n_radial, int lmax,
			bool with_force_dervs
		) {

		#ifdef CXF_PROFILE_B2
			const double t0_wall = omp_get_wtime();
		#endif

		const int n_atoms     = single_bond_vals.GetCols();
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

		//std::vector<double> V_blk( (size_t)n_bond * (size_t)max_stride_r );
		//std::vector<int>    rad_active( n_radial, 0 );
		//std::vector<double> norm_thr( (size_t)use_threads * (size_t)max_stride_r, 0.0 );
		//std::vector<double> G_all( with_force_dervs ? (size_t)n_bond * n_atoms_sz : 0 );
		std::unique_ptr<double[]> V_blk( new double[ (size_t)n_bond * (size_t)max_stride_r ] );
		std::vector<int>          rad_active( n_radial, 0 );
		std::unique_ptr<double[]> norm_thr( new double[ (size_t)use_threads * (size_t)max_stride_r ] );
		std::unique_ptr<double[]> G_all( with_force_dervs ? new double[ (size_t)n_bond * n_atoms_sz ] : nullptr );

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
				const int tid       = omp_get_thread_num();
				const int n_threads = omp_get_num_threads();
			#else
				constexpr int tid       = 0;
				constexpr int n_threads = 1;
			#endif
			double *my_normsq = norm_thr.get() + (size_t)tid * (size_t)max_stride_r;
			std::vector<double> gt_gen;
			std::vector<double> fdot_buf;
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
				std::vector<double> acc_gen; // Full-precision sums of the general l branch
			#endif

			if (with_force_dervs) {
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int p = 0; p < n_bond; p++)
					std::memset( G_all.get() + (size_t)p * n_atoms_sz, 0, n_atoms_sz * sizeof(double) );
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
					PK_PRAGMA_OMP_PRIMARY
					{
						t_mark = omp_get_wtime();
					}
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
					PK_PRAGMA_OMP_PRIMARY
					{
						const double now = omp_get_wtime();
						t_pack += now - t_mark;
						t_mark = now;
					}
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

					const double *v1_base = V_blk.get() + (size_t)(n1 * n_harmonics) * (size_t)stride_r;
					const double *v2_base = V_blk.get() + (size_t)(n2 * n_harmonics) * (size_t)stride_r;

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

				// Reduce per-thread norm_sq for this group (OpenMP can start fewer threads than use_threads)
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int r = 0; r < n_rows; r++) {
					double nsq = 0.0;
					for (int th = 0; th < n_threads; th++)
						nsq += norm_thr[ (size_t)th * (size_t)max_stride_r + r ];
					norms_vec( r ) = std::sqrt( nsq );
				}


				#ifdef CXF_PROFILE_B2
					PK_PRAGMA_OMP_PRIMARY
					{
						const double now = omp_get_wtime();
						t_pass1 += now - t_mark;
						t_mark = now;
					}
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
								const double *v2_base = V_blk.get()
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
								double * __restrict g_row = G_all.get() + (size_t)(n * n_harmonics + h0 + m) * n_atoms_sz;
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
								const double *v2_base = V_blk.get() + (size_t)(n2 * n_harmonics + h0) * (size_t)stride_r + r0;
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
								double * __restrict g_row = G_all.get() + (size_t)(n * n_harmonics + h0 + m) * n_atoms_sz;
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
					PK_PRAGMA_OMP_PRIMARY
					{
						const double now = omp_get_wtime();
						t_pass2 += now - t_mark;
						t_mark = now;
					}
				#endif
			}

			// Pass 3: Contract G_all with sbfd across all global atoms in contiguous chunks
			if (with_force_dervs) {

				#ifdef CXF_PROFILE_B2
					PK_PRAGMA_OMP_PRIMARY
					{
						t_mark = omp_get_wtime();
					}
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
						const double *g_row = G_all.get() + (size_t)p * n_atoms_sz + a0;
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
					PK_PRAGMA_OMP_PRIMARY
					{
						t_pass3 = omp_get_wtime() - t_mark;
					}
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
			int n_radial, int lmax,
			bool with_force_dervs
		) {

		UNUSED(descriptor_indices);

		PK_TIMER_START_2B( inst, XFLARE_B2_compute_b2 );

		const int n_atoms     = single_bond_vals.GetCols();
		const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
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
			n_radial, lmax, with_force_dervs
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
			int nos, int n_radial, int lmax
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
			n_radial, lmax, true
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
		int n_radial, int lmax,
		bool with_force_dervs
	) {

	UNUSED(descriptor_indices);

	PK_TIMER_START_2B( inst, XFLARE_B2_compute_b2 );

	const int n_atoms = single_bond_vals.GetCols(); // Matrix has been transposed to optimize access
	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	// Initialize arrays.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		B2_vals = CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Unset( inst, n_atoms, n_d );
	#else
		B2_vals = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
	#endif
	B2_norms = CPKLAVectorD::Zero( inst, n_atoms );
	B2_force_dots = CPKLAVectorD::Zero( inst, n_neighbors * 3 );

	#ifndef PK_XFLARE_LOWMEM
		if (with_force_dervs)
			B2_force_dervs = CPKLAMatrixD::Zero( inst, n_neighbors * 3, n_d );
		// Cannot use "Unset" here, because it is nowhere initialized below...
		//B2_force_dervs = CPKLAMatrixD::Unset( inst, n_neighbors * 3, n_d );
	#endif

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

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];

		// Callers that only need the descriptor values and their norms (e.g. compute_b2_norm, which recomputes
		// the derivatives on demand) skip the force derivative loops below by zeroing their upper bound.
		const int n_derv_neighbors = with_force_dervs ? n_atom_neighbors : 0;

		#ifdef PK_XFLARE_LOWMEM

			CPKLAMatrixD force_dervs_block( inst );
			if (with_force_dervs)
				force_dervs_block = CPKLAMatrixD::Unset( inst, n_atom_neighbors * 3, n_d );

		#endif

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			// Full-precision row of this atom, one per thread
			CPKLAVectorD B2_row = CPKLAVectorD::Unset( inst, n_d );
		#endif

		const int force_start = cumulative_neighbor_count[ atom ] * 3;
		int counter = 0; // n_d

		for (int n1 = 0; n1 < n_radial; n1++) {
			for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
				for (int l = 0; l < (lmax + 1); l++) {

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
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, const std::vector<double> & )> radial_function,
		std::function<void(std::vector<double> &, double, double, const std::vector<double> & )> cutoff_function,
		int nos, const std::vector<int> & nbas_rad, int lmax, const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps, /*const*/ CXF_Structure & structure,
		const CPKLAMatrixD & cutoffs, const CXF_AgnesiParams & agnesi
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
	// The radial channels of neighbor species s start at radial_offset[ s ]
	std::vector<int> radial_offset( nos + 1, 0 );
	for (int s = 0; s < nos; s++)
		radial_offset[ s + 1 ] = radial_offset[ s ] + nbas_rad[ s ];
	const int nbas_rad_max = *std::max_element( nbas_rad.begin(), nbas_rad.end() );
	const int number_of_harmonics = (lmax + 1) * (lmax + 1);
	const int single_bond_size = radial_offset[ nos ] * number_of_harmonics;

	single_bond_vals = CPKLAMatrixD::Zero( inst, single_bond_size, n_atoms );

	//#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
	//	force_dervs = CPKLAMatrixCustom<CPKCustomFloat_ForceDervs>::Unset( inst, bond_neighbors * 3, single_bond_size );
	//#else
	//	force_dervs = CPKLAMatrixD::Zero( inst, bond_neighbors * 3, single_bond_size );
	//#endif

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		force_dervs = CPKLAMatrixCustom<CPKCustomFloat_ForceDervs>::Unset( inst, bond_neighbors * 3, single_bond_size );
		if (bond_neighbors > 0) {
			CPKCustomFloat_ForceDervs *fd_ptr = force_dervs.GetRawPointer_CM_RW();
			const size_t col_rows = (size_t)bond_neighbors * 3;
			PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
			for (int k = 0; k < single_bond_size; k++)
				std::memset( (void*)(fd_ptr + (size_t)k * col_rows), 0, col_rows * sizeof(CPKCustomFloat_ForceDervs) );
		}
	#else
		force_dervs = CPKLAMatrixD::Unset( inst, bond_neighbors * 3, single_bond_size );
		if (bond_neighbors > 0) {
			double *fd_ptr = force_dervs.GetRawPointer_CM_RW();
			const size_t col_rows = (size_t)bond_neighbors * 3;
			PK_PRAGMA_OMP( "omp parallel for schedule(static)" )
			for (int k = 0; k < single_bond_size; k++)
				std::memset( fd_ptr + (size_t)k * col_rows, 0, col_rows * sizeof(double) );
		}
	#endif

	neighbor_coordinates = CPKLAMatrixD::Zero( inst, bond_neighbors, 3 );

	PK_PRAGMA_OMP( "omp parallel" )
	{
		// Initialize per-thread scratch vectors once (reused across all atoms on this thread).
		std::vector<double> new_radial_hyps =
				agnesi.enabled ? std::vector<double>( 6 ) : radial_hyps;

		std::vector<double> g ( nbas_rad_max, 0 );
		std::vector<double> gx( nbas_rad_max, 0 );
		std::vector<double> gy( nbas_rad_max, 0 );
		std::vector<double> gz( nbas_rad_max, 0 );

		std::vector<double> h ( number_of_harmonics, 0 );
		std::vector<double> hx( number_of_harmonics, 0 );
		std::vector<double> hy( number_of_harmonics, 0 );
		std::vector<double> hz( number_of_harmonics, 0 );

		PK_PRAGMA_OMP( "omp for schedule(static)" )
		for (int i = 0; i < n_atoms; i++) {

			const int i_neighbors = structure.m_neighbor_count[ i ];
			const int rel_index = structure.m_cumulative_neighbor_count[ i ];
			const int central_species = structure.m_species[ i ];
			int neighbor_index = cumulative_neighbor_count[ i ];
			int descriptor_counter;

			for (int j = 0; j < i_neighbors; j++) {

				//#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				//	force_dervs_rows.ZeroFill();
				//#endif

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
				if (agnesi.enabled) {
					new_radial_hyps[ 0 ] = agnesi.r0( central_species, neighbor_species );
					new_radial_hyps[ 1 ] = agnesi.y_rc( central_species, neighbor_species );
					new_radial_hyps[ 2 ] = agnesi.inv_span( central_species, neighbor_species );
					new_radial_hyps[ 3 ] = agnesi.p;
					new_radial_hyps[ 4 ] = agnesi.q;
					new_radial_hyps[ 5 ] = agnesi.a;
				} else
					new_radial_hyps[ 1 ] = rcut;


				// Store neighbor coordinates.
				neighbor_coordinates( neighbor_index, 0 ) = x;
				neighbor_coordinates( neighbor_index, 1 ) = y;
				neighbor_coordinates( neighbor_index, 2 ) = z;

				// Compute radial basis values and spherical harmonics.
				calculate_radial( inst, g, gx, gy, gz, radial_function, cutoff_function, x, y, z, r,
					rcut, nbas_rad[ s ], new_radial_hyps, cutoff_hyps );

				get_Y( inst, h, hx, hy, hz, x, y, z, lmax );

				// Store the products and their derivatives.
				descriptor_counter = radial_offset[ s ] * number_of_harmonics;

				for (int radial_counter = 0; radial_counter < nbas_rad[ s ]; radial_counter++) {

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
						single_bond_vals( descriptor_counter, i ) += bond;

						//#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
						//	// First, accumulate three rows in full precision
						//	force_dervs_rows( 0, descriptor_counter ) += bond_x;
						//	force_dervs_rows( 1, descriptor_counter ) += bond_y;
						//	force_dervs_rows( 2, descriptor_counter ) += bond_z;
						//#else
						//	force_dervs( neighbor_index * 3,     descriptor_counter ) += bond_x;
						//	force_dervs( neighbor_index * 3 + 1, descriptor_counter ) += bond_y;
						//	force_dervs( neighbor_index * 3 + 2, descriptor_counter ) += bond_z;
						//#endif

						// We did not actually add here, every matrix element was accessed only once...
						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
							force_dervs( neighbor_index * 3,     descriptor_counter ).store( bond_x );
							force_dervs( neighbor_index * 3 + 1, descriptor_counter ).store( bond_y );
							force_dervs( neighbor_index * 3 + 2, descriptor_counter ).store( bond_z );
						#else
							force_dervs( neighbor_index * 3,     descriptor_counter ) = bond_x;
							force_dervs( neighbor_index * 3 + 1, descriptor_counter ) = bond_y;
							force_dervs( neighbor_index * 3 + 2, descriptor_counter ) = bond_z;
						#endif

						descriptor_counter++;
					}
				}


				//#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				//
				//	// Transfer the three full-precision rows to the lower-precision output matrix
				//	for (int k=0;k<single_bond_size;k++) {
				//		force_dervs( neighbor_index * 3,     k ).store( force_dervs_rows( 0, k ) );
				//		force_dervs( neighbor_index * 3 + 1, k ).store( force_dervs_rows( 1, k ) );
				//		force_dervs( neighbor_index * 3 + 2, k ).store( force_dervs_rows( 2, k ) );
				//	}
				//
				//#endif


				neighbor_index++;

			} // END for j < i_neighbors

		} // END for i < n_atoms

	}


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

	single_bond_vals = CPKLAMatrixD::Zero( inst, single_bond_size, n_atoms );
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
					single_bond_vals( descriptor_counter, i ) += bond;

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


#define PK_OPT_OS


#ifdef PK_OPT_OS


/**
 * @brief Computes the dot products of the env descriptors with the B2 force derivatives of a
 * specific atomic species.
 *
 * The result equals env_descriptors * descriptor_force_dervs, but the descriptor_force_dervs
 * matrix (Descriptors [n_d] x Forces [n_neighbors * 3]) is never built.
 * Each B2 term is a product of two single bond values, so the env descriptors are contracted
 * with the single bond values first and then with their force derivatives.
 * The envs are processed in chunks that keep each thread's work array in the L2 cache.
 *
 * @param env_descriptors The env descriptors as (Envs [n_envs] x Descriptors [n_d]).
 * @param desc            The DescriptorValues object.
 * @param species         The central atom species currently being evaluated.
 *
 * @return CPKLAMatrixD The force dot products for the specified species as
 * (Envs [n_envs] x Forces [n_neighbors * 3]).
 */
CPKLAMatrixD CXF_B2::compute_force_dot(
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
		#else
			const CPKLAMatrixD & env_descriptors,
		#endif
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dot );

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	// The radial channels of neighbor species t start at radial_offset[ t ]
	std::vector<int> radial_offset( nos + 1, 0 );
	for (int t = 0; t < nos; t++)
		radial_offset[ t + 1 ] = radial_offset[ t ] + m_nbas_rad[ t ];
	const int n_radial = radial_offset[ nos ];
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

			// work( n2_l, e ) = sum_n1 env_descriptors( e, counter ) * single_bond_vals( atom, n1_l )
			// References to equations from Drautz PRB 99 014104 2019
			int counter = 0;  // descriptor, column of env_descriptors
			for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42
				for (int n2 = n1; n2 < n_radial; n2++) {
					for (int l = 0; l < (lmax + 1); l++) {
						#ifdef PK_XFLARE_LOWPREC_DESC_VALS
							const CPKCustomFloat_DescVals * col = envd + (size_t)counter * n_envs + e0;
						#else
							const double * col = envd + (size_t)counter * n_envs + e0;
						#endif
						for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
							const int n1_l = n1 * n_harmonics + l * l + m;
							const int n2_l = n2 * n_harmonics + l * l + m;
							double * w1 = &work[ (size_t)n1_l * ne ];
							if (n1 == n2) {
								const double a = 2.0 * sbv_atom[ n1_l ];
								for (int e = 0; e < ne; e++)
									#ifdef PK_XFLARE_LOWPREC_DESC_VALS
										w1[ e ] += a * (double)col[ e ];
									#else
										w1[ e ] += a * col[ e ];
									#endif
							} else {
								double * w2 = &work[ (size_t)n2_l * ne ];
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
							}
						}
						counter++;
					} // l
				} // n2
			} // n1


			// force_dot( e, tcol ) = sum_k single_bond_force_dervs( ind, k ) * work( k, e )
			// force_dervs of a neighbor are zero outside the block of its species
			for (int n = 0; n < n_atom_neighbors; n++) {

				const int t = atom_species[ desc.m_neighbor_indices[ species ][ col_counter / 3 + n ] ];
				const int k_begin = radial_offset[ t ] * n_harmonics;  // single bond values of neighbor species t
				const int k_end   = radial_offset[ t + 1 ] * n_harmonics;
				const size_t ind = (size_t)force_start[ atom ] + n * 3;  // row of force_dervs

				for (int comp = 0; comp < 3; comp++) {

					const int tcol = col_counter + n * 3 + comp;  // column of force_dot
					double * out = fd + (size_t)tcol * n_envs + e0;

					for (int e = 0; e < ne; e++)
						out[ e ] = 0;

					for (int k = k_begin; k < k_end; k++) {
						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
							const double c = (double)sbfd[ ind + comp + k * sbfd_y ];
						#else
							const double c = sbfd[ ind + comp + k * sbfd_y ];
						#endif
						const double * w = &work[ (size_t)k * ne ];
						for (int e = 0; e < ne; e++)
							out[ e ] += c * w[ e ];
					}
				} // force component
			} // neighbor
		} // chunk and cluster
	}

	PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

	return force_dot;
}


#else // not PK_OPT_OS


CPKLAMatrixD CXF_B2::compute_force_dot(
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
		#else
			const CPKLAMatrixD & env_descriptors,
		#endif
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dot );

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	const int n_radial = std::accumulate( m_nbas_rad.begin(), m_nbas_rad.end(), 0 );
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_d, n_neighbors*3 );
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


	PK_PRAGMA_OMP( "omp parallel for" )
	for (int cluster = 0; cluster < (int)desc.m_atom_indices[ species ].size(); cluster++) {

		const int atom = desc.m_atom_indices[ species ][ cluster ];
		const int col_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
		const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];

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

		for (int n = 0; n < n_atom_neighbors; n++) {
			for (int comp = 0; comp < 3; comp++) {

				const int ind  = force_start + n * 3 + comp;  // row of force_dervs
				const int tcol = col_counter + n * 3 + comp;  // column of descriptor_force_dervs

				int counter = 0;  // descriptor, column of force_dervs

				// References to equations from Drautz PRB 99 014104 2019
				for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
					for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
						for (int l = 0; l < (lmax + 1); l++) {
							const int n1_l = n1 * n_harmonics + l * l;
							const int n2_l = n2 * n_harmonics + l * l;
							double a = 0;  //descriptor_force_dervs( counter, tcol );
							for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
								#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
									a += sbv[ (n1_l+m)+(atom)*sbv_y ] * (double)sbfd[ ind+(n2_l+m)*sbfd_y ] +
										 sbv[ (n2_l+m)+(atom)*sbv_y ] * (double)sbfd[ ind+(n1_l+m)*sbfd_y ];
								#else
									a += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
										 sbv[ (n2_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];
								#endif
							}
							//descriptor_force_dervs( counter, tcol ) = a;
							dfd[ counter+tcol*dfd_y ] = a;
							counter++;
						} // l
					} // n2
				} // n1
			} // force component
		} // neighbor

	} // cluster

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		const CPKLAMatrixD force_dot = LA_MatMatMul_Custom( env_descriptors, descriptor_force_dervs );
	#else
		const CPKLAMatrixD force_dot = LA_MatMatMul( env_descriptors, descriptor_force_dervs );
	#endif

	PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

	return force_dot;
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
CPKLAMatrixD CXF_B2::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dervs );

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	// The radial channels of neighbor species t start at radial_offset[ t ]
	std::vector<int> radial_offset( nos + 1, 0 );
	for (int t = 0; t < nos; t++)
		radial_offset[ t + 1 ] = radial_offset[ t ] + m_nbas_rad[ t ];
	const int n_radial = radial_offset[ nos ];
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
			const bool f1 = (n1 >= radial_offset[ t ]) && (n1 < radial_offset[ t + 1 ]);  // force dervs at n1 are nonzero
			const size_t ind = (size_t)force_start[ atom ] + n * 3;  // row of force_dervs

			for (int n2 = n1; n2 < n_radial; n2++) {

				const bool f2 = (n2 >= radial_offset[ t ]) && (n2 < radial_offset[ t + 1 ]);  // force dervs at n2 are nonzero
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


#endif // PK_XFLARE_LOWMEM




void CXF_B2::init_agnesi() {

	// This call has now moved directly into pk_model_xflare_input.cpp
	//m_agnesi_params.Init( r0_mat, m_cutoffs, p, q, m_descriptor_name.c_str() );
	m_radial_basis = "chebyshev_agnesi"; // Keeps the string member in sync
	m_radial_pointer = chebyshev_agnesi;
}





// END  #ifdef PK_BUILD_xxx
#endif


