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


#include "b1.h"

#include "b2.h"
#include "../cutoffs.h"
#include "descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "../y_grad.h"

#include "../../core/pk_tools.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <vector>



#ifdef PK_NDP_FAST_BRANCH

	static void compute_b1_by_species(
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
			int nos, int N
		);

#endif




CXF_B1::CXF_B1( CPKInstance & inst ) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default ) {

	m_descriptor_name = "B1";
}




CXF_B1::CXF_B1(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default ) {

	m_descriptor_name = "B1";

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




CXF_B1::CXF_B1(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKLAMatrixD & cutoffs
	) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default ) {

	m_descriptor_name = "B1";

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




double CXF_B1::max_cutoff() const {

	return ::max_cutoff( m_cutoffs );
}




void CXF_B1::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// Report radial basis set.
	coeff_file << m_radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = m_descriptor_settings[ 0 ];
	const int n_max = m_descriptor_settings[ 1 ];
	const int l_max = 0;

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




CXF_DescriptorValues CXF_B1::compute_struc( CXF_Structure & structure ) {

	PK_TIMER_START_2( XFLARE_B1_compute_struc );

	// Initialize descriptor values.
	CXF_DescriptorValues desc = CXF_DescriptorValues( m_IN, this );

	desc.m_descriptor_settings = m_descriptor_settings;

	// Compute single bond values.
	CPKLAMatrixD neighbor_coords( m_IN );
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos  = m_descriptor_settings[ 0 ];
	const int N    = m_descriptor_settings[ 1 ];
	const int lmax = 0;


	CPKLAMatrixD single_bond_vals( m_IN );

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> force_dervs( m_IN );
	#else
		CPKLAMatrixD force_dervs( m_IN );
	#endif

	// This function call is "imported" from b2.cpp

	single_bond_multiple_cutoffs(
		m_IN,
		single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
		m_cutoff_pointer, nos, N, lmax, m_radial_hyps, m_cutoff_hyps, structure,
		m_cutoffs
	);


	// Compute descriptor values.
	// These variables are all unused in the fast code branch.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> B1_vals( m_IN );
	#else
		CPKLAMatrixD B1_vals( m_IN );
	#endif
	CPKLAMatrixD B1_force_dervs( m_IN );
	CPKLAVectorD B1_norms( m_IN ), B1_force_dots( m_IN );


	#ifdef PK_NDP_FAST_BRANCH
		if (!m_bFastBranch) {
	#endif

			compute_b1(
				m_IN,
				B1_vals, B1_force_dervs, B1_norms, B1_force_dots, single_bond_vals,
				force_dervs, unique_neighbor_count, cumulative_neighbor_count,
				descriptor_indices, nos, N, lmax
			);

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
	//const int n_d = B1_vals.GetCols();
	const int n_d = nos * N;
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
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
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

// #ifndef PK_XFLARE_LOWMEM
		// Unset rather than Zero: the assignment loop below covers every row of this matrix
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			desc.m_descriptor_force_dervs.push_back( CPKLAMatrixCustom<CPKCustomFloat_ForceDervs>::Unset( m_IN, n_neigh * 3, n_d,
				(CPKMemLogID)PK_MEMLOG_LPMAT_DESCVALS_desc_force_dervs ) );
		#else
			desc.m_descriptor_force_dervs.push_back( CPKLAMatrixD::Unset( m_IN, n_neigh * 3, n_d,
				(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_desc_force_dervs ) );
		#endif
// #endif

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

				desc.m_descriptors[ s ].AssignRow( B1_vals, i, s_count );
				desc.m_descriptor_force_dervs[ s ].AssignBlock( B1_force_dervs, n_neigh * 3, n_d, cum_neigh * 3, 0, n_count * 3, 0 );
				desc.m_descriptor_norms[ s ]( s_count ) = B1_norms( i );
				desc.m_descriptor_force_dots[ s ].AssignSegment( B1_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		#ifdef PK_NDP_FAST_BRANCH
			}
		#endif

		desc.m_neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );

		desc.m_neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.m_cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.m_atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.m_neighbor_indices[ s ][ n_count + z ] = descriptor_indices[ cum_neigh + z ];
	}


	#ifdef PK_NDP_FAST_BRANCH

		if (m_bFastBranch) {

			// Compute B1 descriptors, force derivatives, norms, and force dot products directly into species arrays.
			compute_b1_by_species(
				m_IN,
				desc,
				single_bond_vals,
				force_dervs,
				unique_neighbor_count,
				cumulative_neighbor_count,
				nos, N
			);	
		}

	#endif


	PK_TIMER_STOP_2( XFLARE_B1_compute_struc );

	return desc;
}




#ifdef PK_NDP_FAST_BRANCH


	// Measure detailed timing data
	//#define CXF_PROFILE_B1


	void compute_b1_fast(
			CPKInstance & inst,
			CPKLAMatrixD & B1_vals,
			CPKLAMatrixD & B1_force_dervs,
			CPKLAVectorD & B1_norms,
			CPKLAVectorD & B1_force_dots,
			const CPKLAMatrixD & single_bond_vals,
			const CPKLAMatrixD & single_bond_force_dervs,
			const std::vector<int> & unique_neighbor_count,
			const std::vector<int> & cumulative_neighbor_count,
			const std::vector<int> & descriptor_indices,
			int nos, int N, int lmax
		) {

		UNUSED(descriptor_indices);

		PK_TIMER_START_2B( inst, XFLARE_B1_compute_b1 );

		if (lmax != 0) { // for b1, lmax = m = 0
			inst.pkiprintf_err( "\ncompute_b1(): Error: lmax != 0.\n\n" );
			PKABORT;
		}

		const int n_atoms     = single_bond_vals.GetCols();
		const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
		const int n_d         = nos * N;
		const size_t n_atoms_sz = (size_t)n_atoms;
		const size_t n_f_tot    = (size_t)n_neighbors * 3;

		B1_vals        = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
		B1_force_dervs = CPKLAMatrixD::Unset( inst, n_neighbors * 3, n_d );
		B1_norms       = CPKLAVectorD::Zero(  inst, n_atoms );
		B1_force_dots  = CPKLAVectorD::Zero(  inst, n_neighbors * 3 );

		if ((n_atoms == 0) || (n_d == 0)) {
			PK_TIMER_STOP_2B( inst, XFLARE_B1_compute_b1 );
			return;
		}


		const double *sbv   = single_bond_vals.GetRawPointer_CM_Const();
		const double *sbfd  = single_bond_force_dervs.GetRawPointer_CM_Const();
		const size_t sbv_y  = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();
		double *b1_ptr      = B1_vals.GetRawPointer_CM_RW();
		double *b1fd_ptr    = (n_f_tot > 0) ? B1_force_dervs.GetRawPointer_CM_RW() : nullptr;

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int use_threads = std::min( omp_get_max_threads(), std::max( 1, std::max( n_atoms, n_d ) ) );
		#endif

		PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
		{
			std::vector<double> fdot_local;

			// 1. Transpose single_bond_vals -> B1_vals (column-parallel, unit-stride writes)
			PK_PRAGMA_OMP( "omp for schedule(static)" )
			for (int n1 = 0; n1 < n_d; n1++) {
				double * __restrict dst_col = b1_ptr + (size_t)n1 * n_atoms_sz;
				for (int atom = 0; atom < n_atoms; atom++)
					dst_col[ atom ] = sbv[ (size_t)n1 + (size_t)atom * sbv_y ];
			}

			// 2. Copy single_bond_force_dervs -> B1_force_dervs in parallel
			if (n_f_tot > 0) {
				if (sbfd_y == n_f_tot) {
					const size_t total_elems = n_f_tot * (size_t)n_d;
					#if defined(PK_USE_OMP) && defined(_OPENMP)
						const int tid = omp_get_thread_num();
						const int nth = omp_get_num_threads();
					#else
						constexpr int tid = 0;
						constexpr int nth = 1;
					#endif
					const size_t chunk = ((total_elems + (size_t)nth - 1) / (size_t)nth + 7) & ~size_t(7);
					const size_t beg = std::min( total_elems, (size_t)tid * chunk );
					const size_t end = std::min( total_elems, beg + chunk );
					if (end > beg)
						std::memcpy( b1fd_ptr + beg, sbfd + beg, (end - beg) * sizeof(double) );
				} else {
					PK_PRAGMA_OMP( "omp for schedule(static)" )
					for (int n1 = 0; n1 < n_d; n1++)
						std::memcpy( b1fd_ptr + (size_t)n1 * n_f_tot,
							sbfd + (size_t)n1 * sbfd_y,
							n_f_tot * sizeof(double) );
				}
			}

			// 3. Norms and unit-stride force dot products directly from sbv and sbfd
			PK_PRAGMA_OMP( "omp for schedule(dynamic, 4)" )
			for (int atom = 0; atom < n_atoms; atom++) {
				const double * __restrict sbv_col = sbv + (size_t)atom * sbv_y;
				double nsq = 0.0;
				for (int n1 = 0; n1 < n_d; n1++)
					nsq += sbv_col[ n1 ] * sbv_col[ n1 ];
				B1_norms( atom ) = std::sqrt( nsq );

				const int nf = unique_neighbor_count[ atom ] * 3;
				if (nf == 0)
					continue;

				const size_t fstart = (size_t)cumulative_neighbor_count[ atom ] * 3;
				if ((int)fdot_local.size() < nf)
					fdot_local.resize( nf );
				std::memset( fdot_local.data(), 0, (size_t)nf * sizeof(double) );

				for (int n1 = 0; n1 < n_d; n1++) {
					const double val = sbv_col[ n1 ];
					if (val == 0.0)
						continue;
					const double * __restrict s_col = sbfd + (size_t)n1 * sbfd_y + fstart;
					for (int k = 0; k < nf; k++)
						fdot_local[ k ] += s_col[ k ] * val;
				}

				const int fstart_i = (int)fstart;
				for (int k = 0; k < nf; k++)
					B1_force_dots( fstart_i + k ) = fdot_local[ k ];
			}
		}

		PK_TIMER_STOP_2B( inst, XFLARE_B1_compute_b1 );
	}




	static void compute_b1_by_species(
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
			int nos, int N
		) {

		PK_TIMER_START_2B( inst, XFLARE_B1_compute_b1 );

		#ifdef CXF_PROFILE_B1
			const double t0_wall = omp_get_wtime();
		#endif

		const int n_atoms = desc.m_n_atoms;
		const int n_d     = nos * N;

		if ((n_atoms == 0) || (n_d == 0)) {
			PK_TIMER_STOP_2B( inst, XFLARE_B1_compute_b1 );
			return;
		}

		const double *sbv   = single_bond_vals.GetRawPointer_CM_Const();
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKCustomFloat_ForceDervs *sbfd  = single_bond_force_dervs.GetRawPointer_CM_Const();
		#else
			const double *sbfd  = single_bond_force_dervs.GetRawPointer_CM_Const();
		#endif
		const size_t sbv_y  = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();

		// Map global atom -> (species, local row) and collect species pointers
		std::vector<int> atom_species( n_atoms, 0 );
		std::vector<int> atom_s_row( n_atoms, 0 );
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			std::vector<CPKCustomFloat_DescVals*> desc_ptrs( nos, nullptr );
		#else
			std::vector<double*> desc_ptrs( nos, nullptr );
		#endif
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			std::vector<CPKCustomFloat_ForceDervs*> fderv_ptrs( nos, nullptr );
		#else
			std::vector<double*> fderv_ptrs( nos, nullptr );
		#endif
		std::vector<int> species_order;
		species_order.reserve( nos );

		for (int s = 0; s < nos; s++) {
			const int n_s = desc.m_n_clusters_by_type[ s ];
			if (n_s == 0)
				continue;
			species_order.push_back( s );
			desc_ptrs[ s ] = desc.m_descriptors[ s ].GetRawPointer_CM_RW();
			if (desc.m_n_neighbors_by_type[ s ] > 0)
				fderv_ptrs[ s ] = desc.m_descriptor_force_dervs[ s ].GetRawPointer_CM_RW();
			for (int r = 0; r < n_s; r++) {
				const int a       = desc.m_atom_indices[ s ][ r ];
				atom_species[ a ] = s;
				atom_s_row[ a ]   = r;
			}
		}

		// Sort species heaviest-first (LPT) so large species columns start immediately
		std::sort( species_order.begin(), species_order.end(), [&]( int a, int b ) {
				return desc.m_n_neighbors_by_type[ a ] > desc.m_n_neighbors_by_type[ b ];
			} );

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int max_threads = omp_get_max_threads();
		#else
			constexpr int max_threads = 1;
		#endif

		struct B1ColTask {
			int s;
			int n1;
			int r_beg;
			int r_end;
		};

		std::vector<B1ColTask> tasks;
		tasks.reserve( species_order.size() * (size_t)n_d );

		for (int s : species_order) {
			const int n_s   = desc.m_n_clusters_by_type[ s ];
			const int n_sub = (n_d >= max_threads) ? 1 : std::min( n_s, std::max( 1, (max_threads + n_d - 1) / n_d ) );
			for (int n1 = 0; n1 < n_d; n1++) {
				for (int sub = 0; sub < n_sub; sub++) {
					const int r_beg = (n_s * sub) / n_sub;
					const int r_end = (n_s * (sub + 1)) / n_sub;
					if (r_end > r_beg)
						tasks.push_back( { s, n1, r_beg, r_end } );
				}
			}
		}

		const int n_tasks = (int)tasks.size();

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int use_threads = std::min( max_threads, std::max( 1, std::max( n_tasks, n_atoms ) ) );
		#endif

		#ifdef CXF_PROFILE_B1
			double t_after_pass1 = t0_wall;
		#endif

		PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
		{
			std::vector<double> fdot_local;

			// Pass 1: Column-parallel scatter directly into desc.m_descriptors[s] and desc.m_descriptor_force_dervs[s]
			PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
			for (int t = 0; t < n_tasks; t++) {
				const int s     = tasks[ t ].s;
				const int n1    = tasks[ t ].n1;
				const int r_beg = tasks[ t ].r_beg;
				const int r_end = tasks[ t ].r_end;

				const size_t n_s_sz  = (size_t)desc.m_n_clusters_by_type[s];
				const size_t n_f_s   = (size_t)desc.m_n_neighbors_by_type[s] * 3;
				const int *atom_idx  = desc.m_atom_indices[ s ].data();
				const int *neigh_cnt = desc.m_neighbor_counts[ s ].data();
				const int *cum_local = desc.m_cumulative_neighbor_counts[ s ].data();

				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					CPKCustomFloat_DescVals * __restrict dst_b1 = desc_ptrs[ s ] + (size_t)n1 * n_s_sz;
				#else
					double * __restrict dst_b1 = desc_ptrs[ s ] + (size_t)n1 * n_s_sz;
				#endif

				#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
					CPKCustomFloat_ForceDervs * __restrict dst_fd = fderv_ptrs[ s ] ? (fderv_ptrs[ s ] + (size_t)n1 * n_f_s) : nullptr;
					const CPKCustomFloat_ForceDervs * __restrict src_fd = sbfd + (size_t)n1 * sbfd_y;
				#else
					double * __restrict dst_fd = fderv_ptrs[ s ] ? (fderv_ptrs[ s ] + (size_t)n1 * n_f_s) : nullptr;
					const double * __restrict src_fd = sbfd + (size_t)n1 * sbfd_y;
				#endif

				for (int r = r_beg; r < r_end; r++) {
					const int atom = atom_idx[ r ];

					#ifdef PK_XFLARE_LOWPREC_DESC_VALS
						dst_b1[ r ].store( sbv[ (size_t)n1 + (size_t)atom * sbv_y ] );
					#else
						dst_b1[ r ] = sbv[ (size_t)n1 + (size_t)atom * sbv_y ];
					#endif

					const int nf = neigh_cnt[ r ] * 3;
					if (nf > 0) {
						const size_t src_off = (size_t)cumulative_neighbor_count[ atom ] * 3;
						const size_t dst_off = (size_t)cum_local[ r ] * 3;
						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
							std::memcpy( (void*)(dst_fd + dst_off), (const void*)(src_fd + src_off), (size_t)nf * sizeof(CPKCustomFloat_ForceDervs) );
						#else
							std::memcpy( dst_fd + dst_off, src_fd + src_off, (size_t)nf * sizeof(double) );
						#endif
					}
				}
			}

			#ifdef CXF_PROFILE_B1
				PK_PRAGMA_OMP( "omp master" )
				{ t_after_pass1 = omp_get_wtime(); }
			#endif

			// Pass 2: Compute norms and unit-stride force dot products directly into species vectors
			PK_PRAGMA_OMP( "omp for schedule(dynamic, 4)" )
			for (int atom = 0; atom < n_atoms; atom++) {
				const int s     = atom_species[ atom ];
				const int s_row = atom_s_row[ atom ];
				const double * __restrict sbv_col = sbv + (size_t)atom * sbv_y;

				double nsq = 0.0;
				for (int n1 = 0; n1 < n_d; n1++)
					nsq += sbv_col[ n1 ] * sbv_col[ n1 ];
				desc.m_descriptor_norms[ s ]( s_row ) = std::sqrt( nsq );

				const int nf = unique_neighbor_count[ atom ] * 3;
				if (nf == 0)
					continue;

				const size_t fstart_global = (size_t)cumulative_neighbor_count[ atom ] * 3;
				const int fstart_local     = desc.m_cumulative_neighbor_counts[ s ][ s_row ] * 3;

				if ((int)fdot_local.size() < nf)
					fdot_local.resize( nf );
				std::memset( fdot_local.data(), 0, (size_t)nf * sizeof(double) );

				for (int n1 = 0; n1 < n_d; n1++) {
					const double val = sbv_col[ n1 ];
					if (val == 0.0)
						continue;
					#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
						const CPKCustomFloat_ForceDervs * __restrict s_col = sbfd + (size_t)n1 * sbfd_y + fstart_global;
					#else
						const double * __restrict s_col = sbfd + (size_t)n1 * sbfd_y + fstart_global;
					#endif
					for (int k = 0; k < nf; k++)
						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
							fdot_local[ k ] += (double)s_col[ k ] * val;
						#else
							fdot_local[ k ] += s_col[ k ] * val;
						#endif
				}

				CPKLAVectorD & fd_vec = desc.m_descriptor_force_dots[ s ];
				for (int k = 0; k < nf; k++)
					fd_vec( fstart_local + k ) = fdot_local[ k ];
			}
		}

		#ifdef CXF_PROFILE_B1
			const double t_end = omp_get_wtime();
			std::printf(
				"  compute_b1_by_species (thr=%d, tasks=%d): wall=%.2f ms | scatter=%.2f  norm_fdot=%.2f ms\n",
				use_threads, n_tasks,
				(t_end - t0_wall) * 1e3,
				(t_after_pass1 - t0_wall) * 1e3,
				(t_end - t_after_pass1) * 1e3
			);
		#endif

		PK_TIMER_STOP_2B( inst, XFLARE_B1_compute_b1 );
	}


#endif




void compute_b1(
		CPKInstance & inst,
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			CPKLAMatrixCustom<CPKCustomFloat_DescVals> & B1_vals,
		#else
			CPKLAMatrixD & B1_vals,
		#endif
		CPKLAMatrixD & B1_force_dervs,
		CPKLAVectorD & B1_norms,
		CPKLAVectorD & B1_force_dots,
		const CPKLAMatrixD & single_bond_vals,
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
		#else
			const CPKLAMatrixD & single_bond_force_dervs,
		#endif
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		int nos, int N, int lmax
	) {

	UNUSED(descriptor_indices); UNUSED(lmax);

	PK_TIMER_START_2B( inst, XFLARE_B1_compute_b1 );

	if (lmax != 0) { // for b1, lmax = m = 0
		inst.pkiprintf_err( "\ncompute_b1(): Error: lmax != 0.\n\n" );
		PKABORT;
	}

	#ifdef PK_OPT_RS
		const int n_atoms = single_bond_vals.GetCols();
	#else
		const int n_atoms = single_bond_vals.GetRows();
	#endif

	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_radial = nos * N;
	const int n_d = n_radial; 


	// Initialize arrays.
	#ifdef PK_OPT_RS
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			B1_vals = CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Unset( inst, n_atoms, n_d );
		#else
			B1_vals = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
		#endif
	#else
		B1_vals = CPKLAMatrixD::Zero( inst, n_atoms, n_d );
	#endif

	B1_norms = CPKLAVectorD::Zero( inst, n_atoms );
	B1_force_dots = CPKLAVectorD::Zero( inst, n_neighbors * 3 );
	B1_force_dervs = CPKLAMatrixD::Zero( inst, n_neighbors * 3, n_d );

	#ifdef PK_OPT_RS
		const double *sbv = single_bond_vals.GetRawPointer_CM_Const();
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKCustomFloat_ForceDervs *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#else
			const double *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#endif
		const int sbv_y = single_bond_vals.GetRows();
		const int sbfd_y = single_bond_force_dervs.GetRows();
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];

		// #ifdef PK_XFLARE_LOWMEM
		// 	#ifdef PK_OPT_RS
		// 		CPKLAMatrixD force_dervs_block = CPKLAMatrixD::Unset( n_atom_neighbors * 3, n_d );
		// 	#else
		// 		CPKLAMatrixD force_dervs_block = CPKLAMatrixD::Zero( n_atom_neighbors * 3, n_d );
		// 	#endif
		// #endif

		#if defined(PK_OPT_RS) && defined(PK_XFLARE_LOWPREC_DESC_VALS)
			// Full-precision row of this atom, one per thread
			CPKLAVectorD B1_row = CPKLAVectorD::Zero( inst, n_d );
		#endif

		const int force_start = cumulative_neighbor_count[ atom ] * 3;

		for (int n1 = 0; n1 < n_radial; n1++) {

			#ifdef PK_OPT_RS

				const double val = sbv[ n1 + atom * sbv_y ];

				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					B1_row( n1 ) = val;
				#else
					B1_vals( atom, n1 ) = val;
				#endif

				// Store force derivatives.
				for (int n = 0; n < n_atom_neighbors; n++) {
					for (int comp = 0; comp < 3; comp++) {
						const int ind = force_start + n * 3 + comp;
						#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
							const double derv_val = (double)sbfd[ ind + n1 * sbfd_y ];
						#else
							const double derv_val = sbfd[ ind + n1 * sbfd_y ];
						#endif
						// #ifdef PK_XFLARE_LOWMEM
						// 	force_dervs_block( n * 3 + comp, n1 ) = derv_val;
						// #else
							B1_force_dervs( ind, n1 ) = derv_val;
						// #endif
					}
				}

			#else // Not PK_OPT_RS

				B1_vals( atom, n1 ) += single_bond_vals( atom, n1 );

				// Store force derivatives.
				for (int n = 0; n < n_atom_neighbors; n++) {
					for (int comp = 0; comp < 3; comp++) {
						const int ind = force_start + n * 3 + comp;
						// #ifdef PK_XFLARE_LOWMEM
						// 	// For LOWMEM we only fleetingly store the block required to compute the force_dot vector
						// 	force_dervs_block( n * 3 + comp, n1 ) += single_bond_force_dervs( ind, n1 );
						// #else
							B1_force_dervs( ind, n1 ) += single_bond_force_dervs( ind, n1 );
						// #endif
					}
				}

			#endif
		}


		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			// Pack the full-precision row into the lower-precision matrix
			for (int k=0;k<n_d;k++)
				B1_vals( atom, k ).store( B1_row( k ) );
		#endif


		// Compute descriptor norm and force dot products.
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			B1_norms( atom ) = B1_row.GetNorm();
		#else
			B1_norms( atom ) = sqrt( inst.m_LA.DotP( B1_vals.GetRowVector(atom), B1_vals.GetRowVector( atom ) ) );
		#endif

		if (n_atom_neighbors > 0) {
			// #ifdef PK_XFLARE_LOWMEM
			// 	B1_force_dots.AssignSegment( PK_MatVecMul( force_dervs_block, B1_vals.GetRowVector( atom ) ),
			// 		n_atom_neighbors * 3, 0, force_start );
			// #else
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				B1_force_dots.AssignSegment(
					inst.m_LA.MatVecMul(
						B1_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ),
						B1_row
					),
					n_atom_neighbors * 3, 0, force_start );
			#else
				B1_force_dots.AssignSegment(
					inst.m_LA.MatVecMul(
						B1_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ),
						B1_vals.GetRowVector( atom )
					),
					n_atom_neighbors * 3, 0, force_start );
			#endif
		}

	} // atom

	PK_TIMER_STOP_2B( inst, XFLARE_B1_compute_b1 );
}




#ifdef PK_XFLARE_LOWMEM


// The old implementation of compute_force_dot/dervs (commented-out below) actually use more memory than the baseline Flare!
CPKLAMatrixD CXF_B1::compute_force_dot(
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
		#else
			const CPKLAMatrixD & env_descriptors,
		#endif
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B1_compute_force_dot );

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		const CPKLAMatrixD force_dervs = desc.m_descriptor_force_dervs[ species ].ToMatrixD();
	#else
		const CPKLAMatrixD & force_dervs = desc.m_descriptor_force_dervs[ species ];
	#endif

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		const CPKLAMatrixD force_dot = LA_MatMatMul_NT_Custom( env_descriptors, force_dervs );
	#else
		const CPKLAMatrixD force_dot = LA_MatMatMul_NT( env_descriptors, force_dervs );
	#endif

	PK_TIMER_STOP_2( XFLARE_B1_compute_force_dot );

	return force_dot;
}




CPKLAMatrixD CXF_B1::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B1_compute_force_dervs );

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		const CPKLAMatrixD descriptor_force_dervs = desc.m_descriptor_force_dervs[ species ].ToMatrixD();
	#else
		const CPKLAMatrixD descriptor_force_dervs = desc.m_descriptor_force_dervs[ species ];
	#endif

	PK_TIMER_STOP_2( XFLARE_B1_compute_force_dervs );

	return descriptor_force_dervs;
}




/*
CPKLAMatrixD B1::compute_force_dot(
		const CPKLAMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B1_compute_force_dot );

	const int nos = desc.descriptor_settings[ 0 ];
	const int N   = desc.descriptor_settings[ 1 ];
	const int n_neighbors = desc.n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_d = n_radial;

	#ifdef LOWMEM_MATRIX

		// MB 18.09.2025: Replace many Matrix-Vector products by one Matrix-Matrix product.
		// Faster, but slightly more (local) memory usage.

		#ifdef PK_OPT_RS
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( n_d, n_neighbors*3 );
			const double *sbfd = desc.single_bond_force_dervs.GetRawPointer_CM_Const();
			const int sbfd_y = desc.single_bond_force_dervs.GetRows();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const int dfd_y = descriptor_force_dervs.GetRows();
		#else
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( n_d, n_neighbors*3 );
		#endif

		//if (n_d*n_neighbors*3 > m_IN.m_iLowMemMaxLocal)
		//	m_IN.m_iLowMemMaxLocal = n_d*n_neighbors*3;

PK_PRAGMA_OMP( "omp parallel for" )
		for (int cluster = 0; cluster < (int)desc.atom_indices[ species ].size(); cluster++) {

			const int atom = desc.atom_indices[ species ][ cluster ];
			const int col_counter = desc.cumulative_neighbor_counts[ species ][ cluster ] * 3;

			int force_start = 0;
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.atom_indices[ ts ].size();ti++)
					if (desc.atom_indices[ ts ][ ti ] < atom)
						force_start += desc.neighbor_counts[ ts ][ ti ] * 3;

			if (col_counter + (desc.neighbor_counts[ species ][ cluster ]-1)*3 + 2 >= descriptor_force_dervs.GetCols()) {
				m_IN.pkiprintf_err( "\nB1::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (desc.neighbor_counts[ species ][ cluster ]-1)*3 + 2, descriptor_force_dervs.GetCols() );
				PKABORT;
			}

			for (int n = 0; n < desc.neighbor_counts[ species ][ cluster ]; n++) {
				for (int comp = 0; comp < 3; comp++) {

					const int ind = force_start + n * 3 + comp;  // row of single_bond_force_dervs
					const int tcol = col_counter + n * 3 + comp; // column of descriptor_force_dervs

					for (int n1 = 0; n1 < n_radial; n1++) {
						#ifdef PK_OPT_RS
							dfd[ n1 + tcol * dfd_y ] = sbfd[ ind + n1 * sbfd_y ];
						#else
							descriptor_force_dervs( n1, tcol ) = desc.single_bond_force_dervs( ind, n1 );
						#endif
					} // n1
				} // force component
			} // neighbor


//			The loop below was condensed into the following matrix block copy operation
//			descriptor_force_dervs.AssignBlock_T( desc.single_bond_force_dervs,
//				desc.neighbor_counts[ species ][ cluster ]*3, n_radial,
//				force_start, 0,
//				0, col_counter );


//			for (int n = 0; n < desc.neighbor_counts[ species ][ cluster ]; n++) {
//				for (int comp = 0; comp < 3; comp++) {
//					for (int n1 = 0; n1 < n_radial; n1++)
//						descriptor_force_dervs( n1, col_counter ) =
//							desc.single_bond_force_dervs( force_start, n1 );
//					col_counter++;
//					force_start++;
//				} // force component
//			} // neighbor


		} // atom

		const CPKLAMatrixD force_dot = PK_MatMatMul( env_descriptors, descriptor_force_dervs );

		PK_TIMER_STOP_2( XFLARE_B1_compute_force_dot );

		return force_dot;

	#else // not LOWMEM_MATRIX *********************************************************************************************************


		CPKLAMatrixD force_dot = CPKLAMatrixD::Zero( env_descriptors.GetRows(), n_neighbors*3 );

		#ifdef PK_OPT_RS
			const double *sbfd = desc.single_bond_force_dervs.GetRawPointer_CM_Const();
			const int sbfd_y = desc.single_bond_force_dervs.GetRows();
		#endif

PK_PRAGMA_OMP( "omp parallel for" )
		for (int cluster = 0; cluster < (int)desc.atom_indices[ species ].size(); cluster++) {

			const int atom = desc.atom_indices[ species ][ cluster ];
			int col_counter = desc.cumulative_neighbor_counts[ species ][ cluster ] * 3;

			int force_start = 0;
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.atom_indices[ ts ].size();ti++)
					if (desc.atom_indices[ ts ][ ti ] < atom)
						force_start += desc.neighbor_counts[ ts ][ ti ] * 3;

			for (int n = 0; n < desc.neighbor_counts[ species ][ cluster ]; n++) {

				for (int comp = 0; comp < 3; comp++) {

					const int ind = force_start + n * 3 + comp;  // row of force_dervs
					CPKLAVectorD descriptor_force_dervs_row( n_d );

					for (int n1 = 0; n1 < n_radial; n1++) {
						#ifdef PK_OPT_RS
							descriptor_force_dervs_row( n1 ) = sbfd[ ind + n1 * sbfd_y ];
						#else
							descriptor_force_dervs_row( n1 ) = desc.single_bond_force_dervs( ind, n1 );
						#endif
					} // n1

					force_dot.AssignColumn( PK_MatVecMul( env_descriptors, descriptor_force_dervs_row ), col_counter + n * 3 + comp );

				} // force component

			} // neighbor

		} // atom

		PK_TIMER_STOP_2( XFLARE_B1_compute_force_dot );

		return force_dot;

	#endif
}




CPKLAMatrixD B1::compute_force_dervs(
		const DescriptorValues & desc, const int species
	) {

	// PK_TIMER_START_2( XFLARE_B1_compute_force_dervs );

	const int nos = desc.descriptor_settings[ 0 ];
	const int N   = desc.descriptor_settings[ 1 ];
	const int n_neighbors = desc.n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_d = n_radial;

	#ifdef LOWMEM_MATRIX

	#ifdef PK_OPT_RS
		CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( n_neighbors*3, n_d );
		const double *sbfd = desc.single_bond_force_dervs.GetRawPointer_CM_Const();
		const int sbfd_y = desc.single_bond_force_dervs.GetRows();
		double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
		const int dfd_y = descriptor_force_dervs.GetRows();
	#else
		CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( n_neighbors*3, n_d );
	#endif

	//if (n_d*n_neighbors*3 > m_IN.m_iLowMemMaxLocal)
	//	m_IN.m_iLowMemMaxLocal = n_d*n_neighbors*3;

PK_PRAGMA_OMP( "omp parallel for" )
	for (int cluster = 0; cluster < (int)desc.atom_indices[ species ].size(); cluster++) {

		const int atom = desc.atom_indices[ species ][ cluster ];
		const int row_counter = desc.cumulative_neighbor_counts[ species ][ cluster ] * 3;
		const int n_atom_neighbors = desc.neighbor_counts[ species ][ cluster ];

		int force_start = 0;
		for (int ts=0;ts<nos;ts++)
			for (int ti=0;ti<(int)desc.atom_indices[ ts ].size();ti++)
				if (desc.atom_indices[ ts ][ ti ] < atom)
					force_start += desc.neighbor_counts[ ts ][ ti ] * 3;

		if (row_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetRows()) {
			m_IN.pkiprintf_err( "\nB1::compute_force_dervs(): Error: Row index out of range (%d/%d).\n\n",
				row_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetRows() );
			PKABORT;
		}

		for (int n = 0; n < n_atom_neighbors; n++) {
			for (int comp = 0; comp < 3; comp++) {

				const int ind  = force_start + n * 3 + comp;  // row of single_bond_force_dervs
				const int trow = row_counter + n * 3 + comp;  // row of descriptor_force_dervs

				for (int n1 = 0; n1 < n_radial; n1++) {
					#ifdef PK_OPT_RS
						dfd[ trow + n1 * dfd_y ] = sbfd[ ind + n1 * sbfd_y ];
					#else
						descriptor_force_dervs( trow, n1 ) = desc.single_bond_force_dervs( ind, n1 );
					#endif
				} // n1
			} // force component
		} // neighbor
	} // cluster

	// PK_TIMER_STOP_2( XFLARE_B1_compute_force_dervs );

	return descriptor_force_dervs;

	#else // not LOWMEM_MATRIX

		m_IN.pkiprintf_err( "\nB1::compute_force_dervs(): Error: The non-LOWMEM_MATRIX path is not implemented.\n\n" );
		PKABORT;

	#endif
}
*/


#endif // #ifdef PK_XFLARE_LOWMEM




// END  #ifdef PK_BUILD_xxx
#endif


