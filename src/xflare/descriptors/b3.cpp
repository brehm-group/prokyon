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




#include "b3.h"

#include "../cutoffs.h"
#include "descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "wigner3j.h"
#include "../y_grad.h"

#include "../../core/pk_tools.h"


#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <vector>




#ifdef PK_NDP_FAST_BRANCH

	static void compute_B3_by_species(
			CPKInstance & inst,
			CXF_DescriptorValues & desc,
			const CPKLAMatrixC & single_bond_vals,
			const CPKLAMatrixC & single_bond_force_dervs,
			const std::vector<int> & cumulative_neighbor_count,
			const std::vector<CXF_B3::lTriplet> & angular_basis,
			int nos, int N, int lmax
		);

#endif





CXF_B3::CXF_B3( CPKInstance & inst ) : CXF_Descriptor( inst ), m_wigner3j_coeffs( inst ),
		m_cutoffs( inst ), m_bFastBranch( fast_branch_default ) {

	m_descriptor_name = "B3";
}




CXF_B3::CXF_B3(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) : CXF_Descriptor( inst ), m_wigner3j_coeffs( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default ) {

	m_descriptor_name = "B3";

	m_radial_basis = radial_basis;
	m_cutoff_function = cutoff_function;
	m_radial_hyps = radial_hyps;
	m_cutoff_hyps = cutoff_hyps;
	m_descriptor_settings = descriptor_settings;

	m_wigner3j_coeffs = compute_coeffs( m_IN, descriptor_settings[ 2 ] );

	set_radial_basis( radial_basis, m_radial_pointer );
	set_cutoff( cutoff_function, m_cutoff_pointer );

	// Create cutoff matrix.
	const int n_species = descriptor_settings[ 0 ];
	const double cutoff_val = radial_hyps[ 1 ];
	m_cutoffs = CPKLAMatrixD::Constant( m_IN, n_species, n_species, cutoff_val );

	// Pre-computing angular indices.
	precompute_angular_indices( descriptor_settings[ 2 ] );
}




CXF_B3::CXF_B3(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKLAMatrixD & cutoffs
	) : CXF_Descriptor( inst ), m_wigner3j_coeffs( inst ), m_cutoffs( inst ), m_bFastBranch( fast_branch_default ) {

	m_descriptor_name = "B3";

	m_radial_basis = radial_basis;
	m_cutoff_function = cutoff_function;
	m_radial_hyps = radial_hyps;
	m_cutoff_hyps = cutoff_hyps;
	m_descriptor_settings = descriptor_settings;

	m_wigner3j_coeffs = compute_coeffs( m_IN, descriptor_settings[ 2 ] );

	set_radial_basis( radial_basis, m_radial_pointer );
	set_cutoff( cutoff_function, m_cutoff_pointer );

	// Assign cutoff matrix.
	validate_cutoff_matrix( cutoffs, descriptor_settings[ 0 ], m_descriptor_name.c_str() );
	m_cutoffs = cutoffs;

	// Pre-computing angular indices.
	precompute_angular_indices( descriptor_settings[ 2 ] );
}




double CXF_B3::max_cutoff() const {

	return ::max_cutoff( m_cutoffs );
}




void CXF_B3::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// Report radial basis set.
	coeff_file << m_radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = m_descriptor_settings[ 0 ];
	const int n_max     = m_descriptor_settings[ 1 ];
	const int l_max     = m_descriptor_settings[ 2 ];
	//double cutoff = radial_hyps[1];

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




CXF_DescriptorValues CXF_B3::compute_struc( CXF_Structure & structure ) {

	PK_TIMER_START_2( XFLARE_B3_compute_struc );

	// Initialize descriptor values.
	CXF_DescriptorValues desc = CXF_DescriptorValues( m_IN, this );

	#ifdef PK_XFLARE_LOWMEM
		desc.m_descriptor_settings = m_descriptor_settings;
	#endif

	// Compute single bond values.
	CPKLAMatrixD neighbor_coords( m_IN );
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos  = m_descriptor_settings[ 0 ];
	const int N    = m_descriptor_settings[ 1 ];
	const int lmax = m_descriptor_settings[ 2 ];

	#ifdef PK_XFLARE_LOWMEM

		complex_single_bond_multiple_cutoffs(
			m_IN,
			desc.m_complex_single_bond_vals, desc.m_complex_single_bond_force_dervs,
			neighbor_coords, unique_neighbor_count, cumulative_neighbor_count,
			descriptor_indices, m_radial_pointer, m_cutoff_pointer, nos,
			N, lmax, m_radial_hyps, m_cutoff_hyps, structure, m_cutoffs
		);

	#else

		CPKLAMatrixC single_bond_vals( m_IN );
		
		#ifdef PK_XFLARE_FORCE_DERVS_SP
			CPKLAMatrixCF force_dervs( m_IN );
		#else
			CPKLAMatrixC force_dervs( m_IN );
		#endif

		complex_single_bond_multiple_cutoffs(
			m_IN,
			single_bond_vals, force_dervs, neighbor_coords,
			unique_neighbor_count, cumulative_neighbor_count,
			descriptor_indices, m_radial_pointer, m_cutoff_pointer, nos,
			N, lmax, m_radial_hyps, m_cutoff_hyps, structure, m_cutoffs
		);

	#endif


	// Compute descriptor values.
	// These variables are all unused in the fast code branch.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> B3_vals( m_IN );
	#else
		CPKLAMatrixD B3_vals( m_IN );
	#endif
	CPKLAVectorD B3_norms( m_IN ), B3_force_dots( m_IN );
	#ifndef PK_XFLARE_LOWMEM
		CPKLAMatrixD B3_force_dervs( m_IN );
	#endif


	#ifdef PK_NDP_FAST_BRANCH
		if (!m_bFastBranch) {
	#endif

			#ifdef PK_XFLARE_LOWMEM

				compute_B3(
					m_IN, m_IN.m_LA,
					B3_vals, B3_norms, B3_force_dots, desc.m_complex_single_bond_vals,
					desc.m_complex_single_bond_force_dervs, unique_neighbor_count, cumulative_neighbor_count,
					descriptor_indices, m_angular_basis, nos, N, lmax, m_wigner3j_coeffs
				);

			#else

				compute_B3(
					m_IN, m_IN.m_LA,
					B3_vals, B3_force_dervs, B3_norms, B3_force_dots, single_bond_vals,
					force_dervs, unique_neighbor_count, cumulative_neighbor_count,
					descriptor_indices, m_angular_basis, nos, N, lmax, m_wigner3j_coeffs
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
	const int n_radial = nos * N;
	//const int n_d = B3_vals.GetCols();
	const int n_d = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * (int)m_angular_basis.size();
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
				desc.m_descriptors.push_back( CPKLAMatrixD::Unset( m_IN, n_s, n_d,
					(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_descriptors ) );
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

				//desc.descriptors[s].row(s_count) = B3_vals.row(i);
				desc.m_descriptors[ s ].AssignRow( B3_vals, i, s_count );

				desc.m_descriptor_norms[ s ]( s_count ) = B3_norms( i );

				//desc.descriptor_force_dots[s].segment(n_count * 3, n_neigh * 3) = B3_force_dots.segment(cum_neigh * 3, n_neigh * 3);
				desc.m_descriptor_force_dots[ s ].AssignSegment( B3_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

				#ifndef PK_XFLARE_LOWMEM
					//desc.descriptor_force_dervs[s].block(n_count * 3, 0, n_neigh * 3, n_d) =
					// B3_force_dervs.block(cum_neigh * 3, 0, n_neigh * 3, n_d);
					desc.m_descriptor_force_dervs[ s ].AssignBlock( B3_force_dervs, n_neigh * 3, n_d, cum_neigh * 3,
						0, n_count * 3, 0 );
				#endif

		#ifdef PK_NDP_FAST_BRANCH
			}
		#endif


		//desc.neighbor_coordinates[s].block(n_count, 0, n_neigh, 3) = neighbor_coords.block(cum_neigh, 0, n_neigh, 3);
		desc.m_neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );


		desc.m_neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.m_cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.m_atom_indices[ s ][ s_count ] = i;

		//desc.neighbor_indices[s].segment(n_count, n_neigh) = descriptor_indices.segment(cum_neigh, n_neigh);
		for (int z=0;z<n_neigh;z++)
			desc.m_neighbor_indices[ s ][ n_count+z ] = descriptor_indices[ cum_neigh+z ];
	}


	#ifdef PK_NDP_FAST_BRANCH

		if (m_bFastBranch) {

			// Compute B3 descriptors, norms, and force dot products directly into species-grouped arrays.
			compute_B3_by_species(
				m_IN,
				desc,
				desc.m_complex_single_bond_vals,
				desc.m_complex_single_bond_force_dervs,
				cumulative_neighbor_count,
				m_angular_basis,
				nos, N, lmax
			);
		}

	#endif


	PK_TIMER_STOP_2( XFLARE_B3_compute_struc );

	return desc;
}




#ifdef PK_NDP_FAST_BRANCH


	// Inner AVX-512-friendly kernel for one (n2, n3) pair over a contiguous block of `ab` atoms
	template <int AB_FIXED>
	static void compute_b3_pair_kernel(
			const int n2,
			const int n3,
			const int ab_runtime,
			const int a0,
			const size_t n_atoms,
			const int n_radial,
			const int n_harmonics,
			const int n_ls,
			const int total_ch,
			const int * __restrict pair12_off,
			const int * __restrict l_ch_off,
			const int * __restrict ch_h1,
			const int * __restrict ch_trip_off,
			const int * __restrict trip_h2,
			const int * __restrict trip_h3,
			const double * __restrict trip_w,
			const uint32_t * __restrict active_mask,
			const double * __restrict V_re,
			const double * __restrict V_im,
			double * __restrict M1_re,
			double * __restrict M1_im,
			double * __restrict C_re,
			double * __restrict C_im,
			double * __restrict G_re,
			double * __restrict G_im,
			double * __restrict norm_sq,
			double * __restrict b3_ptr
	) {

		const int ab = (AB_FIXED > 0) ? AB_FIXED : ab_runtime;
		const uint32_t m23 = active_mask[ n2 ] & active_mask[ n3 ];
		const size_t ab_bytes = (size_t)ab * sizeof(double);

		// Fast zero path when no atom in this block has both n2 and n3 active
		if (m23 == 0) {
			for (int n1 = 0; n1 <= n2; n1++) {
				const size_t col0 = (size_t)(pair12_off[ n1 * n_radial + n2 ] + (n3 - n2))
								  * (size_t)n_ls;
				for (int l_idx = 0; l_idx < n_ls; l_idx++)
					std::memset( b3_ptr + (col0 + (size_t)l_idx) * n_atoms + a0, 0, ab_bytes );
			}
			return;
		}

		const double * __restrict v2_re_base = V_re + (size_t)(n2 * n_harmonics) * ab;
		const double * __restrict v2_im_base = V_im + (size_t)(n2 * n_harmonics) * ab;
		const double * __restrict v3_re_base = V_re + (size_t)(n3 * n_harmonics) * ab;
		const double * __restrict v3_im_base = V_im + (size_t)(n3 * n_harmonics) * ab;

		// 1. Build M1(ch, u) = sum_{(h2,h3,w)} w * v(n2, h2, u) * v(n3, h3, u) and zero C(ch, u)
		const size_t ch_ab = (size_t)total_ch * (size_t)ab;
		std::memset( M1_re, 0, ch_ab * sizeof(double) );
		std::memset( M1_im, 0, ch_ab * sizeof(double) );
		std::memset( C_re,  0, ch_ab * sizeof(double) );
		std::memset( C_im,  0, ch_ab * sizeof(double) );

		for (int ch = 0; ch < total_ch; ch++) {
			double * __restrict mr = M1_re + (size_t)ch * ab;
			double * __restrict mi = M1_im + (size_t)ch * ab;
			const int t0 = ch_trip_off[ ch ];
			const int t1 = ch_trip_off[ ch + 1 ];
			for (int t = t0; t < t1; t++) {
				const double w = trip_w[ t ];
				const double * __restrict v2r = v2_re_base + (size_t)trip_h2[ t ] * ab;
				const double * __restrict v2i = v2_im_base + (size_t)trip_h2[ t ] * ab;
				const double * __restrict v3r = v3_re_base + (size_t)trip_h3[ t ] * ab;
				const double * __restrict v3i = v3_im_base + (size_t)trip_h3[ t ] * ab;
				for (int u = 0; u < ab; u++) {
					mr[ u ] += w * (v2r[ u ] * v3r[ u ] - v2i[ u ] * v3i[ u ]);
					mi[ u ] += w * (v2r[ u ] * v3i[ u ] + v2i[ u ] * v3r[ u ]);
				}
			}
		}

		// 2. Sweep n1 = 0..n2: compute B3_vals, accumulate norm_sq, Term-1 G[n1], and shared C
		alignas(64) double b_vec[ 32 ];

		for (int n1 = 0; n1 <= n2; n1++) {
			const size_t col0 = (size_t)(pair12_off[ n1 * n_radial + n2 ] + (n3 - n2))
							  * (size_t)n_ls;

			if ((active_mask[ n1 ] & m23) == 0) {
				for (int l_idx = 0; l_idx < n_ls; l_idx++)
					std::memset( b3_ptr + (col0 + (size_t)l_idx) * n_atoms + a0, 0, ab_bytes );
				continue;
			}

			const double * __restrict v1_re_base = V_re + (size_t)(n1 * n_harmonics) * ab;
			const double * __restrict v1_im_base = V_im + (size_t)(n1 * n_harmonics) * ab;
			double * __restrict g1_re_base       = G_re + (size_t)(n1 * n_harmonics) * ab;
			double * __restrict g1_im_base       = G_im + (size_t)(n1 * n_harmonics) * ab;

			for (int l_idx = 0; l_idx < n_ls; l_idx++) {
				const int c0 = l_ch_off[ l_idx ];
				const int c1 = l_ch_off[ l_idx + 1 ];

				for (int u = 0; u < ab; u++)
					b_vec[ u ] = 0.0;

				for (int ch = c0; ch < c1; ch++) {
					const size_t h_off = (size_t)ch_h1[ ch ] * ab;
					const double * __restrict v1r = v1_re_base + h_off;
					const double * __restrict v1i = v1_im_base + h_off;
					const double * __restrict mr  = M1_re + (size_t)ch * ab;
					const double * __restrict mi  = M1_im + (size_t)ch * ab;
					for (int u = 0; u < ab; u++)
						b_vec[ u ] += v1r[ u ] * mr[ u ] - v1i[ u ] * mi[ u ];
				}

				double * __restrict dst = b3_ptr + (col0 + (size_t)l_idx) * n_atoms + a0;
				for (int u = 0; u < ab; u++) {
					const double bu = b_vec[ u ];
					dst[ u ]      = bu;
					norm_sq[ u ] += bu * bu;
				}

				for (int ch = c0; ch < c1; ch++) {
					const size_t h_off = (size_t)ch_h1[ ch ] * ab;
					const double * __restrict v1r = v1_re_base + h_off;
					const double * __restrict v1i = v1_im_base + h_off;
					const double * __restrict mr  = M1_re + (size_t)ch * ab;
					const double * __restrict mi  = M1_im + (size_t)ch * ab;
					double * __restrict g1r       = g1_re_base + h_off;
					double * __restrict g1i       = g1_im_base + h_off;
					double * __restrict cr        = C_re + (size_t)ch * ab;
					double * __restrict ci        = C_im + (size_t)ch * ab;
					for (int u = 0; u < ab; u++) {
						const double bu = b_vec[ u ];
						g1r[ u ] += bu * mr[ u ];
						g1i[ u ] += bu * mi[ u ];
						cr[ u ]  += bu * v1r[ u ];
						ci[ u ]  += bu * v1i[ u ];
					}
				}
			}
		}

		// 3. Contract shared C(ch, u) into Term-2 G[n2, h2] and Term-3 G[n3, h3]
		double * __restrict g2_re_base = G_re + (size_t)(n2 * n_harmonics) * ab;
		double * __restrict g2_im_base = G_im + (size_t)(n2 * n_harmonics) * ab;
		double * __restrict g3_re_base = G_re + (size_t)(n3 * n_harmonics) * ab;
		double * __restrict g3_im_base = G_im + (size_t)(n3 * n_harmonics) * ab;

		for (int ch = 0; ch < total_ch; ch++) {
			const double * __restrict cr = C_re + (size_t)ch * ab;
			const double * __restrict ci = C_im + (size_t)ch * ab;
			const int t0 = ch_trip_off[ ch ];
			const int t1 = ch_trip_off[ ch + 1 ];
			for (int t = t0; t < t1; t++) {
				const double w = trip_w[ t ];
				const size_t h2_off = (size_t)trip_h2[ t ] * ab;
				const size_t h3_off = (size_t)trip_h3[ t ] * ab;

				const double * __restrict v2r = v2_re_base + h2_off;
				const double * __restrict v2i = v2_im_base + h2_off;
				const double * __restrict v3r = v3_re_base + h3_off;
				const double * __restrict v3i = v3_im_base + h3_off;
				double * __restrict g2r       = g2_re_base + h2_off;
				double * __restrict g2i       = g2_im_base + h2_off;
				double * __restrict g3r       = g3_re_base + h3_off;
				double * __restrict g3i       = g3_im_base + h3_off;

				for (int u = 0; u < ab; u++) {
					const double wcr = w * cr[ u ];
					const double wci = w * ci[ u ];
					g2r[ u ] += wcr * v3r[ u ] - wci * v3i[ u ];
					g2i[ u ] += wcr * v3i[ u ] + wci * v3r[ u ];
					g3r[ u ] += wcr * v2r[ u ] - wci * v2i[ u ];
					g3i[ u ] += wcr * v2i[ u ] + wci * v2r[ u ];
				}
			}
		}
	}




	// This is no longer used in the optimized code. Still keep for testing and other uses.
	// It is also optimized and very fast now.
	void compute_B3_fast(
			CPKInstance & inst,
			CPKLinAlg & la,
			CPKLAMatrixD & B3_vals,
			CPKLAVectorD & B3_norms,
			CPKLAVectorD & B3_force_dots,
			const CPKLAMatrixC & single_bond_vals,
			const CPKLAMatrixC & single_bond_force_dervs,
			const std::vector<int> & unique_neighbor_count,
			const std::vector<int> & cumulative_neighbor_count,
			const std::vector<int> & descriptor_indices,
			const std::vector<CXF_B3::lTriplet> & angular_basis,
			int nos, int N, int lmax, const CPKLAVectorD & wigner3j_coeffs
		) {

		UNUSED(la);
		UNUSED(descriptor_indices);
		UNUSED(wigner3j_coeffs);

		PK_TIMER_START_2B( inst, XFLARE_B3_compute_b3 );

		const int n_atoms     = single_bond_vals.GetCols();
		const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
		const int n_radial    = nos * N;
		const int n_harmonics = (lmax + 1) * (lmax + 1);
		const int n_bond      = n_radial * n_harmonics;
		const int n_ls        = (int)angular_basis.size();
		const int n_d         = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * n_ls;

		B3_vals       = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
		B3_norms      = CPKLAVectorD::Zero(  inst, n_atoms );
		B3_force_dots = CPKLAVectorD::Zero(  inst, n_neighbors * 3 );

		if ((n_atoms == 0) || (n_d == 0)) {
			PK_TIMER_STOP_2B( inst, XFLARE_B3_compute_b3 );
			return;
		}

		const std::complex<double> *sbv  = single_bond_vals.GetRawPointer_CM_Const();
		const std::complex<double> *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		const size_t sbv_y  = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();
		double *b3_ptr      = B3_vals.GetRawPointer_CM_RW();

		// 1. Group each l_triplet's m-triplets by distinct h1 (preserves exact angular_basis)
		std::vector<int> l_ch_off( n_ls + 1, 0 );
		std::vector<int> ch_h1;
		std::vector<int> ch_trip_off( 1, 0 );
		std::vector<int> trip_h2, trip_h3;
		std::vector<double> trip_w;

		std::vector<int> h1_to_local( n_harmonics, -1 );
		std::vector<int> used_h1;
		std::vector<std::vector<int>> tmp_h2, tmp_h3;
		std::vector<std::vector<double>> tmp_w;

		for (int l_idx = 0; l_idx < n_ls; l_idx++) {
			used_h1.clear();
			tmp_h2.clear();
			tmp_h3.clear();
			tmp_w.clear();

			for (const auto & tr : angular_basis[ l_idx ].triplets) {
				int loc = h1_to_local[ tr.h1 ];
				if (loc < 0) {
					loc = (int)used_h1.size();
					h1_to_local[ tr.h1 ] = loc;
					used_h1.push_back( tr.h1 );
					tmp_h2.emplace_back();
					tmp_h3.emplace_back();
					tmp_w.emplace_back();
				}
				tmp_h2[ loc ].push_back( tr.h2 );
				tmp_h3[ loc ].push_back( tr.h3 );
				tmp_w[ loc ].push_back( tr.w3j );
			}

			for (size_t loc = 0; loc < used_h1.size(); loc++) {
				h1_to_local[ used_h1[ loc ] ] = -1;
				ch_h1.push_back( used_h1[ loc ] );
				trip_h2.insert( trip_h2.end(), tmp_h2[ loc ].begin(), tmp_h2[ loc ].end() );
				trip_h3.insert( trip_h3.end(), tmp_h3[ loc ].begin(), tmp_h3[ loc ].end() );
				trip_w.insert(  trip_w.end(),  tmp_w[  loc ].begin(), tmp_w[  loc ].end() );
				ch_trip_off.push_back( (int)trip_h2.size() );
			}
			l_ch_off[l_idx + 1] = (int)ch_h1.size();
		}
		const int total_ch = (int)ch_h1.size();

		// 2. Column offset table for (n1 <= n2 <= n3) and LPT-sorted (n2 <= n3) pair tasks
		std::vector<int> pair12_off( (size_t)n_radial * n_radial, 0 );
		{
			int t = 0;
			for (int n1 = 0; n1 < n_radial; n1++) {
				for (int n2 = n1; n2 < n_radial; n2++) {
					pair12_off[ n1 * n_radial + n2 ] = t;
					t += (n_radial - n2);
				}
			}
		}

		struct Pair23 {
			int n2;
			int n3;
		};

		const int n_pairs23 = n_radial * (n_radial + 1) / 2;
		std::vector<Pair23> pairs23;
		pairs23.reserve( n_pairs23 );
		// Heaviest n2 first (n2 + 1 iterations of n1) for tight LPT load balancing
		for (int n2 = n_radial - 1; n2 >= 0; n2--)
			for (int n3 = n2; n3 < n_radial; n3++)
				pairs23.push_back( { n2, n3 } );

		// Keep per-thread G_re + G_im <= 512 KB (fits inside Zen 4 private L2)
		int AB_block = 32;
		if ((size_t)n_bond * 32 * 2 * sizeof(double) > 512ULL * 1024ULL)
			AB_block = 16;
		if ((size_t)n_bond * 16 * 2 * sizeof(double) > 512ULL * 1024ULL)
			AB_block = 8;

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int max_threads = omp_get_max_threads();
			const int use_threads = std::min( max_threads, std::max( 1, n_pairs23 ) );
		#else
			constexpr int use_threads = 1;
		#endif

		const size_t g_stride = (size_t)n_bond * (size_t)AB_block;
		std::vector<double> V_re( g_stride );
		std::vector<double> V_im( g_stride );
		std::vector<double> G_tot_re( g_stride );
		std::vector<double> G_tot_im( g_stride );
		std::vector<double> G_thr_re( (size_t)use_threads * g_stride );
		std::vector<double> G_thr_im( (size_t)use_threads * g_stride );
		std::vector<double> norm_thr( (size_t)use_threads * (size_t)AB_block );
		std::vector<uint32_t> active_mask( n_radial, 0 );

		PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
		{
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				const int tid = omp_get_thread_num();
			#else
				constexpr int tid = 0;
			#endif
			const size_t ch_ab_max = (size_t)total_ch * (size_t)AB_block;
			std::vector<double> M1_re( ch_ab_max );
			std::vector<double> M1_im( ch_ab_max );
			std::vector<double> C_re( ch_ab_max );
			std::vector<double> C_im( ch_ab_max );
			std::vector<double> fdot_local;

			double *my_G_re   = G_thr_re.data() + (size_t)tid * g_stride;
			double *my_G_im   = G_thr_im.data() + (size_t)tid * g_stride;
			double *my_normsq = norm_thr.data() + (size_t)tid * AB_block;

			for (int a0 = 0; a0 < n_atoms; a0 += AB_block) {
				const int ab = std::min( AB_block, n_atoms - a0 );
				const size_t cur_g_len = (size_t)n_bond * (size_t)ab;

				// Zero this thread's L2-resident G and norm accumulators
				std::memset( my_G_re, 0, cur_g_len * sizeof(double) );
				std::memset( my_G_im, 0, cur_g_len * sizeof(double));
				std::memset( my_normsq, 0, (size_t)ab * sizeof(double) );

				// Unpack sbv for [a0, a0 + ab) into SoA V_re/V_im and build active bitmask
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int n_rad = 0; n_rad < n_radial; n_rad++) {
					uint32_t mask = 0;
					for (int u = 0; u < ab; u++) {
						const std::complex<double> *src =
							sbv + (size_t)(a0 + u) * sbv_y + (size_t)n_rad * n_harmonics;
						bool nz = false;
						for (int h = 0; h < n_harmonics; h++) {
							const double re = src[ h ].real();
							const double im = src[ h ].imag();
							const size_t dst_idx = (size_t)(n_rad * n_harmonics + h) * ab + u;
							V_re[ dst_idx ] = re;
							V_im[ dst_idx ] = im;
							if ((re != 0.0) || (im != 0.0))
								nz = true;
						}
						if (nz)
							mask |= (uint32_t{1} << u);
					}
					active_mask[ n_rad ] = mask;
				} // implicit barrier: V_re, V_im, active_mask ready

				// Compute B3_vals, norm_sq, and per-thread G across all 1,596 (n2 <= n3) pairs
				PK_PRAGMA_OMP( "omp for schedule(dynamic, 4)" )
				for (int p = 0; p < n_pairs23; p++) {
					const int n2 = pairs23[ p ].n2;
					const int n3 = pairs23[ p ].n3;
					if (ab == 32) {
						compute_b3_pair_kernel<32>(
							n2, n3, 32, a0, (size_t)n_atoms,
							n_radial, n_harmonics, n_ls, total_ch,
							pair12_off.data(), l_ch_off.data(), ch_h1.data(), ch_trip_off.data(),
							trip_h2.data(), trip_h3.data(), trip_w.data(), active_mask.data(),
							V_re.data(), V_im.data(), M1_re.data(), M1_im.data(),
							C_re.data(), C_im.data(), my_G_re, my_G_im, my_normsq, b3_ptr
						);
					} else if (ab == 16) {
						compute_b3_pair_kernel<16>(
							n2, n3, 16, a0, (size_t)n_atoms,
							n_radial, n_harmonics, n_ls, total_ch,
							pair12_off.data(), l_ch_off.data(), ch_h1.data(), ch_trip_off.data(),
							trip_h2.data(), trip_h3.data(), trip_w.data(), active_mask.data(),
							V_re.data(), V_im.data(), M1_re.data(), M1_im.data(),
							C_re.data(), C_im.data(), my_G_re, my_G_im, my_normsq, b3_ptr
						);
					} else if (ab == 8) {
						compute_b3_pair_kernel<8>(
							n2, n3, 8, a0, (size_t)n_atoms,
							n_radial, n_harmonics, n_ls, total_ch,
							pair12_off.data(), l_ch_off.data(), ch_h1.data(), ch_trip_off.data(),
							trip_h2.data(), trip_h3.data(), trip_w.data(), active_mask.data(),
							V_re.data(), V_im.data(), M1_re.data(), M1_im.data(),
							C_re.data(), C_im.data(), my_G_re, my_G_im, my_normsq, b3_ptr
						);
					} else {
						compute_b3_pair_kernel<0>(
							n2, n3, ab, a0, (size_t)n_atoms,
							n_radial, n_harmonics, n_ls, total_ch,
							pair12_off.data(), l_ch_off.data(), ch_h1.data(), ch_trip_off.data(),
							trip_h2.data(), trip_h3.data(), trip_w.data(), active_mask.data(),
							V_re.data(), V_im.data(), M1_re.data(), M1_im.data(),
							C_re.data(), C_im.data(), my_G_re, my_G_im, my_normsq, b3_ptr
						);
					}
				} // implicit barrier: all pairs finished for [a0, a0 + ab)

				// Reduce per-thread G into G_tot (parallel across n_bond = 896 channels)
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int p = 0; p < n_bond; p++) {
					const size_t off = (size_t)p * ab;
					double * __restrict dr = G_tot_re.data() + off;
					double * __restrict di = G_tot_im.data() + off;
					std::memset( dr, 0, (size_t)ab * sizeof(double) );
					std::memset( di, 0, (size_t)ab * sizeof(double) );
					for (int th = 0; th < use_threads; th++) {
						const double * __restrict sr = G_thr_re.data() + (size_t)th * g_stride + off;
						const double * __restrict si = G_thr_im.data() + (size_t)th * g_stride + off;
						for (int u = 0; u < ab; u++) {
							dr[ u ] += sr[ u ];
							di[ u ] += si[ u ];
						}
					}
				} // implicit barrier: G_tot ready

				// Reduce B3_norms and contract unit-stride B3_force_dots for [a0, a0 + ab)
				PK_PRAGMA_OMP( "omp for schedule(static)" )
				for (int u = 0; u < ab; u++) {
					const int atom = a0 + u;
					double nsq = 0.0;
					for (int th = 0; th < use_threads; th++)
						nsq += norm_thr[ (size_t)th * AB_block + u ];
					B3_norms( atom ) = std::sqrt( nsq );

					const int n_f = unique_neighbor_count[ atom ] * 3;
					if (n_f == 0)
						continue;

					const size_t fstart = (size_t)cumulative_neighbor_count[ atom ] * 3;
					if ((int)fdot_local.size() < n_f)
						fdot_local.resize( n_f );
					std::memset( fdot_local.data(), 0, (size_t)n_f * sizeof(double) );

					for (int p = 0; p < n_bond; p++) {
						const double gr = G_tot_re[ (size_t)p * ab + u ];
						const double gi = G_tot_im[ (size_t)p * ab + u ];
						if ((gr == 0.0) && (gi == 0.0))
							continue;
						const std::complex<double> * __restrict s_col =
							sbfd + (size_t)p * sbfd_y + fstart;
						for (int k = 0; k < n_f; k++)
							fdot_local[ k ] += s_col[ k ].real() * gr - s_col[ k ].imag() * gi;
					}

					for (int k = 0; k < n_f; k++)
						B3_force_dots( (int)fstart + k ) = fdot_local[k];
				} // implicit barrier before next atom block reuses V_re/V_im/G_tot
			}
		}

		PK_TIMER_STOP_2B( inst, XFLARE_B3_compute_b3 );
	}




	static void compute_B3_by_species(
			CPKInstance & inst,
			CXF_DescriptorValues & desc,
			const CPKLAMatrixC & single_bond_vals,
			const CPKLAMatrixC & single_bond_force_dervs,
			const std::vector<int> & cumulative_neighbor_count,
			const std::vector<CXF_B3::lTriplet> & angular_basis,
			int nos, int N, int lmax
		) {

		PK_TIMER_START_2B( inst, XFLARE_B3_compute_b3 );

		const int n_radial    = nos * N;
		const int n_harmonics = (lmax + 1) * (lmax + 1);
		const int n_bond      = n_radial * n_harmonics;
		const int n_ls        = (int)angular_basis.size();
		const int n_d         = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * n_ls;

		if ((desc.m_n_atoms == 0) || (n_d == 0)) {
			PK_TIMER_STOP_2B( inst, XFLARE_B3_compute_b3 );
			return;
		}

		const std::complex<double> * sbv  = single_bond_vals.GetRawPointer_CM_Const();
		const std::complex<double> * sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		const size_t sbv_y  = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();

		// 1. Group each l_triplet's m-triplets by distinct h1
		std::vector<int> l_ch_off( n_ls + 1, 0 );
		std::vector<int> ch_h1;
		std::vector<int> ch_trip_off( 1, 0 );
		std::vector<int> trip_h2, trip_h3;
		std::vector<double> trip_w;

		std::vector<int> h1_to_local( n_harmonics, -1 );
		std::vector<int> used_h1;
		std::vector<std::vector<int>> tmp_h2, tmp_h3;
		std::vector<std::vector<double>> tmp_w;

		for (int l_idx = 0; l_idx < n_ls; l_idx++) {
			used_h1.clear();
			tmp_h2.clear();
			tmp_h3.clear();
			tmp_w.clear();

			for (const auto & tr : angular_basis[ l_idx ].triplets) {
				int loc = h1_to_local[ tr.h1 ];
				if (loc < 0) {
					loc = (int)used_h1.size();
					h1_to_local[ tr.h1 ] = loc;
					used_h1.push_back( tr.h1 );
					tmp_h2.emplace_back();
					tmp_h3.emplace_back();
					tmp_w.emplace_back();
				}
				tmp_h2[ loc ].push_back( tr.h2 );
				tmp_h3[ loc ].push_back( tr.h3 );
				tmp_w[ loc ].push_back( tr.w3j );
			}

			for (size_t loc = 0; loc < used_h1.size(); loc++) {
				h1_to_local[ used_h1[ loc ] ] = -1;
				ch_h1.push_back( used_h1[ loc ] );
				trip_h2.insert( trip_h2.end(), tmp_h2[ loc ].begin(), tmp_h2[ loc ].end() );
				trip_h3.insert( trip_h3.end(), tmp_h3[ loc ].begin(), tmp_h3[ loc ].end() );
				trip_w.insert( trip_w.end(), tmp_w[ loc ].begin(), tmp_w[ loc ].end() );
				ch_trip_off.push_back( (int)trip_h2.size() );
			}
			l_ch_off[ l_idx + 1 ] = (int)ch_h1.size();
		}

		const int total_ch = (int)ch_h1.size();

		// 2. Column offset table for (n1 <= n2 <= n3) and LPT-sorted (n2 <= n3) pair tasks
		std::vector<int> pair12_off( (size_t)n_radial * n_radial, 0 );
		{
			int t = 0;
			for (int n1 = 0; n1 < n_radial; n1++) {
				for (int n2 = n1; n2 < n_radial; n2++) {
					pair12_off[ n1 * n_radial + n2 ] = t;
					t += (n_radial - n2);
				}
			}
		}

		struct Pair23 {
			int n2;
			int n3;
		};

		const int n_pairs23 = n_radial * (n_radial + 1) / 2;
		std::vector<Pair23> pairs23;
		pairs23.reserve( n_pairs23 );
		for (int n2 = n_radial - 1; n2 >= 0; n2--)
			for (int n3 = n2; n3 < n_radial; n3++)
				pairs23.push_back( { n2, n3 } );

		// Keep per-thread G_re + G_im <= 512 KB (L2-resident)
		int AB_block = 32;
		if ((size_t)n_bond * 32 * 2 * sizeof(double) > 512ULL * 1024ULL)
			AB_block = 16;
		if ((size_t)n_bond * 16 * 2 * sizeof(double) > 512ULL * 1024ULL)
			AB_block = 8;

		#if defined(PK_USE_OMP) && defined(_OPENMP)
			const int max_threads = omp_get_max_threads();
			const int use_threads = std::min( max_threads, std::max( 1, n_pairs23 ) );
		#else
			constexpr int use_threads = 1;
		#endif

		const size_t g_stride = (size_t)n_bond * (size_t)AB_block;
		std::vector<double> V_re( g_stride );
		std::vector<double> V_im( g_stride );
		std::vector<double> G_tot_re( g_stride );
		std::vector<double> G_tot_im( g_stride );
		std::vector<double> G_thr_re( (size_t)use_threads * g_stride );
		std::vector<double> G_thr_im( (size_t)use_threads * g_stride );
		std::vector<double> norm_thr( (size_t)use_threads * (size_t)AB_block );
		std::vector<uint32_t> active_mask( n_radial, 0 );

		PK_PRAGMA_OMP( "omp parallel num_threads(use_threads)" )
		{
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				const int tid = omp_get_thread_num();
			#else
				constexpr int tid = 0;
			#endif
			const size_t ch_ab_max = (size_t)total_ch * (size_t)AB_block;
			std::vector<double> M1_re( ch_ab_max );
			std::vector<double> M1_im( ch_ab_max );
			std::vector<double> C_re( ch_ab_max );
			std::vector<double> C_im( ch_ab_max );
			std::vector<double> fdot_local;

			double *my_G_re   = G_thr_re.data() + (size_t)tid * g_stride;
			double *my_G_im   = G_thr_im.data() + (size_t)tid * g_stride;
			double *my_normsq = norm_thr.data() + (size_t)tid * AB_block;

			for (int s = 0; s < nos; s++) {

				const int n_s = desc.m_n_clusters_by_type[ s ];
				if (n_s == 0)
					continue;

				double *b3_s_ptr = desc.m_descriptors[ s ].GetRawPointer_CM_RW();
				const int *atom_idx_s = desc.m_atom_indices[ s ].data();

				for (int r0 = 0; r0 < n_s; r0 += AB_block) {
					const int ab = std::min( AB_block, n_s - r0 );
					const size_t cur_g_len = (size_t)n_bond * (size_t)ab;

					std::memset( my_G_re, 0, cur_g_len * sizeof(double) );
					std::memset( my_G_im, 0, cur_g_len * sizeof(double) );
					std::memset( my_normsq, 0, (size_t)ab * sizeof(double) );

					// Unpack sbv for species s rows [r0, r0 + ab)
					PK_PRAGMA_OMP( "omp for schedule(static)" )
					for (int n_rad = 0; n_rad < n_radial; n_rad++) {
						uint32_t mask = 0;
						for (int u = 0; u < ab; u++) {
							const int atom = atom_idx_s[ r0 + u ];
							const std::complex<double> *src =
								sbv + (size_t)atom * sbv_y + (size_t)n_rad * n_harmonics;
							bool nz = false;
							for (int h = 0; h < n_harmonics; h++) {
								const double re = src[ h ].real();
								const double im = src[ h ].imag();
								const size_t dst_idx = (size_t)(n_rad * n_harmonics + h) * ab + u;
								V_re[ dst_idx ] = re;
								V_im[ dst_idx ] = im;
								if ((re != 0.0) || (im != 0.0))
									nz = true;
							}
							if (nz)
								mask |= (uint32_t{1} << u);
						}
						active_mask[ n_rad ] = mask;
					}

					// Write directly into desc.m_descriptors[s] rows [r0, r0 + ab)
					PK_PRAGMA_OMP( "omp for schedule(dynamic, 4)" )
					for (int p = 0; p < n_pairs23; p++) {
						const int n2 = pairs23[ p ].n2;
						const int n3 = pairs23[ p ].n3;
						if (ab == 32) {
							compute_b3_pair_kernel<32>(
								n2, n3, 32, r0, (size_t)n_s,
								n_radial, n_harmonics, n_ls, total_ch,
								pair12_off.data(), l_ch_off.data(), ch_h1.data(), ch_trip_off.data(),
								trip_h2.data(), trip_h3.data(), trip_w.data(), active_mask.data(),
								V_re.data(), V_im.data(), M1_re.data(), M1_im.data(),
								C_re.data(), C_im.data(), my_G_re, my_G_im, my_normsq, b3_s_ptr
							);
						} else if (ab == 16) {
							compute_b3_pair_kernel<16>(
								n2, n3, 16, r0, (size_t)n_s,
								n_radial, n_harmonics, n_ls, total_ch,
								pair12_off.data(), l_ch_off.data(), ch_h1.data(), ch_trip_off.data(),
								trip_h2.data(), trip_h3.data(), trip_w.data(), active_mask.data(),
								V_re.data(), V_im.data(), M1_re.data(), M1_im.data(),
								C_re.data(), C_im.data(), my_G_re, my_G_im, my_normsq, b3_s_ptr
							);
						} else if (ab == 8) {
							compute_b3_pair_kernel<8>(
								n2, n3, 8, r0, (size_t)n_s,
								n_radial, n_harmonics, n_ls, total_ch,
								pair12_off.data(), l_ch_off.data(), ch_h1.data(), ch_trip_off.data(),
								trip_h2.data(), trip_h3.data(), trip_w.data(), active_mask.data(),
								V_re.data(), V_im.data(), M1_re.data(), M1_im.data(),
								C_re.data(), C_im.data(), my_G_re, my_G_im, my_normsq, b3_s_ptr
							);
						} else {
							compute_b3_pair_kernel<0>(
								n2, n3, ab, r0, (size_t)n_s,
								n_radial, n_harmonics, n_ls, total_ch,
								pair12_off.data(), l_ch_off.data(), ch_h1.data(), ch_trip_off.data(),
								trip_h2.data(), trip_h3.data(), trip_w.data(), active_mask.data(),
								V_re.data(), V_im.data(), M1_re.data(), M1_im.data(),
								C_re.data(), C_im.data(), my_G_re, my_G_im, my_normsq, b3_s_ptr
							);
						}
					}

					// Reduce per-thread G into G_tot
					PK_PRAGMA_OMP( "omp for schedule(static)" )
					for (int p = 0; p < n_bond; p++) {
						const size_t off = (size_t)p * ab;
						double * __restrict dr = G_tot_re.data() + off;
						double * __restrict di = G_tot_im.data() + off;
						std::memset( dr, 0, (size_t)ab * sizeof(double) );
						std::memset( di, 0, (size_t)ab * sizeof(double) );
						for (int th = 0; th < use_threads; th++) {
							const double * __restrict sr = G_thr_re.data() + (size_t)th * g_stride + off;
							const double * __restrict si = G_thr_im.data() + (size_t)th * g_stride + off;
							for (int u = 0; u < ab; u++) {
								dr[ u ] += sr[ u ];
								di[ u ] += si[ u ];
							}
						}
					}

					// Write desc.m_descriptor_norms[s] and desc.m_descriptor_force_dots[s] directly
					PK_PRAGMA_OMP( "omp for schedule(static)" )
					for (int u = 0; u < ab; u++) {

						const int s_row = r0 + u;
						const int atom  = atom_idx_s[ s_row ];

						double nsq = 0.0;
						for (int th = 0; th < use_threads; th++)
							nsq += norm_thr[ (size_t)th * AB_block + u ];
						desc.m_descriptor_norms[ s ]( s_row ) = std::sqrt( nsq );

						const int n_f = desc.m_neighbor_counts[ s ][ s_row ] * 3;
						if (n_f == 0)
							continue;

						const size_t fstart_global = (size_t)cumulative_neighbor_count[ atom ] * 3;
						const int fstart_local     = desc.m_cumulative_neighbor_counts[ s ][ s_row ] * 3;

						if ((int)fdot_local.size() < n_f)
							fdot_local.resize( n_f );
						std::memset( fdot_local.data(), 0, (size_t)n_f * sizeof(double) );

						for (int p = 0; p < n_bond; p++) {
							const double gr = G_tot_re[ (size_t)p * ab + u ];
							const double gi = G_tot_im[ (size_t)p * ab + u ];
							if ((gr == 0.0) && (gi == 0.0))
								continue;
							const std::complex<double> * __restrict s_col =
								sbfd + (size_t)p * sbfd_y + fstart_global;
							for (int k = 0; k < n_f; k++)
								fdot_local[ k ] += s_col[ k ].real() * gr - s_col[ k ].imag() * gi;
						}

						for (int k = 0; k < n_f; k++)
							desc.m_descriptor_force_dots[ s ]( fstart_local + k ) = fdot_local[ k ];
					}
				}
			}
		}

		PK_TIMER_STOP_2B( inst, XFLARE_B3_compute_b3 );
	}


#endif




void compute_B3(
		CPKInstance & inst,
		CPKLinAlg & la,
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			CPKLAMatrixCustom<CPKCustomFloat_DescVals> & B3_vals,
		#else
			CPKLAMatrixD & B3_vals,
		#endif
		#ifndef PK_XFLARE_LOWMEM
			CPKLAMatrixD & B3_force_dervs,
		#endif
		CPKLAVectorD & B3_norms,
		CPKLAVectorD & B3_force_dots,
		const CPKLAMatrixC & single_bond_vals,
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKLAMatrixComplexCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
		#elif defined(PK_XFLARE_FORCE_DERVS_SP) // Store force_dervs in single precision?
			const CPKLAMatrixCF & single_bond_force_dervs,
		#else
			const CPKLAMatrixC & single_bond_force_dervs,
		#endif
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		const std::vector<CXF_B3::lTriplet> & angular_basis,
		int nos, int N, int lmax, const CPKLAVectorD & wigner3j_coeffs
	) {

	UNUSED(descriptor_indices);
	UNUSED(wigner3j_coeffs);
	UNUSED(la);

	PK_TIMER_START_2B( inst, XFLARE_B3_compute_b3 );

	#ifdef PK_OPT_RS
		const int n_atoms = (int)single_bond_vals.GetCols();
	#else
		const int n_atoms = (int)single_bond_vals.GetRows();
	#endif

	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	//int n_bond = n_radial * n_harmonics;

	// One entry per valid (l1, l2, l3) triple. This has to match the number of l-triplets
	// the loops below iterate, so take it from angular_basis.
	const int n_ls = (int)angular_basis.size();

	const int n_d = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * n_ls;

	// Initialize arrays.
	#ifdef PK_OPT_RS
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			CPKLAVectorD B3_row = CPKLAVectorD::Unset( inst, n_d );
			B3_vals = CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Unset( inst, n_atoms, n_d );
		#else
			B3_vals = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
		#endif
	#else
		B3_vals = CPKLAMatrixD::Zero( inst, n_atoms, n_d );
	#endif

	B3_norms = CPKLAVectorD::Zero( inst, n_atoms );
	B3_force_dots = CPKLAVectorD::Zero( inst, n_neighbors * 3 );

	#ifndef PK_XFLARE_LOWMEM
		B3_force_dervs = CPKLAMatrixD::Zero( inst, n_neighbors * 3, n_d );
	#endif

	#ifdef PK_OPT_RS
		const std::complex<double> *sbv = single_bond_vals.GetRawPointer_CM_Const();
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKCustomComplex<CPKCustomFloat_ForceDervs> *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#elif defined(PK_XFLARE_FORCE_DERVS_SP)
			const std::complex<float> *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#else
			const std::complex<double> *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#endif
		const size_t sbv_y = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];
		const int force_start = cumulative_neighbor_count[ atom ] * 3;
		//int n1, n2, n3, l1, l2, l3, m1, m2, m3, n1_l, n2_l, n3_l;
		//int n1_l, n2_l, n3_l;

		#ifdef PK_XFLARE_LOWMEM
			// Instead of holding the whole (n_atom_neighbors*3 x n_d) block, keep one column
			// and fold it into B3_force_dots as soon as its m-triplets have been summed.
			std::vector<double> b_col( n_atom_neighbors * 3, 0.0 );
		#endif

		int counter = 0;

		for (int n1 = 0; n1 < n_radial; n1++) {
			for (int n2 = n1; n2 < n_radial; n2++) {
				for (int n3 = n2; n3 < n_radial; n3++) {

					// Loop over pre-computed (l1, l2, l3) combinations
					for (const auto & l_triplet : angular_basis) {

						#ifdef PK_OPT_RS
							double a = 0;
						#endif

						#ifdef PK_XFLARE_LOWMEM
							for (int k = 0; k < n_atom_neighbors * 3; k++)
								b_col[ k ] = 0.0;
						#endif

						// Loop over pre-computed (m1, m2, m3) combinations for this l-triplet
						for (const auto & triplet : l_triplet.triplets) {

							const int n1_l = n1 * n_harmonics + triplet.h1;
							const int n2_l = n2 * n_harmonics + triplet.h2;
							const int n3_l = n3 * n_harmonics + triplet.h3;

							const double w3j = triplet.w3j;

							#ifdef PK_OPT_RS

								std::complex<double> v1 = sbv[ n1_l + atom * sbv_y ];
								std::complex<double> v2 = sbv[ n2_l + atom * sbv_y ];
								std::complex<double> v3 = sbv[ n3_l + atom * sbv_y ];

								std::complex<double> w1 = w3j * v2 * v3;
								std::complex<double> w2 = w3j * v1 * v3;
								std::complex<double> w3 = w3j * v1 * v2;

								// Since w1 = w3j * v2 * v3, then v1 * v2 * v3 * w3j = v1 * w1
								// and real(A_complex * B_complex) = (A_real * B_real - A_imaginary * B_imaginary)
								//a += std::real( v1 * v2 * v3 * w3j );
								a += ( v1.real() * w1.real() - v1.imag() * w1.imag() );

								for (int n = 0; n < n_atom_neighbors; n++) {
									for (int comp = 0; comp < 3; comp++) {
										const int ind = force_start + n * 3 + comp;

										#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
											std::complex<double> sbfd1 = (std::complex<double>)sbfd[ ind + n1_l * sbfd_y ];
											std::complex<double> sbfd2 = (std::complex<double>)sbfd[ ind + n2_l * sbfd_y ];
											std::complex<double> sbfd3 = (std::complex<double>)sbfd[ ind + n3_l * sbfd_y ];
										#else
											std::complex<double> sbfd1 = sbfd[ ind + n1_l * sbfd_y ];
											std::complex<double> sbfd2 = sbfd[ ind + n2_l * sbfd_y ];
											std::complex<double> sbfd3 = sbfd[ ind + n3_l * sbfd_y ];
										#endif

										// real(A_complex * B_complex) = (A_real * B_real - A_imaginary * B_imaginary)
										// This avoids unnecessary imaginary floating-point operations
										double b =
											(sbfd1.real() * w1.real() - sbfd1.imag() * w1.imag()) +
											(sbfd2.real() * w2.real() - sbfd2.imag() * w2.imag()) +
											(sbfd3.real() * w3.real() - sbfd3.imag() * w3.imag());

										#ifdef PK_XFLARE_LOWMEM
											b_col[ n * 3 + comp ] += b;
										#else
											B3_force_dervs( ind, counter ) += b;
										#endif
									} // force component
								} // neighbors

							#else // Not PK_OPT_RS

								B3_vals( atom, counter ) += std::real(
									single_bond_vals( atom, n1_l ) *
									single_bond_vals( atom, n2_l ) *
									single_bond_vals( atom, n3_l ) *
									w3j );

								// Store force derivatives.
								for (int n = 0; n < n_atom_neighbors; n++) {
									for (int comp = 0; comp < 3; comp++) {
										const int ind = force_start + n * 3 + comp;
										#ifdef PK_XFLARE_FORCE_DERVS_SP
											double b = std::real( w3j * (
												std::complex<double>( single_bond_force_dervs( ind, n1_l ) ) * single_bond_vals( atom, n2_l ) * single_bond_vals( atom, n3_l ) +
												std::complex<double>( single_bond_force_dervs( ind, n2_l ) ) * single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n3_l ) +
												std::complex<double>( single_bond_force_dervs( ind, n3_l ) ) * single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n2_l )
											));
										#else
											double b = std::real( w3j * (
												single_bond_force_dervs( ind, n1_l ) * single_bond_vals( atom, n2_l ) * single_bond_vals( atom, n3_l ) +
												single_bond_force_dervs( ind, n2_l ) * single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n3_l ) +
												single_bond_force_dervs( ind, n3_l ) * single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n2_l )
											));
										#endif
										#ifdef PK_XFLARE_LOWMEM
											b_col[ n * 3 + comp ] += b;
										#else
											B3_force_dervs( ind, counter ) += b;
										#endif
									} // force component
								} // neighbors

							#endif

						} // m-triplet

						#ifdef PK_OPT_RS
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								B3_row( counter ) = a;
							#else
								B3_vals( atom, counter ) = a;
							#endif
						#endif

						#ifdef PK_XFLARE_LOWMEM
							// This column of the derivative block is complete, so add its contribution to the dot products.
							#ifdef PK_XFLARE_LOWPREC_DESC_VALS
								const double b_val = B3_row( counter );
							#else
								const double b_val = B3_vals( atom, counter );
							#endif
							for (int k = 0; k < n_atom_neighbors * 3; k++)
								B3_force_dots( force_start + k ) += b_col[ k ] * b_val;
						#endif

						counter++;
					} // l-triplet
				} // n3
			} // n2
		} // n1


		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			// Pack the full-precision row into the lower-precision matrix
			for (int k=0;k<n_d;k++)
				B3_vals( atom, k ).store( B3_row( k ) );
		#endif


		// Compute descriptor norm and force dot products.

		//B3_norms(atom) = sqrt(B3_vals.row(atom).dot(B3_vals.row(atom)));
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			B3_norms( atom ) = B3_row.GetNorm();
		#else
			B3_norms( atom ) = sqrt( la.DotP( B3_vals.GetRowVector( atom ), B3_vals.GetRowVector( atom ) ) );
		#endif

		// In the low-memory path B3_force_dots was accumulated column by column above.
		#ifndef PK_XFLARE_LOWMEM
			if (n_atom_neighbors > 0) {
				//B3_force_dots.segment(force_start, n_atom_neighbors * 3) = B3_force_dervs.block(force_start, 0, n_atom_neighbors * 3, n_d ) * B3_vals.row(atom).transpose();
				B3_force_dots.AssignSegment(
					inst.m_LA.MatVecMul(
						B3_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ),
						B3_vals.GetRowVector( atom )
					),
					n_atom_neighbors * 3, 0, force_start );
			}
		#endif

	} // atom

	PK_TIMER_STOP_2B( inst, XFLARE_B3_compute_b3 );
}




/*
void compute_B3(
		CPKLAMatrixD & B3_vals, CPKLAMatrixD & B3_force_dervs,
		CPKLAVectorD & B3_norms, CPKLAVectorD & B3_force_dots,
		const CPKLAMatrixC & single_bond_vals,
		const CPKLAMatrixC & single_bond_force_dervs,
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		const std::vector<B3::lTriplet> & angular_basis,
		int nos, int N, int lmax, const CPKLAVectorD & wigner3j_coeffs
	) {

	UNUSED(descriptor_indices);
	UNUSED(angular_basis);

	#ifdef PK_XFLARE_LOWMEM
		UNUSED(B3_force_dervs);
	#endif

	PK_TIMER_START_2( XFLARE_B3_compute_b3 );

	#ifdef PK_OPT_RS
		const int n_atoms = (int)single_bond_vals.GetCols();
	#else
		const int n_atoms = (int)single_bond_vals.GetRows();
	#endif
	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	//int n_bond = n_radial * n_harmonics;

	int n_ls;
	if (lmax == 0)
		n_ls = 1;
	else if (lmax == 1)
		n_ls = 5;
	else if (lmax == 2)
		n_ls = 15;
	else if (lmax == 3)
		n_ls = 34;
	else if (lmax == 4)
		n_ls = 65;
	else
		PKABORT;

	const int n_d = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * n_ls;

	// Initialize arrays.
	#ifdef PK_OPT_RS
		B3_vals = CPKLAMatrixD::Unset( n_atoms, n_d );
	#else
		B3_vals = CPKLAMatrixD::Zero( n_atoms, n_d );
	#endif
	B3_norms = CPKLAVectorD::Zero( n_atoms );
	B3_force_dots = CPKLAVectorD::Zero( n_neighbors * 3 );

	#ifndef PK_XFLARE_LOWMEM
		B3_force_dervs = CPKLAMatrixD::Zero( n_neighbors * 3, n_d );
	#endif

	#ifdef PK_OPT_RS
		const std::complex<double> *sbv = single_bond_vals.GetRawPointer_CM_Const();
		const std::complex<double> *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		const size_t sbv_y = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];
		const int force_start = cumulative_neighbor_count[ atom ] * 3;
		//int n1, n2, n3, l1, l2, l3, m1, m2, m3, n1_l, n2_l, n3_l;
		//int n1_l, n2_l, n3_l;

		#ifdef PK_XFLARE_LOWMEM
			CPKLAMatrixD force_dervs_block = CPKLAMatrixD::Zero( n_atom_neighbors * 3, n_d );
		#endif

		int counter = 0;

		for (int n1 = 0; n1 < n_radial; n1++) {
			for (int n2 = n1; n2 < n_radial; n2++) {
				for (int n3 = n2; n3 < n_radial; n3++) {
					for (int l1 = 0; l1 < (lmax + 1); l1++) {

						const int ind_1 = (int)std::pow( lmax + 1, 4 ) * l1 * l1;

						for (int l2 = 0; l2 < (lmax + 1); l2++) {

							const int ind_2 = ind_1 + (int)std::pow( lmax + 1, 2 ) * l2 * l2 * (2 * l1 + 1);

							for (int l3 = 0; l3 < (lmax + 1); l3++) {

								if ((abs(l1 - l2) > l3) || (l3 > l1 + l2))
									continue;

								const int ind_3 = ind_2 + l3 * l3 * (2 * l2 + 1) * (2 * l1 + 1);

								#ifdef PK_OPT_RS
									double a = 0;
								#endif

								for (int m1 = 0; m1 < (2 * l1 + 1); m1++) {

									const int n1_l = n1 * n_harmonics + (l1 * l1 + m1);
									const int ind_4 = ind_3 + m1 * (2 * l3 + 1) * (2 * l2 + 1);

									for (int m2 = 0; m2 < (2 * l2 + 1); m2++) {

										const int n2_l = n2 * n_harmonics + (l2 * l2 + m2);
										const int ind_5 = ind_4 + m2 * (2 * l3 + 1);

										for (int m3 = 0; m3 < (2 * l3 + 1); m3++) {

											if (m1 + m2 + m3 - l1 - l2 - l3 != 0)
												continue;

											const int n3_l = n3 * n_harmonics + (l3 * l3 + m3);

											const int m_index = ind_5 + m3;

											const double w3j = wigner3j_coeffs( m_index );

											#ifdef PK_OPT_RS
												std::complex<double> v1 = sbv[n1_l + atom * sbv_y];
												std::complex<double> v2 = sbv[n2_l + atom * sbv_y];
												std::complex<double> v3 = sbv[n3_l + atom * sbv_y];

												a += std::real( v1 * v2 * v3 * w3j );

												for (int n = 0; n < n_atom_neighbors; n++) {
													for (int comp = 0; comp < 3; comp++) {
														const int ind = force_start + n * 3 + comp;
														double b = std::real( w3j * (
															sbfd[ind + n1_l * sbfd_y] * v2 * v3 +
															sbfd[ind + n2_l * sbfd_y] * v1 * v3 +
															sbfd[ind + n3_l * sbfd_y] * v1 * v2
														));

														#ifdef PK_XFLARE_LOWMEM
															force_dervs_block( n * 3 + comp, counter ) += b;
														#else
															B3_force_dervs( ind, counter ) += b;
														#endif
													} // comp
												} // neighbors
											#else // Not PK_OPT_RS
												B3_vals( atom, counter ) += std::real( single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n2_l ) * single_bond_vals( atom, n3_l ) * w3j );

												// Store force derivatives.
												for (int n = 0; n < n_atom_neighbors; n++) {
													for (int comp = 0; comp < 3; comp++) {
														const int ind = force_start + n * 3 + comp;
														double b = std::real( w3j * (
															single_bond_force_dervs( ind, n1_l ) * single_bond_vals( atom, n2_l ) * single_bond_vals( atom, n3_l ) +
															single_bond_force_dervs( ind, n2_l ) * single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n3_l ) +
															single_bond_force_dervs( ind, n3_l ) * single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n2_l )
														));
														#ifdef PK_XFLARE_LOWMEM
															force_dervs_block( n * 3 + comp, counter ) += b;
														#else
															B3_force_dervs( ind, counter ) += b;
														#endif
													} // comp
												} // neighbors
											#endif
										} // m3
									} // m2
								} // m1

								#ifdef PK_OPT_RS
									B3_vals( atom, counter ) = a;
								#endif
								counter++;
							} // l3
						} // l2
					} // l1
				} // n3
			} // n2
		} // n1

		// Compute descriptor norm and force dot products.

		//B3_norms(atom) = sqrt(B3_vals.row(atom).dot(B3_vals.row(atom)));
		B3_norms( atom ) = sqrt( PK_DotP( B3_vals.GetRowVector( atom ), B3_vals.GetRowVector( atom ) ) );

		if (n_atom_neighbors > 0) {
		#ifdef PK_XFLARE_LOWMEM
			B3_force_dots.AssignSegment( PK_MatVecMul( force_dervs_block, B3_vals.GetRowVector( atom ) ),
				n_atom_neighbors * 3, 0, force_start );
		#else
			//B3_force_dots.segment(force_start, n_atom_neighbors * 3) = B3_force_dervs.block(force_start, 0, n_atom_neighbors * 3, n_d ) * B3_vals.row(atom).transpose();
			B3_force_dots.AssignSegment( PK_MatVecMul( B3_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ), B3_vals.GetRowVector( atom ) ),
				n_atom_neighbors * 3, 0, force_start );
		#endif
		}

	} // atom

	PK_TIMER_STOP_2( XFLARE_B3_compute_b3 );
}
*/




void complex_single_bond_multiple_cutoffs(
		CPKInstance & inst,
		CPKLAMatrixC & single_bond_vals,
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			CPKLAMatrixComplexCustom<CPKCustomFloat_ForceDervs> & force_dervs,
		#elif defined(PK_XFLARE_FORCE_DERVS_SP) // Store force_dervs in single precision?
			CPKLAMatrixCF & force_dervs,
		#else
			CPKLAMatrixC & force_dervs,
		#endif
		CPKLAMatrixD & neighbor_coordinates,
		std::vector<int> & neighbor_count,
		std::vector<int> & cumulative_neighbor_count,
		std::vector<int> & neighbor_indices,
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
		std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
		int nos, int N, int lmax, const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps, const CXF_Structure & structure,
		const CPKLAMatrixD & cutoffs
	) {

	PK_TIMER_START_2B( inst, XFLARE_B3_single_bond_mul_cut );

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
		single_bond_vals = CPKLAMatrixC::Zero( inst, single_bond_size, n_atoms );
	#else
		single_bond_vals = CPKLAMatrixC::Zero( inst, n_atoms, single_bond_size );
	#endif

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		CPKLAMatrixC force_dervs_rows = CPKLAMatrixC::Unset( inst, 3, single_bond_size );
		force_dervs = CPKLAMatrixComplexCustom<CPKCustomFloat_ForceDervs>::Unset( inst, bond_neighbors * 3, single_bond_size );
	#elif defined(PK_XFLARE_FORCE_DERVS_SP)
		force_dervs = CPKLAMatrixCF::Zero( inst, bond_neighbors * 3, single_bond_size );
	#else
		force_dervs = CPKLAMatrixC::Zero( inst, bond_neighbors * 3, single_bond_size );
	#endif

	neighbor_coordinates = CPKLAMatrixD::Zero( inst, bond_neighbors, 3 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {

		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		int neighbor_index = cumulative_neighbor_count[ i ];
		const int central_species = structure.m_species[ i ];

		// Initialize radial hyperparameters.
		std::vector<double> new_radial_hyps = radial_hyps;

		// Initialize radial and spherical harmonic vectors.
		std::vector<double> g  = std::vector<double>( N, 0 );
		std::vector<double> gx = std::vector<double>( N, 0 );
		std::vector<double> gy = std::vector<double>( N, 0 );
		std::vector<double> gz = std::vector<double>( N, 0 );

		CPKLAVectorC h( inst ), hx( inst ), hy( inst ), hz( inst );

		//double x, y, z, r, g_val, gx_val, gy_val, gz_val;
		//std::complex<double> bond, bond_x, bond_y, bond_z, h_val;
		//int /*s, neigh_index,*/ descriptor_counter /*, unique_ind*/;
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

			get_complex_Y( inst, h, hx, hy, hz, x, y, z, lmax );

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
					const std::complex<double> h_val = h( angular_counter );
					const std::complex<double> bond = g_val * h_val;

					// Calculate derivatives with the product rule.
					const std::complex<double> bond_x = gx_val * h_val + g_val * hx( angular_counter );
					const std::complex<double> bond_y = gy_val * h_val + g_val * hy( angular_counter );
					const std::complex<double> bond_z = gz_val * h_val + g_val * hz( angular_counter );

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
					#elif defined(PK_XFLARE_FORCE_DERVS_SP)
						force_dervs( neighbor_index * 3,     descriptor_counter ) += std::complex<float>( bond_x );
						force_dervs( neighbor_index * 3 + 1, descriptor_counter ) += std::complex<float>( bond_y );
						force_dervs( neighbor_index * 3 + 2, descriptor_counter ) += std::complex<float>( bond_z );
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

	PK_TIMER_STOP_2B( inst, XFLARE_B3_single_bond_mul_cut );
}




/**
 * @brief Precomputes valid angular momentum triplets and Wigner coefficients.
 *
 * Since the six inner nested loops only depend on lmax, we only need to compute
 * these indices and store their corresponding Wigner coefficients once and
 * iterate over them in compute_force_dot (and also in compute_B3).
 *
 * @param lmax The maximum spherical harmonic degree for the B3 descriptor.
 */
void CXF_B3::precompute_angular_indices( int lmax ) {

	m_angular_basis.clear();

	const int lp1_2 = (lmax + 1) * (lmax + 1);
	const int lp1_4 = lp1_2 * lp1_2;

	// With Condon-Shortley Y_lm the (-m) triplet is (-1)^(l1+l2+l3) times the conjugate of the (m) one:
	// the real parts cancel for odd l1+l2+l3 (dropped) and are equal for even (one kept, w3j doubled)
	for (int l1 = 0; l1 < (lmax + 1); l1++) {
		const int ind_1 = lp1_4 * l1 * l1;
		for (int l2 = 0; l2 < (lmax + 1); l2++) {
			const int ind_2 = ind_1 + lp1_2 * l2 * l2 * (2 * l1 + 1);
			for (int l3 = 0; l3 < (lmax + 1); l3++) {
				if ((abs( l1 - l2 ) > l3) || (l3 > l1 + l2))
					continue;
				const int ind_3 = ind_2 + l3 * l3 * (2 * l2 + 1) * (2 * l1 + 1);

				// Odd l1+l2+l3: the component is zero, so it is not part of the descriptor
				if ((l1 + l2 + l3) % 2 != 0)
					continue;

				// Create a bucket for this specific l-combination
				lTriplet current_l_triplet;

				for (int m1 = 0; m1 < (2 * l1 + 1); m1++) {
					const int ind_4 = ind_3 + m1 * (2 * l3 + 1) * (2 * l2 + 1);
					for (int m2 = 0; m2 < (2 * l2 + 1); m2++) {
						const int ind_5 = ind_4 + m2 * (2 * l3 + 1);
						for (int m3 = 0; m3 < (2 * l3 + 1); m3++) {
							if (m1 + m2 + m3 - l1 - l2 - l3 != 0)
								continue;

							// Keep one triplet of each (m, -m) pair, with weight 2:
							// the one with m1 > 0, or m1 = 0 and m2 > 0 (the loop indices are m + l).
							// The triplet with all m = 0 is its own mirror and is kept once.
							double weight;
							if ((m1 > l1) || ((m1 == l1) && (m2 > l2)))
								weight = 2.0;
							else if ((m1 == l1) && (m2 == l2))
								weight = 1.0;
							else
								continue;

							mTriplet triplet;

							triplet.h1 = l1 * l1 + m1;
							triplet.h2 = l2 * l2 + m2;
							triplet.h3 = l3 * l3 + m3;

							triplet.w3j = weight * m_wigner3j_coeffs( ind_5 + m3 );

							// Add to the current l bucket
							current_l_triplet.triplets.push_back( triplet );

						} // m3
					} // m2
				} // m1

				// Store the current l bucket
				m_angular_basis.push_back( current_l_triplet );

			} // l3
		} // l2
	} // l1

}




#ifdef PK_XFLARE_LOWMEM



CPKLAMatrixD CXF_B3::compute_force_dot(
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
		#else
			const CPKLAMatrixD & env_descriptors,
		#endif
		const CXF_DescriptorValues & desc, const int species
	) {

	#ifdef LOWMEM_MATRIX

		PK_TIMER_START_2( XFLARE_B3_compute_force_dot );

		const int nos  = desc.m_descriptor_settings[ 0 ];
		const int N    = desc.m_descriptor_settings[ 1 ];
		const int lmax = desc.m_descriptor_settings[ 2 ];
		const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
		const int n_radial = nos * N;
		const int n_harmonics = (lmax + 1) * (lmax + 1);

		const int n_ls = (int)m_angular_basis.size();

		const int n_d = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * n_ls;

		#ifdef PK_OPT_RS
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_d, n_neighbors*3 );
			const std::complex<double> *sbv = desc.m_complex_single_bond_vals.GetRawPointer_CM_Const();
			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				const CPKCustomComplex<CPKCustomFloat_ForceDervs> *sbfd = desc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
			#elif defined(PK_XFLARE_FORCE_DERVS_SP)
				const std::complex<float> *sbfd = desc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
			#else
				const std::complex<double> *sbfd = desc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
			#endif
			const size_t sbv_y = (size_t)desc.m_complex_single_bond_vals.GetRows();
			const size_t sbfd_y = (size_t)desc.m_complex_single_bond_force_dervs.GetRows();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();
		#else
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( m_IN, n_d, n_neighbors*3 );
		#endif

		//if (static_cast<size_t>( n_d ) * n_neighbors * 3 > static_cast<size_t>( m_IN.m_iLowMemMaxLocal ))
		//	m_IN.m_iLowMemMaxLocal = static_cast<int>(static_cast<size_t>( n_d ) * n_neighbors * 3 );

PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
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
				m_IN.pkiprintf_err( "\nCXF_B3::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetCols() );
				PKABORT;
			}

			#ifdef PK_OPT_RS
				// Zero out this column before accumulating
				for (int n = 0; n < n_atom_neighbors; n++) {
					for (int comp = 0; comp < 3; comp++) {
						const int tcol = col_counter + n * 3 + comp;  // column of descriptor_force_dervs
						const size_t col_offset = static_cast<size_t>( tcol ) * static_cast<size_t>( dfd_y );
						for (size_t i = 0; i < static_cast<size_t>( n_d ); i++)
							dfd[ i + col_offset ] = 0;
					}
				}
			#endif

			int counter = 0;

			for (int n1 = 0; n1 < n_radial; n1++) {
				for (int n2 = n1; n2 < n_radial; n2++) {
					for (int n3 = n2; n3 < n_radial; n3++) {

						// Loop over pre-computed (l1, l2, l3) combinations
						for (const auto & l_triplet : m_angular_basis) {

							// Loop over pre-computed (m1, m2, m3) combinations for this l-triplet
							for (const auto & triplet : l_triplet.triplets) {

								const int n1_l = n1 * n_harmonics + triplet.h1;
								const int n2_l = n2 * n_harmonics + triplet.h2;
								const int n3_l = n3 * n_harmonics + triplet.h3;

								const double w3j = triplet.w3j;

								#ifdef PK_OPT_RS

									std::complex<double> v1 = sbv[ n1_l + atom * sbv_y ];
									std::complex<double> v2 = sbv[ n2_l + atom * sbv_y ];
									std::complex<double> v3 = sbv[ n3_l + atom * sbv_y ];

									std::complex<double> w1 = w3j * v2 * v3;
									std::complex<double> w2 = w3j * v1 * v3;
									std::complex<double> w3 = w3j * v1 * v2;

									for (int n = 0; n < n_atom_neighbors; n++) {
										for (int comp = 0; comp < 3; comp++) {

											const int ind = force_start + n * 3 + comp;  // row of force_dervs

											#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
												std::complex<double> sbfd1 = (std::complex<double>)sbfd[ ind + n1_l * sbfd_y ];
												std::complex<double> sbfd2 = (std::complex<double>)sbfd[ ind + n2_l * sbfd_y ];
												std::complex<double> sbfd3 = (std::complex<double>)sbfd[ ind + n3_l * sbfd_y ];
											#else
												std::complex<double> sbfd1 = sbfd[ ind + n1_l * sbfd_y ];
												std::complex<double> sbfd2 = sbfd[ ind + n2_l * sbfd_y ];
												std::complex<double> sbfd3 = sbfd[ ind + n3_l * sbfd_y ];
											#endif

											// real(A_complex * B_complex) = (A_real * B_real - A_imaginary * B_imaginary)
											const double b =
												(sbfd1.real() * w1.real() - sbfd1.imag() * w1.imag()) +
												(sbfd2.real() * w2.real() - sbfd2.imag() * w2.imag()) +
												(sbfd3.real() * w3.real() - sbfd3.imag() * w3.imag());

											const int tcol = col_counter + n * 3 + comp;  // column of descriptor_force_dervs
											// Use 64-bit for the pointer arithmetic to prevent Integer Overflow!
											dfd[ static_cast<size_t>( counter ) + static_cast<size_t>( tcol ) * static_cast<size_t>( dfd_y ) ] += b;
										} // force component
									} // neighbor

								#else // Not PK_OPT_RS

									for (int n = 0; n < n_atom_neighbors; n++) {
										for (int comp = 0; comp < 3; comp++) {

											const int ind = force_start + n * 3 + comp;  // row of force_dervs
											const int tcol = col_counter + n * 3 + comp;  // column of descriptor_force_dervs

											#ifdef PK_XFLARE_FORCE_DERVS_SP
												descriptor_force_dervs( counter, tcol ) += std::real( w3j * (
													std::complex<double>( desc.m_complex_single_bond_force_dervs( ind, n1_l ) ) * desc.m_complex_single_bond_vals( atom, n2_l ) * desc.m_complex_single_bond_vals( atom, n3_l ) +
													std::complex<double>( desc.m_complex_single_bond_force_dervs( ind, n2_l ) ) * desc.m_complex_single_bond_vals( atom, n1_l ) * desc.m_complex_single_bond_vals( atom, n3_l ) +
													std::complex<double>( desc.m_complex_single_bond_force_dervs( ind, n3_l ) ) * desc.m_complex_single_bond_vals( atom, n1_l ) * desc.m_complex_single_bond_vals( atom, n2_l )
												));
											#else
												descriptor_force_dervs( counter, tcol ) += std::real( w3j * (
													desc.m_complex_single_bond_force_dervs( ind, n1_l ) * desc.m_complex_single_bond_vals( atom, n2_l ) * desc.m_complex_single_bond_vals( atom, n3_l ) +
													desc.m_complex_single_bond_force_dervs( ind, n2_l ) * desc.m_complex_single_bond_vals( atom, n1_l ) * desc.m_complex_single_bond_vals( atom, n3_l ) +
													desc.m_complex_single_bond_force_dervs( ind, n3_l ) * desc.m_complex_single_bond_vals( atom, n1_l ) * desc.m_complex_single_bond_vals( atom, n2_l )
												));
											#endif
										} // force component
									} // neighbor

								#endif

							} // m-triplet
							counter++;
						} // l-triplet
					} // n3
				} // n2
			} // n1

		} // cluster


		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD force_dot = LA_MatMatMul_Custom( env_descriptors, descriptor_force_dervs );
		#else
			const CPKLAMatrixD force_dot = LA_MatMatMul( env_descriptors, descriptor_force_dervs );
		#endif


		PK_TIMER_STOP_2( XFLARE_B3_compute_force_dot );

		return force_dot;

	#else // not LOWMEM_MATRIX *********************************************************************************************************

		UNUSED( env_descriptors ); UNUSED( desc ); UNUSED( species );

		m_IN.pkiprintf_err( "\nCXF_B3::compute_force_dot(): Error: The non-LOWMEM_MATRIX path is not implemented.\n\n" );
		PKABORT;

	#endif
}




/*
CPKLAMatrixD B3::compute_force_dot(
		const CPKLAMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B3_compute_force_dot );

	const int nos  = desc.descriptor_settings[ 0 ];
	const int N    = desc.descriptor_settings[ 1 ];
	const int lmax = desc.descriptor_settings[ 2 ];
	const int n_neighbors = desc.n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);

	int n_ls;
	if (lmax == 0)
		n_ls = 1;
	else if (lmax == 1)
		n_ls = 5;
	else if (lmax == 2)
		n_ls = 15;
	else if (lmax == 3)
		n_ls = 34;
	else if (lmax == 4)
		n_ls = 65;
	else
		PKABORT;

	const int n_d = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * n_ls;

	#ifdef LOWMEM_MATRIX

		#ifdef PK_OPT_RS
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( n_d, n_neighbors*3 );
			const std::complex<double> *sbv = desc.complex_single_bond_vals.GetRawPointer_CM_Const();
			const std::complex<double> *sbfd = desc.complex_single_bond_force_dervs.GetRawPointer_CM_Const();
			const size_t sbv_y = (size_t)desc.complex_single_bond_vals.GetRows();
			const size_t sbfd_y = (size_t)desc.complex_single_bond_force_dervs.GetRows();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();
		#else
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( n_d, n_neighbors*3 );
		#endif

		//if (static_cast<size_t>( n_d ) * n_neighbors * 3 > static_cast<size_t>( m_IN.m_iLowMemMaxLocal ))
		//	m_IN.m_iLowMemMaxLocal = static_cast<int>( static_cast<size_t>( n_d ) * n_neighbors * 3 );

PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
		for (int cluster = 0; cluster < (int)desc.atom_indices[ species ].size(); cluster++) {

			const int atom = desc.atom_indices[ species ][ cluster ];
			const int col_counter = desc.cumulative_neighbor_counts[ species ][ cluster ] * 3;
			const int n_atom_neighbors = desc.neighbor_counts[ species ][ cluster ];

			int force_start = 0;
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.atom_indices[ ts ].size();ti++)
					if (desc.atom_indices[ ts ][ ti ] < atom)
						force_start += desc.neighbor_counts[ ts ][ ti ] * 3;

			if (col_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetCols()) {
				m_IN.pkiprintf_err( "\nB3::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetCols() );
				PKABORT;
			}

			for (int n = 0; n < n_atom_neighbors; n++) {
				for (int comp = 0; comp < 3; comp++) {

					const int ind = force_start + n * 3 + comp;  // row of force_dervs
					const int tcol = col_counter + n * 3 + comp;  // column of descriptor_force_dervs

					#ifdef PK_OPT_RS
						// Zero out this column before accumulating
						for (size_t i = 0; i < static_cast<size_t>(n_d); ++i)
							dfd[i + static_cast<size_t>(tcol) * static_cast<size_t>(dfd_y)] = 0;
					#endif

					int counter = 0;

					for (int n1 = 0; n1 < n_radial; n1++) {
						for (int n2 = n1; n2 < n_radial; n2++) {
							for (int n3 = n2; n3 < n_radial; n3++) {
								for (int l1 = 0; l1 < (lmax + 1); l1++) {
									const int ind_1 = (int)std::pow( lmax + 1, 4 ) * l1 * l1;
									for (int l2 = 0; l2 < (lmax + 1); l2++) {
										const int ind_2 = ind_1 + (int)std::pow( lmax + 1, 2 ) * l2 * l2 * (2 * l1 + 1);
										for (int l3 = 0; l3 < (lmax + 1); l3++) {
											if ((abs(l1 - l2) > l3) || (l3 > l1 + l2))
												continue;
											const int ind_3 = ind_2 + l3 * l3 * (2 * l2 + 1) * (2 * l1 + 1);

											#ifdef PK_OPT_RS
												double b = 0;
											#endif

											for (int m1 = 0; m1 < (2 * l1 + 1); m1++) {
												const int n1_l = n1 * n_harmonics + (l1 * l1 + m1);
												const int ind_4 = ind_3 + m1 * (2 * l3 + 1) * (2 * l2 + 1);

												#ifdef PK_OPT_RS
													std::complex<double> v1 = sbv[n1_l + atom * sbv_y];
												#endif

												for (int m2 = 0; m2 < (2 * l2 + 1); m2++) {
													const int n2_l = n2 * n_harmonics + (l2 * l2 + m2);
													const int ind_5 = ind_4 + m2 * (2 * l3 + 1);

													#ifdef PK_OPT_RS
														std::complex<double> v2 = sbv[n2_l + atom * sbv_y];
													#endif

													for (int m3 = 0; m3 < (2 * l3 + 1); m3++) {
														if (m1 + m2 + m3 - l1 - l2 - l3 != 0)
															continue;

														const int n3_l = n3 * n_harmonics + (l3 * l3 + m3);
														const int m_index = ind_5 + m3;

														double w3j = wigner3j_coeffs( m_index );

														#ifdef PK_OPT_RS
															std::complex<double> v3 = sbv[n3_l + atom * sbv_y];

															b += std::real( w3j * (
																sbfd[ind + n1_l * sbfd_y] * v2 * v3 +
																sbfd[ind + n2_l * sbfd_y] * v1 * v3 +
																sbfd[ind + n3_l * sbfd_y] * v1 * v2
															));
														#else
															descriptor_force_dervs( counter, tcol ) += std::real( w3j * (
																desc.complex_single_bond_force_dervs( ind, n1_l ) * desc.complex_single_bond_vals( atom, n2_l ) * desc.complex_single_bond_vals( atom, n3_l ) +
																desc.complex_single_bond_force_dervs( ind, n2_l ) * desc.complex_single_bond_vals( atom, n1_l ) * desc.complex_single_bond_vals( atom, n3_l ) +
																desc.complex_single_bond_force_dervs( ind, n3_l ) * desc.complex_single_bond_vals( atom, n1_l ) * desc.complex_single_bond_vals( atom, n2_l )
															));
														#endif
													} // m3
												} // m2
											} // m1

											#ifdef PK_OPT_RS
												// Use 64-bit for the pointer arithmetic to prevent Integer Overflow!
												//dfd[counter + tcol * dfd_y] += b;
												dfd[ static_cast<size_t>(counter) + static_cast<size_t>(tcol) * static_cast<size_t>(dfd_y) ] += b;
											#endif

											counter++;
										} // l3
									} // l2
								} // l1
							} // n3
						} // n2
					} // n1
				} // force component
			} // neighbor
		} // cluster

		const CPKLAMatrixD force_dot = PK_MatMatMul( env_descriptors, descriptor_force_dervs );

		PK_TIMER_STOP_2( XFLARE_B3_compute_force_dot );

		return force_dot;

	#endif
}
*/




/**
 * @brief Reconstructs the local force derivative matrix for a specific atomic species.
 *
 * Generates a temporary matrix containing the spatial derivatives of the B3 descriptors
 * with respect to the coordinates of all neighboring atoms.
 *
 * @param desc    The DescriptorValues object.
 * @param species The central atom species currently being evaluated.
 *
 * @return CPKLAMatrixD The force derivative matrix for the specified species as
 * (Forces [n_neighbors * 3] x Descriptors [n_d]).
 */
CPKLAMatrixD CXF_B3::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	#ifdef LOWMEM_MATRIX

		PK_TIMER_START_2( XFLARE_B3_compute_force_dervs );

		const int nos  = desc.m_descriptor_settings[ 0 ];
		const int N    = desc.m_descriptor_settings[ 1 ];
		const int lmax = desc.m_descriptor_settings[ 2 ];
		const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
		const int n_radial = nos * N;
		const int n_harmonics = (lmax + 1) * (lmax + 1);

		const int n_ls = (int)m_angular_basis.size();

		const int n_d = (n_radial * (n_radial + 1) * (n_radial + 2) / 6) * n_ls;

		#ifdef PK_OPT_RS
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_neighbors*3, n_d );
			const std::complex<double> *sbv = desc.m_complex_single_bond_vals.GetRawPointer_CM_Const();
			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				const CPKCustomComplex<CPKCustomFloat_ForceDervs> *sbfd = desc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
			#elif defined(PK_XFLARE_FORCE_DERVS_SP)
				const std::complex<float> *sbfd = desc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
			#else
				const std::complex<double> *sbfd = desc.m_complex_single_bond_force_dervs.GetRawPointer_CM_Const();
			#endif
			const size_t sbv_y = (size_t)desc.m_complex_single_bond_vals.GetRows();
			const size_t sbfd_y = (size_t)desc.m_complex_single_bond_force_dervs.GetRows();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();
		#else
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( m_IN, n_neighbors*3, n_d );
		#endif

		//if (static_cast<size_t>( n_d ) * n_neighbors * 3 > static_cast<size_t>( m_IN.m_iLowMemMaxLocal ))
		//	m_IN.m_iLowMemMaxLocal = static_cast<int>( static_cast<size_t>( n_d ) * n_neighbors * 3 );

PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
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
				m_IN.pkiprintf_err( "\nCXF_B3::compute_force_dervs(): Error: Row index out of range (%d/%d).\n\n",
					row_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetRows() );
				PKABORT;
			}

			#ifdef PK_OPT_RS
				// Zero out this row before accumulating
				for (int n = 0; n < n_atom_neighbors; n++) {
					for (int comp = 0; comp < 3; comp++) {
						const int trow = row_counter + n * 3 + comp;  // row of descriptor_force_dervs
						for (size_t i = 0; i < static_cast<size_t>( n_d ); i++)
							dfd[ static_cast<size_t>( trow ) + i * static_cast<size_t>( dfd_y ) ] = 0;
					}
				}
			#endif

			int counter = 0;

			for (int n1 = 0; n1 < n_radial; n1++) {
				for (int n2 = n1; n2 < n_radial; n2++) {
					for (int n3 = n2; n3 < n_radial; n3++) {

						// Loop over pre-computed (l1, l2, l3) combinations
						for (const auto & l_triplet : m_angular_basis) {

							// Loop over pre-computed (m1, m2, m3) combinations for this l-triplet
							for (const auto & triplet : l_triplet.triplets) {

								const int n1_l = n1 * n_harmonics + triplet.h1;
								const int n2_l = n2 * n_harmonics + triplet.h2;
								const int n3_l = n3 * n_harmonics + triplet.h3;

								const double w3j = triplet.w3j;

								#ifdef PK_OPT_RS

									std::complex<double> v1 = sbv[ n1_l + atom * sbv_y ];
									std::complex<double> v2 = sbv[ n2_l + atom * sbv_y ];
									std::complex<double> v3 = sbv[ n3_l + atom * sbv_y ];

									std::complex<double> w1 = w3j * v2 * v3;
									std::complex<double> w2 = w3j * v1 * v3;
									std::complex<double> w3 = w3j * v1 * v2;

									for (int n = 0; n < n_atom_neighbors; n++) {
										for (int comp = 0; comp < 3; comp++) {

											const int ind = force_start + n * 3 + comp;  // row of force_dervs

											#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
												std::complex<double> sbfd1 = (std::complex<double>)sbfd[ ind + n1_l * sbfd_y ];
												std::complex<double> sbfd2 = (std::complex<double>)sbfd[ ind + n2_l * sbfd_y ];
												std::complex<double> sbfd3 = (std::complex<double>)sbfd[ ind + n3_l * sbfd_y ];
											#else
												std::complex<double> sbfd1 = sbfd[ ind + n1_l * sbfd_y ];
												std::complex<double> sbfd2 = sbfd[ ind + n2_l * sbfd_y ];
												std::complex<double> sbfd3 = sbfd[ ind + n3_l * sbfd_y ];
											#endif

											// real(A_complex * B_complex) = (A_real * B_real - A_imaginary * B_imaginary)
											const double b =
												(sbfd1.real() * w1.real() - sbfd1.imag() * w1.imag()) +
												(sbfd2.real() * w2.real() - sbfd2.imag() * w2.imag()) +
												(sbfd3.real() * w3.real() - sbfd3.imag() * w3.imag());

											const int trow = row_counter + n * 3 + comp;  // row of descriptor_force_dervs
											// Use 64-bit for the pointer arithmetic to prevent Integer Overflow!
											dfd[ static_cast<size_t>( trow ) + static_cast<size_t>( counter ) * static_cast<size_t>( dfd_y ) ] += b;
										} // force component
									} // neighbor

								#else // Not PK_OPT_RS

									for (int n = 0; n < n_atom_neighbors; n++) {
										for (int comp = 0; comp < 3; comp++) {

											const int ind  = force_start + n * 3 + comp;  // row of force_dervs
											const int trow = row_counter + n * 3 + comp;  // row of descriptor_force_dervs

											#ifdef PK_XFLARE_FORCE_DERVS_SP
												descriptor_force_dervs( trow, counter ) += std::real( w3j * (
													std::complex<double>( desc.m_complex_single_bond_force_dervs( ind, n1_l ) ) * desc.m_complex_single_bond_vals( atom, n2_l ) * desc.m_complex_single_bond_vals( atom, n3_l ) +
													std::complex<double>( desc.m_complex_single_bond_force_dervs( ind, n2_l ) ) * desc.m_complex_single_bond_vals( atom, n1_l ) * desc.m_complex_single_bond_vals( atom, n3_l ) +
													std::complex<double>( desc.m_complex_single_bond_force_dervs( ind, n3_l ) ) * desc.m_complex_single_bond_vals( atom, n1_l ) * desc.m_complex_single_bond_vals( atom, n2_l )
												));
											#else
												descriptor_force_dervs( trow, counter ) += std::real( w3j * (
													desc.m_complex_single_bond_force_dervs( ind, n1_l ) * desc.m_complex_single_bond_vals( atom, n2_l ) * desc.m_complex_single_bond_vals( atom, n3_l ) +
													desc.m_complex_single_bond_force_dervs( ind, n2_l ) * desc.m_complex_single_bond_vals( atom, n1_l ) * desc.m_complex_single_bond_vals( atom, n3_l ) +
													desc.m_complex_single_bond_force_dervs( ind, n3_l ) * desc.m_complex_single_bond_vals( atom, n1_l ) * desc.m_complex_single_bond_vals( atom, n2_l )
												));
											#endif
										} // force component
									} // neighbor

								#endif

							} // m-triplet
							counter++;
						} // l-triplet
					} // n3
				} // n2
			} // n1

		} // cluster

		PK_TIMER_STOP_2( XFLARE_B3_compute_force_dervs );

		return descriptor_force_dervs;

	#else // not LOWMEM_MATRIX

		UNUSED( desc ); UNUSED( species );

		m_IN.pkiprintf_err( "\nCXF_B3::compute_force_dervs(): Error: The non-LOWMEM_MATRIX path is not implemented.\n\n" );
		PKABORT;

	#endif
}


#endif






// END  #ifdef PK_BUILD_xxx
#endif


