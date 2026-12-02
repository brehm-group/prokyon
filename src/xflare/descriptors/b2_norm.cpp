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


#include "b2_norm.h"

#include "../cutoffs.h"
#include "descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "../y_grad.h"

#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>




CXF_B2_Norm::CXF_B2_Norm( CPKInstance & inst ) : CXF_B2( inst ) {

	m_descriptor_name = "B2_Norm";
}




CXF_B2_Norm::CXF_B2_Norm( CPKInstance & inst, const std::string & radial_basis,
	const std::string & cutoff_function,
	const std::vector<double> & radial_hyps,
	const std::vector<double> & cutoff_hyps,
	const std::vector<int> & descriptor_settings )
		: CXF_B2( inst, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings ) {

	m_descriptor_name = "B2_Norm";
}




CXF_B2_Norm::CXF_B2_Norm( CPKInstance & inst, const std::string & radial_basis,
	const std::string & cutoff_function,
	const std::vector<double> & radial_hyps,
	const std::vector<double> & cutoff_hyps,
	const std::vector<int> & descriptor_settings,
	const CPKLAMatrixD & cutoffs )
		: CXF_B2( inst, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings, cutoffs ) {

	m_descriptor_name = "B2_Norm";
}




CXF_DescriptorValues CXF_B2_Norm::compute_struc( CXF_Structure & structure ) {

	PK_TIMER_START_2( XFLARE_B2_Norm_compute_struc );

	// Initialize descriptor values.
	CXF_DescriptorValues desc = CXF_DescriptorValues( m_IN, this );

	#ifdef PK_XFLARE_LOWMEM
		desc.m_descriptor_settings = m_descriptor_settings;
	#endif

	// Compute single bond values.
	CPKLAMatrixD neighbor_coords( m_IN );
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos = m_descriptor_settings[ 0 ];
	const int N = m_descriptor_settings[ 1 ];
	const int lmax = m_descriptor_settings[ 2 ];

	#ifdef PK_XFLARE_LOWMEM

		single_bond_multiple_cutoffs(
			m_IN,
			desc.m_single_bond_vals, desc.m_single_bond_force_dervs, neighbor_coords, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
			m_cutoff_pointer, nos, N, lmax, m_radial_hyps, m_cutoff_hyps, structure,
			m_cutoffs
		);

	#else

		CPKLAMatrixD single_bond_vals( m_IN );
		
		#ifdef PK_XFLARE_FORCE_DERVS_SP
			CPKLAMatrixF force_dervs( m_IN );
		#else
			CPKLAMatrixD force_dervs( m_IN );
		#endif

		single_bond_multiple_cutoffs(
			m_IN,
			single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
			m_cutoff_pointer, nos, N, lmax, m_radial_hyps, m_cutoff_hyps, structure,
			m_cutoffs
		);

	#endif

	// Compute descriptor values.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> B2_vals( m_IN );
	#else
		CPKLAMatrixD B2_vals( m_IN );
	#endif
	CPKLAVectorD B2_norms( m_IN ), B2_force_dots( m_IN ), B2_unnorm_norms( m_IN );

	#ifdef PK_XFLARE_LOWMEM

		compute_b2_norm(
			m_IN,
			B2_vals, B2_norms, B2_force_dots, B2_unnorm_norms,
			desc.m_single_bond_vals, desc.m_single_bond_force_dervs, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, nos, N, lmax
		);

	#else

		CPKLAMatrixD B2_force_dervs( m_IN );

		compute_b2_norm(
			m_IN,
			B2_vals, B2_force_dervs, B2_norms, B2_force_dots, B2_unnorm_norms,
			single_bond_vals, force_dervs, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, nos, N, lmax
		);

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
	const int n_d = B2_vals.GetCols();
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

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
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
		desc.m_unnormalized_norms.push_back( CPKLAVectorD::Zero( m_IN, n_s ) );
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

/*		desc.descriptors[ s ].row( s_count ) = B2_vals.row( i );
		desc.descriptor_force_dervs[s].block(n_count * 3, 0, n_neigh * 3, n_d) =
			B2_force_dervs.block(cum_neigh * 3, 0, n_neigh * 3, n_d);
		
		desc.neighbor_coordinates[s].block(n_count, 0, n_neigh, 3) =
			neighbor_coords.block(cum_neigh, 0, n_neigh, 3);
		desc.descriptor_norms[s](s_count) = B2_norms(i);
		desc.descriptor_force_dots[s].segment(n_count * 3, n_neigh * 3) =
			B2_force_dots.segment(cum_neigh * 3, n_neigh * 3);

		desc.neighbor_counts[s][ s_count ] = n_neigh;
		desc.cumulative_neighbor_counts[s][ s_count ] = n_count;
		desc.atom_indices[s][ s_count ] = i;

		desc.neighbor_indices[s].segment(n_count, n_neigh) = descriptor_indices.segment(cum_neigh, n_neigh);*/

		// Verified against the original above and against B2::compute_struc.
		desc.m_descriptors[ s ].AssignRow( B2_vals, i, s_count );

		#ifndef PK_XFLARE_LOWMEM
			desc.m_descriptor_force_dervs[ s ].AssignBlock( B2_force_dervs, n_neigh * 3, n_d, cum_neigh * 3,
				0, n_count * 3, 0 );
		#endif

		desc.m_neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );
		desc.m_descriptor_norms[ s ]( s_count ) = B2_norms( i );
		desc.m_unnormalized_norms[ s ]( s_count ) = B2_unnorm_norms( i );
		desc.m_descriptor_force_dots[ s ].AssignSegment( B2_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.m_neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.m_cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.m_atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.m_neighbor_indices[ s ][ n_count+z ] = descriptor_indices[ cum_neigh+z ];
	}

	PK_TIMER_STOP_2( XFLARE_B2_Norm_compute_struc );

	return desc;
}




void compute_b2_norm(
	CPKInstance & inst,
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> & B2_vals,
	#else
		CPKLAMatrixD & B2_vals,
	#endif
	#ifndef PK_XFLARE_LOWMEM
		CPKLAMatrixD & B2_force_dervs,
	#endif
	CPKLAVectorD & B2_norms,
	CPKLAVectorD & B2_force_dots,
	CPKLAVectorD & B2_unnorm_norms,
	const CPKLAMatrixD & single_bond_vals,
	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
	#elif defined(PK_XFLARE_FORCE_DERVS_SP) // Store force_dervs in single precision?
		const CPKLAMatrixF & single_bond_force_dervs,
	#else
		const CPKLAMatrixD & single_bond_force_dervs,
	#endif
	const std::vector<int> & unique_neighbor_count,
	const std::vector<int> & cumulative_neighbor_count,
	const std::vector<int> & descriptor_indices, int nos, int N, int lmax ) {

	PK_TIMER_START_2B( inst, XFLARE_B2_Norm_comp_b2_norm );

	#ifdef PK_OPT_RS
		const int n_atoms = single_bond_vals.GetCols();
	#else
		const int n_atoms = single_bond_vals.GetRows();
	#endif

	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_radial = nos * N;
	// const int n_harmonics = (lmax + 1) * (lmax + 1);
	// const int n_bond = n_radial * n_harmonics;
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	const double empty_thresh = 1.0e-8;

	// Compute unnormalized B2 values.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> B2_vals_1( inst );
	#else
		CPKLAMatrixD B2_vals_1( inst );
	#endif
	CPKLAVectorD B2_norms_1( inst ), B2_force_dots_1( inst );

	// In the low-memory path the unnormalized derivatives are never read here: the
	// normalized ones are rebuilt on demand in compute_force_dervs/compute_force_dot.
	// Ask compute_b2 for the values and norms only.
	#ifdef PK_XFLARE_LOWMEM
		const bool with_force_dervs = false;
	#else
		const bool with_force_dervs = true;
	#endif

	// compute_b2 allocates whatever it is handed, so let the unnormalized derivatives land
	// directly in the output matrix: the quotient rule below then rewrites them in place,
	// which saves a second full (n_neighbors*3 x n_d) allocation and its zero-fill.

	#ifdef PK_XFLARE_LOWMEM
		compute_b2(
			inst,
			B2_vals_1, B2_norms_1, B2_force_dots_1,
			single_bond_vals, single_bond_force_dervs, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, nos, N, lmax,
			with_force_dervs
		);
	#else
		compute_b2(
			inst,
			B2_vals_1, B2_force_dervs, B2_norms_1, B2_force_dots_1,
			single_bond_vals, single_bond_force_dervs, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, nos, N, lmax,
			with_force_dervs
		);
	#endif

	// Normalize the descriptor values.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
		B2_vals = CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Zero( inst, n_atoms, n_d );
	#else
		B2_vals = CPKLAMatrixD::Zero( inst, n_atoms, n_d );
	#endif
	B2_norms = CPKLAVectorD::Zero( inst, n_atoms );

	// The force dot products of a normalized descriptor are identically zero: ||B_hat|| is 1
	// for every configuration, so differentiating gives 2 * B_hat . grad B_hat = 0. Leave the
	// vector at its zero initialization instead of computing it, as the low-memory path does.
	B2_force_dots = CPKLAVectorD::Zero( inst, n_neighbors * 3 );

	// Retain the norms used for the normalization.
	B2_unnorm_norms = CPKLAVectorD::Zero( inst, n_atoms );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {

		const double norm_val = B2_norms_1( i );

		// Continue if atom i has no neighbors.
		if (norm_val < empty_thresh)
			continue;

		// Reciprocals hoisted out of the element loops below.
		const double inv_norm = 1.0 / norm_val;

		//B2_vals.row(i) = B2_vals_1.row(i) / norm_val;
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
			UNUSED(inv_norm);
			//B2_vals.AssignRow_Scale( B2_vals_1, inv_norm, i, i );
			// Not yet implemented
			PKABORT;
		#else
			B2_vals.AssignRow_Scale( B2_vals_1, inv_norm, i, i );
		#endif

		B2_norms( i ) = 1.0;
		B2_unnorm_norms( i ) = norm_val;

		#ifndef PK_XFLARE_LOWMEM

			const double inv_norm_3 = inv_norm * inv_norm * inv_norm;
			const int n_atom_neighbors = unique_neighbor_count[ i ];
			const int force_start = cumulative_neighbor_count[ i ] * 3;

			for (int j = 0; j < n_atom_neighbors; j++) {
				for (int k = 0; k < 3; k++) {
					const int ind = force_start + j * 3 + k;
					// The dot product does not depend on l, so fold it into the scale factor.
					const double dot_scaled = B2_force_dots_1( ind ) * inv_norm_3;
					// Quotient rule, applied in place: B2_force_dervs still holds
					// the unnormalized derivatives that compute_b2 wrote there.
					// ∇B_norm = (∇B/||B||) - B * (B * ∇B)/||B||^3
					for (int l = 0; l < n_d; l++)
						B2_force_dervs( ind, l ) = B2_force_dervs( ind, l ) * inv_norm - B2_vals_1( i, l ) * dot_scaled;
				}
			}

		#endif
	}

	PK_TIMER_STOP_2B( inst, XFLARE_B2_Norm_comp_b2_norm );
}




#ifdef PK_XFLARE_LOWMEM



CPKLAMatrixD CXF_B2_Norm::compute_force_dot(
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
		#else
			const CPKLAMatrixD & env_descriptors,
		#endif
		const CXF_DescriptorValues & desc, const int species
	) {

	#ifdef LOWMEM_MATRIX

		PK_TIMER_START_2( XFLARE_B2_Norm_comp_force_dot );

		const int nos  = desc.m_descriptor_settings[ 0 ];
		const int N    = desc.m_descriptor_settings[ 1 ];
		const int lmax = desc.m_descriptor_settings[ 2 ];
		const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
		const int n_radial = nos * N;
		const int n_harmonics = (lmax + 1) * (lmax + 1);
		const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

		#ifdef PK_OPT_RS
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_d, n_neighbors*3 );
			const double *sbv = desc.m_single_bond_vals.GetRawPointer_CM_Const();
			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				const CPKCustomFloat_ForceDervs *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			#elif defined(PK_XFLARE_FORCE_DERVS_SP) // Store force_dervs in single precision?
				const float *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			#else
				const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			#endif
			const size_t sbv_y = (size_t)desc.m_single_bond_vals.GetRows();
			const size_t sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();
		#else
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( m_IN, n_d, n_neighbors*3 );
		#endif

		//if (static_cast<size_t>( n_d ) * n_neighbors * 3 > static_cast<size_t>( m_IN.m_iLowMemMaxLocal ))
		//	m_IN.m_iLowMemMaxLocal = static_cast<int>(static_cast<size_t>( n_d ) * n_neighbors * 3 );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int cluster = 0; cluster < (int)desc.m_atom_indices[ species ].size(); cluster++) {

			const int atom = desc.m_atom_indices[ species ][ cluster ];
			const int col_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
			const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];

			int force_start = 0;
			for (int ts = 0; ts < nos; ts++)
				for (int ti = 0; ti < (int)desc.m_atom_indices[ ts ].size(); ti++)
					if (desc.m_atom_indices[ ts ][ ti ] < atom)
						force_start += desc.m_neighbor_counts[ ts ][ ti ] * 3;

			if (col_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetCols()) {
				m_IN.pkiprintf_err( "\nCXF_B2_Norm::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetCols() );
				PKABORT;
			}

			/** -------------------------------------------------------
			* Normalized B descriptor:
			* B_hat = B / ||B||
			*
			* Quotient rule:
			* ∇B_hat = (∇B * ||B|| - B * ∇||B||) / ||B||^2
			*
			* J = ∇B  and  ∇||B|| = (B * J)/||B||  -->
			*
			* ∇B_hat = (J/||B||) - B * (B * J)/||B||^3
			*
			* Substituting B = ||B|| * B_hat collapses this to a single division:
			*
			* ∇B_hat = (J - B_hat * (B_hat * J)) / ||B||
			-------------------------------------------------------- */

			// 1. Fetch the normalized descriptor (B_hat) and the norm it was divided by.
			//    Both were established once in compute_struc.
			const double norm_val = desc.m_unnormalized_norms[ species ]( cluster );

			std::vector<double> B_hat( n_d );
			for (int c = 0; c < n_d; c++)
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
					B_hat[ c ] = (double)desc.m_descriptors[ species ]( cluster, c );
				#else
					B_hat[ c ] = desc.m_descriptors[ species ]( cluster, c );
				#endif

			// Reused by every (neighbor, component) below; each pass assigns all n_d
			// entries before reading them, so no re-initialization is needed.
			std::vector<double> J_col( n_d );

			// 2. Compute the unnormalized descriptor derivatives (J)
			for (int n = 0; n < n_atom_neighbors; n++) {
				for (int comp = 0; comp < 3; comp++) {

					const int ind = force_start + n * 3 + comp;
					const int tcol = col_counter + n * 3 + comp;

					double B_hat_J_dot = 0.0;
					int counter = 0;

					// Calculate the unnormalized derivatives column (J_col)
					// and its dot product with B_hat (B_hat_J_dot)
					for (int n1 = 0; n1 < n_radial; n1++) {
						for (int n2 = n1; n2 < n_radial; n2++) {
							for (int l = 0; l < (lmax + 1); l++) {
								/*const*/ int n1_l = n1 * n_harmonics + l * l;
								/*const*/ int n2_l = n2 * n_harmonics + l * l;
								double a = 0;

								#ifdef PK_OPT_RS
									for (int m = 0; m < (2 * l + 1); m++)
										#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
											a += sbv[ (n1_l+m)+(atom)*sbv_y ] * (double)sbfd[ ind+(n2_l+m)*sbfd_y ] +
												 sbv[ (n2_l+m)+(atom)*sbv_y ] * (double)sbfd[ ind+(n1_l+m)*sbfd_y ];
										#else
											a += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
												 sbv[ (n2_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];
										#endif
								#else
									for (int m = 0; m < (2 * l + 1); m++) {
										a += desc.m_single_bond_vals( atom, n1_l ) * desc.m_single_bond_force_dervs( ind, n2_l ) +
											 desc.m_single_bond_vals( atom, n2_l ) * desc.m_single_bond_force_dervs( ind, n1_l );
										n1_l++;
										n2_l++;
									}
								#endif

								J_col[ counter ] = a;
								B_hat_J_dot += a * B_hat[ counter ]; // This is (B_hat * J)
								counter++;
							} // l
						} // n2
					} //n1

					// 3. Apply the quotient rule
					if (norm_val > 0.0) {
						for (int c = 0; c < n_d; c++) {
							const double val = (J_col[ c ] - B_hat[ c ] * B_hat_J_dot) / norm_val; // This is ∇B_hat
							#ifdef PK_OPT_RS
								dfd[ c + tcol * dfd_y ] = val;
							#else
								descriptor_force_dervs( c, tcol ) = val;
							#endif
						}
					} else {
						for (int c = 0; c < n_d; c++) {
							#ifdef PK_OPT_RS
								dfd[ c + tcol * dfd_y ] = 0.0;
							#else
								descriptor_force_dervs( c, tcol ) = 0.0;
							#endif
						}
					}

				} // force component
			} // neighbor
		} // cluster

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixD force_dot = LA_MatMatMul_Custom( env_descriptors, descriptor_force_dervs );
		#else
			const CPKLAMatrixD force_dot = LA_MatMatMul( env_descriptors, descriptor_force_dervs );
		#endif

		PK_TIMER_STOP_2( XFLARE_B2_Norm_comp_force_dot );

		return force_dot;

	#else // not LOWMEM_MATRIX *********************************************************************************************************

		UNUSED( env_descriptors ); UNUSED( desc ); UNUSED( species );

		m_IN.pkiprintf_err( "\nCXF_B2_Norm::compute_force_dot(): Error: The non-LOWMEM_MATRIX path is not implemented.\n\n" );
		PKABORT;

	#endif
}




/**
 * @brief Reconstructs the local force derivative matrix for a specific atomic species.
 *
 * Generates a temporary matrix containing the spatial derivatives of the B2_Norm
 * descriptors with respect to the coordinates of all neighboring atoms.
 *
 * @param desc    The DescriptorValues object.
 * @param species The central atom species currently being evaluated.
 *
 * @return CPKLAMatrixD The force derivative matrix for the specified species as
 * (Forces [n_neighbors * 3] x Descriptors [n_d]).
 */
CPKLAMatrixD CXF_B2_Norm::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	#ifdef LOWMEM_MATRIX

		PK_TIMER_START_2( XFLARE_B2_Norm_comp_force_dervs );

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
			#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
				const CPKCustomFloat_ForceDervs *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			#elif defined(PK_XFLARE_FORCE_DERVS_SP) // Store force_dervs in single precision?
				const float *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			#else
				const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			#endif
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
			for (int ts = 0; ts < nos; ts++)
				for (int ti = 0; ti < (int)desc.m_atom_indices[ ts ].size(); ti++)
					if (desc.m_atom_indices[ ts ][ ti ] < atom)
						force_start += desc.m_neighbor_counts[ ts ][ ti ] * 3;

			if (row_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetRows()) {
				m_IN.pkiprintf_err( "\nCXF_B2_Norm::compute_force_dervs(): Error: Row index out of range (%d/%d).\n\n",
					row_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetRows() );
				PKABORT;
			}

			// 1. Fetch the normalized descriptor (B_hat) and the norm it was divided by.
			const double norm_val = desc.m_unnormalized_norms[ species ]( cluster );

			std::vector<double> B_hat( n_d );
			for (int c = 0; c < n_d; c++)
				#ifdef PK_XFLARE_LOWPREC_DESC_VALS // Store descriptor values in lower precision?
					B_hat[ c ] = (double)desc.m_descriptors[ species ]( cluster, c );
				#else
					B_hat[ c ] = desc.m_descriptors[ species ]( cluster, c );
				#endif

			// Reused by every (neighbor, component) below
			std::vector<double> J_col( n_d );

			// 2. Compute the unnormalized descriptor derivatives (J)
			for (int n = 0; n < n_atom_neighbors; n++) {
				for (int comp = 0; comp < 3; comp++) {

					const int ind  = force_start + n * 3 + comp;
					const int trow = row_counter + n * 3 + comp;

					double B_hat_J_dot = 0.0;
					int counter = 0;

					// Calculate the unnormalized derivatives column (J_col)
					// and its dot product with B_hat (B_hat_J_dot)
					for (int n1 = 0; n1 < n_radial; n1++) {
						for (int n2 = n1; n2 < n_radial; n2++) {
							for (int l = 0; l < (lmax + 1); l++) {
								/*const*/ int n1_l = n1 * n_harmonics + l * l;
								/*const*/ int n2_l = n2 * n_harmonics + l * l;
								double a = 0;

								#ifdef PK_OPT_RS
									for (int m = 0; m < (2 * l + 1); m++)
										#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
											a += sbv[ (n1_l+m)+(atom)*sbv_y ] * (double)sbfd[ ind+(n2_l+m)*sbfd_y ] +
												 sbv[ (n2_l+m)+(atom)*sbv_y ] * (double)sbfd[ ind+(n1_l+m)*sbfd_y ];
										#else
											a += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
												 sbv[ (n2_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];
										#endif
								#else
									for (int m = 0; m < (2 * l + 1); m++) {
										a += desc.m_single_bond_vals( atom, n1_l ) * desc.m_single_bond_force_dervs( ind, n2_l ) +
											 desc.m_single_bond_vals( atom, n2_l ) * desc.m_single_bond_force_dervs( ind, n1_l );
										n1_l++;
										n2_l++;
									}
								#endif

								J_col[ counter ] = a;
								B_hat_J_dot += a * B_hat[ counter ]; // This is (B_hat * J)
								counter++;
							} // l
						} // n2
					} //n1

					// 3. Apply the quotient rule
					if (norm_val > 0.0) {
						for (int c = 0; c < n_d; c++) {
							const double val = (J_col[ c ] - B_hat[ c ] * B_hat_J_dot) / norm_val; // This is ∇B_hat
							#ifdef PK_OPT_RS
								dfd[ trow + c * dfd_y ] = val;
							#else
								descriptor_force_dervs( trow, c ) = val;
							#endif
						}
					} else {
						for (int c = 0; c < n_d; c++) {
							#ifdef PK_OPT_RS
								dfd[ trow + c * dfd_y ] = 0.0;
							#else
								descriptor_force_dervs( trow, c ) = 0.0;
							#endif
						}
					}

				} // force component
			} // neighbor
		} // cluster

		PK_TIMER_STOP_2( XFLARE_B2_Norm_comp_force_dervs );

		return descriptor_force_dervs;

	#else // not LOWMEM_MATRIX

		UNUSED( desc ); UNUSED( species );

		m_IN.pkiprintf_err( "\nCXF_B2_Norm::compute_force_dervs(): Error: The non-LOWMEM_MATRIX path is not implemented.\n\n" );
		PKABORT;

	#endif
}


#endif




// END  #ifdef PK_BUILD_xxx
#endif


