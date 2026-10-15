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
######      Nat. Commun. 2022, 13.1, 5183                         ######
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

#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <assert.h>




B1::B1( CPKInstance & inst ) : Descriptor( inst ), cutoffs( inst ) {

	descriptor_name = "B1";
}



B1::B1(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) : Descriptor( inst ), cutoffs( inst ) {

	descriptor_name = "B1";

	this->radial_basis = radial_basis;
	this->cutoff_function = cutoff_function;
	this->radial_hyps = radial_hyps;
	this->cutoff_hyps = cutoff_hyps;
	this->descriptor_settings = descriptor_settings;

	set_radial_basis( radial_basis, this->radial_pointer );
	set_cutoff( cutoff_function, this->cutoff_pointer );

	// Create cutoff matrix.
	int n_species = descriptor_settings[ 0 ];
	double cutoff_val = radial_hyps[ 1 ];
	cutoffs = CPKMatrixD::Constant( m_IN, n_species, n_species, cutoff_val );
}



B1::B1(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKMatrixD & cutoffs
	) : Descriptor( inst ), cutoffs( inst ) {

	descriptor_name = "B1";

	this->radial_basis = radial_basis;
	this->cutoff_function = cutoff_function;
	this->radial_hyps = radial_hyps;
	this->cutoff_hyps = cutoff_hyps;
	this->descriptor_settings = descriptor_settings;

	set_radial_basis( radial_basis, this->radial_pointer );
	set_cutoff( cutoff_function, this->cutoff_pointer );

	// Assign cutoff matrix.
	validate_cutoff_matrix( cutoffs, descriptor_settings[ 0 ], descriptor_name.c_str() );
	this->cutoffs = cutoffs;
}



double B1::max_cutoff() const {

	return ::max_cutoff( cutoffs );
}



void B1::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// Report radial basis set.
	coeff_file << radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = descriptor_settings[ 0 ];
	const int n_max = descriptor_settings[ 1 ];
	const int l_max = 0;

	coeff_file << n_species << " " << n_max << " " << l_max << " ";
	coeff_file << coeff_size << "\n";
	coeff_file << cutoff_function << "\n";

	// Report cutoffs to 2 decimal places.
	coeff_file << std::fixed << std::setprecision( 2 );
	for (int i = 0; i < n_species; i ++)
		for (int j = 0; j < n_species; j ++)
			coeff_file << cutoffs(i, j) << " ";

	coeff_file << "\n";
}



DescriptorValues B1::compute_struc( Structure & structure ) {

	PK_TIMER_START_3( XFLARE_B1_compute_struc );

	// Initialize descriptor values.
	DescriptorValues desc = DescriptorValues( m_IN, this );

// #ifdef PK_XFLARE_LOWMEM
// 	desc.descriptor_settings = descriptor_settings;
// #endif

	// Compute single bond values.
	CPKMatrixD neighbor_coords( m_IN );
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos  = descriptor_settings[ 0 ];
	const int N    = descriptor_settings[ 1 ];
	const int lmax = 0;

// #ifdef PK_XFLARE_LOWMEM

// 	// This function call is "imported" from b2.cpp
// 	single_bond_multiple_cutoffs(
// 		desc.single_bond_vals, desc.single_bond_force_dervs, neighbor_coords, unique_neighbor_count,
// 		cumulative_neighbor_count, descriptor_indices, radial_pointer,
// 		cutoff_pointer, nos, N, lmax, radial_hyps, cutoff_hyps, structure,
// 		cutoffs
// 	);

// #else

	CPKMatrixD single_bond_vals( m_IN ), force_dervs( m_IN );

	// This function call is "imported" from b2.cpp
	single_bond_multiple_cutoffs(
		m_IN,
		single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, radial_pointer,
		cutoff_pointer, nos, N, lmax, radial_hyps, cutoff_hyps, structure,
		cutoffs
	);

// #endif

//#ifdef PK_XFLARE_LOWMEM
//	desc.single_bond_vals = single_bond_vals;
//	desc.single_bond_force_dervs = force_dervs;
//#endif

	// Compute descriptor values.
	CPKMatrixD B1_vals( m_IN ), B1_force_dervs( m_IN );
	CPKVectorD B1_norms( m_IN ), B1_force_dots( m_IN );

// #ifdef PK_XFLARE_LOWMEM
// 	compute_b1(
// 		B1_vals, B1_force_dervs, B1_norms, B1_force_dots, desc.single_bond_vals,
// 		desc.single_bond_force_dervs, unique_neighbor_count, cumulative_neighbor_count,
// 		descriptor_indices, nos, N, lmax
// 	);
// #else
	compute_b1(
		m_IN,
		B1_vals, B1_force_dervs, B1_norms, B1_force_dots, single_bond_vals,
		force_dervs, unique_neighbor_count, cumulative_neighbor_count,
		descriptor_indices, nos, N, lmax
	);
// #endif

	// Gather species information.
	const int noa = structure.noa;
	std::vector<int> species_count( nos, 0 );
	std::vector<int> neighbor_count( nos, 0 );
	for (int i = 0; i < noa; i++) {
		const int s = structure.species[ i ];
		const int n_neigh = unique_neighbor_count[ i ];
		species_count[ s ]++;
		neighbor_count[ s ] += n_neigh;
	}

	// Initialize arrays.
	const int n_d = B1_vals.GetCols();
	desc.n_descriptors = n_d;
	desc.n_types = nos;
	desc.n_atoms = noa;
	desc.volume = structure.volume;
	desc.cumulative_type_count.push_back( 0 );

	for (int s = 0; s < nos; s++) {

		const int n_s = species_count[ s ];
		const int n_neigh = neighbor_count[ s ];

		// Record species and neighbor count.
		desc.n_clusters_by_type.push_back( n_s );
		desc.cumulative_type_count.push_back( desc.cumulative_type_count[ s ] + n_s );
		desc.n_clusters += n_s;
		desc.n_neighbors_by_type.push_back( n_neigh );
		desc.descriptors.push_back( CPKMatrixD::Zero( m_IN, n_s, n_d, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_descriptors ) );

// #ifndef PK_XFLARE_LOWMEM
		// Unset rather than Zero: the assignment loop below covers every row of this matrix
		desc.descriptor_force_dervs.push_back( CPKMatrixD::Unset( m_IN, n_neigh * 3, n_d, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_desc_force_dervs ) );
// #endif

		desc.neighbor_coordinates.push_back( CPKMatrixD::Zero( m_IN, n_neigh, 3, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_neighbor_coordinates ) );

		desc.cutoff_values.push_back( CPKVectorD::Ones( m_IN, n_s ) );
		desc.cutoff_dervs.push_back( CPKVectorD::Zero( m_IN, n_neigh * 3 ) );
		desc.descriptor_norms.push_back( CPKVectorD::Zero( m_IN, n_s ) );
		desc.descriptor_force_dots.push_back( CPKVectorD::Zero( m_IN, n_neigh * 3 ) );

		desc.neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.atom_indices.push_back( std::vector<int>( n_s, 0 ) );
		desc.neighbor_indices.push_back( std::vector<int>( n_neigh, 0 ) );
	}

	// Assign to structure.
	std::vector<int> atom_s_count( noa, 0 ); // index of atom i within its own species
	std::vector<int> atom_n_count( noa, 0 ); // neighbor offset of atom i within its own species

	{
		std::vector<int> species_counter( nos, 0 );
		std::vector<int> neighbor_counter( nos, 0 );

		for (int i = 0; i < noa; i++) {
			const int s = structure.species[ i ];
			atom_s_count[ i ] = species_counter[ s ]++;
			atom_n_count[ i ] = neighbor_counter[ s ];
			neighbor_counter[ s ] += unique_neighbor_count[ i ];
		}
	}

	// Total over all atoms, which cumulative_neighbor_count already accumulated.
	desc.n_neighbor_total = cumulative_neighbor_count[ noa ];

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < noa; i++) {

		const int s = structure.species[ i ];
		const int s_count = atom_s_count[ i ];
		const int n_neigh = unique_neighbor_count[ i ];
		const int n_count = atom_n_count[ i ];
		const int cum_neigh = cumulative_neighbor_count[ i ];

		desc.descriptors[ s ].AssignRow( B1_vals, i, s_count );

// #ifndef PK_XFLARE_LOWMEM
		desc.descriptor_force_dervs[s].AssignBlock( B1_force_dervs, n_neigh * 3, n_d, cum_neigh * 3, 0, n_count * 3, 0 );
// #endif

		desc.neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );
		desc.descriptor_norms[ s ]( s_count ) = B1_norms( i );
		desc.descriptor_force_dots[ s ].AssignSegment( B1_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.neighbor_indices[ s ][ n_count + z ] = descriptor_indices[ cum_neigh + z ];
	}

	PK_TIMER_STOP_3( XFLARE_B1_compute_struc );

	return desc;
}



void compute_b1(
		CPKInstance & inst,
		CPKMatrixD & B1_vals, CPKMatrixD & B1_force_dervs,
		CPKVectorD & B1_norms, CPKVectorD & B1_force_dots,
		const CPKMatrixD & single_bond_vals,
		const CPKMatrixD & single_bond_force_dervs,
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		int nos, int N, int lmax
	) {

	UNUSED(descriptor_indices); UNUSED(lmax);

	// #ifdef PK_XFLARE_LOWMEM
	// 	UNUSED(B1_force_dervs);
	// #endif

	PK_TIMER_START_3B( inst, XFLARE_B1_compute_b1 );

	assert( lmax == 0 ); // for b1, lmax = m = 0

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
		B1_vals = CPKMatrixD::Unset( inst, n_atoms, n_d );
	#else
		B1_vals = CPKMatrixD::Zero( inst, n_atoms, n_d );
	#endif

	B1_norms = CPKVectorD::Zero( inst, n_atoms );
	B1_force_dots = CPKVectorD::Zero( inst, n_neighbors * 3 );

// #ifndef PK_XFLARE_LOWMEM
	B1_force_dervs = CPKMatrixD::Zero( inst, n_neighbors * 3, n_d );
// #endif

	#ifdef PK_OPT_RS
		const double *sbv = single_bond_vals.GetRawPointer_CM_Const();
		const double *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		const int sbv_y = single_bond_vals.GetRows();
		const int sbfd_y = single_bond_force_dervs.GetRows();
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];

		// #ifdef PK_XFLARE_LOWMEM
		// 	#ifdef PK_OPT_RS
		// 		CPKMatrixD force_dervs_block = CPKMatrixD::Unset( n_atom_neighbors * 3, n_d );
		// 	#else
		// 		CPKMatrixD force_dervs_block = CPKMatrixD::Zero( n_atom_neighbors * 3, n_d );
		// 	#endif
		// #endif

		const int force_start = cumulative_neighbor_count[ atom ] * 3;

		for (int n1 = 0; n1 < n_radial; n1++) {

			#ifdef PK_OPT_RS
				const double val = sbv[n1 + atom * sbv_y];
				B1_vals( atom, n1 ) = val;

				// Store force derivatives.
				for (int n = 0; n < n_atom_neighbors; n++) {
					for (int comp = 0; comp < 3; comp++) {
						const int ind = force_start + n * 3 + comp;
						const double derv_val = sbfd[ind + n1 * sbfd_y];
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

		// Compute descriptor norm and force dot products.
		B1_norms(atom) = sqrt( inst.m_LA.DotP( B1_vals.GetRowVector(atom), B1_vals.GetRowVector( atom ) ) );

		if (n_atom_neighbors > 0) {
			// #ifdef PK_XFLARE_LOWMEM
			// 	B1_force_dots.AssignSegment( PK_MatVecMul( force_dervs_block, B1_vals.GetRowVector( atom ) ),
			// 		n_atom_neighbors * 3, 0, force_start );
			// #else
				B1_force_dots.AssignSegment( inst.m_LA.MatVecMul( B1_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ), B1_vals.GetRowVector( atom ) ),
					n_atom_neighbors * 3, 0, force_start );
			// #endif
		}

	} // atom

	PK_TIMER_STOP_3B( inst, XFLARE_B1_compute_b1 );
}



#ifdef PK_XFLARE_LOWMEM

// The old implementation of compute_force_dot/dervs (commented-out bellow) actually use more memory than the baseline Flare!
CPKMatrixD B1::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B1_compute_force_dot );

	const CPKMatrixD force_dot = LA_MatMatMul_NT( env_descriptors, desc.descriptor_force_dervs[species] );

	PK_TIMER_STOP_2( XFLARE_B1_compute_force_dot );

	return force_dot;
}



CPKMatrixD B1::compute_force_dervs(
		const DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B1_compute_force_dervs );

	const CPKMatrixD descriptor_force_dervs = desc.descriptor_force_dervs[species];

	PK_TIMER_STOP_2( XFLARE_B1_compute_force_dervs );

	return descriptor_force_dervs;
}


/*
CPKMatrixD B1::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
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
			CPKMatrixD descriptor_force_dervs = CPKMatrixD::Unset( n_d, n_neighbors*3 );
			const double *sbfd = desc.single_bond_force_dervs.GetRawPointer_CM_Const();
			const int sbfd_y = desc.single_bond_force_dervs.GetRows();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const int dfd_y = descriptor_force_dervs.GetRows();
		#else
			CPKMatrixD descriptor_force_dervs = CPKMatrixD::Zero( n_d, n_neighbors*3 );
		#endif

		if (n_d*n_neighbors*3 > g_iLowMemMaxLocal)
			g_iLowMemMaxLocal = n_d*n_neighbors*3;

PK_PRAGMA_OMP( "omp parallel for" )
		for (int cluster = 0; cluster < (int)desc.atom_indices[ species ].size(); cluster++) {

			const int atom = desc.atom_indices[ species ][ cluster ];
			const int col_counter = desc.cumulative_neighbor_counts[ species ][ cluster ] * 3;

			int force_start = 0;
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.atom_indices[ ts ].size();ti++)
					if (desc.atom_indices[ ts ][ ti ] < atom)
						force_start += desc.neighbor_counts[ ts ][ ti ] * 3;

			if (col_counter + (desc.neighbor_counts[species][cluster]-1)*3 + 2 >= descriptor_force_dervs.GetCols()) {
				pkprintf_err( "\nB1::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (desc.neighbor_counts[species][cluster]-1)*3 + 2, descriptor_force_dervs.GetCols() );
				PKABORT;
			}

			for (int n = 0; n < desc.neighbor_counts[ species ][ cluster ]; n++) {
				for (int comp = 0; comp < 3; comp++) {

					const int ind = force_start + n * 3 + comp;  // row of single_bond_force_dervs
					const int tcol = col_counter + n * 3 + comp; // column of descriptor_force_dervs

					for (int n1 = 0; n1 < n_radial; n1++) {
						#ifdef PK_OPT_RS
							dfd[n1 + tcol * dfd_y] = sbfd[ind + n1 * sbfd_y];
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

		const CPKMatrixD force_dot = PK_MatMatMul( env_descriptors, descriptor_force_dervs );

		PK_TIMER_STOP_2( XFLARE_B1_compute_force_dot );

		return force_dot;

	#else // not LOWMEM_MATRIX *********************************************************************************************************


		CPKMatrixD force_dot = CPKMatrixD::Zero( env_descriptors.GetRows(), n_neighbors*3 );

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
					CPKVectorD descriptor_force_dervs_row( n_d );

					for (int n1 = 0; n1 < n_radial; n1++) {
						#ifdef PK_OPT_RS
							descriptor_force_dervs_row( n1 ) = sbfd[ind + n1 * sbfd_y];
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



CPKMatrixD B1::compute_force_dervs(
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
		CPKMatrixD descriptor_force_dervs = CPKMatrixD::Unset( n_neighbors*3, n_d );
		const double *sbfd = desc.single_bond_force_dervs.GetRawPointer_CM_Const();
		const int sbfd_y = desc.single_bond_force_dervs.GetRows();
		double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
		const int dfd_y = descriptor_force_dervs.GetRows();
	#else
		CPKMatrixD descriptor_force_dervs = CPKMatrixD::Zero( n_neighbors*3, n_d );
	#endif

	if (n_d*n_neighbors*3 > g_iLowMemMaxLocal)
		g_iLowMemMaxLocal = n_d*n_neighbors*3;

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
			pkprintf_err( "\nB1::compute_force_dervs(): Error: Row index out of range (%d/%d).\n\n",
				row_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetRows() );
			PKABORT;
		}

		for (int n = 0; n < n_atom_neighbors; n++) {
			for (int comp = 0; comp < 3; comp++) {

				const int ind  = force_start + n * 3 + comp;  // row of single_bond_force_dervs
				const int trow = row_counter + n * 3 + comp;  // row of descriptor_force_dervs

				for (int n1 = 0; n1 < n_radial; n1++) {
					#ifdef PK_OPT_RS
						dfd[trow + n1 * dfd_y] = sbfd[ind + n1 * sbfd_y];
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

		pkprintf_err( "\nB1::compute_force_dervs(): Error: The non-LOWMEM_MATRIX path not implemented.\n\n" );
		PKABORT;

	#endif
}
*/

#endif // #ifdef PK_XFLARE_LOWMEM



// END  #ifdef PK_BUILD_xxx
#endif


