

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include "b2_norm.h"
#include "../cutoffs.h"
#include "descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "../y_grad.h"
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>



B2_Norm::B2_Norm() {
}



B2_Norm::B2_Norm( const std::string & radial_basis,
	const std::string & cutoff_function,
	const std::vector<double> & radial_hyps,
	const std::vector<double> & cutoff_hyps,
	const std::vector<int> & descriptor_settings )
		: B2( radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings ) {
}



DescriptorValues B2_Norm::compute_struc( Structure & structure ) {

	#ifdef PK_FLARE_LOWMEM

		UNUSED( structure );

		pkprintf_err( "\nB2_Norm::compute_struc(): Error: Not yet adapted for LOWMEM.\n\n" );
		PKABORT;

	#else

	// Initialize descriptor values.
	DescriptorValues desc = DescriptorValues( this );

	// Compute single bond values.
	CPKMatrixD single_bond_vals, force_dervs, neighbor_coords;
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos = descriptor_settings[ 0 ];
	const int N = descriptor_settings[ 1 ];
	const int lmax = descriptor_settings[ 2 ];

	compute_single_bond(
		single_bond_vals, force_dervs, neighbor_coords,
		unique_neighbor_count, cumulative_neighbor_count,
		descriptor_indices, radial_pointer, cutoff_pointer, nos,
		N, lmax, radial_hyps, cutoff_hyps, structure );

	// Compute descriptor values.
	CPKMatrixD B2_vals, B2_force_dervs;
	CPKVectorD B2_norms, B2_force_dots;

	compute_b2_norm(
		B2_vals, B2_force_dervs, B2_norms, B2_force_dots,
		single_bond_vals, force_dervs, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, nos, N, lmax );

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
	const int n_d = B2_vals.GetCols();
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

		desc.descriptors.push_back( CPKMatrixD::Zero( n_s, n_d ) );
		desc.descriptor_force_dervs.push_back( CPKMatrixD::Zero( n_neigh * 3, n_d ) );
		desc.neighbor_coordinates.push_back( CPKMatrixD::Zero( n_neigh, 3 ) );

		desc.cutoff_values.push_back( CPKVectorD::Ones( n_s ) );
		desc.cutoff_dervs.push_back( CPKVectorD::Zero( n_neigh * 3 ) );
		desc.descriptor_norms.push_back( CPKVectorD::Zero( n_s ) );
		desc.descriptor_force_dots.push_back( CPKVectorD::Zero( n_neigh * 3 ) );

		desc.neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.atom_indices.push_back( std::vector<int>( n_s, 0 ) );
		desc.neighbor_indices.push_back( std::vector<int>( n_neigh, 0 ) );
	}

	// Assign to structure.
	std::vector<int> species_counter( nos, 0 );
	std::vector<int> neighbor_counter( nos, 0 );

	for (int i = 0; i < noa; i++) {

		const int s = structure.species[ i ];
		const int s_count = species_counter[ s ];
		const int n_neigh = unique_neighbor_count[ i ];
		const int n_count = neighbor_counter[ s ];
		const int cum_neigh = cumulative_neighbor_count[ i ];

/*		desc.descriptors[s].row(s_count) = B2_vals.row(i);
		desc.descriptor_force_dervs[s].block(n_count * 3, 0, n_neigh * 3, n_d) = B2_force_dervs.block(cum_neigh * 3, 0, n_neigh * 3, n_d);
		
		desc.neighbor_coordinates[s].block(n_count, 0, n_neigh, 3) = neighbor_coords.block(cum_neigh, 0, n_neigh, 3);
		desc.descriptor_norms[s](s_count) = B2_norms(i);
		desc.descriptor_force_dots[s].segment(n_count * 3, n_neigh * 3) = B2_force_dots.segment(cum_neigh * 3, n_neigh * 3);

		desc.neighbor_counts[s][ s_count ] = n_neigh;
		desc.cumulative_neighbor_counts[s][ s_count ] = n_count;
		desc.atom_indices[s][ s_count ] = i;

		desc.neighbor_indices[s].segment(n_count, n_neigh) = descriptor_indices.segment(cum_neigh, n_neigh);*/

		// Need to check if the code below is correctly adapted!
		desc.descriptors[ s ].AssignRow( B2_vals, i, s_count );

#ifndef PK_FLARE_LOWMEM
		desc.descriptor_force_dervs[ s ].AssignBlock( B2_force_dervs, n_neigh * 3, n_d, cum_neigh * 3, 0, n_count * 3, 0 );
#endif

		desc.neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );
		desc.descriptor_norms[s](s_count) = B2_norms( i );
		desc.descriptor_force_dots[ s ].AssignSegment( B2_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.neighbor_indices[ s ][ n_count+z ] = descriptor_indices[ cum_neigh+z ];

		species_counter[ s ]++;
		neighbor_counter[ s ] += n_neigh;
	}

	return desc;

	#endif
}



void compute_b2_norm(
	CPKMatrixD & B2_vals, CPKMatrixD & B2_force_dervs,
	CPKVectorD & B2_norms, CPKVectorD & B2_force_dots,
	const CPKMatrixD & single_bond_vals,
	const CPKMatrixD & single_bond_force_dervs,
	const std::vector<int> & unique_neighbor_count,
	const std::vector<int> & cumulative_neighbor_count,
	const std::vector<int> & descriptor_indices, int nos, int N, int lmax ) {

	#ifdef PK_FLARE_LOWMEM

		UNUSED( B2_vals );
		UNUSED( B2_force_dervs );
		UNUSED( B2_norms );
		UNUSED( B2_force_dots );
		UNUSED( single_bond_vals );
		UNUSED( single_bond_force_dervs );
		UNUSED( unique_neighbor_count );
		UNUSED( cumulative_neighbor_count );
		UNUSED( descriptor_indices );
		UNUSED( nos );
		UNUSED( N );
		UNUSED( lmax );

		pkprintf_err( "\ncompute_b2_norm(): Error: Not yet adapted for LOWMEM.\n\n" );
		PKABORT;

	#else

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
	CPKMatrixD B2_vals_1, B2_force_dervs_1;
	CPKVectorD B2_norms_1, B2_force_dots_1;

	compute_b2(
		B2_vals_1, B2_force_dervs_1, B2_norms_1, B2_force_dots_1,
		single_bond_vals, single_bond_force_dervs, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, nos, N, lmax );

	// Normalize the descriptor values.
	B2_vals = CPKMatrixD::Zero( n_atoms, n_d );
	B2_force_dervs = CPKMatrixD::Zero( n_neighbors * 3, n_d );
	B2_norms = CPKVectorD::Zero( n_atoms );
	B2_force_dots = CPKVectorD::Zero( n_neighbors * 3 );

	for (int i = 0; i < n_atoms; i++) {

		const double norm_val = B2_norms_1( i );

		// Continue if atom i has no neighbors.
		if (norm_val < empty_thresh)
			continue;

		const double norm_val_3 = norm_val * norm_val * norm_val;

		//B2_vals.row(i) = B2_vals_1.row(i) / norm_val;
		B2_vals.AssignRow_Scale( B2_vals_1, 1.0 / norm_val, i, i );

		B2_norms(i) = 1.0;
		const int n_atom_neighbors = unique_neighbor_count[ i ];
		const int force_start = cumulative_neighbor_count[ i ] * 3;

		for (int j = 0; j < n_atom_neighbors; j++) {
			for (int k = 0; k < 3; k++) {
				const int ind = force_start + j * 3 + k;
				//B2_force_dervs.row(ind) = B2_force_dervs_1.row(ind) / norm_val - B2_vals_1.row(i) * B2_force_dots_1(ind) / norm_val_3;
				for (int l=0;l<B2_force_dervs.GetCols();l++)
					B2_force_dervs( ind, l ) = B2_force_dervs_1( ind, l ) / norm_val - B2_vals_1( i, l ) * B2_force_dots_1( ind ) / norm_val_3;
			}
		}

		//B2_force_dots.segment(force_start, n_atom_neighbors * 3) = B2_force_dervs.block(force_start, 0, n_atom_neighbors * 3, n_d) * B2_vals.row(i).transpose();
#ifdef PK_FLARE_LOWMEM
		B2_force_dots.AssignSegment( PK_MatVecMul( force_dervs_block, B2_vals.GetRowVector( i ) ),
			n_atom_neighbors * 3, 0, force_start );
#else
		B2_force_dots.AssignSegment( PK_MatVecMul( B2_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ), B2_vals.GetRowVector( i ) ),
			n_atom_neighbors * 3, 0, force_start );
#endif
	}

	#endif
}



#ifdef PK_FLARE_LOWMEM

CPKMatrixD B2_Norm::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) {

	UNUSED(env_descriptors); UNUSED(desc); UNUSED(species);

	pkprintf_err( "\nB2_Norm::compute_force_dot(): Error: B2_Norm descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}

#endif



// END  #ifdef PK_BUILD_xxx
#endif


