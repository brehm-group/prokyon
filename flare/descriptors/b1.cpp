

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include "b1.h"
#include "b2.h"
#include "../cutoffs.h"
#include "descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "../y_grad.h"
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>
#include <assert.h>

#include "../../pk_tools.h"



B1::B1() {
}



B1::B1(
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) {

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
	cutoffs = CPKMatrixD::Constant( n_species, n_species, cutoff_val );
}



B1::B1(
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKMatrixD & cutoffs
	) {

	this->radial_basis = radial_basis;
	this->cutoff_function = cutoff_function;
	this->radial_hyps = radial_hyps;
	this->cutoff_hyps = cutoff_hyps;
	this->descriptor_settings = descriptor_settings;

	set_radial_basis( radial_basis, this->radial_pointer );
	set_cutoff( cutoff_function, this->cutoff_pointer );

	// Assign cutoff matrix.
	this->cutoffs = cutoffs;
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

	PK_TIMER_START_3( FLARE_B1_compute_struc );

	// Initialize descriptor values.
	DescriptorValues desc = DescriptorValues( this );

	// Compute single bond values.
	CPKMatrixD neighbor_coords;
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos  = descriptor_settings[ 0 ];
	const int N    = descriptor_settings[ 1 ];
	const int lmax = 0;

	CPKMatrixD single_bond_vals, force_dervs;

	// This function call is "imported" from b2.cpp
	single_bond_multiple_cutoffs(
		single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, radial_pointer,
		cutoff_pointer, nos, N, lmax, radial_hyps, cutoff_hyps, structure,
		cutoffs
	);

	// Compute descriptor values.
	CPKMatrixD B1_vals, B1_force_dervs;
	CPKVectorD B1_norms, B1_force_dots;

	compute_b1(
		B1_vals, B1_force_dervs, B1_norms, B1_force_dots, single_bond_vals,
		force_dervs, unique_neighbor_count, cumulative_neighbor_count,
		descriptor_indices, nos, N, lmax
	);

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
	desc.n_neighbor_total = 0;

	for (int s = 0; s < nos; s++) {

		const int n_s = species_count[ s ];
		const int n_neigh = neighbor_count[ s ];

		// Record species and neighbor count.
		desc.n_clusters_by_type.push_back( n_s );
		desc.cumulative_type_count.push_back( desc.cumulative_type_count[ s ] + n_s );
		desc.n_clusters += n_s;
		desc.n_neighbors_by_type.push_back( n_neigh );
		desc.descriptors.push_back( CPKMatrixD::Zero( n_s, n_d, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_descriptors ) );

		desc.descriptor_force_dervs.push_back( CPKMatrixD::Zero( n_neigh * 3, n_d, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_desc_force_dervs ) );

		desc.neighbor_coordinates.push_back( CPKMatrixD::Zero( n_neigh, 3, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_neighbor_coordinates ) );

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

		desc.descriptors[ s ].AssignRow( B1_vals, i, s_count );

		desc.descriptor_force_dervs[s].AssignBlock( B1_force_dervs, n_neigh * 3, n_d, cum_neigh * 3, 0, n_count * 3, 0 );

		desc.neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );
		desc.descriptor_norms[ s ]( s_count ) = B1_norms( i );
		desc.descriptor_force_dots[ s ].AssignSegment( B1_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.neighbor_indices[ s ][ n_count + z ] = descriptor_indices[ cum_neigh + z ];

		species_counter[ s ]++;
		neighbor_counter[ s ] += n_neigh;
		desc.n_neighbor_total += n_neigh;
	}

	PK_TIMER_STOP_3( FLARE_B1_compute_struc );

	return desc;
}



void compute_b1(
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

	PK_TIMER_START_3( FLARE_B1_compute_b1 );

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
		B1_vals = CPKMatrixD::Unset( n_atoms, n_d );
	#else
		B1_vals = CPKMatrixD::Zero( n_atoms, n_d );
	#endif
	B1_norms = CPKVectorD::Zero( n_atoms );
	B1_force_dots  = CPKVectorD::Zero( n_neighbors * 3 );
	B1_force_dervs = CPKMatrixD::Zero( n_neighbors * 3, n_d );

	#ifdef PK_OPT_RS
		const double *sbv = single_bond_vals.GetRawPointer_CM_Const();
		const double *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		const int sbv_y = single_bond_vals.GetRows();
		const int sbfd_y = single_bond_force_dervs.GetRows();
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];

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

						B1_force_dervs( ind, n1 ) = derv_val;
					}
				}
			#else // Not PK_OPT_RS
				B1_vals( atom, n1 ) += single_bond_vals( atom, n1 );

				// Store force derivatives.
				for (int n = 0; n < n_atom_neighbors; n++) {
					for (int comp = 0; comp < 3; comp++) {
						const int ind = force_start + n * 3 + comp;

						B1_force_dervs( ind, n1 ) += single_bond_force_dervs( ind, n1 );
					}
				}
			#endif
		}

		// Compute descriptor norm and force dot products.
		B1_norms(atom) = sqrt( PK_DotP( B1_vals.GetRowVector(atom), B1_vals.GetRowVector( atom ) ) );

		if (n_atom_neighbors > 0) {
			B1_force_dots.AssignSegment( PK_MatVecMul( B1_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ), B1_vals.GetRowVector( atom ) ),
				n_atom_neighbors * 3, 0, force_start );
		}

	} // atom

	PK_TIMER_STOP_3( FLARE_B1_compute_b1 );
}



#ifdef PK_FLARE_LOWMEM


CPKMatrixD B1::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( FLARE_B1_compute_force_dot );

	const CPKMatrixD force_dot = PK_MatMatMul_NT( env_descriptors, desc.descriptor_force_dervs[species] );

	PK_TIMER_STOP_2( FLARE_B1_compute_force_dot );

	return force_dot;
}



CPKMatrixD B1::compute_force_dervs(
		const DescriptorValues & desc, const int species
	) {

	// PK_TIMER_START_2( FLARE_B1_compute_force_dervs );

	const CPKMatrixD descriptor_force_dervs = desc.descriptor_force_dervs[species];

	// PK_TIMER_STOP_2( FLARE_B1_compute_force_dervs );

	return descriptor_force_dervs;
}


#endif // #ifdef PK_FLARE_LOWMEM



// END  #ifdef PK_BUILD_xxx
#endif


