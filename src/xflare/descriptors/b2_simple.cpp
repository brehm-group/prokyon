/*######################################################################
######               _____   _       ___    _____   _____         ######
######              |  ___| | |     / _ \  | ___ \ |  ___|        ######
######       __  __ | |_    | |    / /_\ \ | |_/ / | |__          ######
######       \ \/ / |  _|   | |    |  _  | |    /  |  __|         ######
######        >  <  | |     | |__  | | | | | |\ \  | |___         ######
######       /_/\_\ \_|     \____| \_| |_/ \_| \_| \____/         ######
######                                                            ######
######         Machine Learning for Atomistic Simulation          ######
######              using Sparse Gaussian Processes               ######
######                                                            ######
######    (c) Hossam Elgabarty, Omid Shayestehpour,               ######
######        Robert Schade, Martin Brehm                         ######
######        2024 - 2026                                         ######
######        Paderborn University, Germany                       ######
######                                                            ######
######    https://prokyon-lib.org/                                ######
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


#include "b2_simple.h"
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




B2_Simple::B2_Simple( CPKInstance & inst ) : Descriptor( inst ), cutoffs( inst ) {

	descriptor_name = "B2_Simple";
}



B2_Simple::B2_Simple(
		CPKInstance & inst,
		const std::string & radial_basis,
		const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) : Descriptor( inst ), cutoffs( inst ) {

	descriptor_name = "B2_Simple";

	this->radial_basis = radial_basis;
	this->cutoff_function = cutoff_function;
	this->radial_hyps = radial_hyps;
	this->cutoff_hyps = cutoff_hyps;
	this->descriptor_settings = descriptor_settings;

	set_radial_basis( radial_basis, this->radial_pointer );
	set_cutoff( cutoff_function, this->cutoff_pointer );

	// Create cutoff matrix.
	const int n_species = descriptor_settings[ 0 ];
	const double cutoff_val = radial_hyps[ 1 ];
	cutoffs = CPKMatrixD::Constant( m_IN, n_species, n_species, cutoff_val );
}



B2_Simple::B2_Simple(
		CPKInstance & inst,
		const std::string & radial_basis,
		const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKMatrixD & cutoffs
	) : Descriptor( inst ), cutoffs( inst ) {

	descriptor_name = "B2_Simple";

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



double B2_Simple::max_cutoff() const {

	return ::max_cutoff( cutoffs );
}



void B2_Simple::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// Report radial basis set.
	coeff_file << radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = descriptor_settings[ 0 ];
	const int n_max     = descriptor_settings[ 1 ];
	const int l_max     = descriptor_settings[ 2 ];

	coeff_file << n_species << " " << n_max << " " << l_max << " ";
	coeff_file << coeff_size << "\n";
	coeff_file << cutoff_function << "\n";

	// Report cutoff to 2 decimal places.
	coeff_file << std::fixed << std::setprecision( 2 );
	for (int i = 0; i < n_species; i ++)
		for (int j = 0; j < n_species; j ++)
			coeff_file << cutoffs(i, j) << " ";

	coeff_file << "\n";
}



DescriptorValues B2_Simple::compute_struc( Structure & structure ) {

	PK_TIMER_START_3( XFLARE_B2_Simple_compute_struc );

	// Initialize descriptor values.
	DescriptorValues desc = DescriptorValues( m_IN, this );

	// Compute single bond values.
	CPKMatrixD neighbor_coords( m_IN );
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos  = descriptor_settings[ 0 ];
	const int N    = descriptor_settings[ 1 ];
	const int lmax = descriptor_settings[ 2 ];

	CPKMatrixD single_bond_vals( m_IN ), force_dervs( m_IN );

	single_bond_multiple_cutoffs(
		m_IN,
		single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, radial_pointer,
		cutoff_pointer, nos, N, lmax, radial_hyps, cutoff_hyps, structure,
		cutoffs
	);

	// Compute descriptor values.
	CPKMatrixD B2_vals( m_IN ), B2_force_dervs( m_IN );
	CPKVectorD B2_norms( m_IN ), B2_force_dots( m_IN );

	compute_b2_simple(
		m_IN,
		B2_vals, B2_force_dervs, B2_norms, B2_force_dots,
		single_bond_vals, force_dervs, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, nos, N, lmax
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

		desc.descriptors.push_back( CPKMatrixD::Zero( m_IN, n_s, n_d, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_descriptors ) );

		// Unset rather than Zero: the assignment loop below covers every row of this matrix
		desc.descriptor_force_dervs.push_back( CPKMatrixD::Unset( m_IN, n_neigh * 3, n_d, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_desc_force_dervs ) );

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

		desc.descriptors[s].AssignRow( B2_vals, i, s_count );

		desc.descriptor_force_dervs[s].AssignBlock( B2_force_dervs, n_neigh * 3, n_d, cum_neigh * 3, 0, n_count * 3, 0 );

		desc.neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );
		desc.descriptor_norms[ s ]( s_count ) = B2_norms( i );
		desc.descriptor_force_dots[ s ].AssignSegment( B2_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.neighbor_indices[ s ][ n_count+z ] = descriptor_indices[ cum_neigh+z ];
	}

	PK_TIMER_STOP_3( XFLARE_B2_Simple_compute_struc );

	return desc;
}



void compute_b2_simple(
		CPKInstance & inst,
		CPKMatrixD & B2_vals,
		CPKMatrixD & B2_force_dervs,
		CPKVectorD & B2_norms, CPKVectorD & B2_force_dots,
		const CPKMatrixD & single_bond_vals,
		const CPKMatrixD & single_bond_force_dervs,
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		int nos, int N, int lmax
	) {

	UNUSED(descriptor_indices);

	PK_TIMER_START_3B( inst, XFLARE_B2_Simple_comp_b2_simple );

	#ifdef PK_OPT_RS
		const int n_atoms = single_bond_vals.GetCols();
	#else
		const int n_atoms = single_bond_vals.GetRows();
	#endif
	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = n_radial * (lmax + 1);

	// Initialize arrays.
	#ifdef PK_OPT_RS
		B2_vals = CPKMatrixD::Unset( inst, n_atoms, n_d );
	#else
		B2_vals = CPKMatrixD::Zero( inst, n_atoms, n_d );
	#endif
	B2_norms = CPKVectorD::Zero( inst, n_atoms );
	B2_force_dots  = CPKVectorD::Zero( inst, n_neighbors * 3 );
	B2_force_dervs = CPKMatrixD::Zero( inst, n_neighbors * 3, n_d );


	#ifdef PK_OPT_RS
		const double *sbv = single_bond_vals.GetRawPointer_CM_Const();
		const double *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		const size_t sbv_y = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];

		const int force_start = cumulative_neighbor_count[ atom ] * 3;
		int counter = 0;

		for (int n1 = 0; n1 < n_radial; n1++) {
			for (int l = 0; l < (lmax + 1); l++) {

				const int n1_l = n1 * n_harmonics + l * l;
				double a = 0;

				#ifdef PK_OPT_RS
					// Store descriptor value
					for (int m = 0; m < (2 * l + 1); m++)
						a += sbv[(n1_l + m) + atom * sbv_y] * sbv[(n1_l + m) + atom * sbv_y];

					B2_vals( atom, counter ) = a;

					// Store force derivatives
					for (int n = 0; n < n_atom_neighbors; n++) {
						for (int comp = 0; comp < 3; comp++) {
							double b = 0;
							const int ind = force_start + n * 3 + comp;

							for (int m = 0; m < (2 * l + 1); m++)
								b += 2 * sbv[(n1_l + m) + atom * sbv_y] * sbfd[ind + (n1_l + m) * sbfd_y];

							B2_force_dervs( ind, counter ) = b;
						}
					}
				#else // Not PK_OPT_RS
					for (int m = 0; m < (2 * l + 1); m++) {

						a += single_bond_vals( atom, n1_l + m ) * single_bond_vals( atom, n1_l + m );

						// Store force derivatives.
						for (int n = 0; n < n_atom_neighbors; n++) {
							for (int comp = 0; comp < 3; comp++) {
								const int ind = force_start + n * 3 + comp;

								B2_force_dervs( ind, counter ) +=
									2 * single_bond_vals( atom, n1_l + m ) * single_bond_force_dervs( ind, n1_l + m );
							}
						}
					}
					B2_vals( atom, counter ) = a;
				#endif

				counter++;
			}
		}

		// Compute descriptor norm and force dot products.
		B2_norms(atom) = sqrt( inst.m_LA.DotP( B2_vals.GetRowVector(atom), B2_vals.GetRowVector( atom ) ) );

		if (n_atom_neighbors > 0) {
			B2_force_dots.AssignSegment( inst.m_LA.MatVecMul( B2_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ), B2_vals.GetRowVector( atom ) ),
				n_atom_neighbors * 3, 0, force_start );
		}

	}

	PK_TIMER_STOP_3B( inst, XFLARE_B2_Simple_comp_b2_simple );
}






#ifdef PK_XFLARE_LOWMEM


CPKMatrixD B2_Simple::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_Simple_comp_force_dot );

	const CPKMatrixD force_dot = LA_MatMatMul_NT( env_descriptors, desc.descriptor_force_dervs[species] );

	PK_TIMER_STOP_2( XFLARE_B2_Simple_comp_force_dot );

	return force_dot;
}



CPKMatrixD B2_Simple::compute_force_dervs(
		const DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_Simple_comp_force_dervs );

	const CPKMatrixD descriptor_force_dervs = desc.descriptor_force_dervs[species];

	PK_TIMER_STOP_2( XFLARE_B2_Simple_comp_force_dervs );

	return descriptor_force_dervs;
}


#endif // #ifdef PK_XFLARE_LOWMEM




// END  #ifdef PK_BUILD_xxx
#endif


