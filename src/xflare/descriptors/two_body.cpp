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


#include "two_body.h"
#include "../cutoffs.h"

#include <iostream>




TwoBody::TwoBody( CPKInstance & inst ) : Descriptor( inst ) {

	descriptor_name = "TwoBody";
	cutoff = 0;
}



TwoBody::TwoBody( CPKInstance & inst, double cutoff, int n_species, const std::string & cutoff_name,
	const std::vector<double> & cutoff_hyps ) : Descriptor( inst ) {

	descriptor_name = "TwoBody";

	this->cutoff = cutoff;
	this->n_species = n_species;

	this->cutoff_name = cutoff_name;
	this->cutoff_hyps = cutoff_hyps;

	set_cutoff( cutoff_name, this->cutoff_function );
}



DescriptorValues TwoBody::compute_struc( Structure & structure ) {

	#ifdef PK_XFLARE_LOWMEM

		UNUSED( structure );

		m_IN.pkiprintf_err( "\nTwoBody::compute_struc(): Error: Not yet adapted for LOWMEM.\n\n" );
		PKABORT;

	#else

		// Initialize descriptor values.
		DescriptorValues desc = DescriptorValues( m_IN, this );

		desc.n_descriptors = 1;
		desc.n_types = n_species * (n_species + 1) / 2;
		desc.n_atoms = structure.noa;
		desc.volume = structure.volume;

		// Count types.
		std::vector<int> type_count( desc.n_types, 0 );
		for (int i = 0; i < desc.n_atoms; i++) {
			const int i_species = structure.species[ i ];
			const int i_neighbors = structure.neighbor_count[ i ];
			const int rel_index = structure.cumulative_neighbor_count[ i ];
			for (int j = 0; j < i_neighbors; j++) {
				const int neigh_index = rel_index + j;
				const int j_species = structure.neighbor_species[ neigh_index ];
				const int struc_index = structure.structure_indices[ neigh_index ];
				// Avoid counting the same pair twice.
				if ((j_species > i_species) || ((j_species == i_species) && (struc_index >= i))) {
					const int species_diff = j_species - i_species;
					const int current_type = desc.n_types - (n_species - i_species) * (n_species - i_species + 1) / 2 + species_diff;
					const double r = structure.relative_positions( neigh_index, 0 );
					// Check that atom is within descriptor cutoff.
					if (r <= cutoff) {
						// Update type count.
						type_count[ current_type ]++;
					}
				}
			}
		}

		// Initialize arrays.
		desc.cumulative_type_count.push_back( 0 );

		for (int s = 0; s < desc.n_types; s++) {

			const int n_s = type_count[ s ];

			// Record species and neighbor count.
			// (For the 2-body descriptor, there is 1 neighbor.)
			desc.n_clusters_by_type.push_back( n_s );
			desc.cumulative_type_count.push_back( desc.cumulative_type_count[s] + n_s );
			desc.n_clusters += n_s;
			desc.n_neighbors_by_type.push_back( n_s );

			desc.descriptors.push_back( CPKMatrixD::Zero( m_IN, n_s, 1 ) );
			desc.descriptor_force_dervs.push_back( CPKMatrixD::Zero( m_IN, n_s * 3, 1 ) );
			desc.neighbor_coordinates.push_back( CPKMatrixD::Zero( m_IN, n_s, 3 ) );

			desc.descriptor_norms.push_back( CPKVectorD::Zero( m_IN, n_s ) );
			desc.descriptor_force_dots.push_back( CPKVectorD::Zero( m_IN, n_s * 3 ) );
			desc.cutoff_values.push_back( CPKVectorD::Zero( m_IN, n_s ) );
			desc.cutoff_dervs.push_back( CPKVectorD::Zero( m_IN, n_s * 3 ) );

			desc.neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
			desc.cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
			desc.atom_indices.push_back( std::vector<int>( n_s, 0 ) );
			desc.neighbor_indices.push_back( std::vector<int>( n_s, 0 ) );
		}

		// Store descriptors.
		std::vector<int> type_counter( desc.n_types, 0 );
		std::vector<double> cutoff_values( 2, 0 );

		for (int i = 0; i < desc.n_atoms; i++) {

			const int i_species = structure.species[ i ];
			const int i_neighbors = structure.neighbor_count[ i ];
			const int rel_index = structure.cumulative_neighbor_count[ i ];

			for (int j = 0; j < i_neighbors; j++) {

				const int neigh_index = rel_index + j;
				const int j_species = structure.neighbor_species[ neigh_index ];
				const int struc_index = structure.structure_indices[ neigh_index ];

				// Avoid counting the same pair twice.
				if ((j_species > i_species) || ((j_species == i_species) && (struc_index >= i))) {

					const int species_diff = j_species - i_species;
					const int current_type = desc.n_types - (n_species - i_species) * (n_species - i_species + 1) / 2 + species_diff;
					const double r = structure.relative_positions( neigh_index, 0 );

					// Check that atom is within descriptor cutoff.
					if (r <= cutoff) {

						const int count = type_counter[ current_type ];
						desc.descriptors[ current_type ]( count, 0 ) = r;

						// Compute cutoff values.
						cutoff_function( cutoff_values, r, cutoff, cutoff_hyps );
						desc.cutoff_values[ current_type ]( count ) = cutoff_values[ 0 ];

						for (int k = 0; k < 3; k++) {
							double neighbor_coordinate = structure.relative_positions( neigh_index, k + 1 );
							desc.descriptor_force_dervs[ current_type ]( count * 3 + k, 0 ) = neighbor_coordinate / r;
							desc.neighbor_coordinates[ current_type ]( count, k ) = neighbor_coordinate;
							desc.cutoff_dervs[ current_type ]( count * 3 + k ) = cutoff_values[ 1 ] * neighbor_coordinate / r;
							desc.descriptor_force_dots[ current_type ]( count * 3 + k ) =
								desc.descriptor_force_dervs[ current_type ]( count * 3 + k, 0 ) * desc.descriptors[ current_type ]( count, 0 );
						}

						desc.descriptor_norms[ current_type ]( count ) = r;
						desc.neighbor_counts[ current_type ][ count ] = 1;
						desc.cumulative_neighbor_counts[ current_type ][ count ] = count;
						desc.atom_indices[ current_type ][ count ] = i;
						desc.neighbor_indices[ current_type ][ count ] = struc_index;
						type_counter[ current_type ]++;
					}
				}
			}
		}

		return desc;

	#endif
}



#ifdef PK_XFLARE_LOWMEM

CPKMatrixD TwoBody::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) {

	UNUSED(env_descriptors); UNUSED(desc); UNUSED(species);

	m_IN.pkiprintf_err( "\nTwoBody::compute_force_dot(): Error: TwoBody descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}



CPKMatrixD TwoBody::compute_force_dervs(
		const DescriptorValues & desc, const int species
	) {

	UNUSED(desc); UNUSED(species);

	m_IN.pkiprintf_err( "\nTwoBody::compute_force_dervs(): Error: TwoBody descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}

#endif



// END  #ifdef PK_BUILD_xxx
#endif


