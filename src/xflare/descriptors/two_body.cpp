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


#include "two_body.h"

#include "../cutoffs.h"

#include <iostream>




CXF_TwoBody::CXF_TwoBody( CPKInstance & inst ) : CXF_Descriptor( inst ) {

	m_descriptor_name = "TwoBody";
	m_cutoff = 0;
}




CXF_TwoBody::CXF_TwoBody( CPKInstance & inst, double cutoff, int n_species, const std::string & cutoff_name,
	const std::vector<double> & cutoff_hyps ) : CXF_Descriptor( inst ) {

	m_descriptor_name = "TwoBody";

	m_cutoff = cutoff;
	m_n_species = n_species;

	m_cutoff_name = cutoff_name;
	m_cutoff_hyps = cutoff_hyps;

	set_cutoff( cutoff_name, m_cutoff_function );
}




CXF_DescriptorValues CXF_TwoBody::compute_struc( CXF_Structure & structure ) {

	#ifdef PK_XFLARE_LOWMEM

		UNUSED( structure );

		m_IN.pkiprintf_err( "\nCXF_TwoBody::compute_struc(): Error: Not yet adapted for LOWMEM.\n\n" );
		PKABORT;

	#else // Not LOWMEM

		// Initialize descriptor values.
		CXF_DescriptorValues desc = CXF_DescriptorValues( m_IN, this );

		desc.m_n_descriptors = 1;
		desc.m_n_types = m_n_species * (m_n_species + 1) / 2;
		desc.m_n_atoms = structure.m_noa;
		desc.m_volume = structure.m_volume;

		// Count types.
		std::vector<int> type_count( desc.m_n_types, 0 );
		for (int i = 0; i < desc.m_n_atoms; i++) {
			const int i_species = structure.m_species[ i ];
			const int i_neighbors = structure.m_neighbor_count[ i ];
			const int rel_index = structure.m_cumulative_neighbor_count[ i ];
			for (int j = 0; j < i_neighbors; j++) {
				const int neigh_index = rel_index + j;
				const int j_species = structure.m_neighbor_species[ neigh_index ];
				const int struc_index = structure.m_structure_indices[ neigh_index ];
				// Avoid counting the same pair twice.
				if ((j_species > i_species) || ((j_species == i_species) && (struc_index >= i))) {
					const int species_diff = j_species - i_species;
					const int current_type = desc.m_n_types - (m_n_species - i_species) *
						(m_n_species - i_species + 1) / 2 + species_diff;
					const double r = structure.m_relative_positions( neigh_index, 0 );
					// Check that atom is within descriptor cutoff.
					if (r <= m_cutoff) {
						// Update type count.
						type_count[ current_type ]++;
					}
				}
			}
		}

		// Initialize arrays.
		desc.m_cumulative_type_count.push_back( 0 );

		for (int s = 0; s < desc.m_n_types; s++) {

			const int n_s = type_count[ s ];

			// Record species and neighbor count.
			// (For the 2-body descriptor, there is 1 neighbor.)
			desc.m_n_clusters_by_type.push_back( n_s );
			desc.m_cumulative_type_count.push_back( desc.m_cumulative_type_count[ s ] + n_s );
			desc.m_n_clusters += n_s;
			desc.m_n_neighbors_by_type.push_back( n_s );

			desc.m_descriptors.push_back( CPKLAMatrixD::Zero( m_IN, n_s, 1 ) );
			desc.m_descriptor_force_dervs.push_back( CPKLAMatrixD::Zero( m_IN, n_s * 3, 1 ) );
			desc.m_neighbor_coordinates.push_back( CPKLAMatrixD::Zero( m_IN, n_s, 3 ) );

			desc.m_descriptor_norms.push_back( CPKLAVectorD::Zero( m_IN, n_s ) );
			desc.m_descriptor_force_dots.push_back( CPKLAVectorD::Zero( m_IN, n_s * 3 ) );
			desc.m_cutoff_values.push_back( CPKLAVectorD::Zero( m_IN, n_s ) );
			desc.m_cutoff_dervs.push_back( CPKLAVectorD::Zero( m_IN, n_s * 3 ) );

			desc.m_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
			desc.m_cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
			desc.m_atom_indices.push_back( std::vector<int>( n_s, 0 ) );
			desc.m_neighbor_indices.push_back( std::vector<int>( n_s, 0 ) );
		}

		// Store descriptors.
		std::vector<int> type_counter( desc.m_n_types, 0 );
		std::vector<double> cutoff_values( 2, 0 );

		for (int i = 0; i < desc.m_n_atoms; i++) {

			const int i_species = structure.m_species[ i ];
			const int i_neighbors = structure.m_neighbor_count[ i ];
			const int rel_index = structure.m_cumulative_neighbor_count[ i ];

			for (int j = 0; j < i_neighbors; j++) {

				const int neigh_index = rel_index + j;
				const int j_species = structure.m_neighbor_species[ neigh_index ];
				const int struc_index = structure.m_structure_indices[ neigh_index ];

				// Avoid counting the same pair twice.
				if ((j_species > i_species) || ((j_species == i_species) && (struc_index >= i))) {

					const int species_diff = j_species - i_species;
					const int current_type = desc.m_n_types - (m_n_species - i_species) *
						(m_n_species - i_species + 1) / 2 + species_diff;
					const double r = structure.m_relative_positions( neigh_index, 0 );

					// Check that atom is within descriptor cutoff.
					if (r <= m_cutoff) {

						const int count = type_counter[ current_type ];
						desc.m_descriptors[ current_type ]( count, 0 ) = r;

						// Compute cutoff values.
						m_cutoff_function( cutoff_values, r, m_cutoff, m_cutoff_hyps );
						desc.m_cutoff_values[ current_type ]( count ) = cutoff_values[ 0 ];

						for (int k = 0; k < 3; k++) {
							double neighbor_coordinate = structure.m_relative_positions( neigh_index, k + 1 );
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 + k, 0 ) = neighbor_coordinate / r;
							desc.m_neighbor_coordinates[ current_type ]( count, k ) = neighbor_coordinate;
							desc.m_cutoff_dervs[ current_type ]( count * 3 + k ) = cutoff_values[ 1 ] * neighbor_coordinate / r;
							desc.m_descriptor_force_dots[ current_type ]( count * 3 + k ) =
								desc.m_descriptor_force_dervs[ current_type ]( count * 3 + k, 0 ) *
								desc.m_descriptors[ current_type ]( count, 0 );
						}

						desc.m_descriptor_norms[ current_type ]( count ) = r;
						desc.m_neighbor_counts[ current_type ][ count ] = 1;
						desc.m_cumulative_neighbor_counts[ current_type ][ count ] = count;
						desc.m_atom_indices[ current_type ][ count ] = i;
						desc.m_neighbor_indices[ current_type ][ count ] = struc_index;
						type_counter[ current_type ]++;
					}
				}
			}
		}

		return desc;

	#endif
}




#ifdef PK_XFLARE_LOWMEM



CPKLAMatrixD CXF_TwoBody::compute_force_dot(
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
		#else
			const CPKLAMatrixD & env_descriptors,
		#endif
		const CXF_DescriptorValues & desc, const int species
	) {

	UNUSED(env_descriptors); UNUSED(desc); UNUSED(species);

	m_IN.pkiprintf_err( "\nCXF_TwoBody::compute_force_dot(): Error: TwoBody descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}




CPKLAMatrixD CXF_TwoBody::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	UNUSED(desc); UNUSED(species);

	m_IN.pkiprintf_err( "\nCXF_TwoBody::compute_force_dervs(): Error: TwoBody descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}



#endif




// END  #ifdef PK_BUILD_xxx
#endif


