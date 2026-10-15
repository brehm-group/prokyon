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


#include "three_body.h"
#include "../cutoffs.h"

#include <iostream>




ThreeBody::ThreeBody( CPKInstance & inst ) : Descriptor( inst ) {

	descriptor_name = "ThreeBody";
	cutoff = 0;
}



ThreeBody::ThreeBody( CPKInstance & inst, double cutoff, int n_species,
	const std::string & cutoff_name,
	const std::vector<double> & cutoff_hyps ) : Descriptor( inst ) {

	descriptor_name = "ThreeBody";

	this->cutoff = cutoff;
	this->n_species = n_species;

	this->cutoff_name = cutoff_name;
	this->cutoff_hyps = cutoff_hyps;

	set_cutoff( cutoff_name, this->cutoff_function );
}



DescriptorValues ThreeBody::compute_struc( Structure & structure ) {

	#ifdef PK_XFLARE_LOWMEM

		UNUSED( structure );

		m_IN.pkiprintf_err( "\nThreeBody::compute_struc(): Error: Not yet adapted for LOWMEM.\n\n" );
		PKABORT;

	#else

	// Initialize descriptor values.
	DescriptorValues desc = DescriptorValues( m_IN, this );

	desc.n_descriptors = 3;
	desc.n_types = n_species * (n_species + 1) * (n_species + 2) / 6;
	desc.n_atoms = structure.noa;
	desc.volume = structure.volume;

	// int n_neighbors = structure.n_neighbors;

	// Count types.
	std::vector<int> type_count( desc.n_types, 0 );

	// TODO: Consider parallelizing.
	for (int i = 0; i < desc.n_atoms; i++) {

		const int i_species = structure.species[ i ];
		const int t1 = desc.n_types - (n_species - i_species) * (n_species - i_species + 1) * (n_species - i_species + 2) / 6;
		const int i_neighbors = structure.neighbor_count[ i ];
		const int rel_index = structure.cumulative_neighbor_count[ i ];

		for (int j = 0; j < i_neighbors; j++) {

			const int neigh_index_1 = rel_index + j;
			const int j_species = structure.neighbor_species[ neigh_index_1 ];

			if (j_species < i_species)
				continue;

			const int t2 = (n_species - i_species) * (n_species - i_species + 1) / 2 -
				(n_species - j_species) * (n_species - j_species + 1) / 2;

			const double r1 = structure.relative_positions( neigh_index_1, 0 );

			if (r1 > cutoff)
				continue;

			const double x1 = structure.relative_positions( neigh_index_1, 1 );
			const double y1 = structure.relative_positions( neigh_index_1, 2 );
			const double z1 = structure.relative_positions( neigh_index_1, 3 );

			for (int k = 0; k < i_neighbors; k++) {
				if (j == k)
					continue;
				const int neigh_index_2 = rel_index + k;
				const int k_species = structure.neighbor_species[ neigh_index_2 ];
				if (k_species < j_species)
					continue;
				const int t3 = k_species - j_species;
				const double r2 = structure.relative_positions( neigh_index_2, 0 );
				if (r2 > cutoff)
					continue;
				const double x2 = structure.relative_positions( neigh_index_2, 1 );
				const double y2 = structure.relative_positions( neigh_index_2, 2 );
				const double z2 = structure.relative_positions( neigh_index_2, 3 );
				const double r3 = sqrt( pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2) );
				if (r3 > cutoff)
					continue;
				const int current_type = t1 + t2 + t3;
				type_count[ current_type ]++;
			}
		}
	}

	// Initialize arrays.
	desc.cumulative_type_count.push_back( 0 );

	for (int s = 0; s < desc.n_types; s++) {

		const int n_s = type_count[ s ];
		const int n_neigh = n_s * 2;
		const int n_d = 3;

		// Record species and neighbor count.
		// (For the 3-body descriptor, there are 2 neighbors.)
		desc.n_clusters_by_type.push_back( n_s );
		desc.cumulative_type_count.push_back( desc.cumulative_type_count[s] + n_s );
		desc.n_clusters += n_s;
		desc.n_neighbors_by_type.push_back( n_neigh );

		desc.descriptors.push_back( CPKMatrixD::Zero( m_IN, n_s, n_d ) );
		desc.descriptor_force_dervs.push_back( CPKMatrixD::Zero( m_IN, n_neigh * 3, n_d ) );
		desc.neighbor_coordinates.push_back( CPKMatrixD::Zero( m_IN, n_neigh, 3 ) );

		desc.descriptor_norms.push_back( CPKVectorD::Zero( m_IN, n_s ) );
		desc.descriptor_force_dots.push_back( CPKVectorD::Zero( m_IN, n_neigh * 3 ) );
		desc.cutoff_values.push_back( CPKVectorD::Zero( m_IN, n_s ) );
		desc.cutoff_dervs.push_back( CPKVectorD::Zero( m_IN, n_neigh * 3 ) );

		desc.neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.atom_indices.push_back( std::vector<int>( n_s, 0 ) );
		desc.neighbor_indices.push_back( std::vector<int>( n_neigh, 0 ) );
	}

	// Store descriptors.
	std::vector<int> type_counter( desc.n_types, 0 );
	std::vector<double> cut1( 2, 0 ), cut2( 2, 0 ), cut3( 3, 0 );

	for (int i = 0; i < desc.n_atoms; i++) {

		const int i_species = structure.species[ i ];
		const int t1 = desc.n_types - (n_species - i_species) * (n_species - i_species + 1) * (n_species - i_species + 2) / 6;
		const int i_neighbors = structure.neighbor_count[ i ];
		const int rel_index = structure.cumulative_neighbor_count[ i ];

		for (int j = 0; j < i_neighbors; j++) {

			const int neigh_index_1 = rel_index + j;
			const int j_species = structure.neighbor_species[ neigh_index_1 ];

			if (j_species < i_species)
				continue;

			const int t2 = (n_species - i_species) * (n_species - i_species + 1) / 2 -
				(n_species - j_species) * (n_species - j_species + 1) / 2;

			const int struc_index_1 = structure.structure_indices[ neigh_index_1 ];
			const double r1 = structure.relative_positions( neigh_index_1, 0 );

			if (r1 > cutoff)
				continue;

			const double x1 = structure.relative_positions( neigh_index_1, 1 );
			const double y1 = structure.relative_positions( neigh_index_1, 2 );
			const double z1 = structure.relative_positions( neigh_index_1, 3 );

			for (int k = 0; k < i_neighbors; k++) {

				if (j == k)
					continue;

				const int neigh_index_2 = rel_index + k;
				const int k_species = structure.neighbor_species[ neigh_index_2 ];

				if (k_species < j_species)
					continue;

				const int t3 = k_species - j_species;
				const int struc_index_2 = structure.structure_indices[ neigh_index_2 ];
				const double r2 = structure.relative_positions( neigh_index_2, 0 );

				if (r2 > cutoff)
					continue;

				const double x2 = structure.relative_positions( neigh_index_2, 1 );
				const double y2 = structure.relative_positions( neigh_index_2, 2 );
				const double z2 = structure.relative_positions( neigh_index_2, 3 );
				const double r3 = sqrt( pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2) );

				if (r3 > cutoff)
					continue;

				const int current_type = t1 + t2 + t3;

				const int count = type_counter[ current_type ];
				desc.descriptors[ current_type ]( count, 0 ) = r1;
				desc.descriptors[ current_type ]( count, 1 ) = r2;
				desc.descriptors[ current_type ]( count, 2 ) = r3;

				// Compute cutoff values.
				cutoff_function( cut1, r1, cutoff, cutoff_hyps );
				cutoff_function( cut2, r2, cutoff, cutoff_hyps );
				cutoff_function( cut3, r3, cutoff, cutoff_hyps );
				desc.cutoff_values[ current_type ]( count ) = cut1[ 0 ] * cut2[ 0 ] * cut3[ 0 ];

				for (int k = 0; k < 3; k++) {

					const double neigh_coord_1 = structure.relative_positions( neigh_index_1, k + 1 );
					const double neigh_coord_2 = structure.relative_positions( neigh_index_2, k + 1 );
					const double coord_diff = neigh_coord_2 - neigh_coord_1;

					// First neighbor.
					desc.descriptor_force_dervs[ current_type ]( count * 2 * 3 + k, 0 ) = neigh_coord_1 / r1;
					desc.descriptor_force_dervs[ current_type ]( count * 2 * 3 + k, 2 ) = -coord_diff / r3;

					desc.neighbor_coordinates[ current_type ]( count * 2, k ) = neigh_coord_1;
					desc.cutoff_dervs[ current_type ]( count * 2 * 3 + k ) =
						cut1[ 1 ] * cut2[ 0 ] * cut3[ 0 ] * neigh_coord_1 / r1 - cut1[ 0 ] * cut2[ 0 ] * cut3[ 1 ] * coord_diff / r3;

					//desc.descriptor_force_dots[current_type](count * 2 * 3 + k) =
					//	desc.descriptor_force_dervs[current_type].row(count * 2 * 3 + k).dot(desc.descriptors[current_type].row(count));
					desc.descriptor_force_dots[ current_type ]( count * 2 * 3 + k ) = LA_DotP(
						desc.descriptor_force_dervs[ current_type ].GetRowVector( count * 2 * 3 + k ),
						desc.descriptors[ current_type ].GetRowVector( count ) );

					// Second neighbor.
					desc.descriptor_force_dervs[ current_type ]( count * 2 * 3 + 3 + k, 1 ) = neigh_coord_2 / r2;
					desc.descriptor_force_dervs[ current_type ]( count * 2 * 3 + 3 + k, 2 ) = coord_diff / r3;

					//desc.descriptor_force_dots[current_type](count * 2 * 3 + 3 + k) =
					//	desc.descriptor_force_dervs[current_type].row(count * 2 * 3 + 3 + k).dot(desc.descriptors[current_type].row(count));
					desc.descriptor_force_dots[ current_type ]( count * 2 * 3 + 3 + k ) = LA_DotP(
						desc.descriptor_force_dervs[ current_type ].GetRowVector( count * 2 * 3 + 3 + k ),
						desc.descriptors[ current_type ].GetRowVector( count ) );

					desc.neighbor_coordinates[ current_type ]( count * 2 + 1, k ) = neigh_coord_2;

					desc.cutoff_dervs[ current_type ]( count * 2 * 3 + 3 + k ) =
						cut1[ 0 ] * cut2[ 1 ] * cut3[ 0 ] * neigh_coord_2 / r2 + cut1[ 0 ] * cut2[ 0 ] * cut3[ 1 ] * coord_diff / r3;
				}

				desc.descriptor_norms[ current_type ]( count ) = sqrt( r1 * r1 + r2 * r2 + r3 * r3 );
				desc.neighbor_counts[ current_type ][ count ] = 2;
				desc.cumulative_neighbor_counts[ current_type ][ count ] = count * 2;
				desc.atom_indices[ current_type ][ count ] = i;
				desc.neighbor_indices[ current_type ][ count * 2 ] = struc_index_1;
				desc.neighbor_indices[ current_type ][ count * 2 + 1 ] = struc_index_2;

				type_counter[ current_type ]++;
			}
		}
	}

	return desc;

	#endif
}



#ifdef PK_XFLARE_LOWMEM

CPKMatrixD ThreeBody::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) {

	UNUSED(env_descriptors); UNUSED(desc); UNUSED(species);

	m_IN.pkiprintf_err( "\nThreeBody::compute_force_dot(): Error: ThreeBody descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}



CPKMatrixD ThreeBody::compute_force_dervs(
		const DescriptorValues & desc, const int species
	) {

	UNUSED(desc); UNUSED(species);

	m_IN.pkiprintf_err( "\nThreeBody::compute_force_dervs(): Error: ThreeBody descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}

#endif



// END  #ifdef PK_BUILD_xxx
#endif


