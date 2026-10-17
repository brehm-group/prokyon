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


#include "four_body.h"
#include "../cutoffs.h"

#include <iostream>




CXF_FourBody::CXF_FourBody( CPKInstance & inst ) : CXF_Descriptor( inst ) {

	m_descriptor_name = "FourBody";
	m_cutoff = 0;
}




CXF_FourBody::CXF_FourBody( CPKInstance & inst, double cutoff, int n_species,
	const std::string & cutoff_name,
	const std::vector<double> & cutoff_hyps ) : CXF_Descriptor( inst ) {

	m_descriptor_name = "FourBody";

	this->m_cutoff = cutoff;
	this->m_n_species = n_species;

	this->m_cutoff_name = cutoff_name;
	this->m_cutoff_hyps = cutoff_hyps;

	set_cutoff( cutoff_name, this->m_cutoff_function );
}




CXF_DescriptorValues CXF_FourBody::compute_struc( CXF_Structure & structure ) {

	#ifdef PK_XFLARE_LOWMEM

		UNUSED( structure );

		m_IN.pkiprintf_err( "\nCXF_FourBody::compute_struc(): Error: Not yet adapted for LOWMEM.\n\n" );
		PKABORT;

	#else // Not LOWMEM

		// Initialize descriptor values.
		CXF_DescriptorValues desc = CXF_DescriptorValues( m_IN, this );

		desc.m_n_descriptors = 6;
		desc.m_n_types = m_n_species * (m_n_species + 1) * (m_n_species + 2) * (m_n_species + 3) / (2 * 3 * 4);
		desc.m_n_atoms = structure.m_noa;
		desc.m_volume = structure.m_volume;

		// const int n_neighbors = structure.n_neighbors;

		// Count types.
		std::vector<int> type_count( desc.m_n_types, 0 );

		// TODO: Consider parallelizing.
		for (int i = 0; i < desc.m_n_atoms; i++) {

			const int i_species = structure.m_species[ i ];
			const int t1 = desc.m_n_types - (m_n_species - i_species) * (m_n_species - i_species + 1) *
				(m_n_species - i_species + 2) * (m_n_species - i_species + 3) / 24;
			const int i_neighbors = structure.m_neighbor_count[ i ];
			const int rel_index = structure.m_cumulative_neighbor_count[ i ];

			// First loop over neighbors.
			for (int j = 0; j < i_neighbors; j++) {

				const int neigh_index_1 = rel_index + j;
				const int j_species = structure.m_neighbor_species[ neigh_index_1 ];

				if (j_species < i_species)
					continue;

				const int t2 = (m_n_species - i_species) * (m_n_species - i_species + 1) * (m_n_species - i_species + 2) / 6 -
					(m_n_species - j_species) * (m_n_species - j_species + 1) * (m_n_species - j_species + 2) / 6;

				const double r1 = structure.m_relative_positions(neigh_index_1, 0);

				if (r1 > m_cutoff)
					continue;

				// Second loop over neighbors.
				for (int k = 0; k < i_neighbors; k++) {

					if (j == k)
						continue;

					const int neigh_index_2 = rel_index + k;
					const int k_species = structure.m_neighbor_species[ neigh_index_2 ];

					if (k_species < j_species)
						continue;

					const int t3 = (m_n_species - j_species) * (m_n_species - j_species + 1) / 2 -
						(m_n_species - k_species) * (m_n_species - k_species + 1) / 2;

					const double r2 = structure.m_relative_positions( neigh_index_2, 0 );

					if (r2 > m_cutoff)
						continue;

					// Third loop over neighbors.
					for (int l = 0; l < i_neighbors; l++) {
						if ((j == l) || (k == l))
							continue;
						const int neigh_index_3 = rel_index + l;
						const int l_species = structure.m_neighbor_species[ neigh_index_3 ];
						if (l_species < k_species)
							continue;
						const int t4 = l_species - k_species;
						const double r3 = structure.m_relative_positions( neigh_index_3, 0 );
						if (r3 > m_cutoff)
							continue;
						const int current_type = t1 + t2 + t3 + t4;
						type_count[ current_type ]++;
					}
				}
			}
		}

		// Initialize arrays.
		desc.m_cumulative_type_count.push_back( 0 );

		for (int s = 0; s < desc.m_n_types; s++) {

			const int n_s = type_count[ s ];
			const int n_neigh = n_s * 3;
			const int n_d = 6;

			desc.m_n_clusters_by_type.push_back( n_s );
			desc.m_cumulative_type_count.push_back( desc.m_cumulative_type_count[ s ] + n_s );
			desc.m_n_clusters += n_s;
			desc.m_n_neighbors_by_type.push_back( n_neigh );

			desc.m_descriptors.push_back( CPKMatrixD::Zero( m_IN, n_s, n_d ) );
			desc.m_descriptor_force_dervs.push_back( CPKMatrixD::Zero( m_IN, n_neigh * 3, n_d ) );
			desc.m_neighbor_coordinates.push_back( CPKMatrixD::Zero( m_IN, n_neigh, 3 ) );

			desc.m_descriptor_norms.push_back( CPKVectorD::Zero( m_IN, n_s ) );
			desc.m_descriptor_force_dots.push_back( CPKVectorD::Zero( m_IN, n_neigh * 3 ) );
			desc.m_cutoff_values.push_back( CPKVectorD::Zero( m_IN, n_s ) );
			desc.m_cutoff_dervs.push_back( CPKVectorD::Zero( m_IN, n_neigh * 3 ) );

			desc.m_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
			desc.m_cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
			desc.m_atom_indices.push_back( std::vector<int>( n_s, 0 ) );
			desc.m_neighbor_indices.push_back( std::vector<int>( n_neigh, 0 ) );
		}

		// Store descriptors.
		std::vector<int> type_counter( desc.m_n_types, 0 );
		std::vector<double> cut1( 2, 0 ), cut2( 2, 0 ), cut3( 3, 0 ), cut4( 3, 0 );

		for (int i = 0; i < desc.m_n_atoms; i++) {

			const int i_species = structure.m_species[ i ];
			const int t1 = desc.m_n_types - (m_n_species - i_species) * (m_n_species - i_species + 1) *
				(m_n_species - i_species + 2) * (m_n_species - i_species + 3) / 24;
			const int i_neighbors = structure.m_neighbor_count[ i ];
			const int rel_index = structure.m_cumulative_neighbor_count[ i ];

			// First loop over neighbors.
			for (int j = 0; j < i_neighbors; j++) {

				const int neigh_index_1 = rel_index + j;
				const int j_species = structure.m_neighbor_species[ neigh_index_1 ];

				if (j_species < i_species)
					continue;

				const int t2 = (m_n_species - i_species) * (m_n_species - i_species + 1) * (m_n_species - i_species + 2) / 6 -
					(m_n_species - j_species) * (m_n_species - j_species + 1) * (m_n_species - j_species + 2) / 6;
				const int struc_index_1 = structure.m_structure_indices[ neigh_index_1 ];
				const double r1 = structure.m_relative_positions( neigh_index_1, 0 );

				if (r1 > m_cutoff)
					continue;

				const double x1 = structure.m_relative_positions( neigh_index_1, 1 );
				const double y1 = structure.m_relative_positions( neigh_index_1, 2 );
				const double z1 = structure.m_relative_positions( neigh_index_1, 3 );

				// Second loop over neighbors.
				for (int k = 0; k < i_neighbors; k++) {

					if (j == k)
						continue;

					const int neigh_index_2 = rel_index + k;
					const int k_species = structure.m_neighbor_species[ neigh_index_2 ];

					if (k_species < j_species)
						continue;

					const int t3 = (m_n_species - j_species) * (m_n_species - j_species + 1) / 2 -
						(m_n_species - k_species) * (m_n_species - k_species + 1) / 2;
					const int struc_index_2 = structure.m_structure_indices[ neigh_index_2 ];
					const double r2 = structure.m_relative_positions( neigh_index_2, 0 );

					if (r2 > m_cutoff)
						continue;

					const double x2 = structure.m_relative_positions( neigh_index_2, 1 );
					const double y2 = structure.m_relative_positions( neigh_index_2, 2 );
					const double z2 = structure.m_relative_positions( neigh_index_2, 3 );
					const double r3 = sqrt( pow(x2 - x1, 2) + pow(y2 - y1, 2) + pow(z2 - z1, 2) );

					// Third loop over neighbors.
					for (int l = 0; l < i_neighbors; l++) {

						if ((j == l) || (k == l))
							continue;

						const int neigh_index_3 = rel_index + l;
						const int l_species = structure.m_neighbor_species[ neigh_index_3 ];

						if (l_species < k_species)
							continue;

						const int t4 = l_species - k_species;
						const int struc_index_3 = structure.m_structure_indices[ neigh_index_3 ];
						const double r4 = structure.m_relative_positions( neigh_index_3, 0 );

						if (r4 > m_cutoff)
							continue;

						const double x3 = structure.m_relative_positions( neigh_index_3, 1 );
						const double y3 = structure.m_relative_positions( neigh_index_3, 2 );
						const double z3 = structure.m_relative_positions( neigh_index_3, 3 );
						const double r5 = sqrt( pow(x3 - x1, 2) + pow(y3 - y1, 2) + pow(z3 - z1, 2) );
						const double r6 = sqrt( pow(x3 - x2, 2) + pow(y3 - y2, 2) + pow(z3 - z2, 2) );

						const int current_type = t1 + t2 + t3 + t4;
						const int count = type_counter[ current_type ];

						desc.m_descriptors[ current_type ]( count, 0 ) = r1;
						desc.m_descriptors[ current_type ]( count, 1 ) = r2;
						desc.m_descriptors[ current_type ]( count, 2 ) = r3;
						desc.m_descriptors[ current_type ]( count, 3 ) = r4;
						desc.m_descriptors[ current_type ]( count, 4 ) = r5;
						desc.m_descriptors[ current_type ]( count, 5 ) = r6;

						// Compute cutoff values.
						m_cutoff_function( cut1, r1, m_cutoff, m_cutoff_hyps );
						m_cutoff_function( cut2, r2, m_cutoff, m_cutoff_hyps );
						m_cutoff_function( cut3, r4, m_cutoff, m_cutoff_hyps );

						desc.m_cutoff_values[ current_type ]( count ) = cut1[ 0 ] * cut2[ 0 ] * cut3[ 0 ];

						#error Bug
						// Here is definitely a bug which we introduced (was not present in the original FLARE):
						// This loop variable is "k", but the one two loops further out is also "k"...
						// We need to fix this.
						for (int k = 0; k < 3; k++) {

							const double neigh_coord_1 = structure.m_relative_positions( neigh_index_1, k + 1 );
							const double neigh_coord_2 = structure.m_relative_positions( neigh_index_2, k + 1 );
							const double neigh_coord_3 = structure.m_relative_positions( neigh_index_3, k + 1 );

							const double coord_diff_1 = neigh_coord_2 - neigh_coord_1;
							const double coord_diff_2 = neigh_coord_3 - neigh_coord_1;
							const double coord_diff_3 = neigh_coord_3 - neigh_coord_2;

							// First neighbor.
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + k, 0 ) = neigh_coord_1 / r1;
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + k, 2 ) = -coord_diff_1 / r3;
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + k, 4 ) = -coord_diff_2 / r5;

							desc.m_neighbor_coordinates[ current_type ]( count * 3, k ) = neigh_coord_1;
							desc.m_cutoff_dervs[ current_type ]( count * 3 * 3 + k ) =
								cut1[ 1 ] * cut2[ 0 ] * cut3[ 0 ] * neigh_coord_1 / r1;

							//desc.descriptor_force_dots[current_type](count * 3 * 3 + k) =
							//	desc.descriptor_force_dervs[current_type].row(count * 3 * 3 + k).dot(desc.descriptors[current_type].row(count));
							desc.m_descriptor_force_dots[ current_type ]( count * 3 * 3 + k ) = LA_DotP(
								desc.m_descriptor_force_dervs[ current_type ].GetRowVector( count * 3 * 3 + k ),
								desc.m_descriptors[ current_type ].GetRowVector( count ) );

							// Second neighbor.
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + 3 + k, 1 ) = neigh_coord_2 / r2;
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + 3 + k, 2 ) = coord_diff_1 / r3;
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + 3 + k, 5 ) = -coord_diff_3 / r6;

							desc.m_neighbor_coordinates[ current_type ]( count * 3 + 1, k ) = neigh_coord_2;
							desc.m_cutoff_dervs[ current_type ]( count * 3 * 3 + 3 + k ) =
								cut1[ 0 ] * cut2[ 1 ] * cut3[ 0 ] * neigh_coord_2 / r2;

							//desc.descriptor_force_dots[current_type](count * 3 * 3 + 3 + k) =
							//	desc.descriptor_force_dervs[current_type].row(count * 3 * 3 + 3 + k).dot(desc.descriptors[current_type].row(count));
							desc.m_descriptor_force_dots[ current_type ]( count * 3 * 3 + 3 + k ) = LA_DotP(
								desc.m_descriptor_force_dervs[ current_type ].GetRowVector( count * 3 * 3 + 3 + k ),
								desc.m_descriptors[ current_type ].GetRowVector( count ) );

							// Third neighbor.
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + 6 + k, 3 ) = neigh_coord_3 / r4;
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + 6 + k, 4 ) = coord_diff_2 / r5;
							desc.m_descriptor_force_dervs[ current_type ]( count * 3 * 3 + 6 + k, 5 ) = coord_diff_3 / r6;

							desc.m_neighbor_coordinates[ current_type ]( count * 3 + 2, k ) = neigh_coord_3;
							desc.m_cutoff_dervs[ current_type ]( count * 3 * 3 + 6 + k ) =
								cut1[ 0 ] * cut2[ 0 ] * cut3[ 1 ] * neigh_coord_3 / r4;

							//desc.descriptor_force_dots[current_type](count * 3 * 3 + 6 + k) =
							//	desc.descriptor_force_dervs[current_type].row(count * 3 * 3 + 6 + k).dot(desc.descriptors[current_type].row(count));
							desc.m_descriptor_force_dots[ current_type ]( count * 3 * 3 + 6 + k ) = LA_DotP(
								desc.m_descriptor_force_dervs[ current_type ].GetRowVector( count * 3 * 3 + 6 + k ),
								desc.m_descriptors[ current_type ].GetRowVector( count ) );
						}

						desc.m_descriptor_norms[ current_type ]( count ) = sqrt( r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5 + r6 * r6 );
						desc.m_neighbor_counts[ current_type ][ count ] = 3;
						desc.m_cumulative_neighbor_counts[ current_type ][ count ] = count * 3;
						desc.m_atom_indices[ current_type ][ count ] = i;
						desc.m_neighbor_indices[ current_type ][ count * 3 ] = struc_index_1;
						desc.m_neighbor_indices[ current_type ][ count * 3 + 1 ] = struc_index_2;
						desc.m_neighbor_indices[ current_type ][ count * 3 + 2 ] = struc_index_3;

						type_counter[ current_type ]++;
					}
				}
			}
		}

		return desc;

	#endif
}




#ifdef PK_XFLARE_LOWMEM



CPKMatrixD CXF_FourBody::compute_force_dot(
		const CPKMatrixD & env_descriptors, const CXF_DescriptorValues & desc, const int species
	) {

	UNUSED(env_descriptors); UNUSED(desc); UNUSED(species);

	m_IN.pkiprintf_err( "\nCXF_FourBody::compute_force_dot(): Error: FourBody descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}




CPKMatrixD CXF_FourBody::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	UNUSED(desc); UNUSED(species);

	m_IN.pkiprintf_err( "\nCXF_FourBody::compute_force_dervs(): Error: FourBody descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}



#endif




// END  #ifdef PK_BUILD_xxx
#endif


