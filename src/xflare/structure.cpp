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
######    (c) Omid Shayestehpour, Hossam Elgabarty,               ######
######        Robert Schade, Christian Dressler, Martin Brehm     ######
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
#include "../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE


#include "structure.h"

#include "../core/pk_tools.h"

#include <fstream> // File operations
#include <iostream>




CXF_Structure::CXF_Structure( CPKInstance & inst ) : m_IN( inst ), m_LA( inst.m_LA ), m_relative_positions( inst ),
		m_energy( inst ), m_forces( inst ), m_stresses( inst ), m_mean_efs( inst ), m_variance_efs( inst ),
		m_kernel_mat( inst ), m_bStoreClusters( false ) {

}




// The neighbor list is built once, from a single scalar cutoff, and every descriptor then
// filters it down to its own cutoffs. A descriptor reaching past the neighbor list would
// silently see a truncated environment, so refuse to build the structure in that case.
static void check_descriptor_cutoffs( const std::vector<CXF_Descriptor*> & descriptor_calculators, double cutoff ) {

	for (int i = 0; i < (int)descriptor_calculators.size(); i++) {

		const double desc_cutoff = descriptor_calculators[ i ]->max_cutoff();

		if (desc_cutoff > cutoff) {
			pkprintf_err( "\ncheck_descriptor_cutoffs(): Error: Descriptor %d (%s) requires a cutoff of %f Angstrom, "
				"but the neighbor list only reaches %f Angstrom.\n\n",
				i + 1, descriptor_calculators[ i ]->m_descriptor_name.c_str(), desc_cutoff, cutoff );
			PKABORT;
		}
	}
}




CXF_Structure::CXF_Structure( CPKInstance & inst, const CPKMatrix3 & cell, const std::vector<int> & species,
		const std::vector<CPKVector3> & positions ) : CXF_Structure( inst ) {

	m_bPeriodic = true;

	// Set cell, species, and positions.
	m_cell = cell;
	m_species = species;
	m_positions = positions;
	m_single_sweep_cutoff = get_single_sweep_cutoff();
	m_volume = fabs( cell.Det() );
	m_noa = (int)species.size();

	m_cell_inverse = cell;
	m_cell_inverse.Invert();

	// Store wrapped positions.
	m_wrapped_positions = wrap_positions();
}




CXF_Structure::CXF_Structure(
		CPKInstance & inst, const CPKMatrix3 & cell, const std::vector<int> & species, const std::vector<CPKVector3> & positions,
		double cutoff, std::vector<CXF_Descriptor*> descriptor_calculators, const bool store_clusters )
		: CXF_Structure( inst, cell, species, positions )
	{

	PK_TIMER_START_2( XFLARE_STRUCT_constructor );

	check_descriptor_cutoffs( descriptor_calculators, cutoff );

	m_cutoff = cutoff;
	m_descriptor_calculators = descriptor_calculators;
	m_sweep = (int)ceil(cutoff / m_single_sweep_cutoff);
	m_bStoreClusters = store_clusters;

	// Initialize neighbor count.
	m_neighbor_count = std::vector<int>( m_noa, 0 );
	m_cumulative_neighbor_count = std::vector<int>( m_noa + 1, 0 );

	compute_neighbors();

	compute_descriptors();

	PK_TIMER_STOP_2( XFLARE_STRUCT_constructor );
}




CXF_Structure::CXF_Structure( CPKInstance & inst, const std::vector<int> & species,
		const std::vector<CPKVector3> & positions ) : CXF_Structure( inst ) {

	// Non-periodic constructor

	m_bPeriodic = false;

	// Set species, and positions.
	m_species = species;
	m_positions = positions;
	m_single_sweep_cutoff = 0;
	m_volume = 0;
	m_noa = (int)species.size();

	// Store wrapped positions (dummy as non-periodic)
	m_wrapped_positions = positions;
}




CXF_Structure::CXF_Structure(
		CPKInstance & inst, const std::vector<int> & species, const std::vector<CPKVector3> & positions,
		double cutoff, std::vector<CXF_Descriptor*> descriptor_calculators, const bool store_clusters )
		: CXF_Structure( inst, species, positions )
	{

	PK_TIMER_START_2( XFLARE_STRUCT_constructor );

	// Non-periodic constructor

	check_descriptor_cutoffs( descriptor_calculators, cutoff );

	m_cutoff = cutoff;
	m_descriptor_calculators = descriptor_calculators;
	m_sweep = 0;
	m_bStoreClusters = store_clusters;

	// Initialize neighbor count.
	m_neighbor_count = std::vector<int>( m_noa, 0 );
	m_cumulative_neighbor_count = std::vector<int>( m_noa + 1, 0 );

	compute_neighbors();

	compute_descriptors();

	PK_TIMER_STOP_2( XFLARE_STRUCT_constructor );
}




void CXF_Structure::compute_descriptors() {

	m_descriptors.clear();
	for (int i = 0; i < (int)m_descriptor_calculators.size(); i++) {
		m_descriptors.push_back( m_descriptor_calculators[ i ]->compute_struc( *this ) );
		#if defined(PK_XFLARE_LOWPREC_DESC_VALS) || defined(PK_XFLARE_LOWPREC_FORCE_DERVS)
			m_descriptors.back().CheckLowPrecRange( i );
		#endif
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			m_descriptors.back().SetNormsFromStoredValues();
		#endif
	}
}




void CXF_Structure::compute_neighbors() {

	PK_TIMER_START_2( XFLARE_compute_neighbors );

	if (m_bPeriodic) {

		// Count the neighbors of each atom and compute the relative positions
		// of all candidate neighbors.
		// Per-atom buffers: distance and relative position, atom index
		std::vector<std::vector<double> > all_positions( m_noa );
		std::vector<std::vector<int> > all_indices( m_noa );

		// The cell vectors form the *columns* of the cell matrix

		const double ax = m_cell( 0, 0 );
		const double ay = m_cell( 1, 0 );
		const double az = m_cell( 2, 0 );
		const double bx = m_cell( 0, 1 );
		const double by = m_cell( 1, 1 );
		const double bz = m_cell( 2, 1 );
		const double cx = m_cell( 0, 2 );
		const double cy = m_cell( 1, 2 );
		const double cz = m_cell( 2, 2 );

		const double cutoffsq = m_cutoff*m_cutoff;

		// Cutoff in units of the lattice plane spacings (a row of the inverse cell has length 1/spacing).
		// The margin covers round-off, the distance check below decides.
		double reach[ 3 ];
		for (int k = 0; k < 3; k++)
			reach[ k ] = 1.0e-9 + m_cutoff * sqrt( m_cell_inverse( k, 0 ) * m_cell_inverse( k, 0 ) +
				m_cell_inverse( k, 1 ) * m_cell_inverse( k, 1 ) + m_cell_inverse( k, 2 ) * m_cell_inverse( k, 2 ) );

		std::vector<CPKVector3> frac( m_noa );
		for (int i = 0; i < m_noa; i++)
			frac[ i ] = m_cell_inverse * m_wrapped_positions[ i ];

		// Compute neighbor lists and relative positions.
PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < m_noa; i++) {

			const CPKVector3 pos_atom = m_wrapped_positions[ i ];
			const CPKVector3 frac_atom = frac[ i ];
			std::vector<double> & i_positions = all_positions[ i ];
			std::vector<int> & i_indices = all_indices[ i ];

			for (int j = 0; j < m_noa; j++) {

				const double dx = m_wrapped_positions[ j ][ 0 ] - pos_atom[ 0 ];
				const double dy = m_wrapped_positions[ j ][ 1 ] - pos_atom[ 1 ];
				const double dz = m_wrapped_positions[ j ][ 2 ] - pos_atom[ 2 ];

				// Only the images s with |df + s| < reach can be inside the cutoff
				const double df1 = frac[ j ][ 0 ] - frac_atom[ 0 ];
				const double df2 = frac[ j ][ 1 ] - frac_atom[ 1 ];
				const double df3 = frac[ j ][ 2 ] - frac_atom[ 2 ];

				const int s1_min = (int)ceil( -reach[ 0 ] - df1 ), s1_max = (int)floor( reach[ 0 ] - df1 );
				const int s2_min = (int)ceil( -reach[ 1 ] - df2 ), s2_max = (int)floor( reach[ 1 ] - df2 );
				const int s3_min = (int)ceil( -reach[ 2 ] - df3 ), s3_max = (int)floor( reach[ 2 ] - df3 );

				for (int s1 = s1_min; s1 <= s1_max; s1++) {
					for (int s2 = s2_min; s2 <= s2_max; s2++) {
						for (int s3 = s3_min; s3 <= s3_max; s3++) {

							const double imx = dx + s1 * ax + s2 * bx + s3 * cx;
							const double imy = dy + s1 * ay + s2 * by + s3 * cy;
							const double imz = dz + s1 * az + s2 * bz + s3 * cz;

							const double distsq = imx*imx + imy*imy + imz*imz;

							// Store coordinates and distance.
							if ((distsq < cutoffsq) && (distsq != 0)) {
								i_positions.push_back( sqrt( distsq ) );
								i_positions.push_back( imx );
								i_positions.push_back( imy );
								i_positions.push_back( imz );
								i_indices.push_back( j );
							}
						}
					}
				}
			}
			m_neighbor_count[ i ] = (int)i_indices.size();
		}

		// Store cumulative neighbor counts.
		for (int i = 1; i < m_noa + 1; i++)
			m_cumulative_neighbor_count[ i ] += m_cumulative_neighbor_count[ i - 1 ] + m_neighbor_count[ i - 1 ];

		// Store relative positions.
		m_n_neighbors = m_cumulative_neighbor_count[ m_noa ];
		m_relative_positions.SetID( PK_MEMLOG_MAT_STRUCTURE_relative_positions );
		m_relative_positions = CPKLAMatrixD::Zero( m_IN, m_n_neighbors, 4 );

		m_structure_indices = std::vector<int>( m_n_neighbors, 0 );
		m_neighbor_species  = std::vector<int>( m_n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < m_noa; i++) {
			const int n_neighbors = m_neighbor_count[ i ];
			const int rel_index = m_cumulative_neighbor_count[ i ];
			for (int j = 0; j < n_neighbors; j++) {
				const int current_index = all_indices[ i ][ j ];
				m_structure_indices[ rel_index + j ] = current_index;
				m_neighbor_species[ rel_index + j ] = m_species[ current_index ];
				for (int k = 0; k < 4; k++)
					m_relative_positions( rel_index + j, k ) = all_positions[ i ][ 4 * j + k ];
			}
		}

	} else { // Non-periodic

		// Count the neighbors of each atom and compute the relative positions
		// of all candidate neighbors.
		// Per-atom buffers: distance and relative position, atom index
		std::vector<std::vector<double> > all_positions( m_noa );
		std::vector<std::vector<int> > all_indices( m_noa );

		const double cutoffsq = m_cutoff*m_cutoff;

		// Compute neighbor lists and relative positions.
PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < m_noa; i++) {

			const CPKVector3 pos_atom = m_wrapped_positions[ i ];
			std::vector<double> & i_positions = all_positions[ i ];
			std::vector<int> & i_indices = all_indices[ i ];

			for (int j = 0; j < m_noa; j++) {

				const double dx = m_wrapped_positions[ j ][ 0 ] - pos_atom[ 0 ];
				const double dy = m_wrapped_positions[ j ][ 1 ] - pos_atom[ 1 ];
				const double dz = m_wrapped_positions[ j ][ 2 ] - pos_atom[ 2 ];

				const double distsq = dx*dx + dy*dy + dz*dz;

				// Store coordinates and distance.
				if ((distsq < cutoffsq) && (distsq != 0)) {
					i_positions.push_back( sqrt( distsq ) );
					i_positions.push_back( dx );
					i_positions.push_back( dy );
					i_positions.push_back( dz );
					i_indices.push_back( j );
				}
			}
			m_neighbor_count[ i ] = (int)i_indices.size();
		}

		// Store cumulative neighbor counts.
		for (int i = 1; i < m_noa + 1; i++)
			m_cumulative_neighbor_count[ i ] += m_cumulative_neighbor_count[ i - 1 ] + m_neighbor_count[ i - 1 ];

		// Store relative positions.
		m_n_neighbors = m_cumulative_neighbor_count[ m_noa ];
		m_relative_positions = CPKLAMatrixD::Zero( m_IN, m_n_neighbors, 4 );

		m_structure_indices = std::vector<int>( m_n_neighbors, 0 );
		m_neighbor_species  = std::vector<int>( m_n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < m_noa; i++) {
			const int n_neighbors = m_neighbor_count[ i ];
			const int rel_index = m_cumulative_neighbor_count[ i ];
			for (int j = 0; j < n_neighbors; j++) {
				const int current_index = all_indices[ i ][ j ];
				m_structure_indices[ rel_index + j ] = current_index;
				m_neighbor_species[ rel_index + j ] = m_species[ current_index ];
				for (int k = 0; k < 4; k++)
					m_relative_positions( rel_index + j, k ) = all_positions[ i ][ 4 * j + k ];
			}
		}

	} // END IF non-periodic

	PK_TIMER_STOP_2( XFLARE_compute_neighbors );
}




/*
void CXF_Structure::compute_neighbors() {

	PK_TIMER_START_2( XFLARE_compute_neighbors );

	if (m_bPeriodic) {

		// Count the neighbors of each atom and compute the relative positions
		// of all candidate neighbors.
		const int sweep_unit = 2 * m_sweep + 1;
		const int sweep_no = sweep_unit * sweep_unit * sweep_unit;
		CPKLAMatrixD all_positions = CPKLAMatrixD::Zero( m_IN, m_noa * m_noa * sweep_no, 4 );

		std::vector<int> all_indices( m_noa * m_noa * sweep_no, 0 );

		// The cell vectors form the *columns* of the cell matrix

		const double ax = m_cell( 0, 0 );
		const double ay = m_cell( 1, 0 );
		const double az = m_cell( 2, 0 );
		const double bx = m_cell( 0, 1 );
		const double by = m_cell( 1, 1 );
		const double bz = m_cell( 2, 1 );
		const double cx = m_cell( 0, 2 );
		const double cy = m_cell( 1, 2 );
		const double cz = m_cell( 2, 2 );

		const double cutoffsq = m_cutoff*m_cutoff;

		// Compute neighbor lists and relative positions.
PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < m_noa; i++) {

			const CPKVector3 pos_atom = m_wrapped_positions[ i ];
			const int i_index = i * m_noa * sweep_no;
			int counter = 0;

			for (int j = 0; j < m_noa; j++) {

				const double dx = m_wrapped_positions[ j ][ 0 ] - pos_atom[ 0 ];
				const double dy = m_wrapped_positions[ j ][ 1 ] - pos_atom[ 1 ];
				const double dz = m_wrapped_positions[ j ][ 2 ] - pos_atom[ 2 ];

				for (int s1 = -m_sweep; s1 < m_sweep + 1; s1++) {
					for (int s2 = -m_sweep; s2 < m_sweep + 1; s2++) {
						for (int s3 = -m_sweep; s3 < m_sweep + 1; s3++) {

							const double imx = dx + s1 * ax + s2 * bx + s3 * cx;
							const double imy = dy + s1 * ay + s2 * by + s3 * cy;
							const double imz = dz + s1 * az + s2 * bz + s3 * cz;

							const double distsq = imx*imx + imy*imy + imz*imz;

							// Store coordinates and distance.
							if ((distsq < cutoffsq) && (distsq != 0)) {
								m_neighbor_count[ i ]++;
								const int row_index = i_index + counter;
								all_positions( row_index, 0 ) = sqrt( distsq );
								all_positions( row_index, 1 ) = imx;
								all_positions( row_index, 2 ) = imy;
								all_positions( row_index, 3 ) = imz;
								all_indices[ row_index ] = j;
								counter++;
							}
						}
					}
				}
			}
		}

		// Store cumulative neighbor counts.
		for (int i = 1; i < m_noa + 1; i++)
			m_cumulative_neighbor_count[ i ] += m_cumulative_neighbor_count[ i - 1 ] + m_neighbor_count[ i - 1 ];

		// Store relative positions.
		m_n_neighbors = m_cumulative_neighbor_count[ m_noa ];
		m_relative_positions.SetID( PK_MEMLOG_MAT_STRUCTURE_relative_positions );
		m_relative_positions = CPKLAMatrixD::Zero( m_IN, m_n_neighbors, 4 );

		m_structure_indices = std::vector<int>( m_n_neighbors, 0 );
		m_neighbor_species  = std::vector<int>( m_n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < m_noa; i++) {
			const int n_neighbors = m_neighbor_count[ i ];
			const int rel_index = m_cumulative_neighbor_count[ i ];
			const int all_index = i * m_noa * sweep_no;
			for (int j = 0; j < n_neighbors; j++) {
				const int current_index = all_indices[ all_index + j ];
				m_structure_indices[ rel_index + j ] = current_index;
				m_neighbor_species[ rel_index + j ] = m_species[ current_index ];
				for (int k = 0; k < 4; k++)
					m_relative_positions( rel_index + j, k ) = all_positions( all_index + j, k );
			}
		}

	} else { // Non-periodic

		// Count the neighbors of each atom and compute the relative positions
		// of all candidate neighbors.
		CPKLAMatrixD all_positions = CPKLAMatrixD::Zero( m_IN, m_noa * m_noa, 4 );
		std::vector<int> all_indices( m_noa * m_noa, 0 );

		const double cutoffsq = m_cutoff*m_cutoff;

		// Compute neighbor lists and relative positions.
PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < m_noa; i++) {

			const CPKVector3 pos_atom = m_wrapped_positions[ i ];
			const int i_index = i * m_noa;
			int counter = 0;

			for (int j = 0; j < m_noa; j++) {

				const double dx = m_wrapped_positions[ j ][ 0 ] - pos_atom[ 0 ];
				const double dy = m_wrapped_positions[ j ][ 1 ] - pos_atom[ 1 ];
				const double dz = m_wrapped_positions[ j ][ 2 ] - pos_atom[ 2 ];

				const double distsq = dx*dx + dy*dy + dz*dz;

				// Store coordinates and distance.
				if ((distsq < cutoffsq) && (distsq != 0)) {
					m_neighbor_count[ i ]++;
					const int row_index = i_index + counter;
					all_positions( row_index, 0 ) = sqrt( distsq );
					all_positions( row_index, 1 ) = dx;
					all_positions( row_index, 2 ) = dy;
					all_positions( row_index, 3 ) = dz;
					all_indices[ row_index ] = j;
					counter++;
				}
			}
		}

		// Store cumulative neighbor counts.
		for (int i = 1; i < m_noa + 1; i++)
			m_cumulative_neighbor_count[ i ] += m_cumulative_neighbor_count[ i - 1 ] + m_neighbor_count[ i - 1 ];

		// Store relative positions.
		m_n_neighbors = m_cumulative_neighbor_count[ m_noa ];
		m_relative_positions = CPKLAMatrixD::Zero( m_IN, m_n_neighbors, 4 );

		m_structure_indices = std::vector<int>( m_n_neighbors, 0 );
		m_neighbor_species  = std::vector<int>( m_n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int i = 0; i < m_noa; i++) {
			const int n_neighbors = m_neighbor_count[ i ];
			const int rel_index = m_cumulative_neighbor_count[ i ];
			const int all_index = i * m_noa;
			for (int j = 0; j < n_neighbors; j++) {
				const int current_index = all_indices[ all_index + j ];
				m_structure_indices[ rel_index + j ] = current_index;
				m_neighbor_species[ rel_index + j ] = m_species[ current_index ];
				for (int k = 0; k < 4; k++)
					m_relative_positions( rel_index + j, k ) = all_positions( all_index + j, k );
			}
		}

	} // END IF non-periodic

	PK_TIMER_STOP_2( XFLARE_compute_neighbors );
}
*/




/*
inline int PeriodicImage1D( double val, double mi, double ma ) {

	return (int)floor( (val-mi) / (ma-mi) );
}
*/




std::vector<CPKVector3> CXF_Structure::wrap_positions() const {

	std::vector<CPKVector3> wrapped_positions( m_noa );

	if (m_bPeriodic) {

		int n;

		for (int z=0;z<m_noa;z++) {

			CPKVector3 coord = m_cell_inverse * m_positions[ z ];

			n = PeriodicImage1D( coord[ 0 ], 0, 1.0 );
			if (n != 0)
				coord[ 0 ] -= n;

			n = PeriodicImage1D( coord[ 1 ], 0, 1.0 );
			if (n != 0)
				coord[ 1 ] -= n;

			n = PeriodicImage1D( coord[ 2 ], 0, 1.0 );
			if (n != 0)
				coord[ 2 ] -= n;

			wrapped_positions[ z ] = m_cell * coord;
		}

	} else // Non-periodic: Just copy positions
		wrapped_positions = m_positions;

	return wrapped_positions;
}




double CXF_Structure::get_single_sweep_cutoff() const {

	// The cell vectors form the *columns* of the cell matrix

	const CPKVector3 vec1 = CPKVector3( m_cell( 0, 0 ), m_cell( 1, 0 ), m_cell( 2, 0 ) );
	const CPKVector3 vec2 = CPKVector3( m_cell( 0, 1 ), m_cell( 1, 1 ), m_cell( 2, 1 ) );
	const CPKVector3 vec3 = CPKVector3( m_cell( 0, 2 ), m_cell( 1, 2 ), m_cell( 2, 2 ) );

	// Smallest lattice plane spacing: each vector on the unit normal of the other two.
	// The in-plane heights of the vector pairs overestimate it for triclinic cells.
	// Normalizing before the dot product keeps orthogonal cells exact.
	CPKVector3 normal1 = CrossP( vec2, vec3 );
	CPKVector3 normal2 = CrossP( vec3, vec1 );
	CPKVector3 normal3 = CrossP( vec1, vec2 );

	normal1.Normalize();
	normal2.Normalize();
	normal3.Normalize();

	const double spacings[ 3 ] = {
		fabs( DotP( vec1, normal1 ) ),
		fabs( DotP( vec2, normal2 ) ),
		fabs( DotP( vec3, normal3 ) )
	};

	double single_sweep_cutoff = spacings[ 0 ];

	for (int i = 1; i < 3; i++)
		if (spacings[ i ] < single_sweep_cutoff)
			single_sweep_cutoff = spacings[ i ];

	return single_sweep_cutoff;
}




// END  #ifdef PK_BUILD_xxx
#endif


