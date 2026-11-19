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


#include "b2.h"

#include "../cutoffs.h"
#include "descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "../y_grad.h"
#include "../../core/pk_tools.h"

#include <algorithm> // std::fill_n
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>




CXF_B2::CXF_B2( CPKInstance & inst ) : CXF_Descriptor( inst ), m_cutoffs( inst ) {

	m_descriptor_name = "B2";
}




CXF_B2::CXF_B2(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) : CXF_Descriptor( inst ), m_cutoffs( inst ) {

	m_descriptor_name = "B2";

	m_radial_basis = radial_basis;
	m_cutoff_function = cutoff_function;
	m_radial_hyps = radial_hyps;
	m_cutoff_hyps = cutoff_hyps;
	m_descriptor_settings = descriptor_settings;

	set_radial_basis( radial_basis, m_radial_pointer );
	set_cutoff( cutoff_function, m_cutoff_pointer );

	// Create cutoff matrix.
	const int n_species = descriptor_settings[ 0 ];
	const double cutoff_val = radial_hyps[ 1 ];
	m_cutoffs = CPKLAMatrixD::Constant( m_IN, n_species, n_species, cutoff_val );
}




CXF_B2::CXF_B2(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKLAMatrixD & cutoffs
	) : CXF_Descriptor( inst ), m_cutoffs( inst ) {

	m_descriptor_name = "B2";

	m_radial_basis = radial_basis;
	m_cutoff_function = cutoff_function;
	m_radial_hyps = radial_hyps;
	m_cutoff_hyps = cutoff_hyps;
	m_descriptor_settings = descriptor_settings;

	set_radial_basis( radial_basis, m_radial_pointer );
	set_cutoff( cutoff_function, m_cutoff_pointer );

	// Assign cutoff matrix.
	validate_cutoff_matrix( cutoffs, descriptor_settings[ 0 ], m_descriptor_name.c_str() );
	m_cutoffs = cutoffs;
}




double CXF_B2::max_cutoff() const {

	return ::max_cutoff( m_cutoffs );
}




void CXF_B2::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// Report radial basis set.
	coeff_file << m_radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = m_descriptor_settings[ 0 ];
	const int n_max     = m_descriptor_settings[ 1 ];
	const int l_max     = m_descriptor_settings[ 2 ];

	coeff_file << n_species << " " << n_max << " " << l_max << " ";
	coeff_file << coeff_size << "\n";
	coeff_file << m_cutoff_function << "\n";

	// Report cutoffs to 2 decimal places.
	coeff_file << std::fixed << std::setprecision( 2 );
	for (int i = 0; i < n_species; i ++)
		for (int j = 0; j < n_species; j ++)
			coeff_file << m_cutoffs( i, j ) << " ";

	coeff_file << "\n";
}




CXF_DescriptorValues CXF_B2::compute_struc( CXF_Structure & structure ) {

	PK_TIMER_START_2( XFLARE_B2_compute_struc );

	// Initialize descriptor values.
	CXF_DescriptorValues desc = CXF_DescriptorValues( m_IN, this );

	#ifdef PK_XFLARE_LOWMEM
		desc.m_descriptor_settings = m_descriptor_settings;
	#endif


	CPKLAMatrixD neighbor_coords( m_IN );
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos  = m_descriptor_settings[ 0 ];
	const int N    = m_descriptor_settings[ 1 ];
	const int lmax = m_descriptor_settings[ 2 ];

	#ifdef PK_XFLARE_LOWMEM

		single_bond_multiple_cutoffs(
			m_IN, desc.m_single_bond_vals, desc.m_single_bond_force_dervs, neighbor_coords,
			unique_neighbor_count, cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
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
			m_IN, single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
			cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
			m_cutoff_pointer, nos, N, lmax, m_radial_hyps, m_cutoff_hyps, structure,
			m_cutoffs
		);

	#endif

	// Compute descriptor values.
	CPKLAMatrixD B2_vals( m_IN );
	CPKLAVectorD B2_norms( m_IN ), B2_force_dots( m_IN );

	#ifdef PK_XFLARE_LOWMEM

		compute_b2(
			m_IN, B2_vals, /*B2_force_dervs,*/ B2_norms, B2_force_dots, desc.m_single_bond_vals,
			desc.m_single_bond_force_dervs, unique_neighbor_count, cumulative_neighbor_count,
			descriptor_indices, nos, N, lmax
		);

	#else

		CPKLAMatrixD B2_force_dervs( m_IN );

		compute_b2(
			m_IN, B2_vals, B2_force_dervs, B2_norms, B2_force_dots, single_bond_vals,
			force_dervs, unique_neighbor_count, cumulative_neighbor_count,
			descriptor_indices, nos, N, lmax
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
		desc.m_descriptors.push_back( CPKLAMatrixD::Zero( m_IN, n_s, n_d,
			(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_descriptors ) );

		#ifndef PK_XFLARE_LOWMEM

			// Unset rather than Zero: the assignment loop below covers every row of this matrix
			// (the per-atom blocks tile [0, n_neigh*3) exactly) and all n_d columns.
			desc.m_descriptor_force_dervs.push_back( CPKLAMatrixD::Unset( m_IN, n_neigh * 3, n_d,
				(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_desc_force_dervs ) );

		#endif

		desc.m_neighbor_coordinates.push_back( CPKLAMatrixD::Zero( m_IN, n_neigh, 3,
			(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_neighbor_coordinates ) );

		desc.m_cutoff_values.push_back( CPKLAVectorD::Ones( m_IN, n_s ) );
		desc.m_cutoff_dervs.push_back( CPKLAVectorD::Zero( m_IN, n_neigh * 3 ) );
		desc.m_descriptor_norms.push_back( CPKLAVectorD::Zero( m_IN, n_s ) );
		desc.m_descriptor_force_dots.push_back( CPKLAVectorD::Zero( m_IN, n_neigh * 3 ) );

		desc.m_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.m_cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.m_atom_indices.push_back( std::vector<int>( n_s, 0 ) );
		desc.m_neighbor_indices.push_back( std::vector<int>( n_neigh, 0 ) );
	}

	// Assign to structure.
	// The per-species running counts are prefix sums, which is the only thing that made this
	// loop sequential. Resolve them up front in one cheap pass, after which every iteration
	// writes to locations belonging solely to its own atom and the loop parallelizes.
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

		desc.m_descriptors[ s ].AssignRow( B2_vals, i, s_count );

		#ifndef PK_XFLARE_LOWMEM
			desc.m_descriptor_force_dervs[ s ].AssignBlock( B2_force_dervs, n_neigh * 3, n_d,
				cum_neigh * 3, 0, n_count * 3, 0 );
		#endif

		desc.m_neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );
		desc.m_descriptor_norms[ s ]( s_count ) = B2_norms( i );
		desc.m_descriptor_force_dots[ s ].AssignSegment( B2_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.m_neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.m_cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.m_atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.m_neighbor_indices[ s ][ n_count+z ] = descriptor_indices[ cum_neigh+z ];
	}

	PK_TIMER_STOP_2( XFLARE_B2_compute_struc );

	return desc;
}




void compute_b2(
		CPKInstance & inst,
		CPKLAMatrixD & B2_vals,
		#ifndef PK_XFLARE_LOWMEM
			CPKLAMatrixD & B2_force_dervs,
		#endif
		CPKLAVectorD & B2_norms,
		CPKLAVectorD & B2_force_dots,
		const CPKLAMatrixD & single_bond_vals,
		#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
			const CPKLAMatrixF & single_bond_force_dervs,
		#else
			const CPKLAMatrixD & single_bond_force_dervs,
		#endif
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		int nos, int N, int lmax,
		bool with_force_dervs
	) {

	UNUSED(descriptor_indices);

	PK_TIMER_START_2B( inst, XFLARE_B2_compute_b2 );

	#ifdef PK_OPT_RS // Matrix has been transposed to optimize access
		const int n_atoms = single_bond_vals.GetCols();
	#else
		const int n_atoms = single_bond_vals.GetRows();
	#endif
	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	// Initialize arrays.
	#ifdef PK_OPT_RS
		B2_vals = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
	#else
		B2_vals = CPKLAMatrixD::Zero( inst, n_atoms, n_d );
	#endif
	B2_norms = CPKLAVectorD::Zero( inst, n_atoms );
	B2_force_dots = CPKLAVectorD::Zero( inst, n_neighbors * 3 );

	#ifndef PK_XFLARE_LOWMEM
		if (with_force_dervs)
			B2_force_dervs = CPKLAMatrixD::Zero( inst, n_neighbors * 3, n_d );
		// Cannot use "Unset" here, because it is nowhere initialized below...
		//B2_force_dervs = CPKLAMatrixD::Unset( inst, n_neighbors * 3, n_d );
	#endif

	#ifdef PK_OPT_RS
		// Moved raw pointer access into the interface
		//double *sbv = ((Eigen::MatrixXd*)single_bond_vals.m_pMatrix)->data();
		//double *sbfd = ((Eigen::MatrixXd*)single_bond_force_dervs.m_pMatrix)->data();
		const double *sbv = single_bond_vals.GetRawPointer_CM_Const();
		#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
			const float *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#else
			const double *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
		#endif
		const size_t sbv_y = (size_t)single_bond_vals.GetRows();
		const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];

		// Callers that only need the descriptor values and their norms (e.g. compute_b2_norm, which recomputes
		// the derivatives on demand) skip the force derivative loops below by zeroing their upper bound.
		const int n_derv_neighbors = with_force_dervs ? n_atom_neighbors : 0;

		#ifdef PK_XFLARE_LOWMEM

			CPKLAMatrixD force_dervs_block( inst );
			if (with_force_dervs) {
				#ifdef PK_OPT_RS
					force_dervs_block = CPKLAMatrixD::Unset( inst, n_atom_neighbors * 3, n_d );
				#else
					force_dervs_block = CPKLAMatrixD::Zero( inst, n_atom_neighbors * 3, n_d );
				#endif
			}

		#endif

		const int force_start = cumulative_neighbor_count[ atom ] * 3;
		int counter = 0; // n_d

		for (int n1 = 0; n1 < n_radial; n1++) {
			for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
				for (int l = 0; l < (lmax + 1); l++) {

					#ifdef PK_OPT_RS

						double a = 0;
						const int n1_l = n1 * n_harmonics + l * l;
						const int n2_l = n2 * n_harmonics + l * l;

						for (int m = 0; m < (2 * l + 1); m++)
							a += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbv[ (n2_l+m)+(atom)*sbv_y ];
							//single_bond_vals( n1_l+m,atom ) * single_bond_vals( n2_l+m,atom);

						B2_vals( atom, counter ) = a;

						// Store force derivatives.
						for (int n = 0; n < n_derv_neighbors; n++) {
							for (int comp = 0; comp < 3; comp++) {
								double b = 0;
								const int ind = force_start + n * 3 + comp;

								for (int m = 0; m < (2 * l + 1); m++)
									b += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
									     sbv[ (n2_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];

								#ifdef PK_XFLARE_LOWMEM
									// For LOWMEM we only fleetingly store the block required to compute the force_dot vector
									//force_dervs_block( n * 3 + comp, counter ) +=
									//	single_bond_vals( n1_l+m,atom ) * single_bond_force_dervs( ind, n2_l+m ) +
									//	single_bond_vals( n2_l+m,atom ) * single_bond_force_dervs( ind, n1_l+m );
									force_dervs_block( n * 3 + comp, counter ) = b;
								#else
									//B2_force_dervs( ind, counter ) +=
									//	single_bond_vals( n1_l+m,atom ) * single_bond_force_dervs( ind, n2_l+m ) +
									//	single_bond_vals( n2_l+m,atom ) * single_bond_force_dervs( ind, n1_l+m );
									B2_force_dervs( ind, counter ) = b;
								#endif

							} // comp
						} // n

					#else // Not PK_OPT_RS

						for (int m = 0; m < (2 * l + 1); m++) {

							const int n1_l = n1 * n_harmonics + l * l + m;
							const int n2_l = n2 * n_harmonics + l * l + m;

							B2_vals( atom, counter ) += single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n2_l );

							// Store force derivatives.
							for (int n = 0; n < n_derv_neighbors; n++) {
								for (int comp = 0; comp < 3; comp++) {

									const int ind = force_start + n * 3 + comp;

									#ifdef PK_XFLARE_LOWMEM
										// For LOWMEM we only fleetingly store the block required to compute the force_dot vector
										force_dervs_block( n * 3 + comp, counter ) +=
											single_bond_vals( atom, n1_l ) * single_bond_force_dervs( ind, n2_l ) +
											single_bond_vals( atom, n2_l ) * single_bond_force_dervs( ind, n1_l );
									#else
										B2_force_dervs( ind, counter ) +=
											single_bond_vals( atom, n1_l ) * single_bond_force_dervs( ind, n2_l ) +
											single_bond_vals( atom, n2_l ) * single_bond_force_dervs( ind, n1_l );
									#endif
								}
							} // neighbors
						} // m

					#endif

					counter++;
				} // l
			} // n2
		} // n1

		// Compute descriptor norm and force dot products.
		//B2_norms( atom ) = sqrt( inst.m_LA.DotP( B2_vals.GetRowVector( atom ), B2_vals.GetRowVector( atom ) ) );
		// MB 18.11.2026: Maybe slightly more efficient
		B2_norms( atom ) = B2_vals.GetRowNorm( atom );

		if (with_force_dervs && (n_atom_neighbors > 0)) {

			#ifdef PK_XFLARE_LOWMEM
				B2_force_dots.AssignSegment( inst.m_LA.MatVecMul( force_dervs_block, B2_vals.GetRowVector( atom ) ),
					n_atom_neighbors * 3, 0, force_start );
			#else
				B2_force_dots.AssignSegment(
					inst.m_LA.MatVecMul(
						B2_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ),
						B2_vals.GetRowVector( atom )
					),
					n_atom_neighbors * 3, 0, force_start
				);
			#endif
		}

	} // atom

	PK_TIMER_STOP_2B( inst, XFLARE_B2_compute_b2 );
}




void single_bond_multiple_cutoffs(
		CPKInstance & inst,
		CPKLAMatrixD & single_bond_vals,
		#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
			CPKLAMatrixF & force_dervs,
		#else
			CPKLAMatrixD & force_dervs,
		#endif
		CPKLAMatrixD & neighbor_coordinates,
		std::vector<int> & neighbor_count,
		std::vector<int> & cumulative_neighbor_count,
		std::vector<int> & neighbor_indices,
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
		std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
		int nos, int N, int lmax, const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps, /*const*/ CXF_Structure & structure,
		const CPKLAMatrixD & cutoffs
	) {

	PK_TIMER_START_2B( inst, XFLARE_B2_single_bond_mul_cut );

	const int n_atoms = structure.m_noa;
	const int n_neighbors = structure.m_n_neighbors;

	// Count atoms inside the descriptor cutoff.
	neighbor_count = std::vector<int>( n_atoms, 0 );
	std::vector<int> store_neighbors( n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		const int central_species = structure.m_species[ i ];
		for (int j = 0; j < i_neighbors; j++) {
			const int current_count = neighbor_count[ i ];
			const int neigh_index = rel_index + j;
			const int neighbor_species = structure.m_neighbor_species[ neigh_index ];
			const double rcut = cutoffs( central_species, neighbor_species );
			const double r = structure.m_relative_positions( neigh_index, 0 );
			// Check that atom is within descriptor cutoff.
			if (r <= rcut) {
				const int struc_index = structure.m_structure_indices[ neigh_index ];
				// Update neighbor list.
				store_neighbors[ rel_index + current_count ] = struc_index;
				neighbor_count[ i ]++;
			}
		}
	}

	// Count cumulative number of unique neighbors.
	cumulative_neighbor_count = std::vector<int>( n_atoms + 1, 0 );

	for (int i = 1; i < n_atoms + 1; i++)
		cumulative_neighbor_count[ i ] += cumulative_neighbor_count[ i - 1 ] + neighbor_count[ i - 1 ];

	// Record neighbor indices.
	const int bond_neighbors = cumulative_neighbor_count[ n_atoms ];
	neighbor_indices = std::vector<int>( bond_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = neighbor_count[ i ];
		const int ind1 = cumulative_neighbor_count[ i ];
		const int ind2 = structure.m_cumulative_neighbor_count[ i ];
		for (int j = 0; j < i_neighbors; j++)
			neighbor_indices[ ind1 + j ] = store_neighbors[ ind2 + j ];
	}

	// Initialize single bond arrays.
	const int number_of_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * number_of_harmonics;
	const int single_bond_size = no_bond_vals * nos;

	#ifdef PK_OPT_RS
		single_bond_vals = CPKLAMatrixD::Zero( inst, single_bond_size, n_atoms );
	#else
		single_bond_vals = CPKLAMatrixD::Zero( inst, n_atoms, single_bond_size );
	#endif

	#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
		force_dervs = CPKLAMatrixF::Zero( inst, bond_neighbors * 3, single_bond_size );
	#else
		force_dervs = CPKLAMatrixD::Zero( inst, bond_neighbors * 3, single_bond_size );
	#endif

	neighbor_coordinates = CPKLAMatrixD::Zero( inst, bond_neighbors, 3 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {

		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		const int central_species = structure.m_species[ i ];
		int neighbor_index = cumulative_neighbor_count[ i ];

		// Initialize radial hyperparameters.
		std::vector<double> new_radial_hyps = radial_hyps;

		// Initialize radial and spherical harmonic vectors.
		std::vector<double> g  = std::vector<double>( N, 0 );
		std::vector<double> gx = std::vector<double>( N, 0 );
		std::vector<double> gy = std::vector<double>( N, 0 );
		std::vector<double> gz = std::vector<double>( N, 0 );

		std::vector<double> h  = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hx = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hy = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hz = std::vector<double>( number_of_harmonics, 0 );

		int descriptor_counter;

		for (int j = 0; j < i_neighbors; j++) {

			const int neigh_index = rel_index + j;
			const int neighbor_species = structure.m_neighbor_species[ neigh_index ];
			const double rcut = cutoffs( central_species, neighbor_species );
			const double r = structure.m_relative_positions( neigh_index, 0 );

			if (r > rcut)
				continue; // Skip if outside cutoff.

			const double x = structure.m_relative_positions( neigh_index, 1 );
			const double y = structure.m_relative_positions( neigh_index, 2 );
			const double z = structure.m_relative_positions( neigh_index, 3 );
			const int s = structure.m_neighbor_species[ neigh_index ];

			// Reset the endpoint of the radial basis set.
			new_radial_hyps[ 1 ] = rcut;

			// Store neighbor coordinates.
			neighbor_coordinates( neighbor_index, 0 ) = x;
			neighbor_coordinates( neighbor_index, 1 ) = y;
			neighbor_coordinates( neighbor_index, 2 ) = z;

			// Compute radial basis values and spherical harmonics.
			calculate_radial( inst, g, gx, gy, gz, radial_function, cutoff_function, x, y, z, r,
				rcut, N, new_radial_hyps, cutoff_hyps );

			get_Y( inst, h, hx, hy, hz, x, y, z, lmax );

			// Store the products and their derivatives.
			descriptor_counter = s * no_bond_vals;

			for (int radial_counter = 0; radial_counter < N; radial_counter++) {

				// Retrieve radial values.
				const double g_val  = g [ radial_counter ];
				const double gx_val = gx[ radial_counter ];
				const double gy_val = gy[ radial_counter ];
				const double gz_val = gz[ radial_counter ];

				for (int angular_counter = 0; angular_counter < number_of_harmonics; angular_counter++) {

					// Compute single bond value.
					const double h_val = h[ angular_counter ];
					const double bond = g_val * h_val;

					// Calculate derivatives with the product rule.
					const double bond_x = gx_val * h_val + g_val * hx[ angular_counter ];
					const double bond_y = gy_val * h_val + g_val * hy[ angular_counter ];
					const double bond_z = gz_val * h_val + g_val * hz[ angular_counter ];

					// Update single bond arrays.
					#ifdef PK_OPT_RS
						single_bond_vals( descriptor_counter, i ) += bond;
					#else
						single_bond_vals( i, descriptor_counter ) += bond;
					#endif

					#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
						force_dervs( neighbor_index * 3,     descriptor_counter ) += (float)bond_x;
						force_dervs( neighbor_index * 3 + 1, descriptor_counter ) += (float)bond_y;
						force_dervs( neighbor_index * 3 + 2, descriptor_counter ) += (float)bond_z;
					#else
						force_dervs( neighbor_index * 3,     descriptor_counter ) += bond_x;
						force_dervs( neighbor_index * 3 + 1, descriptor_counter ) += bond_y;
						force_dervs( neighbor_index * 3 + 2, descriptor_counter ) += bond_z;
					#endif

					descriptor_counter++;
				}
			}

			neighbor_index++;
		}
	}


	if (structure.m_bStoreClusters) {

		structure.m_iaaaClusters.push_back( std::vector<std::vector<int> >( n_atoms ) );

		for (int i = 0; i < n_atoms; i++) {

			structure.m_iaaaClusters.back()[ i ].push_back( i );

			for (int j = 0; j < structure.m_neighbor_count[ i ]; j++) {

				const int neigh_index = structure.m_cumulative_neighbor_count[ i ] + j;
				const int neighbor_species = structure.m_neighbor_species[ neigh_index ];
				const double rcut = cutoffs( structure.m_species[ i ], neighbor_species );
				const double r = structure.m_relative_positions( neigh_index, 0 );

				if (r > rcut)
					continue; // Skip if outside cutoff.

				structure.m_iaaaClusters.back()[ i ].push_back( structure.m_structure_indices[ neigh_index ] );
			}
		}
	}


	PK_TIMER_STOP_2B( inst, XFLARE_B2_single_bond_mul_cut );
}




#ifdef UNUSED_CODE

// This function is deprecated and not used anymore !!
void compute_single_bond(
		CPKInstance & inst,
		CPKLAMatrixD & single_bond_vals, CPKLAMatrixD & force_dervs,
		CPKLAMatrixD & neighbor_coordinates,
		std::vector<int> & neighbor_count,
		std::vector<int> & cumulative_neighbor_count,
		std::vector<int> & neighbor_indices,
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
		std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
		int nos, int N, int lmax, const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps, const CXF_Structure & structure
	) {

	const int n_atoms = structure.m_noa;
	const int n_neighbors = structure.m_n_neighbors;

	// TODO: Make rcut an attribute of the descriptor calculator.
	const double rcut = radial_hyps[ 1 ];

	// Count atoms inside the descriptor cutoff.
	neighbor_count = std::vector<int>( n_atoms, 0 );
	std::vector<int> store_neighbors( n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		for (int j = 0; j < i_neighbors; j++) {
			const int current_count = neighbor_count[ i ];
			const int neigh_index = rel_index + j;
			const double r = structure.m_relative_positions( neigh_index, 0 );
			// Check that atom is within descriptor cutoff.
			if (r <= rcut) {
				const int struc_index = structure.m_structure_indices[ neigh_index ];
				// Update neighbor list.
				store_neighbors[ rel_index + current_count ] = struc_index;
				neighbor_count[ i ]++;
			}
		}
	}

	// Count cumulative number of unique neighbors.
	cumulative_neighbor_count = std::vector<int>( n_atoms + 1, 0 );
	for (int i = 1; i < n_atoms + 1; i++)
		cumulative_neighbor_count[ i ] += cumulative_neighbor_count[ i - 1 ] + neighbor_count[ i - 1 ];

	// Record neighbor indices.
	const int bond_neighbors = cumulative_neighbor_count[ n_atoms ];
	neighbor_indices = std::vector<int>( bond_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = neighbor_count[ i ];
		const int ind1 = cumulative_neighbor_count[ i ];
		const int ind2 = structure.m_cumulative_neighbor_count[ i ];
		for (int j = 0; j < i_neighbors; j++)
			neighbor_indices[ ind1 + j ] = store_neighbors[ ind2 + j ];
	}

	// Initialize single bond arrays.
	const int number_of_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * number_of_harmonics;
	const int single_bond_size = no_bond_vals * nos;

	#ifdef PK_OPT_RS
		single_bond_vals = CPKLAMatrixD::Zero( inst, single_bond_size, n_atoms );
	#else
		single_bond_vals = CPKLAMatrixD::Zero( inst, n_atoms, single_bond_size );
	#endif
	force_dervs = CPKLAMatrixD::Zero( inst, bond_neighbors * 3, single_bond_size );
	neighbor_coordinates = CPKLAMatrixD::Zero( inst, bond_neighbors, 3 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {

		const int i_neighbors = structure.m_neighbor_count[ i ];
		const int rel_index = structure.m_cumulative_neighbor_count[ i ];
		int neighbor_index = cumulative_neighbor_count[ i ];

		// Initialize radial and spherical harmonic vectors.
		std::vector<double> g  = std::vector<double>( N, 0 );
		std::vector<double> gx = std::vector<double>( N, 0 );
		std::vector<double> gy = std::vector<double>( N, 0 );
		std::vector<double> gz = std::vector<double>( N, 0 );

		std::vector<double> h  = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hx = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hy = std::vector<double>( number_of_harmonics, 0 );
		std::vector<double> hz = std::vector<double>( number_of_harmonics, 0 );

		int descriptor_counter;

		for (int j = 0; j < i_neighbors; j++) {

			const int neigh_index = rel_index + j;
			const double r = structure.m_relative_positions( neigh_index, 0 );

			if (r > rcut)
				continue; // Skip if outside cutoff.

			const double x = structure.m_relative_positions( neigh_index, 1 );
			const double y = structure.m_relative_positions( neigh_index, 2 );
			const double z = structure.m_relative_positions( neigh_index, 3 );
			const int s = structure.m_neighbor_species[ neigh_index ];

			// Store neighbor coordinates.
			neighbor_coordinates( neighbor_index, 0 ) = x;
			neighbor_coordinates( neighbor_index, 1 ) = y;
			neighbor_coordinates( neighbor_index, 2 ) = z;

			// Compute radial basis values and spherical harmonics.
			calculate_radial( inst, g, gx, gy, gz, radial_function, cutoff_function, x, y, z, r,
				rcut, N, radial_hyps, cutoff_hyps );

			get_Y( inst, h, hx, hy, hz, x, y, z, lmax );

			// Store the products and their derivatives.
			descriptor_counter = s * no_bond_vals;

			for (int radial_counter = 0; radial_counter < N; radial_counter++) {

				// Retrieve radial values.
				const double g_val  =  g[ radial_counter ];
				const double gx_val = gx[ radial_counter ];
				const double gy_val = gy[ radial_counter ];
				const double gz_val = gz[ radial_counter ];

				for (int angular_counter = 0; angular_counter < number_of_harmonics; angular_counter++) {

					// Compute single bond value.
					const double h_val = h[ angular_counter ];
					const double bond = g_val * h_val;

					// Calculate derivatives with the product rule.
					const double bond_x = gx_val * h_val + g_val * hx[ angular_counter ];
					const double bond_y = gy_val * h_val + g_val * hy[ angular_counter ];
					const double bond_z = gz_val * h_val + g_val * hz[ angular_counter ];

					// Update single bond arrays.
					#ifdef PK_OPT_RS
						single_bond_vals( descriptor_counter, i ) += bond;
					#else
						single_bond_vals( i, descriptor_counter ) += bond;
					#endif

					force_dervs( neighbor_index * 3,     descriptor_counter ) += bond_x;
					force_dervs( neighbor_index * 3 + 1, descriptor_counter ) += bond_y;
					force_dervs( neighbor_index * 3 + 2, descriptor_counter ) += bond_z;

					descriptor_counter++;
				}
			}

			neighbor_index++;
		}
	}
}

#endif




#ifdef PK_XFLARE_LOWMEM


#ifdef PK_OPT_RS
	#define MB_OPT_261102 // A further optimization on top of Robert's,
                          // it saves a few percent runtime in compute_force_dot()
	#define PK_OPT_OS     // OS 12.11.2026: Contract the env descriptors with the
                          // single bond values first in compute_force_dot()
#endif



#ifdef PK_OPT_OS


// OS 12.11.2026: Each B2 term is a product of two single bond values, so the env descriptors
// are contracted with the single bond values first and then with their force dervs, in chunks
// of atom environments that keep the work array small enough for the cache.
// The (n_d x n_neighbors*3) descriptor_force_dervs is never built.
CPKLAMatrixD CXF_B2::compute_force_dot(
		const CPKLAMatrixD & env_descriptors, const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dot );

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int N    = desc.m_descriptor_settings[ 1 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * n_harmonics;  // single bond values of one neighbor species
	const int n_envs = env_descriptors.GetRows();
	// Size of the work array per thread: half of one L2 cache was fastest, 256K if unknown
	static const int l2_bytes = GetL2CacheSize();  // read once per process
	const int chunk_bytes = (l2_bytes > 0) ? l2_bytes / 2 : 256 * 1024;

	// Environments per pass, a multiple of 8 for the vectorized loops
	int chunk = chunk_bytes / (n_radial * n_harmonics * (int)sizeof( double )) / 8 * 8;
	if (chunk < 8)
		chunk = 8;

	const int n_chunks = (n_envs + chunk - 1) / chunk;
	const int n_clusters = (int)desc.m_atom_indices[ species ].size();

	CPKLAMatrixD force_dot = CPKLAMatrixD::Unset( m_IN, n_envs, n_neighbors*3 );

	const double *envd = env_descriptors.GetRawPointer_CM_Const();
	const double *sbv = desc.m_single_bond_vals.GetRawPointer_CM_Const();
	#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
		const float *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif
	const size_t sbv_y = (size_t)desc.m_single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
	double *fd = force_dot.GetRawPointer_CM_RW();

	// Species and first row in force_dervs of every atom
	std::vector<int> atom_species( desc.m_n_atoms, 0 );
	std::vector<int> force_start( desc.m_n_atoms + 1, 0 );

	for (int ts = 0; ts < nos; ts++) {
		for (int ti = 0; ti < (int)desc.m_atom_indices[ ts ].size(); ti++) {
			atom_species[ desc.m_atom_indices[ ts ][ ti ] ] = ts;
			force_start[ desc.m_atom_indices[ ts ][ ti ] + 1 ] = desc.m_neighbor_counts[ ts ][ ti ] * 3;
		}
	}

	for (int i = 0; i < desc.m_n_atoms; i++)
		force_start[ i + 1 ] += force_start[ i ];

PK_PRAGMA_OMP( "omp parallel" )
	{
		std::vector<double> work( (size_t)n_radial * n_harmonics * chunk );  // single bond values x chunk

		// Chunk-major, so the threads share a chunk of env_descriptors,
		// and species with fewer atoms than threads still keep all threads busy
PK_PRAGMA_OMP( "omp for schedule(dynamic, 1)" )
		for (int it = 0; it < n_chunks * n_clusters; it++) {

			const int e0 = (it / n_clusters) * chunk;
			const int ne = (n_envs - e0 < chunk) ? (n_envs - e0) : chunk;
			const int cluster = it % n_clusters;
			const int atom = desc.m_atom_indices[ species ][ cluster ];
			const int col_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
			const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];
			const double *sbv_atom = sbv + (size_t)atom * sbv_y;

			if (col_counter + (n_atom_neighbors - 1) * 3 + 2 >= force_dot.GetCols()) {
				m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (n_atom_neighbors - 1) * 3 + 2, force_dot.GetCols() );
				PKABORT;
			}

			// std::fill() compiles to memset(), which is expected to be faster than loop-based initialization
			std::fill_n( work.begin(), (size_t)n_radial * n_harmonics * ne, 0.0 );

			// MB: Optimized the nested loop structure via Gemini 4 Pro
			//     Gave around 5% faster execution in this routine in my tests...
			#define PK_FORCE_DOT_LOOP_OPT

			#ifdef PK_FORCE_DOT_LOOP_OPT

				// OS: The results are identical to the original loop,
				//     but it is only about 2% faster in my tests...

				// MB: Re-introduced __restrict, as it helps the compiler and does not hurt.
				//     We should use this in all places in the code where applicable to help optimization.
				const double * __restrict col = envd + e0;

				for (int n1 = 0; n1 < n_radial; n1++) {

					const size_t base1 = (size_t)n1 * n_harmonics;

					// Diagonal case (n2 == n1)
					size_t lm = 0;
					for (int l = 0; l <= lmax; l++, col += n_envs) {
						for (int m = 0; m < 2 * l + 1; m++, lm++) {
							const size_t n1_l = base1 + lm;
							double * __restrict w1 = &work[ n1_l * ne ];
							const double a = 2.0 * sbv_atom[ n1_l ];
							for (int e = 0; e < ne; e++)
								w1[ e ] += a * col[ e ];
						} // for m
					} // for l

					// Off-diagonal cases (n2 > n1): w1 and w2 never alias
					for (int n2 = n1 + 1; n2 < n_radial; n2++) {
						const size_t base2 = (size_t)n2 * n_harmonics;
						lm = 0;
						for (int l = 0; l <= lmax; l++, col += n_envs) {
							for (int m = 0; m < 2 * l + 1; m++, lm++) {
								const size_t n1_l = base1 + lm;
								const size_t n2_l = base2 + lm;
								double * __restrict w1 = &work[ n1_l * ne ];
								double * __restrict w2 = &work[ n2_l * ne ];
								const double a1 = sbv_atom[ n1_l ];
								const double a2 = sbv_atom[ n2_l ];
								for (int e = 0; e < ne; e++) {
									w1[ e ] += a2 * col[ e ];
									w2[ e ] += a1 * col[ e ];
								}
							} // for m
						} // for l
					} // for n2

				} // for n1

			#else // Omid's original code - definitely keep for the readability

				// work( n2_l, e ) = sum_n1 env_descriptors( e, counter ) * single_bond_vals( atom, n1_l )
				// References to equations from Drautz PRB 99 014104 2019
				int counter = 0;  // descriptor, column of env_descriptors
				for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42
					for (int n2 = n1; n2 < n_radial; n2++) {
						for (int l = 0; l < (lmax + 1); l++) {
							const double * col = envd + (size_t)counter * n_envs + e0;
							for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
								const int n1_l = n1 * n_harmonics + l * l + m;
								const int n2_l = n2 * n_harmonics + l * l + m;
								double * w1 = &work[ (size_t)n1_l * ne ];
								if (n1 == n2) {
									const double a = 2.0 * sbv_atom[ n1_l ];
									for (int e = 0; e < ne; e++)
										w1[ e ] += a * col[ e ];
								} else {
									double * w2 = &work[ (size_t)n2_l * ne ];
									const double a1 = sbv_atom[ n1_l ];
									const double a2 = sbv_atom[ n2_l ];
									for (int e = 0; e < ne; e++) {
										w1[ e ] += a2 * col[ e ];
										w2[ e ] += a1 * col[ e ];
									}
								}
							}
							counter++;
						} // l
					} // n2
				} // n1

			#endif


			// force_dot( e, tcol ) = sum_k single_bond_force_dervs( ind, k ) * work( k, e )
			// force_dervs of a neighbor are zero outside the block of its species
			for (int n = 0; n < n_atom_neighbors; n++) {

				const int k0 = atom_species[ desc.m_neighbor_indices[ species ][ col_counter / 3 + n ] ] * no_bond_vals;
				const size_t ind = (size_t)force_start[ atom ] + n * 3;  // row of force_dervs

				for (int comp = 0; comp < 3; comp++) {

					const int tcol = col_counter + n * 3 + comp;  // column of force_dot
					double * out = fd + (size_t)tcol * n_envs + e0;

					for (int e = 0; e < ne; e++)
						out[ e ] = 0;

					for (int k = 0; k < no_bond_vals; k++) {
						const double c = sbfd[ ind + comp + (k0 + k) * sbfd_y ];
						const double * w = &work[ (size_t)(k0 + k) * ne ];
						for (int e = 0; e < ne; e++)
							out[ e ] += c * w[ e ];
					}
				} // force component
			} // neighbor
		} // chunk and cluster
	}

	PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

	return force_dot;
}


#else // not PK_OPT_OS


CPKLAMatrixD CXF_B2::compute_force_dot(
		const CPKLAMatrixD & env_descriptors, const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dot );

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int N    = desc.m_descriptor_settings[ 1 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	#ifdef LOWMEM_MATRIX

		// MB 18.09.2025: Replace many Matrix-Vector products by one Matrix-Matrix product.
		// Faster, but slightly more (local) memory usage.

		#ifdef PK_OPT_RS // GetRawPointer_CM_Const
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_d, n_neighbors*3 );
			//double *sbv = ((Eigen::MatrixXd*)desc.single_bond_vals.m_pMatrix)->data();
			//double *sbfd = ((Eigen::MatrixXd*)desc.single_bond_force_dervs.m_pMatrix)->data();
			const double *sbv = desc.m_single_bond_vals.GetRawPointer_CM_Const();
			#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
				const float *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			#else
				const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
			#endif
			const size_t sbv_y = (size_t)desc.m_single_bond_vals.GetRows();
			const size_t sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
			//double *dfd = ((Eigen::MatrixXd*)descriptor_force_dervs.m_pMatrix)->data();
			double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
			const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();
		#else
			CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Zero( m_IN, n_d, n_neighbors*3 );
		#endif

		//if (static_cast<size_t>( n_d ) * n_neighbors * 3 > static_cast<size_t>( m_IN.m_iLowMemMaxLocal ))
		//	m_IN.m_iLowMemMaxLocal = static_cast<int>( static_cast<size_t>( n_d ) * n_neighbors * 3 );

PK_PRAGMA_OMP( "omp parallel for" )
		for (int cluster = 0; cluster < (int)desc.m_atom_indices[ species ].size(); cluster++) {

			const int atom = desc.m_atom_indices[ species ][ cluster ];
			const int col_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
			const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];

			#if defined(PK_OPT_RS) && defined(MB_OPT_261102) // MB 02.11.2026: A further optimization try
				const int atom_sbv_y = atom * (int)sbv_y;
			#endif

			int force_start = 0;
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.m_atom_indices[ ts ].size();ti++)
					if (desc.m_atom_indices[ ts ][ ti ] < atom)
						force_start += desc.m_neighbor_counts[ ts ][ ti ] * 3;

			if (col_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetCols()) {
				m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
					col_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetCols() );
				PKABORT;
			}

			for (int n = 0; n < n_atom_neighbors; n++) {
				for (int comp = 0; comp < 3; comp++) {

					const int ind = force_start + n * 3 + comp;  // row of force_dervs
					//m_IN.pkiprintf( "XFLARE_B2_compute_force_dot %d %d %d %d\n",species,cluster,atom,ind);
					const int tcol = col_counter + n * 3 + comp;  // column of descriptor_force_dervs

					#if defined(PK_OPT_RS) && defined(MB_OPT_261102) // MB 02.11.2026: A further optimization try
						int counter = tcol*(int)dfd_y;  // descriptor, column of force_dervs
					#else 
						int counter = 0;  // descriptor, column of force_dervs
					#endif

					// References to equations from Drautz PRB 99 014104 2019
					for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
						for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
							for (int l = 0; l < (lmax + 1); l++) {
								#ifdef PK_OPT_RS
									const int n1_l = n1 * n_harmonics + l * l;
									const int n2_l = n2 * n_harmonics + l * l;
									#ifdef MB_OPT_261102 // MB 02.11.2026: A further optimization try
										dfd[ counter ] = 0;
										const int mmax = 2 * l + 1;
										int tidx1 = n1_l+atom_sbv_y;
										int tidx2 = n2_l+atom_sbv_y;
										int tidx3 = ind+n2_l*(int)sbfd_y;
										int tidx4 = ind+n1_l*(int)sbfd_y;
										for (int m = 0; m < mmax; m++) {  // Eq. 41
											dfd[ counter ] += sbv[ tidx1 ] * sbfd[ tidx3 ] + sbv[ tidx2 ] * sbfd[ tidx4 ];
											tidx1++;
											tidx2++;
											tidx3 += (int)sbfd_y;
											tidx4 += (int)sbfd_y;
										}
									#else // Robert's original optimized code
										double a = 0;  //descriptor_force_dervs( counter, tcol );
										for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
											//a += desc.single_bond_vals( atom, n1_l+m ) * desc.single_bond_force_dervs( ind, n2_l+m ) +
											//     desc.single_bond_vals( atom, n2_l+m ) * desc.single_bond_force_dervs( ind, n1_l+m );
											//a += sbv[ atom+(n1_l+m)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
											//     sbv[ atom+(n2_l+m)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];
											a += sbv[ (n1_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
												 sbv[ (n2_l+m)+(atom)*sbv_y ] * sbfd[ ind+(n1_l+m)*sbfd_y ];
										}
										//descriptor_force_dervs( counter, tcol ) = a;
										dfd[ counter+tcol*dfd_y ] = a;
									#endif
								#else // Not PK_OPT_RS
									int n1_l = n1 * n_harmonics + l * l;
									int n2_l = n2 * n_harmonics + l * l;
									for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
										descriptor_force_dervs( counter, tcol ) +=
											desc.m_single_bond_vals( atom, n1_l ) * desc.m_single_bond_force_dervs( ind, n2_l ) +
											desc.m_single_bond_vals( atom, n2_l ) * desc.m_single_bond_force_dervs( ind, n1_l );
										n1_l++;
										n2_l++;
									} // descriptor
								#endif
								counter++;
							} // l
						} // n2
					} // n1
				} // force component
			} // neighbor

			//m_IN.pkiprintf( "XFLARE_B2_compute_force_dot end %d %d %f\n",species, cluster,omp_get_wtime()-t0);

		} // cluster

		const CPKLAMatrixD force_dot = LA_MatMatMul( env_descriptors, descriptor_force_dervs );

		//usage.Report();

		PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

		return force_dot;

	#else // not LOWMEM_MATRIX *********************************************************************************************************

		#define MB_NEXT_TRY

		#ifdef MB_NEXT_TRY

			CPKLAMatrixD force_dot = CPKLAMatrixD::Zero( m_IN, env_descriptors.GetRows(), n_neighbors*3 );

PK_PRAGMA_OMP( "omp parallel for" )
			for (int cluster = 0; cluster < (int)desc.m_atom_indices[ species ].size(); cluster++) {

				const int atom = desc.m_atom_indices[ species ][ cluster ];
				int col_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;

				int force_start = 0;
				for (int ts=0;ts<nos;ts++)
					for (int ti=0;ti<(int)desc.m_atom_indices[ ts ].size();ti++)
						if (desc.m_atom_indices[ ts ][ ti ] < atom)
							force_start += desc.m_neighbor_counts[ ts ][ ti ] * 3;

				for (int n = 0; n < desc.m_neighbor_counts[ species ][ cluster ]; n++) {

					for (int comp = 0; comp < 3; comp++) {

						const int ind = force_start + n * 3 + comp;  // row of force_dervs
						int counter = 0;  // descriptor, column of force_dervs
						CPKLAVectorD descriptor_force_dervs_row = CPKLAVectorD::Zero( m_IN, n_d );

						// References to equations from Drautz PRB 99 014104 2019
						for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
							for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
								for (int l = 0; l < (lmax + 1); l++) {
									for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
										const int n1_l = n1 * n_harmonics + l * l + m;
										const int n2_l = n2 * n_harmonics + l * l + m;
										descriptor_force_dervs_row( counter ) +=
											desc.m_single_bond_vals( atom, n1_l ) * desc.m_single_bond_force_dervs( ind, n2_l ) +
											desc.m_single_bond_vals( atom, n2_l ) * desc.m_single_bond_force_dervs( ind, n1_l );
									} // descriptor
									counter++;
								} // l
							} // n2
						} // n1

						force_dot.AssignColumn( LA_MatVecMul( env_descriptors, descriptor_force_dervs_row ),
							col_counter + n * 3 + comp );

					} // force component

				} // neighbor

			} // cluster

			PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

			return force_dot;

		#else

			// Hossam's original LOWMEM implementation

			const int n_atoms = desc.n_atoms;

			CPKLAMatrixD force_dot = CPKLAMatrixD::Zero( env_descriptors.GetRows(), n_neighbors*3 );

PK_PRAGMA_OMP( "omp parallel for" )
			for (int atom = 0; atom < n_atoms; atom++) {

				if (species != str.species[ atom ])
					continue;

				int col_counter = 0;

				for (int atom_i=0; atom_i < atom; atom_i++)
					if (str.species[ atom_i ] == species)
						col_counter += str.neighbor_count[ atom_i ] * 3;

				const int force_start = str.cumulative_neighbor_count[ atom ] * 3;

				if (col_counter + (str.neighbor_count[ atom ]-1)*3 + 2 >= force_dot.GetCols()) {
					m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dot(): Error: Column index out of range (%d/%d).\n\n",
						col_counter + (str.neighbor_count[ atom ]-1)*3 + 2, force_dot.GetCols() );
					PKABORT;
				}

				for (int n = 0; n < str.neighbor_count[ atom ]; n++) {

					for (int comp = 0; comp < 3; comp++) {

						const int ind = force_start + n * 3 + comp;  // row of force_dervs
						int counter = 0;  // descriptor, column of force_dervs
						CPKLAVectorD descriptor_force_dervs_row = CPKLAVectorD::Zero( n_d );

						// References to equations from Drautz PRB 99 014104 2019
						for (int n1 = 0; n1 < n_radial; n1++) {  // Eq. 42, giving n_d ~ n_radial**2 * lmax+1
							for (int n2 = n1; n2 < n_radial; n2++) {  // can be simplified
								for (int l = 0; l < (lmax + 1); l++) {
									for (int m = 0; m < (2 * l + 1); m++) {  // Eq. 41
										const int n1_l = n1 * n_harmonics + l * l + m;
										const int n2_l = n2 * n_harmonics + l * l + m;
										descriptor_force_dervs_row( counter ) +=
											desc.single_bond_vals( atom, n1_l ) * desc.single_bond_force_dervs( ind, n2_l ) +
											desc.single_bond_vals( atom, n2_l ) * desc.single_bond_force_dervs( ind, n1_l );
									} // descriptor
									counter++;
								} // l
							} // n2
						} // n1

						force_dot.AssignColumn( PK_MatVecMul( env_descriptors, descriptor_force_dervs_row ),
							col_counter + n * 3 + comp );

					} // force component

				} // neighbor

			} // cluster

			PK_TIMER_STOP_2( XFLARE_B2_compute_force_dot );

			return force_dot;

		#endif

	#endif
}


#endif // PK_OPT_OS




/**
 * @brief Reconstructs the local force derivative matrix for a specific atomic species.
 *
 * Generates a temporary matrix containing the spatial derivatives of the B2 descriptors
 * with respect to the coordinates of all neighboring atoms.
 *
 * @param desc    The DescriptorValues object.
 * @param species The central atom species currently being evaluated.
 *
 * @return CPKLAMatrixD The force derivative matrix for the specified species as
 * (Forces [n_neighbors * 3] x Descriptors [n_d]).
 */
#ifdef PK_OPT_OS


// OS 19.11.2026: As in compute_force_dot(), the force dervs of a neighbor are zero outside
// the block of its species, so only the terms with force dervs in that block are summed.
CPKLAMatrixD CXF_B2::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_compute_force_dervs );

	const int nos  = desc.m_descriptor_settings[ 0 ];
	const int N    = desc.m_descriptor_settings[ 1 ];
	const int lmax = desc.m_descriptor_settings[ 2 ];
	const int n_neighbors = desc.m_n_neighbors_by_type[ species ];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);
	const int n_clusters = (int)desc.m_atom_indices[ species ].size();

	CPKLAMatrixD descriptor_force_dervs = CPKLAMatrixD::Unset( m_IN, n_neighbors*3, n_d ); // (forces x features)

	const double *sbv = desc.m_single_bond_vals.GetRawPointer_CM_Const();
	#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
		const float *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const double *sbfd = desc.m_single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif
	const size_t sbv_y = (size_t)desc.m_single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)desc.m_single_bond_force_dervs.GetRows();
	double *dfd = descriptor_force_dervs.GetRawPointer_CM_RW();
	const size_t dfd_y = (size_t)descriptor_force_dervs.GetRows();

	// Species and first row in force_dervs of every atom
	std::vector<int> atom_species( desc.m_n_atoms, 0 );
	std::vector<int> force_start( desc.m_n_atoms + 1, 0 );

	for (int ts = 0; ts < nos; ts++) {
		for (int ti = 0; ti < (int)desc.m_atom_indices[ ts ].size(); ti++) {
			atom_species[ desc.m_atom_indices[ ts ][ ti ] ] = ts;
			force_start[ desc.m_atom_indices[ ts ][ ti ] + 1 ] = desc.m_neighbor_counts[ ts ][ ti ] * 3;
		}
	}

	for (int i = 0; i < desc.m_n_atoms; i++)
		force_start[ i + 1 ] += force_start[ i ];

	// One item per cluster and n1: its columns of descriptor_force_dervs stay in cache,
	// and species with fewer atoms than threads still keep all threads busy
PK_PRAGMA_OMP( "omp parallel for schedule(dynamic, 1)" )
	for (int it = 0; it < n_clusters * n_radial; it++) {

		const int cluster = it / n_radial;
		const int n1 = it % n_radial;
		const int atom = desc.m_atom_indices[ species ][ cluster ];
		const int row_counter = desc.m_cumulative_neighbor_counts[ species ][ cluster ] * 3;
		const int n_atom_neighbors = desc.m_neighbor_counts[ species ][ cluster ];
		const double *sbv_atom = sbv + (size_t)atom * sbv_y;

		if (row_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetRows()) {
			m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dervs(): Error: Row index out of range (%d/%d).\n\n",
				row_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetRows() );
			PKABORT;
		}

		// Columns (n1, n2 >= n1, l) of this item, the first one is counter0
		const int counter0 = (n1 * n_radial - n1 * (n1 - 1) / 2) * (lmax + 1);
		const int n_cols = (n_radial - n1) * (lmax + 1);

		for (int c = 0; c < n_cols; c++)
			std::fill_n( dfd + (size_t)(counter0 + c) * dfd_y + row_counter, n_atom_neighbors * 3, 0.0 );

		for (int n = 0; n < n_atom_neighbors; n++) {

			const int t = atom_species[ desc.m_neighbor_indices[ species ][ row_counter / 3 + n ] ];
			const bool f1 = (n1 / N == t);  // force dervs at n1 are nonzero
			const size_t ind = (size_t)force_start[ atom ] + n * 3;  // row of force_dervs

			for (int n2 = n1; n2 < n_radial; n2++) {

				const bool f2 = (n2 / N == t);  // force dervs at n2 are nonzero
				if (!f1 && !f2)
					continue;

				for (int l = 0; l < (lmax + 1); l++) {

					const int n1_l = n1 * n_harmonics + l * l;
					const int n2_l = n2 * n_harmonics + l * l;
					const int n_m  = 2 * l + 1;
					const int counter = counter0 + (n2 - n1) * (lmax + 1) + l;  // column of descriptor_force_dervs
					double *out = dfd + (size_t)counter * dfd_y + row_counter + n * 3;

					for (int comp = 0; comp < 3; comp++) {

						double a = 0;

						if (f1 && f2) {
							for (int m = 0; m < n_m; m++)
								a += sbv_atom[ n1_l + m ] * sbfd[ ind + comp + (n2_l + m) * sbfd_y ] +
									 sbv_atom[ n2_l + m ] * sbfd[ ind + comp + (n1_l + m) * sbfd_y ];
						} else if (f2) {
							for (int m = 0; m < n_m; m++)
								a += sbv_atom[ n1_l + m ] * sbfd[ ind + comp + (n2_l + m) * sbfd_y ];
						} else {
							for (int m = 0; m < n_m; m++)
								a += sbv_atom[ n2_l + m ] * sbfd[ ind + comp + (n1_l + m) * sbfd_y ];
						}

						out[ comp ] = a;
					} // force component
				} // l
			} // n2
		} // neighbor
	} // cluster and n1

	PK_TIMER_STOP_2( XFLARE_B2_compute_force_dervs );

	return descriptor_force_dervs;
}


#else // not PK_OPT_OS


CPKLAMatrixD CXF_B2::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	#ifdef LOWMEM_MATRIX

		PK_TIMER_START_2( XFLARE_B2_compute_force_dervs );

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
			#ifdef PK_XFLARE_FORCE_DERVS_SP // Store force_dervs in single precision?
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
			for (int ts=0;ts<nos;ts++)
				for (int ti=0;ti<(int)desc.m_atom_indices[ ts ].size();ti++)
					if (desc.m_atom_indices[ ts ][ ti ] < atom)
						force_start += desc.m_neighbor_counts[ ts ][ ti ] * 3;

			if (row_counter + (n_atom_neighbors - 1) * 3 + 2 >= descriptor_force_dervs.GetRows()) {
				m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dervs(): Error: Row index out of range (%d/%d).\n\n",
					row_counter + (n_atom_neighbors - 1) * 3 + 2, descriptor_force_dervs.GetRows() );
				PKABORT;
			}

			int counter = 0;

			for (int n1 = 0; n1 < n_radial; n1++) {
				for (int n2 = n1; n2 < n_radial; n2++) {
					for (int l = 0; l < (lmax + 1); l++) {

						const int n1_l = n1 * n_harmonics + l * l;
						const int n2_l = n2 * n_harmonics + l * l;
						const int n_m  = 2 * l + 1;

						#ifdef PK_OPT_RS
							const double *sbv1 = sbv + n1_l + atom * sbv_y;
							const double *sbv2 = sbv + n2_l + atom * sbv_y;
						#endif

						for (int n = 0; n < n_atom_neighbors; n++) {
							for (int comp = 0; comp < 3; comp++) {

								const int ind  = force_start + n * 3 + comp;  // row of force_dervs
								const int trow = row_counter + n * 3 + comp;  // row of descriptor_force_dervs

								double a = 0;

								#ifdef PK_OPT_RS
									for (int m = 0; m < n_m; m++)
										a += sbv1[ m ] * sbfd[ ind+(n2_l+m)*sbfd_y ] +
											 sbv2[ m ] * sbfd[ ind+(n1_l+m)*sbfd_y ];

									dfd[ trow + counter * dfd_y ] = a;
								#else
									for (int m = 0; m < n_m; m++)
										a += desc.m_single_bond_vals( atom, n1_l + m ) * desc.m_single_bond_force_dervs( ind, n2_l + m ) +
											 desc.m_single_bond_vals( atom, n2_l + m ) * desc.m_single_bond_force_dervs( ind, n1_l + m );

									descriptor_force_dervs( trow, counter ) = a;
								#endif

							} // force component
						} // neighbor

						counter++;
					} // l
				} // n2
			} // n1

		} // cluster

		PK_TIMER_STOP_2( XFLARE_B2_compute_force_dervs );

		return descriptor_force_dervs;

	#else // not LOWMEM_MATRIX

		UNUSED( desc ); UNUSED( species );

		m_IN.pkiprintf_err( "\nCXF_B2::compute_force_dervs: Error: The non-LOWMEM_MATRIX path is not implemented.\n\n" );
		PKABORT;

	#endif
}


#endif // PK_OPT_OS


#endif




// END  #ifdef PK_BUILD_xxx
#endif


