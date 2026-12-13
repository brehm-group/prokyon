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
#include <numeric>




CXF_B2_Simple::CXF_B2_Simple( CPKInstance & inst ) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_agnesi_params( inst ) {

	m_descriptor_name = "B2_Simple";
}




CXF_B2_Simple::CXF_B2_Simple(
		CPKInstance & inst,
		const std::string & radial_basis,
		const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_agnesi_params( inst ) {

	m_descriptor_name = "B2_Simple";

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

	m_nbas_rad.assign( n_species, descriptor_settings[ 1 ] );
}




CXF_B2_Simple::CXF_B2_Simple(
		CPKInstance & inst,
		const std::string & radial_basis,
		const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKLAMatrixD & cutoffs,
		const std::vector<int> & nbas_rad
	) : CXF_Descriptor( inst ), m_cutoffs( inst ), m_agnesi_params( inst ) {

	m_descriptor_name = "B2_Simple";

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

	if (nbas_rad.empty())
		m_nbas_rad.assign( descriptor_settings[ 0 ], descriptor_settings[ 1 ] );
	else {
		validate_nbas_rad( nbas_rad, descriptor_settings[ 0 ], m_descriptor_name.c_str() );
		m_nbas_rad = nbas_rad;
	}
}




double CXF_B2_Simple::max_cutoff() const {

	return ::max_cutoff( m_cutoffs );
}




void CXF_B2_Simple::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// The file format has no place for r0, p, and q
	if (m_agnesi_params.enabled) {
		m_IN.pkiprintf_err( "\nCXF_B2_Simple::write_to_file(): Error: Mapping is not implemented for the Agnesi radial basis.\n\n" );
		PKABORT;
	}

	// The file format has one radial basis size for all species
	for (int s = 0; s < (int)m_nbas_rad.size(); s++) {
		if (m_nbas_rad[ s ] != m_descriptor_settings[ 1 ]) {
			m_IN.pkiprintf_err( "\nCXF_B2_Simple::write_to_file(): Error: Mapping is not implemented for per-species radial basis sizes.\n\n" );
			PKABORT;
		}
	}

	// Report radial basis set.
	coeff_file << m_radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = m_descriptor_settings[ 0 ];
	const int n_max     = m_descriptor_settings[ 1 ];
	const int l_max     = m_descriptor_settings[ 2 ];

	coeff_file << n_species << " " << n_max << " " << l_max << " ";
	coeff_file << coeff_size << "\n";
	coeff_file << m_cutoff_function << "\n";

	// Report cutoff to 2 decimal places.
	coeff_file << std::fixed << std::setprecision( 2 );
	for (int i = 0; i < n_species; i ++)
		for (int j = 0; j < n_species; j ++)
			coeff_file << m_cutoffs( i, j ) << " ";

	coeff_file << "\n";
}




CXF_DescriptorValues CXF_B2_Simple::compute_struc( CXF_Structure & structure ) {

	PK_TIMER_START_2( XFLARE_B2_Simple_compute_struc );

	// Initialize descriptor values.
	CXF_DescriptorValues desc = CXF_DescriptorValues( m_IN, this );

	// Compute single bond values.
	CPKLAMatrixD neighbor_coords( m_IN );
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos  = m_descriptor_settings[ 0 ];
	const int lmax = m_descriptor_settings[ 2 ];
	const int n_radial = std::accumulate( m_nbas_rad.begin(), m_nbas_rad.end(), 0 );

	CPKLAMatrixD single_bond_vals( m_IN );

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> force_dervs( m_IN );
	#else
		CPKLAMatrixD force_dervs( m_IN );
	#endif

	single_bond_multiple_cutoffs(
		m_IN,
		single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, m_radial_pointer,
		m_cutoff_pointer, nos, m_nbas_rad, lmax, m_radial_hyps, m_cutoff_hyps, structure,
		m_cutoffs, m_agnesi_params
	);

	// Compute descriptor values.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> B2_vals( m_IN );
	#else
		CPKLAMatrixD B2_vals( m_IN );
	#endif
	CPKLAMatrixD B2_force_dervs( m_IN );
	CPKLAVectorD B2_norms( m_IN ), B2_force_dots( m_IN );

	compute_b2_simple(
		m_IN,
		B2_vals, B2_force_dervs, B2_norms, B2_force_dots,
		single_bond_vals, force_dervs, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, n_radial, lmax
	);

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

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			desc.m_descriptors.push_back( CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Zero( m_IN, n_s, n_d,
				(CPKMemLogID)PK_MEMLOG_LPMAT_DESCVALS_descriptors ) );
		#else
			desc.m_descriptors.push_back( CPKLAMatrixD::Zero( m_IN, n_s, n_d,
				(CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_descriptors ) );
		#endif

		// Unset rather than Zero: the assignment loop below covers every row of this matrix
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			desc.m_descriptor_force_dervs.push_back( CPKLAMatrixCustom<CPKCustomFloat_ForceDervs>::Unset( m_IN, n_neigh * 3, n_d,
				(CPKMemLogID)PK_MEMLOG_LPMAT_DESCVALS_desc_force_dervs ) );
		#else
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

		desc.m_descriptor_force_dervs[ s ].AssignBlock( B2_force_dervs, n_neigh * 3, n_d, cum_neigh * 3, 0, n_count * 3, 0 );

		desc.m_neighbor_coordinates[ s ].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );
		desc.m_descriptor_norms[ s ]( s_count ) = B2_norms( i );
		desc.m_descriptor_force_dots[ s ].AssignSegment( B2_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.m_neighbor_counts[ s ][ s_count ] = n_neigh;
		desc.m_cumulative_neighbor_counts[ s ][ s_count ] = n_count;
		desc.m_atom_indices[ s ][ s_count ] = i;

		for (int z=0;z<n_neigh;z++)
			desc.m_neighbor_indices[ s ][ n_count+z ] = descriptor_indices[ cum_neigh+z ];
	}

	PK_TIMER_STOP_2( XFLARE_B2_Simple_compute_struc );

	return desc;
}




void compute_b2_simple(
		CPKInstance & inst,
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			CPKLAMatrixCustom<CPKCustomFloat_DescVals> & B2_vals,
		#else
			CPKLAMatrixD & B2_vals,
		#endif
		CPKLAMatrixD & B2_force_dervs,
		CPKLAVectorD & B2_norms,
		CPKLAVectorD & B2_force_dots,
		const CPKLAMatrixD & single_bond_vals,
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			const CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & single_bond_force_dervs,
		#else
			const CPKLAMatrixD & single_bond_force_dervs,
		#endif
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		int n_radial, int lmax
	) {

	UNUSED(descriptor_indices);

	PK_TIMER_START_2B( inst, XFLARE_B2_Simple_comp_b2_simple );

	const int n_atoms = single_bond_vals.GetCols();

	const int n_neighbors = cumulative_neighbor_count[ n_atoms ];
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = n_radial * (lmax + 1);

	// Initialize arrays.
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		B2_vals = CPKLAMatrixCustom<CPKCustomFloat_DescVals>::Unset( inst, n_atoms, n_d );
	#else
		B2_vals = CPKLAMatrixD::Unset( inst, n_atoms, n_d );
	#endif

	B2_norms = CPKLAVectorD::Zero( inst, n_atoms );
	B2_force_dots  = CPKLAVectorD::Zero( inst, n_neighbors * 3 );
	B2_force_dervs = CPKLAMatrixD::Zero( inst, n_neighbors * 3, n_d );


	const double *sbv = single_bond_vals.GetRawPointer_CM_Const();
	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		const CPKCustomFloat_ForceDervs *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
	#else
		const double *sbfd = single_bond_force_dervs.GetRawPointer_CM_Const();
	#endif
	const size_t sbv_y = (size_t)single_bond_vals.GetRows();
	const size_t sbfd_y = (size_t)single_bond_force_dervs.GetRows();

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[ atom ];

		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			// Full-precision row of this atom, one per thread
			CPKLAVectorD B2_row = CPKLAVectorD::Unset( inst, n_d );
		#endif

		const int force_start = cumulative_neighbor_count[ atom ] * 3;
		int counter = 0;

		for (int n1 = 0; n1 < n_radial; n1++) {
			for (int l = 0; l < (lmax + 1); l++) {

				const int n1_l = n1 * n_harmonics + l * l;
				double a = 0;

				// Store descriptor value
				for (int m = 0; m < (2 * l + 1); m++)
					a += sbv[ (n1_l + m) + atom * sbv_y ] * sbv[ (n1_l + m) + atom * sbv_y ];

				#ifdef PK_XFLARE_LOWPREC_DESC_VALS
					B2_row( counter ) = a;
				#else
					B2_vals( atom, counter ) = a;
				#endif

				// Store force derivatives
				for (int n = 0; n < n_atom_neighbors; n++) {
					for (int comp = 0; comp < 3; comp++) {
						double b = 0;
						const int ind = force_start + n * 3 + comp;

						for (int m = 0; m < (2 * l + 1); m++)
							#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
								b += 2 * sbv[ (n1_l + m) + atom * sbv_y ] * (double)sbfd[ ind + (n1_l + m) * sbfd_y ];
							#else
								b += 2 * sbv[ (n1_l + m) + atom * sbv_y ] * sbfd[ ind + (n1_l + m) * sbfd_y ];
							#endif

						B2_force_dervs( ind, counter ) = b;
					}
				}

				counter++;
			}
		}


		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			// Pack the full-precision row into the lower-precision matrix
			for (int k=0;k<n_d;k++)
				B2_vals( atom, k ).store( B2_row( k ) );
		#endif


		// Compute descriptor norm and force dot products.
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			B2_norms( atom ) = B2_row.GetNorm();
		#else
			B2_norms( atom ) = sqrt( inst.m_LA.DotP( B2_vals.GetRowVector( atom ), B2_vals.GetRowVector( atom ) ) );
		#endif

		if (n_atom_neighbors > 0) {
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				B2_force_dots.AssignSegment(
					inst.m_LA.MatVecMul(
						B2_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ),
						B2_row
					),
					n_atom_neighbors * 3, 0, force_start );
			#else
				B2_force_dots.AssignSegment(
					inst.m_LA.MatVecMul(
						B2_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d ),
						B2_vals.GetRowVector( atom )
					),
					n_atom_neighbors * 3, 0, force_start );
			#endif
		}

	}

	PK_TIMER_STOP_2B( inst, XFLARE_B2_Simple_comp_b2_simple );
}






#ifdef PK_XFLARE_LOWMEM


CPKLAMatrixD CXF_B2_Simple::compute_force_dot(
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
		#else
			const CPKLAMatrixD & env_descriptors,
		#endif
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_Simple_comp_force_dot );

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		const CPKLAMatrixD force_dervs = desc.m_descriptor_force_dervs[ species ].ToMatrixD();
	#else
		const CPKLAMatrixD & force_dervs = desc.m_descriptor_force_dervs[ species ];
	#endif

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		const CPKLAMatrixD force_dot = LA_MatMatMul_NT_Custom( env_descriptors, force_dervs );
	#else
		const CPKLAMatrixD force_dot = LA_MatMatMul_NT( env_descriptors, force_dervs );
	#endif

	PK_TIMER_STOP_2( XFLARE_B2_Simple_comp_force_dot );

	return force_dot;
}




CPKLAMatrixD CXF_B2_Simple::compute_force_dervs(
		const CXF_DescriptorValues & desc, const int species
	) {

	PK_TIMER_START_2( XFLARE_B2_Simple_comp_force_dervs );

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		const CPKLAMatrixD descriptor_force_dervs = desc.m_descriptor_force_dervs[ species ].ToMatrixD();
	#else
		const CPKLAMatrixD descriptor_force_dervs = desc.m_descriptor_force_dervs[ species ];
	#endif

	PK_TIMER_STOP_2( XFLARE_B2_Simple_comp_force_dervs );

	return descriptor_force_dervs;
}


#endif // PK_XFLARE_LOWMEM




void CXF_B2_Simple::init_agnesi() {

	// This call has now moved directly into pk_model_xflare_input.cpp
	//m_agnesi_params.Init( r0_mat, m_cutoffs, p, q, m_descriptor_name.c_str() );
	m_radial_basis = "chebyshev_agnesi"; // Keeps the string member in sync
	m_radial_pointer = chebyshev_agnesi;
}




// END  #ifdef PK_BUILD_xxx
#endif


