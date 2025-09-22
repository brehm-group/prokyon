

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include "b2.h"
#include "../cutoffs.h"
#include "../descriptors/descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "../y_grad.h"
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>

#include "../debugprint.h"




B2::B2() {
}



B2::B2(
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
	const int n_species = descriptor_settings[0];
	const double cutoff_val = radial_hyps[1];
	cutoffs = CPKMatrixD::Constant( n_species, n_species, cutoff_val );
}



B2::B2(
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



void B2::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// Report radial basis set.
	coeff_file << radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = descriptor_settings[0];
	const int n_max = descriptor_settings[1];
	const int l_max = descriptor_settings[2];
	//double cutoff = radial_hyps[1];

	coeff_file << n_species << " " << n_max << " " << l_max << " ";
	coeff_file << coeff_size << "\n";
	coeff_file << cutoff_function << "\n";

	// Report cutoffs to 2 decimal places.
	coeff_file << std::fixed << std::setprecision(2);
	for (int i = 0; i < n_species; i ++)
		for (int j = 0; j < n_species; j ++)
			coeff_file << cutoffs(i, j) << " ";

	coeff_file << "\n";
}



DescriptorValues B2::compute_struc( Structure & structure ) {

	PK_TIMER_START_3( FLARE_B2_compute_struc );

	// Initialize descriptor values.
	DescriptorValues desc = DescriptorValues();

#ifdef PK_FLARE_LOWMEM
	desc.descriptor_settings = descriptor_settings;
#endif

	CPKMatrixD single_bond_vals, force_dervs;

	CPKMatrixD neighbor_coords;
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos = descriptor_settings[0];
	const int N = descriptor_settings[1];
	const int lmax = descriptor_settings[2];

	single_bond_multiple_cutoffs(
		single_bond_vals, force_dervs, neighbor_coords, unique_neighbor_count,
		cumulative_neighbor_count, descriptor_indices, radial_pointer,
		cutoff_pointer, nos, N, lmax, radial_hyps, cutoff_hyps, structure,
		cutoffs
	);

#ifdef PK_FLARE_LOWMEM
	//desc.single_bond_vals = CPKMatrixD::Zero( single_bond_vals.GetRows(), single_bond_vals.GetCols() );
	desc.single_bond_vals = single_bond_vals;
	//desc.single_bond_force_dervs = CPKMatrixD::Zero( force_dervs.GetRows(), force_dervs.GetCols() );
	desc.single_bond_force_dervs = force_dervs;
#endif

	//pkprintf( "@ B2::compute_struc(), force_dervs = (%d x %d)\n", force_dervs.GetRows(), force_dervs.GetCols() );

	// Compute descriptor values.
	CPKMatrixD B2_vals, B2_force_dervs;
	CPKVectorD B2_norms, B2_force_dots;

#ifdef PK_FLARE_LOWMEM
	compute_b2(
		B2_vals, B2_force_dervs, B2_norms, B2_force_dots, desc.single_bond_vals,
		desc.single_bond_force_dervs, unique_neighbor_count, cumulative_neighbor_count,
		descriptor_indices, nos, N, lmax
	);
#else
	compute_b2(
		B2_vals, B2_force_dervs, B2_norms, B2_force_dots, single_bond_vals,
		force_dervs, unique_neighbor_count, cumulative_neighbor_count,
		descriptor_indices, nos, N, lmax
	);
#endif

	// Gather species information.
	const int noa = structure.noa;
	//Eigen::VectorXi species_count = Eigen::VectorXi::Zero(nos);
	//Eigen::VectorXi neighbor_count = Eigen::VectorXi::Zero(nos);
	std::vector<int> species_count( nos, 0 );
	std::vector<int> neighbor_count( nos, 0 );
	for (int i = 0; i < noa; i++) {
		const int s = structure.species[i];
		const int n_neigh = unique_neighbor_count[i];
		species_count[s]++;
		neighbor_count[s] += n_neigh;
	}

	// Initialize arrays.
	const int n_d = B2_vals.GetCols();
	desc.n_descriptors = n_d;
	desc.n_types = nos;
	desc.n_atoms = noa;
	desc.volume = structure.volume;
	desc.cumulative_type_count.push_back( 0 );
	desc.n_neighbor_total = 0;

	for (int s = 0; s < nos; s++) {

		const int n_s = species_count[s];
		const int n_neigh = neighbor_count[s];

		// Record species and neighbor count.
		desc.n_clusters_by_type.push_back( n_s );
		desc.cumulative_type_count.push_back( desc.cumulative_type_count[s] + n_s );
		desc.n_clusters += n_s;
		desc.n_neighbors_by_type.push_back( n_neigh );
		desc.descriptors.push_back( CPKMatrixD::Zero( n_s, n_d ) );

#ifndef PK_FLARE_LOWMEM
		desc.descriptor_force_dervs.push_back( CPKMatrixD::Zero(n_neigh * 3, n_d) );
#endif

		desc.neighbor_coordinates.push_back( CPKMatrixD::Zero(n_neigh, 3) );

		desc.cutoff_values.push_back( CPKVectorD::Ones(n_s) );
		desc.cutoff_dervs.push_back( CPKVectorD::Zero(n_neigh * 3) );
		desc.descriptor_norms.push_back( CPKVectorD::Zero(n_s) );
		desc.descriptor_force_dots.push_back( CPKVectorD::Zero(n_neigh * 3) );

		//desc.neighbor_counts.push_back( Eigen::VectorXi::Zero(n_s) );
		//desc.cumulative_neighbor_counts.push_back( Eigen::VectorXi::Zero(n_s) );
		//desc.atom_indices.push_back( Eigen::VectorXi::Zero(n_s) );
		//desc.neighbor_indices.push_back( Eigen::VectorXi::Zero(n_neigh) );
		desc.neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.cumulative_neighbor_counts.push_back( std::vector<int>( n_s, 0 ) );
		desc.atom_indices.push_back( std::vector<int>( n_s, 0 ) );
		desc.neighbor_indices.push_back( std::vector<int>( n_neigh, 0 ) );
	}

	// Assign to structure.
	//Eigen::VectorXi species_counter = Eigen::VectorXi::Zero(nos);
	//Eigen::VectorXi neighbor_counter = Eigen::VectorXi::Zero(nos);
	std::vector<int> species_counter( nos, 0 );
	std::vector<int> neighbor_counter( nos, 0 );

	for (int i = 0; i < noa; i++) {

		const int s = structure.species[i];
		const int s_count = species_counter[s];
		const int n_neigh = unique_neighbor_count[i];
		const int n_count = neighbor_counter[s];
		const int cum_neigh = cumulative_neighbor_count[i];

		//desc.descriptors[s].row(s_count) = B2_vals.row(i);
		desc.descriptors[s].AssignRow( B2_vals, i, s_count );

#ifndef PK_FLARE_LOWMEM
		//desc.descriptor_force_dervs[s].block(n_count * 3, 0, n_neigh * 3, n_d) = B2_force_dervs.block(cum_neigh * 3, 0, n_neigh * 3, n_d);
		desc.descriptor_force_dervs[s].AssignBlock( B2_force_dervs, n_neigh * 3, n_d, cum_neigh * 3, 0, n_count * 3, 0 );
#endif

		//desc.neighbor_coordinates[s].block(n_count, 0, n_neigh, 3) = neighbor_coords.block(cum_neigh, 0, n_neigh, 3);
		desc.neighbor_coordinates[s].AssignBlock( neighbor_coords, n_neigh, 3, cum_neigh, 0, n_count, 0 );

		desc.descriptor_norms[s](s_count) = B2_norms( i );

		//desc.descriptor_force_dots[s].segment(n_count * 3, n_neigh * 3) = B2_force_dots.segment(cum_neigh * 3, n_neigh * 3);
		desc.descriptor_force_dots[s].AssignSegment( B2_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.neighbor_counts[s][s_count] = n_neigh;
		desc.cumulative_neighbor_counts[s][s_count] = n_count;
		desc.atom_indices[s][s_count] = i;

		//desc.neighbor_indices[s].segment(n_count, n_neigh) = descriptor_indices.segment(cum_neigh, n_neigh);
		for (int z=0;z<n_neigh;z++)
			desc.neighbor_indices[ s ][ n_count+z ] = descriptor_indices[ cum_neigh+z ];

		species_counter[s]++;
		neighbor_counter[s] += n_neigh;
		desc.n_neighbor_total += n_neigh;
	}

	#ifdef PK_FLARE_DEBUG_NEIGHBORS

/*		pkprintf( PK_COL_WHITE, ">>> B2::compute_struc() >>>\n" );
		for (int s=0;s<nos;s++) {
			pkprintf( "*** Species %d: %d neighbors\n", s+1, neighbor_counter[s] );
			for (int i = 0; i < species_counter[s]; i++)
				pkprintf( "    entry %3d, atom %3d/%d: neighbor_count = %3d, cumulative_neighbor_count = %5d\n",
					i+1, desc.atom_indices[s][i], noa, desc.neighbor_counts[s][i], desc.cumulative_neighbor_counts[s][i] );
		}
		pkprintf( PK_COL_WHITE, "<<< B2::compute_struc() <<<\n" );*/

	#endif

	PK_TIMER_STOP_3( FLARE_B2_compute_struc );

	return desc;
}



void compute_b2(
		CPKMatrixD & B2_vals, CPKMatrixD & B2_force_dervs,
		CPKVectorD & B2_norms, CPKVectorD & B2_force_dots,
		const CPKMatrixD & single_bond_vals,
		const CPKMatrixD & single_bond_force_dervs,
		const std::vector<int> & unique_neighbor_count,
		const std::vector<int> & cumulative_neighbor_count,
		const std::vector<int> & descriptor_indices,
		int nos, int N, int lmax
	) {

	UNUSED(descriptor_indices);

	#ifdef PK_FLARE_LOWMEM
		UNUSED(B2_force_dervs);
	#endif

	PK_TIMER_START_3( FLARE_B2_compute_b2 );

	const int n_atoms = single_bond_vals.GetRows();
	const int n_neighbors = cumulative_neighbor_count[n_atoms];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	//int n_bond = n_radial * n_harmonics;
	const int n_d = (n_radial * (n_radial + 1) / 2) * (lmax + 1);

	// Initialize arrays.
	B2_vals = CPKMatrixD::Zero(n_atoms, n_d);
	B2_norms = CPKVectorD::Zero(n_atoms);
	B2_force_dots = CPKVectorD::Zero(n_neighbors * 3);

#ifndef PK_FLARE_LOWMEM
	B2_force_dervs = CPKMatrixD::Zero( n_neighbors * 3, n_d );
#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[atom];

#ifdef PK_FLARE_LOWMEM
		CPKMatrixD force_dervs_block = CPKMatrixD::Zero( n_atom_neighbors * 3, n_d );
#endif

		const int force_start = cumulative_neighbor_count[atom] * 3;
		int counter = 0; // n_d

		for (int n1 = 0; n1 < n_radial; n1++) {
			for (int n2 = n1; n2 < n_radial; n2++) {              // can be simplified
				for (int l = 0; l < (lmax + 1); l++) {
					for (int m = 0; m < (2 * l + 1); m++) {

						const int n1_l = n1 * n_harmonics + l * l + m;
						const int n2_l = n2 * n_harmonics + l * l + m;

						B2_vals( atom, counter ) += single_bond_vals( atom, n1_l ) * single_bond_vals( atom, n2_l );

						// Store force derivatives.
						for (int n = 0; n < n_atom_neighbors; n++) {
							for (int comp = 0; comp < 3; comp++) {

								const int ind = force_start + n * 3 + comp;
#ifdef PK_FLARE_LOWMEM
								//For LOWMEM we only fleetingly store the block required to compute the force_dot vector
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
					counter++;
				} // l
			} // n2
		} // n1

		// Compute descriptor norm and force dot products.
		//B2_norms(atom) = sqrt(B2_vals.row(atom).dot(B2_vals.row(atom)));
		B2_norms(atom) = sqrt( PK_DotP( B2_vals.GetRowVector(atom), B2_vals.GetRowVector(atom) ) );

		if (n_atom_neighbors > 0) {

#ifdef PK_FLARE_LOWMEM
			//B2_force_dots.segment(force_start, n_atom_neighbors * 3) = force_dervs_block * B2_vals.row(atom).transpose();
			B2_force_dots.AssignSegment( PK_MatVecMul( force_dervs_block, B2_vals.GetRowVector(atom) ), n_atom_neighbors * 3, 0, force_start );
#else
			//B2_force_dots.segment(force_start, n_atom_neighbors * 3) = B2_force_dervs.block(force_start, 0, n_atom_neighbors * 3, n_d) * B2_vals.row(atom).transpose();
			B2_force_dots.AssignSegment( PK_MatVecMul( B2_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d), B2_vals.GetRowVector(atom) ), n_atom_neighbors * 3, 0, force_start );
#endif
		}
	} // atom

	PK_TIMER_STOP_3( FLARE_B2_compute_b2 );
}



void single_bond_multiple_cutoffs(
		CPKMatrixD & single_bond_vals, CPKMatrixD & force_dervs,
		CPKMatrixD & neighbor_coordinates,
		std::vector<int> & neighbor_count,
		std::vector<int> & cumulative_neighbor_count,
		std::vector<int> & neighbor_indices,
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
		std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
		int nos, int N, int lmax, const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps, /*const*/ Structure & structure,
		const CPKMatrixD & cutoffs
	) {

	PK_TIMER_START_3( FLARE_B2_single_bond_mul_cut );

	const int n_atoms = structure.noa;
	const int n_neighbors = structure.n_neighbors;

	// Count atoms inside the descriptor cutoff.
	//neighbor_count = Eigen::VectorXi::Zero(n_atoms);
	neighbor_count = std::vector<int>( n_atoms, 0 );

	//Eigen::VectorXi store_neighbors = Eigen::VectorXi::Zero(n_neighbors);
	std::vector<int> store_neighbors( n_neighbors, 0 );

	#ifdef PK_STORE_CLUSTERS
		structure.m_iaaaClusters.push_back( std::vector<std::vector<int> >() );
	#endif

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = structure.neighbor_count[i];
		const int rel_index = structure.cumulative_neighbor_count[i];
		const int central_species = structure.species[i];
		for (int j = 0; j < i_neighbors; j++) {
			const int current_count = neighbor_count[i];
			const int neigh_index = rel_index + j;
			const int neighbor_species = structure.neighbor_species[neigh_index];
			const double rcut = cutoffs( central_species, neighbor_species );
			const double r = structure.relative_positions( neigh_index, 0 );
			// Check that atom is within descriptor cutoff.
			if (r <= rcut) {
				const int struc_index = structure.structure_indices[neigh_index];
				// Update neighbor list.
				store_neighbors[rel_index + current_count] = struc_index;
				neighbor_count[i]++;
			}
		}
	}

	// Count cumulative number of unique neighbors.
	//cumulative_neighbor_count = Eigen::VectorXi::Zero(n_atoms + 1);
	cumulative_neighbor_count = std::vector<int>( n_atoms + 1, 0 );

	for (int i = 1; i < n_atoms + 1; i++) {
		cumulative_neighbor_count[i] += cumulative_neighbor_count[i - 1] + neighbor_count[i - 1];
		//pkprintf( "@ B2::sbmc, i=%d, cum=%d\n", i, cumulative_neighbor_count[i] );
	}

	//pkprintf( "@ sbmc, %d neighbors in total.\n", cumulative_neighbor_count[n_atoms] );

	// Record neighbor indices.
	const int bond_neighbors = cumulative_neighbor_count[n_atoms];
	//neighbor_indices = Eigen::VectorXi::Zero(bond_neighbors);
	neighbor_indices = std::vector<int>( bond_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = neighbor_count[i];
		const int ind1 = cumulative_neighbor_count[i];
		const int ind2 = structure.cumulative_neighbor_count[i];
		for (int j = 0; j < i_neighbors; j++)
			neighbor_indices[ind1 + j] = store_neighbors[ind2 + j];
	}

	// Initialize single bond arrays.
	const int number_of_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * number_of_harmonics;
	const int single_bond_size = no_bond_vals * nos;

//#ifndef PK_FLARE_LOWMEM
	single_bond_vals = CPKMatrixD::Zero( n_atoms, single_bond_size );
	force_dervs = CPKMatrixD::Zero( bond_neighbors * 3, single_bond_size );
//#endif
	neighbor_coordinates = CPKMatrixD::Zero( bond_neighbors, 3 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {

		const int i_neighbors = structure.neighbor_count[i];
		const int rel_index = structure.cumulative_neighbor_count[i];
		const int central_species = structure.species[i];
		int neighbor_index = cumulative_neighbor_count[i];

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

		#ifdef PK_STORE_CLUSTERS
			structure.m_iaaaClusters.back().push_back( std::vector<int>() );
			structure.m_iaaaClusters.back().back().push_back( i );
		#endif

		int descriptor_counter;

		for (int j = 0; j < i_neighbors; j++) {

			const int neigh_index = rel_index + j;
			const int neighbor_species = structure.neighbor_species[neigh_index];
			const double rcut = cutoffs( central_species, neighbor_species );
			const double r = structure.relative_positions( neigh_index, 0 );

			if (r > rcut)
				continue; // Skip if outside cutoff.

			#ifdef PK_STORE_CLUSTERS
				structure.m_iaaaClusters.back().back().push_back( structure.structure_indices[ neigh_index ] );
			#endif

			const double x = structure.relative_positions( neigh_index, 1 );
			const double y = structure.relative_positions( neigh_index, 2 );
			const double z = structure.relative_positions( neigh_index, 3 );
			const int s = structure.neighbor_species[neigh_index];

			// Reset the endpoint of the radial basis set.
			new_radial_hyps[1] = rcut;

			// Store neighbor coordinates.
			neighbor_coordinates( neighbor_index, 0 ) = x;
			neighbor_coordinates( neighbor_index, 1 ) = y;
			neighbor_coordinates( neighbor_index, 2 ) = z;

			// Compute radial basis values and spherical harmonics.
			calculate_radial( g, gx, gy, gz, radial_function, cutoff_function, x, y, z, r, rcut, N, new_radial_hyps, cutoff_hyps );

			get_Y( h, hx, hy, hz, x, y, z, lmax );

			// Store the products and their derivatives.
			descriptor_counter = s * no_bond_vals;

			for (int radial_counter = 0; radial_counter < N; radial_counter++) {

				// Retrieve radial values.
				const double g_val  = g [radial_counter];
				const double gx_val = gx[radial_counter];
				const double gy_val = gy[radial_counter];
				const double gz_val = gz[radial_counter];

				for (int angular_counter = 0; angular_counter < number_of_harmonics; angular_counter++) {

					// Compute single bond value.
					const double h_val = h[angular_counter];
					const double bond = g_val * h_val;

					// Calculate derivatives with the product rule.
					const double bond_x = gx_val * h_val + g_val * hx[angular_counter];
					const double bond_y = gy_val * h_val + g_val * hy[angular_counter];
					const double bond_z = gz_val * h_val + g_val * hz[angular_counter];

					// Update single bond arrays.
					single_bond_vals( i, descriptor_counter ) += bond;

					force_dervs( neighbor_index * 3,     descriptor_counter ) += bond_x;
					force_dervs( neighbor_index * 3 + 1, descriptor_counter ) += bond_y;
					force_dervs( neighbor_index * 3 + 2, descriptor_counter ) += bond_z;

					descriptor_counter++;
				}
			}

			neighbor_index++;
		}
	}

	PK_TIMER_STOP_3( FLARE_B2_single_bond_mul_cut );
}



// It seems that this deprecated function is only called from B2_simple !!

void compute_single_bond(
		CPKMatrixD & single_bond_vals, CPKMatrixD & force_dervs,
		CPKMatrixD & neighbor_coordinates,
		std::vector<int> & neighbor_count,
		std::vector<int> & cumulative_neighbor_count,
		std::vector<int> & neighbor_indices,
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
		std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
		int nos, int N, int lmax, const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps, const Structure & structure
	) {

	const int n_atoms = structure.noa;
	const int n_neighbors = structure.n_neighbors;

	// TODO: Make rcut an attribute of the descriptor calculator.
	const double rcut = radial_hyps[1];

	// Count atoms inside the descriptor cutoff.
	//neighbor_count = Eigen::VectorXi::Zero(n_atoms);
	neighbor_count = std::vector<int>( n_atoms, 0 );
	//Eigen::VectorXi store_neighbors = Eigen::VectorXi::Zero(n_neighbors);
	std::vector<int> store_neighbors( n_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = structure.neighbor_count[i];
		const int rel_index = structure.cumulative_neighbor_count[i];
		for (int j = 0; j < i_neighbors; j++) {
			const int current_count = neighbor_count[i];
			const int neigh_index = rel_index + j;
			const double r = structure.relative_positions( neigh_index, 0 );
			// Check that atom is within descriptor cutoff.
			if (r <= rcut) {
				const int struc_index = structure.structure_indices[neigh_index];
				// Update neighbor list.
				store_neighbors[rel_index + current_count] = struc_index;
				neighbor_count[i]++;
			}
		}
	}

	// Count cumulative number of unique neighbors.
	//cumulative_neighbor_count = Eigen::VectorXi::Zero(n_atoms + 1);
	cumulative_neighbor_count = std::vector<int>( n_atoms + 1, 0 );
	for (int i = 1; i < n_atoms + 1; i++)
		cumulative_neighbor_count[i] += cumulative_neighbor_count[i - 1] + neighbor_count[i - 1];

	// Record neighbor indices.
	const int bond_neighbors = cumulative_neighbor_count[n_atoms];
	//neighbor_indices = Eigen::VectorXi::Zero(bond_neighbors);
	neighbor_indices = std::vector<int>( bond_neighbors, 0 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {
		const int i_neighbors = neighbor_count[i];
		const int ind1 = cumulative_neighbor_count[i];
		const int ind2 = structure.cumulative_neighbor_count[i];
		for (int j = 0; j < i_neighbors; j++)
			neighbor_indices[ind1 + j] = store_neighbors[ind2 + j];
	}

	// Initialize single bond arrays.
	const int number_of_harmonics = (lmax + 1) * (lmax + 1);
	const int no_bond_vals = N * number_of_harmonics;
	const int single_bond_size = no_bond_vals * nos;

	single_bond_vals = CPKMatrixD::Zero( n_atoms, single_bond_size );
	force_dervs = CPKMatrixD::Zero( bond_neighbors * 3, single_bond_size );
	neighbor_coordinates = CPKMatrixD::Zero( bond_neighbors, 3 );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < n_atoms; i++) {

		const int i_neighbors = structure.neighbor_count[i];
		const int rel_index = structure.cumulative_neighbor_count[i];
		int neighbor_index = cumulative_neighbor_count[i];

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
			const double r = structure.relative_positions( neigh_index, 0 );

			if (r > rcut)
				continue; // Skip if outside cutoff.

			const double x = structure.relative_positions( neigh_index, 1 );
			const double y = structure.relative_positions( neigh_index, 2 );
			const double z = structure.relative_positions( neigh_index, 3 );
			const int s = structure.neighbor_species[neigh_index];

			// Store neighbor coordinates.
			neighbor_coordinates( neighbor_index, 0 ) = x;
			neighbor_coordinates( neighbor_index, 1 ) = y;
			neighbor_coordinates( neighbor_index, 2 ) = z;

			// Compute radial basis values and spherical harmonics.
			calculate_radial( g, gx, gy, gz, radial_function, cutoff_function, x, y, z, r, rcut, N, radial_hyps, cutoff_hyps );

			get_Y( h, hx, hy, hz, x, y, z, lmax );

			// Store the products and their derivatives.
			descriptor_counter = s * no_bond_vals;

			for (int radial_counter = 0; radial_counter < N; radial_counter++) {

				// Retrieve radial values.
				const double g_val  = g[ radial_counter];
				const double gx_val = gx[radial_counter];
				const double gy_val = gy[radial_counter];
				const double gz_val = gz[radial_counter];

				for (int angular_counter = 0; angular_counter < number_of_harmonics; angular_counter++) {

					// Compute single bond value.
					const double h_val = h[angular_counter];
					const double bond = g_val * h_val;

					// Calculate derivatives with the product rule.
					const double bond_x = gx_val * h_val + g_val * hx[angular_counter];
					const double bond_y = gy_val * h_val + g_val * hy[angular_counter];
					const double bond_z = gz_val * h_val + g_val * hz[angular_counter];

					// Update single bond arrays.
					single_bond_vals( i, descriptor_counter ) += bond;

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



// END  #ifdef PK_BUILD_xxx
#endif


