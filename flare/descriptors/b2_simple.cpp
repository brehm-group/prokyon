

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include "b2_simple.h"
#include "b2.h"
#include "../cutoffs.h"
#include "descriptor.h"
#include "../radial.h"
#include "../structure.h"
#include "../y_grad.h"
#include <fstream> // File operations
#include <iomanip> // setprecision
#include <iostream>

#include "../../pk_tools.h"



B2_Simple::B2_Simple() {
}



B2_Simple::B2_Simple(
		const std::string & radial_basis,
		const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	) {

	this->radial_basis = radial_basis;
	this->cutoff_function = cutoff_function;
	this->radial_hyps = radial_hyps;
	this->cutoff_hyps = cutoff_hyps;
	this->descriptor_settings = descriptor_settings;

	set_radial_basis(radial_basis, this->radial_pointer);
	set_cutoff(cutoff_function, this->cutoff_pointer);
}



void B2_Simple::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	// Report radial basis set.
	coeff_file << radial_basis << "\n";

	// Record number of species, nmax, lmax, and the cutoff.
	const int n_species = descriptor_settings[0];
	const int n_max = descriptor_settings[1];
	const int l_max = descriptor_settings[2];
	const double cutoff = radial_hyps[1];

	coeff_file << n_species << " " << n_max << " " << l_max << " ";
	coeff_file << coeff_size << "\n";
	coeff_file << cutoff_function << "\n";

	// Report cutoff to 2 decimal places.
	coeff_file << std::fixed << std::setprecision(2);
	coeff_file << cutoff << "\n";
}



DescriptorValues B2_Simple::compute_struc( Structure & structure ) {

	#ifdef PK_FLARE_LOWMEM
		pkprintf_err( "\nB2_Simple::compute_struc(): Error: B2_SIMPLE is not yet adapted for LOWMEM.\n\n ");
		PKABORT;
	#endif

	// Initialize descriptor values.
	DescriptorValues desc = DescriptorValues( this );

	// Compute single bond values.
	CPKMatrixD single_bond_vals, force_dervs, neighbor_coords;
	std::vector<int> unique_neighbor_count, cumulative_neighbor_count, descriptor_indices;

	const int nos = descriptor_settings[0];
	const int N = descriptor_settings[1];
	const int lmax = descriptor_settings[2];

	compute_single_bond(
		single_bond_vals, force_dervs, neighbor_coords,
		unique_neighbor_count, cumulative_neighbor_count,
		descriptor_indices, radial_pointer,
		cutoff_pointer, nos, N, lmax, radial_hyps,
		cutoff_hyps, structure
	);

	// Compute descriptor values.
	CPKMatrixD B2_vals, B2_force_dervs;
	CPKVectorD B2_norms, B2_force_dots;

	compute_b2_simple(
		B2_vals, B2_force_dervs, B2_norms, B2_force_dots,
 		single_bond_vals, force_dervs, unique_neighbor_count,
 		cumulative_neighbor_count, descriptor_indices, nos, N, lmax
	);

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
	desc.cumulative_type_count.push_back(0);
	desc.n_neighbor_total = 0;

	for (int s = 0; s < nos; s++) {

		const int n_s = species_count[s];
		const int n_neigh = neighbor_count[s];

		// Record species and neighbor count.
		desc.n_clusters_by_type.push_back(n_s);
		desc.cumulative_type_count.push_back(desc.cumulative_type_count[s] + n_s);
		desc.n_clusters += n_s;
		desc.n_neighbors_by_type.push_back(n_neigh);

		desc.descriptors.push_back(CPKMatrixD::Zero(n_s, n_d));

#ifndef PK_FLARE_LOWMEM
		desc.descriptor_force_dervs.push_back(CPKMatrixD::Zero(n_neigh * 3, n_d));
#endif
		desc.neighbor_coordinates.push_back(CPKMatrixD::Zero(n_neigh, 3));

		desc.cutoff_values.push_back(CPKVectorD::Ones(n_s));
		desc.cutoff_dervs.push_back(CPKVectorD::Zero(n_neigh * 3));
		desc.descriptor_norms.push_back(CPKVectorD::Zero(n_s));
		desc.descriptor_force_dots.push_back(CPKVectorD::Zero(n_neigh * 3));

		//desc.neighbor_counts.push_back(Eigen::VectorXi::Zero(n_s));
		//desc.cumulative_neighbor_counts.push_back(Eigen::VectorXi::Zero(n_s));
		//desc.atom_indices.push_back(Eigen::VectorXi::Zero(n_s));
		//desc.neighbor_indices.push_back(Eigen::VectorXi::Zero(n_neigh));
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

		desc.descriptor_norms[s](s_count) = B2_norms(i);

		//desc.descriptor_force_dots[s].segment(n_count * 3, n_neigh * 3) = B2_force_dots.segment(cum_neigh * 3, n_neigh * 3);
		desc.descriptor_force_dots[s].AssignSegment( B2_force_dots, n_neigh * 3, cum_neigh * 3, n_count * 3 );

		desc.neighbor_counts[s][s_count] = n_neigh;
		desc.cumulative_neighbor_counts[s][s_count] = n_count;
		desc.atom_indices[s][s_count] = i;

		//desc.neighbor_indices[s].segment(n_count, n_neigh) = descriptor_indices.segment(cum_neigh, n_neigh);
		for (int z=0;z<n_neigh;z++)
			desc.neighbor_indices[s][n_count+z] = descriptor_indices[cum_neigh+z];

		species_counter[s]++;
		neighbor_counter[s] += n_neigh;
		desc.n_neighbor_total += n_neigh;
	}

	return desc;
}



void compute_b2_simple(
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

	const int n_atoms = single_bond_vals.GetRows();
	const int n_neighbors = cumulative_neighbor_count[n_atoms];
	const int n_radial = nos * N;
	const int n_harmonics = (lmax + 1) * (lmax + 1);
	const int n_d = n_radial * (lmax + 1);
	//const int n_bond = n_radial * n_harmonics;

	// Initialize arrays.
	B2_vals = CPKMatrixD::Zero(n_atoms, n_d);
	B2_force_dervs = CPKMatrixD::Zero(n_neighbors * 3, n_d);
	B2_norms = CPKVectorD::Zero(n_atoms);
	B2_force_dots = CPKVectorD::Zero(n_neighbors * 3);

PK_PRAGMA_OMP( "omp parallel for" )
	for (int atom = 0; atom < n_atoms; atom++) {

		const int n_atom_neighbors = unique_neighbor_count[atom];
		const int force_start = cumulative_neighbor_count[atom] * 3;
		//int n1, n2, l, m, n1_l, n2_l;
		//int n1_l;
		int counter = 0;
		for (int n1 = 0; n1 < n_radial; n1++) {
				for (int l = 0; l < (lmax + 1); l++) {
					for (int m = 0; m < (2 * l + 1); m++) {
						const int n1_l = n1 * n_harmonics + (l * l + m);
						B2_vals(atom, counter) += single_bond_vals(atom, n1_l) * single_bond_vals(atom, n1_l);

						// Store force derivatives.
						for (int n = 0; n < n_atom_neighbors; n++) {
							for (int comp = 0; comp < 3; comp++) {
								const int ind = force_start + n * 3 + comp;
								B2_force_dervs(ind, counter) += 2 * single_bond_vals(atom, n1_l) * single_bond_force_dervs(ind, n1_l);
							}
						}
					}
					counter++;
				}
		}

		// Compute descriptor norm and force dot products.

		//B2_norms(atom) = sqrt(B2_vals.row(atom).dot(B2_vals.row(atom)));
		B2_norms(atom) = sqrt( PK_DotP( B2_vals.GetRowVector(atom), B2_vals.GetRowVector(atom) ) );

		//B2_force_dots.segment(force_start, n_atom_neighbors * 3) = B2_force_dervs.block(force_start, 0, n_atom_neighbors * 3, n_d) * B2_vals.row(atom).transpose();
		B2_force_dots.AssignSegment( PK_MatVecMul( B2_force_dervs.GetBlock( force_start, 0, n_atom_neighbors * 3, n_d), B2_vals.GetRowVector(atom) ), n_atom_neighbors * 3, 0, force_start );
	}
}



#ifdef PK_FLARE_LOWMEM  

CPKMatrixD B2_Simple::compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc,
		/*const Structure & str,*/ const int species
	) {

	UNUSED(env_descriptors); UNUSED(desc); UNUSED(species);

	pkprintf_err( "\nB2_Simple::compute_force_dot(): Error: B2_Simple descriptor is not yet adapted for LOWMEM.\n\n" );
	PKABORT;
}

#endif




// END  #ifdef PK_BUILD_xxx
#endif


