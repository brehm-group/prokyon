#ifndef B1_H
#define B1_H

#include "descriptor.h"
#include <string>
#include <vector>
#include <functional>
#include "../../pk_linalg.h"

class Structure;



class B1 : public Descriptor {
public:

	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_pointer;
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_pointer;
	std::string radial_basis, cutoff_function;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;
	//const int K = 1; // Body order
	CPKMatrixD cutoffs;

	std::string descriptor_name = "B1";

	B1();

	B1(
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	);


	B1(
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKMatrixD & cutoffs
	);

	DescriptorValues compute_struc( Structure & structure );

	void write_to_file( std::ofstream & coeff_file, int coeff_size );

#ifdef PK_FLARE_LOWMEM  
	CPKMatrixD compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	);
	CPKMatrixD compute_force_dervs(
		const DescriptorValues & desc, const int species
	);
#endif
};



void compute_b1(
	CPKMatrixD & B1_vals, CPKMatrixD & B1_force_dervs,
	CPKVectorD & B1_norms, CPKVectorD & B1_force_dots,
	const CPKMatrixD & single_bond_vals,
	const CPKMatrixD & single_bond_force_dervs,
	const std::vector<int> & unique_neighbor_count,
	const std::vector<int> & cumulative_neighbor_count,
	const std::vector<int> & descriptor_indices,
	int nos, int N, int lmax
);



#endif
