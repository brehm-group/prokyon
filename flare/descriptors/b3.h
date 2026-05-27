#ifndef B3_H
#define B3_H

#include "descriptor.h"
#include <string>
#include <vector>
#include <functional>
#include "../../pk_linalg.h"


class Structure;



class B3 : public Descriptor {
public:

	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_pointer;
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_pointer;
	std::string radial_basis, cutoff_function;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;
	CPKVectorD wigner3j_coeffs;

	std::string descriptor_name = "B3";

	CPKMatrixD cutoffs;

	B3();

	B3(
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	);


	B3(
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKMatrixD & cutoffs
	);

	DescriptorValues compute_struc( Structure & structure );

	void write_to_file( std::ofstream & coeff_file, int coeff_size );

	struct mTriplet {
		int h1, h2, h3;
		double w3j;
	};
	struct lTriplet {
		std::vector<mTriplet> triplets;
	};
	std::vector<lTriplet> angular_basis;

	void precompute_angular_indices( int lmax );

#ifdef PK_FLARE_LOWMEM
	CPKMatrixD compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	);
	CPKMatrixD compute_force_dervs(
		const DescriptorValues & desc, const int species
	);
#endif
};



void compute_B3(
	CPKMatrixD & B3_vals, CPKMatrixD & B3_force_dervs,
	CPKVectorD & B3_norms, CPKVectorD & B3_force_dots,
	const CPKMatrixC & single_bond_vals,
	const CPKMatrixC & single_bond_force_dervs,
	const std::vector<int> & unique_neighbor_count,
	const std::vector<int> & cumulative_neighbor_count,
	const std::vector<int> & descriptor_indices,
	const std::vector<B3::lTriplet> & angular_basis,
	int nos, int N, int lmax, const CPKVectorD & wigner3j_coeffs
);



void complex_single_bond_multiple_cutoffs(
	CPKMatrixC & single_bond_vals, CPKMatrixC & force_dervs,
	CPKMatrixD & neighbor_coordinates,
	std::vector<int> & neighbor_count,
	std::vector<int> & cumulative_neighbor_count,
	std::vector<int> & neighbor_indices,
	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
	int nos, int N, int lmax, const std::vector<double> & radial_hyps,
	const std::vector<double> & cutoff_hyps, const Structure & structure,
	const CPKMatrixD & cutoffs
);



#endif


