#ifndef B2_H
#define B2_H

#include "descriptor.h"
#include <string>
#include <vector>
#include "../../pk_linalg.h"


class Structure;


class B2 : public Descriptor {
public:
	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_pointer;
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_pointer;
	std::string radial_basis, cutoff_function;
	std::vector<double> radial_hyps, cutoff_hyps;
	std::vector<int> descriptor_settings;

	std::string descriptor_name = "B2";

	/** Matrix of cutoff values, with element (i, j) corresponding to the cutoff
	* assigned to the species pair (i, j), where i is the central species
	* and j is the environment species.
	*/
	CPKMatrixD cutoffs;

	B2();

	B2(
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	);


	/**
	* Construct the B2 descriptor with distinct cutoffs for each pair of species.
	*/
	B2(
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKMatrixD & cutoffs
	);

	DescriptorValues compute_struc( Structure & structure );

	void write_to_file( std::ofstream & coeff_file, int coeff_size );
};



void compute_b2(
	CPKMatrixD & B2_vals, CPKMatrixD & B2_force_dervs,
	CPKVectorD & B2_norms, CPKVectorD & B2_force_dots,
	const CPKMatrixD & single_bond_vals,
	const CPKMatrixD & single_bond_force_dervs,
	//const Eigen::VectorXi & unique_neighbor_count,
	//const Eigen::VectorXi & cumulative_neighbor_count,
	//const Eigen::VectorXi & descriptor_indices,
	const std::vector<int> & unique_neighbor_count,
	const std::vector<int> & cumulative_neighbor_count,
	const std::vector<int> & descriptor_indices,
	int nos, int N, int lmax
);



/**
* Compute single bond vector with different cutoffs assigned to different
* pairs of elements.
*/
void single_bond_multiple_cutoffs(
	CPKMatrixD & single_bond_vals, CPKMatrixD & force_dervs,
	CPKMatrixD & neighbor_coordinates,
	//Eigen::VectorXi & neighbor_count,
	//Eigen::VectorXi & cumulative_neighbor_count,
	//Eigen::VectorXi & neighbor_indices,
	std::vector<int> & neighbor_count,
	std::vector<int> & cumulative_neighbor_count,
	std::vector<int> & neighbor_indices,
	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
	int nos, int N, int lmax, const std::vector<double> & radial_hyps,
	const std::vector<double> & cutoff_hyps, const Structure & structure,
	const CPKMatrixD & cutoffs
);



// It seems that this function is never called or used !!

/**
* TODO: Update other descriptors to call the multi-cutoff version
* instead, and then remove this function.
*/
void compute_single_bond(
	CPKMatrixD & single_bond_vals, CPKMatrixD & force_dervs,
	CPKMatrixD & neighbor_coordinates,
	//Eigen::VectorXi & neighbor_count,
	//Eigen::VectorXi & cumulative_neighbor_count,
	//Eigen::VectorXi & neighbor_indices,
	std::vector<int> & neighbor_count,
	std::vector<int> & cumulative_neighbor_count,
	std::vector<int> & neighbor_indices,
	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
	int nos, int N, int lmax, const std::vector<double> & radial_hyps,
	const std::vector<double> & cutoff_hyps, const Structure & structure
);




#endif




