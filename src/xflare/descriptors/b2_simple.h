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


#ifndef INC__B2_SIMPLE_H
#define INC__B2_SIMPLE_H


// This file must always be the first include
#include "../../core/pk_global.h"

#include "descriptor.h"
#include "../../core/pk_linalg.h"

#include <string>
#include <vector>
#include <functional>


class Structure;



class B2_Simple : public Descriptor {
public:

	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_pointer;
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_pointer;
	std::string radial_basis, cutoff_function;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	CPKMatrixD cutoffs;

	B2_Simple( CPKInstance & inst );

	B2_Simple(
		CPKInstance & inst,
		const std::string &radial_basis,
		const std::string &cutoff_function,
		const std::vector<double> &radial_hyps,
		const std::vector<double> &cutoff_hyps,
		const std::vector<int> &descriptor_settings
	);

	B2_Simple(
		CPKInstance & inst,
		const std::string &radial_basis,
		const std::string &cutoff_function,
		const std::vector<double> &radial_hyps,
		const std::vector<double> &cutoff_hyps,
		const std::vector<int> &descriptor_settings,
		const CPKMatrixD & cutoffs
	);

	DescriptorValues compute_struc( Structure & structure );

	double max_cutoff() const;

	void write_to_file( std::ofstream & coeff_file, int coeff_size );

#ifdef PK_XFLARE_LOWMEM
	CPKMatrixD compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	);

	CPKMatrixD compute_force_dervs(
		const DescriptorValues & desc, const int species
	);
#endif
};




void compute_b2_simple(
	CPKInstance & inst,
	CPKMatrixD & B2_vals,
	CPKMatrixD & B2_force_dervs,
	CPKVectorD & B2_norms, CPKVectorD & B2_force_dots,
	const CPKMatrixD & single_bond_vals,
	const CPKMatrixD & single_bond_force_dervs,
	const std::vector<int> & unique_neighbor_count,
	const std::vector<int> & cumulative_neighbor_count,
	const std::vector<int> & descriptor_indices,
	int nos, int N, int lmax
);




#endif
