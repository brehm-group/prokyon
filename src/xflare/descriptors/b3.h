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


#ifndef INC__B3_H
#define INC__B3_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "descriptor.h"
#include "../../core/pk_linalg.h"

#include <string>
#include <vector>
#include <functional>


class CXF_Structure;



class CXF_B3 : public CXF_Descriptor {
public:

	explicit CXF_B3( CPKInstance & inst );


	CXF_B3(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	);


	CXF_B3(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKMatrixD & cutoffs
	);


	CXF_DescriptorValues compute_struc( CXF_Structure & structure ) override;

	double max_cutoff() const override;

	void write_to_file( std::ofstream & coeff_file, int coeff_size ) override;

	void precompute_angular_indices( int lmax );


	#ifdef PK_XFLARE_LOWMEM

		CPKMatrixD compute_force_dot(
			const CPKMatrixD & env_descriptors, const CXF_DescriptorValues & desc, const int species
		) override;

		CPKMatrixD compute_force_dervs(
			const CXF_DescriptorValues & desc, const int species
		) override;

	#endif


	/*************************************************************/


	struct mTriplet {
		int h1, h2, h3;
		double w3j;
	};

	struct lTriplet {
		std::vector<mTriplet> triplets;
	};

	std::vector<lTriplet> m_angular_basis;

	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> m_radial_pointer;
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> m_cutoff_pointer;
	std::string m_radial_basis, m_cutoff_function;
	std::vector<double> m_cutoff_hyps;
	std::vector<int> m_descriptor_settings;
	CPKVectorD m_wigner3j_coeffs;

	CPKMatrixD m_cutoffs;
};




void compute_B3(
	CPKInstance & inst,
	CPKLinAlg & la,
	CPKMatrixD & B3_vals, CPKMatrixD & B3_force_dervs,
	CPKVectorD & B3_norms, CPKVectorD & B3_force_dots,
	const CPKMatrixC & single_bond_vals,
	const CPKMatrixC & single_bond_force_dervs,
	const std::vector<int> & unique_neighbor_count,
	const std::vector<int> & cumulative_neighbor_count,
	const std::vector<int> & descriptor_indices,
	const std::vector<CXF_B3::lTriplet> & angular_basis,
	int nos, int N, int lmax, const CPKVectorD & wigner3j_coeffs
);




void complex_single_bond_multiple_cutoffs(
	CPKInstance & inst,
	CPKMatrixC & single_bond_vals, CPKMatrixC & force_dervs,
	CPKMatrixD & neighbor_coordinates,
	std::vector<int> & neighbor_count,
	std::vector<int> & cumulative_neighbor_count,
	std::vector<int> & neighbor_indices,
	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> radial_function,
	std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
	int nos, int N, int lmax, const std::vector<double> & radial_hyps,
	const std::vector<double> & cutoff_hyps, const CXF_Structure & structure,
	const CPKMatrixD & cutoffs
);




#endif


