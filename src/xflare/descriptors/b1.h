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


#ifndef INC__B1_H
#define INC__B1_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "descriptor.h"
#include "../radial.h"
#include "../../core/pk_linalg.h"

#include <string>
#include <vector>
#include <functional>


class CXF_Structure;



class CXF_B1 : public CXF_Descriptor {
public:

	explicit CXF_B1( CPKInstance & inst );


	CXF_B1(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	);


	// nbas_rad: radial basis size for each neighbor species (empty: descriptor_settings[ 1 ] for all)
	CXF_B1(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKLAMatrixD & cutoffs,
		const std::vector<int> & nbas_rad = std::vector<int>()
	);


	CXF_DescriptorValues compute_struc( CXF_Structure & structure ) override;

	double max_cutoff() const override;

	void write_to_file( std::ofstream & coeff_file, int coeff_size ) override;


	#ifdef PK_XFLARE_LOWMEM

		CPKLAMatrixD compute_force_dot(
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
			#else
				const CPKLAMatrixD & env_descriptors,
			#endif
			const CXF_DescriptorValues & desc, const int species
		) override;

		CPKLAMatrixD compute_force_dervs(
			const CXF_DescriptorValues & desc, const int species
		) override;

	#endif


	// Switches to the Agnesi radial basis; r0_mat holds r0 for each (central, neighbor) pair of species
	void init_agnesi( const CPKLAMatrixD & r0_mat, double p, double q );


	/**************************************************/


	std::function<void(std::vector<double> &, std::vector<double> &, double, int, const std::vector<double> & )> m_radial_pointer;
	std::function<void(std::vector<double> &, double, double, const std::vector<double> & )> m_cutoff_pointer;
	std::string m_radial_basis, m_cutoff_function;
	std::vector<double> m_cutoff_hyps;
	std::vector<int> m_descriptor_settings;
	// Number of radial basis functions for each neighbor species
	std::vector<int> m_nbas_rad;
	CPKLAMatrixD m_cutoffs;
	bool m_bFastBranch;
	CXF_AgnesiParams m_agnesi_params;
};




void compute_b1(
	CPKInstance & inst,
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> & B1_vals,
	#else
		CPKLAMatrixD & B1_vals,
	#endif
	CPKLAMatrixD & B1_force_dervs,
	CPKLAVectorD & B1_norms,
	CPKLAVectorD & B1_force_dots,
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
);




#ifdef PK_NDP_FAST_BRANCH

	void compute_b1_fast(
			CPKInstance & inst,
			CPKLAMatrixD & B1_vals,
			CPKLAMatrixD & B1_force_dervs,
			CPKLAVectorD & B1_norms,
			CPKLAVectorD & B1_force_dots,
			const CPKLAMatrixD & single_bond_vals,
			const CPKLAMatrixD & single_bond_force_dervs,
			const std::vector<int> & unique_neighbor_count,
			const std::vector<int> & cumulative_neighbor_count,
			const std::vector<int> & descriptor_indices,
			int n_radial, int lmax
		);

#endif




#endif
