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


#ifndef INC__B2_H
#define INC__B2_H


// This file must always be the first include
#include "../../core/pk_global.h"

#include "descriptor.h"

#include "../../core/pk_linalg.h"
#include "../../core/pk_instance.h"

#include <string>
#include <vector>
#include <functional>




class CXF_Structure;




struct CXF_AgnesiParams {

	explicit CXF_AgnesiParams( CPKInstance & inst ) : r0( inst ), y_rc( inst ), inv_span( inst ), m_IN( inst ) {
	}

	bool enabled = false;
	double p = 2.0;
	double q = 4.0;
	double a = 10.0 / 13.0;
	CPKLAMatrixD r0;
	CPKLAMatrixD y_rc;
	CPKLAMatrixD inv_span;
	CPKInstance & m_IN;
};




class CXF_B2 : public CXF_Descriptor {
public:

	explicit CXF_B2( CPKInstance & inst );


	CXF_B2(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings
	);


	/**
	* Construct the B2 descriptor with distinct cutoffs for each pair of species.
	*/
	CXF_B2(
		CPKInstance & inst,
		const std::string & radial_basis, const std::string & cutoff_function,
		const std::vector<double> & radial_hyps,
		const std::vector<double> & cutoff_hyps,
		const std::vector<int> & descriptor_settings,
		const CPKLAMatrixD & cutoffs
	);


	#ifdef PK_RADIAL_AGNESI

		CXF_B2(
			CPKInstance & inst,
			const std::string & radial_basis, const std::string & cutoff_function,
			const std::vector<double> & radial_hyps,
			const std::vector<double> & cutoff_hyps,
			const std::vector<int> & descriptor_settings,
			double agnesi_p, // 2.0
			double agnesi_q, // 4.0
			const CPKLAMatrixD & r0_matrix
		);

		CXF_B2(
			CPKInstance & inst,
			const std::string & radial_basis, const std::string & cutoff_function,
			const std::vector<double> & radial_hyps,
			const std::vector<double> & cutoff_hyps,
			const std::vector<int> & descriptor_settings,
			const CPKLAMatrixD & cutoffs,
			double agnesi_p, // 2.0
			double agnesi_q, // 4.0
			const CPKLAMatrixD & r0_matrix
		);

	#endif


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


	#ifdef PK_RADIAL_AGNESI

		void init_agnesi(const CPKLAMatrixD &r0_mat, double p, double q);

	#endif


	/******************************************************/


	std::function<void(std::vector<double> &, std::vector<double> &, double, int, const std::vector<double> & )> m_radial_pointer;
	std::function<void(std::vector<double> &, double, double, const std::vector<double> & )> m_cutoff_pointer;
	std::string m_radial_basis, m_cutoff_function;
	std::vector<double> m_cutoff_hyps;
	std::vector<int> m_descriptor_settings;

	/** Matrix of cutoff values, with element (i, j) corresponding to the cutoff
	* assigned to the species pair (i, j), where i is the central species
	* and j is the environment species.
	*/
	CPKLAMatrixD m_cutoffs;
	bool m_bFastBranch;

	#ifdef PK_RADIAL_AGNESI
		CXF_AgnesiParams m_agnesi_params;
	#endif
};




void compute_b2(
	CPKInstance & inst,
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> & B2_vals,
	#else
		CPKLAMatrixD & B2_vals,
	#endif
	#ifndef PK_XFLARE_LOWMEM
		CPKLAMatrixD & B2_force_dervs,
	#endif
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
	int nos, int N, int lmax,
	bool with_force_dervs = true
);




#ifdef PK_NDP_FAST_BRANCH

	void compute_b2_fast(
			CPKInstance & inst,
			CPKLAMatrixD & B2_vals,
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
			int nos, int N, int lmax,
			bool with_force_dervs
		);

#endif




/**
* Compute single bond vector with different cutoffs assigned to different
* pairs of elements.
*/
void single_bond_multiple_cutoffs(
	CPKInstance & inst,
	CPKLAMatrixD & single_bond_vals,
	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> & force_dervs,
	#else
		CPKLAMatrixD & force_dervs,
	#endif
	CPKLAMatrixD & neighbor_coordinates,
	std::vector<int> & neighbor_count,
	std::vector<int> & cumulative_neighbor_count,
	std::vector<int> & neighbor_indices,
	std::function<void(std::vector<double> &, std::vector<double> &, double, int, const std::vector<double> & )> radial_function,
	std::function<void(std::vector<double> &, double, double, const std::vector<double> & )> cutoff_function,
	int nos, int N, int lmax, const std::vector<double> & radial_hyps,
	const std::vector<double> & cutoff_hyps, CXF_Structure & structure,
	const CPKLAMatrixD & cutoffs
	#ifdef PK_RADIAL_AGNESI
		, const CXF_AgnesiParams & agnesi // = CXF_AgnesiParams( inst )
	#endif
);



#ifdef UNUSED_CODE
/**
* All the other variants of B2 descriptor also call the multi-cutoff version now.
*/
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
);
#endif // UNUSED_CODE



#endif




