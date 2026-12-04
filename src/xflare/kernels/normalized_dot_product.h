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


#ifndef INC__NORMALIZED_DOT_PRODUCT_H
#define INC__NORMALIZED_DOT_PRODUCT_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "kernel.h"

#include "../../core/pk_linalg.h"

#include <vector>



class CXF_DescriptorValues;
class CXF_ClusterDescriptor;




class CXF_NormalizedDotProduct : public CXF_Kernel {
public:

	explicit CXF_NormalizedDotProduct( CPKInstance & inst );

	CXF_NormalizedDotProduct( CPKInstance & inst, double sigma, int power );

	CPKLAMatrixD envs_envs( const CXF_ClusterDescriptor & envs1, const CXF_ClusterDescriptor & envs2,
		const std::vector<double> & hyps ) override;

	std::vector<CPKLAMatrixD> envs_envs_grad( const CXF_ClusterDescriptor & envs1, const CXF_ClusterDescriptor & envs2,
		const std::vector<double> & hyps ) override;

	CPKLAMatrixD envs_struc( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps ) override;

	#ifdef PK_MB_FAST_B2_FORCE_DOT
		CPKLAMatrixD envs_struc_fast( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
			const std::vector<double> & hyps );
	#endif

	std::vector<CPKLAMatrixD> envs_struc_grad( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps ) override;

	CPKLAVectorD self_kernel_struc( const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) override;

	CPKLAMatrixD struc_struc( const CXF_DescriptorValues & struc1, const CXF_DescriptorValues & struc2,
		const std::vector<double> & hyps ) override;

	// Because of the simplicity of this kernel, Kuu_grad and Kuf_grad can
	// be significantly accelerated over the default implementation, which
	// reconstructs the covariance matrices from scratch.
	std::vector<CPKLAMatrixD> Kuu_grad(
		const CXF_ClusterDescriptor & envs, const CPKLAMatrixD & Kuu,
		const std::vector<double> & new_hyps
	) override;

	std::vector<CPKLAMatrixD> Kuf_grad(
		const CXF_ClusterDescriptor & envs, const std::vector<const CXF_Structure*> & strucs, int kernel_index,
		const CPKLAMatrixD & Kuf, const std::vector<double> & new_hyps
	) override;

	bool rescale_Kuu_Kuf( CPKLAMatrixD & Kuu, CPKLAMatrixD & Kuf, const std::vector<double> & new_hyps ) override;

	void set_hyperparameters( std::vector<double> new_hyps ) override;

	CPKLAMatrixD compute_mapping_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) override;

	CPKLAMatrixD compute_varmap_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) override;

	void write_info( std::ofstream & coeff_file ) override;

	CPKLAMatrixD compute_map_coeff_pow1( const CXF_SparseGP & gp_model, int kernel_index );

	CPKLAMatrixD compute_map_coeff_pow2( const CXF_SparseGP & gp_model, int kernel_index );


	/************************************************/


	double m_sigma, m_sig2;
	const int m_power;

	#ifdef PK_MB_FAST_B2_FORCE_DOT
		CPKLAMatrixD_Workspace m_mForceDotWorkspace;
	#endif
};




#endif
