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


#ifndef INC__SQUARED_EXPONENTIAL_H
#define INC__SQUARED_EXPONENTIAL_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "kernel.h"

#include "../../core/pk_linalg.h"

#include <vector>



class CXF_DescriptorValues;
class CXF_ClusterDescriptor;




class CXF_SquaredExponential : public CXF_Kernel {
public:

	explicit CXF_SquaredExponential( CPKInstance & inst );

	CXF_SquaredExponential( CPKInstance & inst, double sigma, double ls );

	CPKLAMatrixD envs_envs( const CXF_ClusterDescriptor & envs1, const CXF_ClusterDescriptor & envs2,
		const std::vector<double> & hyps ) override;

	std::vector<CPKLAMatrixD> envs_envs_grad( const CXF_ClusterDescriptor & envs1, const CXF_ClusterDescriptor & envs2,
		const std::vector<double> & hyps ) override;

	CPKLAMatrixD envs_struc( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps ) override;

	std::vector<CPKLAMatrixD> envs_struc_grad( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps ) override;

	CPKLAVectorD self_kernel_struc( const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) override;

	CPKLAMatrixD struc_struc( const CXF_DescriptorValues & struc1, const CXF_DescriptorValues & struc2,
		const std::vector<double> & hyps ) override;

	void set_hyperparameters( std::vector<double> hyps ) override;

	CPKLAMatrixD compute_mapping_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) override;

	CPKLAMatrixD compute_varmap_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) override;

	void write_info( std::ofstream & coeff_file ) override;


	/**************************************************/


	double m_sigma, m_ls;
};




#endif


