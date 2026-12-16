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
######    (c) Omid Shayestehpour, Hossam Elgabarty,               ######
######        Robert Schade, Christian Dressler, Martin Brehm     ######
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


#ifndef INC__KERNEL_H
#define INC__KERNEL_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "../descriptors/descriptor.h"
#include "../structure.h"

#include "../../core/pk_linalg.h"
#include "../../core/pk_instance.h"

#include <vector>



class CXF_DescriptorValues;
class CXF_ClusterDescriptor;
class CXF_SparseGP;




class CXF_Kernel {
public:

	explicit CXF_Kernel( CPKInstance & inst );

	CXF_Kernel( CPKInstance & inst, std::vector<double> kernel_hyperparameters );

	virtual ~CXF_Kernel() = default;

	virtual CPKLAMatrixD envs_envs( const CXF_ClusterDescriptor & envs1, const CXF_ClusterDescriptor & envs2,
		const std::vector<double> & hyps ) = 0;

	virtual std::vector<CPKLAMatrixD> envs_envs_grad( const CXF_ClusterDescriptor & envs1, const CXF_ClusterDescriptor & envs2,
		const std::vector<double> & hyps ) = 0;

	virtual CPKLAMatrixD envs_struc( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps ) = 0;

	virtual std::vector<CPKLAMatrixD> envs_struc_grad( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
		const std::vector<double> & hyps ) = 0;

	virtual CPKLAVectorD self_kernel_struc( const CXF_DescriptorValues & struc, const std::vector<double> & hyps ) = 0;

	virtual CPKLAMatrixD struc_struc( const CXF_DescriptorValues & struc1, const CXF_DescriptorValues & struc2,
		const std::vector<double> & hyps ) = 0;

	virtual CPKLAMatrixD compute_mapping_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) = 0;

	virtual CPKLAMatrixD compute_varmap_coefficients( const CXF_SparseGP & gp_model, int kernel_index ) = 0;

	virtual void write_info( std::ofstream & coeff_file ) = 0;

	virtual std::vector<CPKLAMatrixD> Kuu_grad( const CXF_ClusterDescriptor & envs, const CPKLAMatrixD & Kuu,
		const std::vector<double> & hyps );

	virtual std::vector<CPKLAMatrixD> Kuf_grad( const CXF_ClusterDescriptor & envs, const std::vector<const CXF_Structure*> & strucs,
		int kernel_index, const CPKLAMatrixD & Kuf, const std::vector<double> & hyps );

	// Rescales Kuu and Kuf in place to new_hyps if these only scale the kernel (false: not done); call before set_hyperparameters()
	virtual bool rescale_Kuu_Kuf( CPKLAMatrixD & Kuu, CPKLAMatrixD & Kuf, const std::vector<double> & new_hyps );

	virtual void set_hyperparameters( std::vector<double> hyps ) = 0;

	// Does this kernel put non-zero entries in the cross-species blocks of Kuu?
	virtual bool couples_types() const {
		return false;
	}


	/****************************************************************/


	CPKInstance & m_IN;
	CPKLinAlg & m_LA;


	std::vector<double> m_kernel_hyperparameters;
	std::string m_kernel_name;
};



#endif
