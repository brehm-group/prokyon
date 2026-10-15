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


#ifndef INC__KERNEL_H
#define INC__KERNEL_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "../descriptors/descriptor.h"
#include "../structure.h"

#include "../../core/pk_linalg.h"
#include "../../core/pk_instance.h"

#include <vector>



class DescriptorValues;
class ClusterDescriptor;
class SparseGP;



class Kernel {
public:

	explicit Kernel( CPKInstance & inst );

	Kernel( CPKInstance & inst, std::vector<double> kernel_hyperparameters );

	virtual ~Kernel() = default;

	virtual CPKMatrixD envs_envs( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps ) = 0;

	virtual std::vector<CPKMatrixD> envs_envs_grad( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps ) = 0;

	virtual CPKMatrixD envs_struc( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps ) = 0;

	virtual std::vector<CPKMatrixD> envs_struc_grad( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps/*, const Structure & str*/ ) = 0;

	virtual CPKVectorD self_kernel_struc( const DescriptorValues & struc, const std::vector<double> & hyps ) = 0;

	virtual CPKMatrixD struc_struc( const DescriptorValues & struc1, const DescriptorValues & struc2, const std::vector<double> & hyps ) = 0;

	virtual CPKMatrixD compute_mapping_coefficients( const SparseGP & gp_model, int kernel_index ) = 0;

	virtual CPKMatrixD compute_varmap_coefficients( const SparseGP & gp_model, int kernel_index ) = 0;

	virtual void write_info( std::ofstream & coeff_file ) = 0;

	virtual std::vector<CPKMatrixD> Kuu_grad( const ClusterDescriptor & envs, const CPKMatrixD & Kuu, const std::vector<double> & hyps );

	virtual std::vector<CPKMatrixD> Kuf_grad( const ClusterDescriptor & envs, const std::vector<const Structure*> & strucs, int kernel_index, const CPKMatrixD & Kuf, const std::vector<double> & hyps );

	virtual void set_hyperparameters( std::vector<double> hyps ) = 0;

	// Does this kernel put non-zero entries in the cross-species blocks of Kuu?
	virtual bool couples_types() const {
		return false;
	}



	/****************************************************************/


	CPKInstance & m_IN;
	CPKLinAlg & m_LA;


	std::vector<double> kernel_hyperparameters;
	std::string kernel_name;
};



#endif
