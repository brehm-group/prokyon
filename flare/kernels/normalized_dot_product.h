#ifndef NORMALIZED_DOT_PRODUCT_H
#define NORMALIZED_DOT_PRODUCT_H

#include "kernel.h"
#include <vector>
#include "../../pk_linalg.h"



class DescriptorValues;
class ClusterDescriptor;



class NormalizedDotProduct : public Kernel {
public:

	double sigma, sig2, power;

	NormalizedDotProduct();

	NormalizedDotProduct( double sigma, double power );

	CPKMatrixD envs_envs( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps );

	std::vector<CPKMatrixD> envs_envs_grad( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps );

#ifdef PK_FLARE_LOWMEM  
	CPKMatrixD envs_struc( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps, const Structure & str );
#else
	CPKMatrixD envs_struc( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps );
#endif

	std::vector<CPKMatrixD> envs_struc_grad( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps, const Structure & str );

	CPKVectorD self_kernel_struc( const DescriptorValues & struc, const std::vector<double> & hyps );
  
#ifdef PK_FLARE_LOWMEM  
	CPKMatrixD compute_force_dot( const CPKMatrixD & descriptors, const DescriptorValues & struc, const Structure & str, const int species );
#endif

#ifdef UNUSED_CODE
	CPKMatrixD struc_struc( const DescriptorValues & struc1, const DescriptorValues & struc2, const std::vector<double> & hyps );
#endif

	// Because of the simplicity of this kernel, Kuu_grad and Kuf_grad can
	// be significantly accelerated over the default implementation, which
	// reconstructs the covariance matrices from scratch.
	std::vector<CPKMatrixD> Kuu_grad(
		const ClusterDescriptor & envs, const CPKMatrixD & Kuu,
		const std::vector<double> & new_hyps
	);

	std::vector<CPKMatrixD> Kuf_grad(
		const ClusterDescriptor & envs, const std::vector<Structure> & strucs, int kernel_index,
		const CPKMatrixD & Kuf, const std::vector<double> & new_hyps
	);

	void set_hyperparameters( std::vector<double> new_hyps );

	CPKMatrixD compute_map_coeff_pow1( const SparseGP & gp_model, int kernel_index );

	CPKMatrixD compute_map_coeff_pow2( const SparseGP & gp_model, int kernel_index );

	CPKMatrixD compute_mapping_coefficients( const SparseGP & gp_model, int kernel_index );

	CPKMatrixD compute_varmap_coefficients( const SparseGP & gp_model, int kernel_index );

	void write_info( std::ofstream & coeff_file );
};



#endif
