#ifndef KERNEL_H
#define KERNEL_H

#include "../descriptors/descriptor.h"
#include "../structure.h"
//#include "../../contrib/Eigen/Dense"
#include <vector>
#include "../../pk_linalg.h"


class DescriptorValues;
class ClusterDescriptor;
class SparseGP;



class Kernel {
public:
    CPKVectorD kernel_hyperparameters;
    std::string kernel_name;

    Kernel();

    Kernel(CPKVectorD kernel_hyperparameters);

    virtual CPKMatrixD envs_envs( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const CPKVectorD & hyps ) = 0;

    virtual std::vector<CPKMatrixD> envs_envs_grad( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const CPKVectorD & hyps ) = 0;
                 
#ifdef PK_FLARE_LOWMEM
    virtual CPKMatrixD envs_struc( const ClusterDescriptor & envs, const DescriptorValues & struc, const CPKVectorD & hyps, const Structure & str ) = 0;
#else                                      
    virtual CPKMatrixD envs_struc( const ClusterDescriptor & envs, const DescriptorValues & struc, const CPKVectorD & hyps ) = 0;                 
#endif  
                                      
    virtual std::vector<CPKMatrixD> envs_struc_grad(
        const ClusterDescriptor & envs, const DescriptorValues & struc,
        const CPKVectorD & hyps, const Structure & str ) = 0;

    virtual CPKVectorD self_kernel_struc( const DescriptorValues & struc, const CPKVectorD & hyps ) = 0;

#ifdef PK_FLARE_LOWMEM  
    virtual CPKMatrixD compute_force_dot( const CPKMatrixD & descriptors, const DescriptorValues & struc, const Structure & str, const int species ) = 0;
#endif
                                            
                                            
#ifdef UNUSED_CODE
    virtual CPKMatrixD struc_struc( const DescriptorValues & struc1, const DescriptorValues & struc2, const CPKVectorD & hyps ) = 0;
#endif

    virtual CPKMatrixD compute_mapping_coefficients( const SparseGP & gp_model, int kernel_index ) = 0;

    virtual CPKMatrixD compute_varmap_coefficients( const SparseGP & gp_model, int kernel_index ) = 0;

    virtual void write_info( std::ofstream & coeff_file ) = 0;

    virtual std::vector<CPKMatrixD> Kuu_grad( const ClusterDescriptor & envs, const CPKMatrixD & Kuu, const CPKVectorD & hyps );

    virtual std::vector<CPKMatrixD> Kuf_grad( const ClusterDescriptor & envs, const std::vector<Structure> & strucs, int kernel_index, const CPKMatrixD & Kuf, const CPKVectorD & hyps );

    virtual void set_hyperparameters( CPKVectorD hyps ) = 0;

    virtual ~Kernel() = default;
};



#endif
