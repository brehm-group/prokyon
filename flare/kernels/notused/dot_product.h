#ifndef DOT_PRODUCT_H
#define DOT_PRODUCT_H

#include "kernel.h"
//#include "../../contrib/Eigen/Dense"
#include <vector>
#include "../../pk_linalg.h"

class DescriptorValues;
class ClusterDescriptor;

class DotProduct : public Kernel {
public:
  double sigma, sig2, power;

  DotProduct();

  DotProduct(double sigma, double power);

  CPKMatrixD envs_envs(const ClusterDescriptor &envs1,
                            const ClusterDescriptor &envs2,
                            const CPKVectorD &hyps);

  std::vector<CPKMatrixD> envs_envs_grad(const ClusterDescriptor &envs1,
                                              const ClusterDescriptor &envs2,
                                              const CPKVectorD &hyps);

  CPKMatrixD envs_struc(const ClusterDescriptor &envs,
                             const DescriptorValues &struc,
                             const CPKVectorD &hyps);

  std::vector<CPKMatrixD> envs_struc_grad(const ClusterDescriptor &envs,
                                               const DescriptorValues &struc,
                                               const CPKVectorD &hyps);

  CPKVectorD self_kernel_struc(const DescriptorValues &struc,
                                    const CPKVectorD &hyps);

  CPKMatrixD struc_struc(const DescriptorValues &struc1,
                              const DescriptorValues &struc2,
                              const CPKVectorD &hyps);

  // Because of the simplicity of this kernel, Kuu_grad and Kuf_grad can
  // be significantly accelerated over the default implementation, which
  // reconstructs the covariance matrices from scratch.
  std::vector<CPKMatrixD> Kuu_grad(const ClusterDescriptor &envs,
                                        const CPKMatrixD &Kuu,
                                        const CPKVectorD &new_hyps);

  std::vector<CPKMatrixD> Kuf_grad(const ClusterDescriptor &envs,
                                        const std::vector<Structure> &strucs,
                                        int kernel_index,
                                        const CPKMatrixD &Kuf,
                                        const CPKVectorD &new_hyps);

  void set_hyperparameters(CPKVectorD new_hyps);

  CPKMatrixD compute_map_coeff_pow1(const SparseGP &gp_model,
                                         int kernel_index);
  CPKMatrixD compute_map_coeff_pow2(const SparseGP &gp_model,
                                         int kernel_index);

  CPKMatrixD compute_mapping_coefficients(const SparseGP &gp_model,
                                               int kernel_index);
  CPKMatrixD compute_varmap_coefficients(const SparseGP &gp_model,
                                              int kernel_index);
  void write_info(std::ofstream &coeff_file);

};

#endif
