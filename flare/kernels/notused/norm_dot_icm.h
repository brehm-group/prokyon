#ifndef NORMALIZED_DOT_PRODUCT_ICM_H
#define NORMALIZED_DOT_PRODUCT_ICM_H

#include "kernel.h"
//#include "../../contrib/Eigen/Dense"
#include <vector>

class DescriptorValues;
class ClusterDescriptor;

class NormalizedDotProduct_ICM : public Kernel {
public:
  double sigma, sig2, power;
  int no_types, n_icm_coeffs;
  CPKMatrixD icm_coeffs;

  NormalizedDotProduct_ICM();

  NormalizedDotProduct_ICM(double sigma, double power,
                           CPKMatrixD icm_coeffs);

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

  void set_hyperparameters(CPKVectorD new_hyps);

  CPKMatrixD compute_mapping_coefficients(const SparseGP &gp_model,
                                               int kernel_index);
  CPKMatrixD compute_varmap_coefficients(const SparseGP &gp_model,
                                               int kernel_index);
  void write_info(std::ofstream &coeff_file);

};

int get_icm_index(int s1, int s2, int n_types);

#endif
