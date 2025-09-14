#ifndef SQUARED_EXPONENTIAL_H
#define SQUARED_EXPONENTIAL_H

#include "kernel.h"
//#include "../../contrib/Eigen/Dense"
#include <vector>

class DescriptorValues;
class ClusterDescriptor;

class SquaredExponential : public Kernel {
public:
  double sigma, ls, sig2, ls2;

  SquaredExponential();

  SquaredExponential(double sigma, double ls);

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

  void set_hyperparameters(CPKVectorD hyps);

  CPKMatrixD compute_mapping_coefficients(const SparseGP &gp_model,
                                               int kernel_index);
  CPKMatrixD compute_varmap_coefficients(const SparseGP &gp_model,
                                               int kernel_index);
  void write_info(std::ofstream &coeff_file);

};

#endif
