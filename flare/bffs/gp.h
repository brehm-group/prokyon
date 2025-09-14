#ifndef GP_H
#define GP_H

#include "../descriptors/descriptor.h"
#include "../kernels/kernel.h"
#include "../structure.h"
//#include "../../contrib/Eigen/Dense"
#include <vector>

class GP {
public:
  CPKVectorD hyperparameters;

  // Kernel attributes.
  std::vector<Kernel *> kernels;
  std::vector<Eigen::MatrixXd> Kff_kernels;
  Eigen::MatrixXd Kff;
  int n_kernels = 0;

  // Solution attributes.
  Eigen::MatrixXd Kff_inverse;
  CPKVectorD alpha;

  // Training points.
  std::vector<Structure> training_structures;

  // Label attributes.
  CPKVectorD noise_vector, y, label_count;
  int n_energy_labels = 0, n_force_labels = 0, n_stress_labels = 0,
      n_labels = 0, n_strucs = 0;
  double energy_noise, force_noise, stress_noise;

  // Likelihood attributes.
  double log_marginal_likelihood, data_fit, complexity_penalty, trace_term,
      constant_term;
  CPKVectorD likelihood_gradient;

  GP();
  GP(std::vector<Kernel *> kernels, double energy_noise, double force_noise,
     double stress_noise);

  // TODO:
  void add_training_structure(const Structure &structure);
  void update_matrices();
  void predict(Structure &structure);
  void compute_likelihood();
  double compute_likelihood_gradient(const CPKVectorD &hyperparameters);
  void set_hyperparameters(CPKVectorD hyps);
};

void assign_kernels(const Eigen::MatrixXd &efs_kernels,
                    Eigen::MatrixXd &Kff_kernels, int n_energy_1, int n_force_1,
                    int n_stress_1, int n_atoms_1, int n_energy_2,
                    int n_force_2, int n_stress_2, int n_atoms_2, int row,
                    int col);

#endif
