#ifndef SPARSE_GP_H
#define SPARSE_GP_H

#include "descriptors/descriptor.h"
#include "kernels/kernel.h"
#include "structure.h"
#include <vector>
#include "../pk_linalg.h"



class SparseGP {
public:

	std::vector<double> hyperparameters;

	// Kernel attributes.
	std::vector<Kernel*> kernels;
	std::vector<CPKMatrixD> Kuu_kernels, Kuf_kernels;
	CPKMatrixD Kuu, Kuf;
	std::vector<CPKMatrixD> Kuf_e_noise_Kfu, Kuf_f_noise_Kfu, Kuf_s_noise_Kfu;
	CPKMatrixD KnK_e, KnK_f, KnK_s;
	int n_kernels;
	std::vector<std::vector <int> > CUR_buffer; //[kernel][type]
	int CUR_buffer_threshold;
	double Kuu_jitter;
	bool new_restart;

	// Solution attributes.
	CPKMatrixD Sigma, Kuu_inverse, R_inv, L_inv;
	CPKVectorD alpha, R_inv_diag, L_diag;

	// Training and sparse points.
	std::vector<ClusterDescriptor> sparse_descriptors;
	std::vector<const Structure*> training_structures;
	std::vector<std::vector<std::vector<int> > > sparse_indices; //[kernel][frame][atom id]
	std::vector<std::vector<int> > training_atom_indices;
	std::vector<int> removed_frames; // frame ids dropped by the last cur_Kuu (ascending)
	std::vector<int> ref_frame_ids; // stable id per training frame (parallel to training_structures), assigned at add time
	int frame_id_counter; // monotonic source of ref_frame_ids
	//std::vector<std::vector<std::vector<int> > > cumulative_envs_count;  //[kernel][structure][count_per_type]
	//std::vector<std::vector<std::vector<int> > > cumulative_training_type_count; //[kernel][structure][types]

	// Label attributes.
	CPKVectorD noise_vector, y, e_noise_one, f_noise_one, s_noise_one;
	std::vector<int> label_count;
	CPKVectorD inv_e_noise_one, inv_f_noise_one, inv_s_noise_one;
	int n_energy_labels, n_force_labels, n_stress_labels, n_sparse, n_labels, n_strucs, n_low;
	double energy_noise, force_noise, stress_noise, leverage_score;

	// Likelihood attributes.
	double log_marginal_likelihood, data_fit, complexity_penalty, trace_term, constant_term;
	CPKVectorD likelihood_gradient;

	std::vector<unsigned int> m_iaEnvsAdded;

	double m_fEnergyUnitFactor;


	// Constructors.
	//SparseGP();

	SparseGP( std::vector<Kernel*> kernels, double energy_noise, double force_noise, double stress_noise );

	void initialize_sparse_descriptors( const Structure & structure );

	void add_all_environments( const Structure & structure, bool cur );

	void add_specific_environments( const Structure & structure, const std::vector<int> atoms, bool cur, bool no_kernel_update = false );

	void add_random_environments( const Structure & structure, const std::vector<int> & n_added, bool cur );

	void add_uncertain_environments( const Structure & structure, const std::vector<int> & n_added, const std::vector<double> & uncert_threshold, bool cur );

	void add_uncertain_environments( const Structure & structure, const std::vector<int> & n_added, bool cur );

	void add_mix_environments( const Structure & structure, const std::vector<int> & n_added, const std::vector<double> & uncert_threshold, const std::vector<int> & atoms, bool cur );

	std::vector<CPKVectorD> compute_cluster_uncertainties( const Structure & structure );

	std::vector<std::vector<int> > sort_clusters_by_uncertainty( const Structure & structure, std::vector<CPKVectorD> & variances );

	std::vector<std::vector<int> > sort_clusters_by_uncertainty( const Structure & structure );

	void add_training_structure(
		const Structure & structure, const std::vector<int> atom_indices = {-1}, double rel_e_noise = 1,
		double rel_f_noise = 1, double rel_s_noise = 1, bool no_kernel_update = false
	);

	void update_Kuu( const std::vector<ClusterDescriptor> & cluster_descriptors );

	void update_Kuf( const std::vector<ClusterDescriptor> & cluster_descriptors );

	void stack_Kuu();

	void stack_Kuf();

	void cur_Kuu( const int max_n = 200, const double cutoff = 1.0e-10 );

	void remove_sparse_envs( const std::vector<int> & id_discard, const int ikernel );

	void remove_reference_strucs( const std::vector<int> & id_discard );

	void update_matrices_QR( bool silent=true );

	void update_matrices_QR2( bool silent=true );

	void predict_mean( Structure & structure );

	void predict_local_uncertainties( Structure & structure );

	void predict_SOR( Structure & structure );

	void predict_multiple( Structure & structure, bool mean, bool local, bool sor );

	void predict_DTC( Structure & structure );

	void compute_likelihood_stable();

	double compute_likelihood_gradient_stable( bool precomputed_KnK = false );

	void precompute_KnK();

	void compute_KnK( bool precomputed = false );

	CPKMatrixD compute_dKnK( int i );

	void compute_likelihood();

	double compute_likelihood_gradient( const std::vector<double> & hyperparameters );

	void set_hyperparameters( std::vector<double> hyps );

	void write_mapping_coefficients( std::string file_name, std::string contributor, int kernel_index );

	void write_varmap_coefficients( std::string file_name, std::string contributor, int kernel_index );

	void write_sparse_descriptors( std::string file_name, std::string contributor );

	void write_L_inverse( std::string file_name, std::string contributor );
};



#endif


