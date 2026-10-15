/*######################################################################
######               _____   _       ___    _____   _____         ######
######              |  ___| | |     / _ \  | ___ \ |  ___|        ######
######       __  __ | |_    | |    / /_\ \ | |_/ / | |__          ######
######       \ \/ / |  _|   | |    |  _  | |    /  |  __|         ######
######        >  <  | |     | |__  | | | | | |\ \  | |___         ######
######       /_/\_\ \_|     \____| \_| |_/ \_| \_| \____/         ######
######                                                            ######
######         Machine Learning for Atomistic Simulation          ######
######              using Sparse Gaussian Processes               ######
######                                                            ######
######    (c) Hossam Elgabarty, Omid Shayestehpour,               ######
######        Robert Schade, Martin Brehm                         ######
######        2024 - 2026                                         ######
######        Paderborn University, Germany                       ######
######                                                            ######
######    https://prokyon-lib.org/                                ######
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


#ifndef INC__SPARSE_GP_H
#define INC__SPARSE_GP_H


// This file must always be the first include
#include "../core/pk_global.h"


#include "descriptors/descriptor.h"
#include "kernels/kernel.h"
#include "structure.h"

#include "../core/pk_linalg.h"
#include "../core/pk_random.h"
#include "../core/pk_instance.h"

#include <vector>



class SparseGP {
public:

	SparseGP( CPKInstance & inst, std::vector<Kernel*> kernels, double energy_noise, double force_noise, double stress_noise );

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

	void CUR_Kuu_legacy( const int max_n = 200, const double cutoff = 1.0e-10 );

	void CUR_Kuu( const std::vector<bool> & prune_kernel = {} );

	void CUR_KnK( const std::vector<bool> & prune_kernel = {} );

	void CUR_Kuu_KnK( const std::vector<bool> & prune_kernel = {} );

	void run_CUR( const std::vector<bool> & prune_kernel = {} );

	std::vector<bool> CUR_full_buffer() const;

	std::vector<int> CUR_type_caps( const int ikernel );

	void cap_sparse_envs( const int ikernel, const std::vector<double> & scores, const std::vector<int> & caps );

	void remove_sparse_envs( const std::vector<int> & id_discard, const int ikernel );

	void remove_reference_strucs( const std::vector<int> & id_discard );

	void update_matrices_QR( bool silent=true );

	void update_matrices_QR_Cholesky( bool silent=true );

	void predict_mean( Structure & structure );

	void predict_local_uncertainties( Structure & structure );

	void predict_SOR( Structure & structure );

	void predict_multiple( Structure & structure, bool mean, bool local, bool sor );

	void predict_DTC( Structure & structure );

	void compute_likelihood_stable();

	double compute_likelihood_gradient_stable( bool precomputed_KnK = false );

	bool KnK_cache_usable() const;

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


	/***********************************************************************************************/


	CPKInstance & m_IN;
	CPKLinAlg & m_LA;


	/////////////////////////////


	CPKMatrixD Kuu, Kuf;
	CPKMatrixD KnK_e, KnK_f, KnK_s;

	// Solution attributes.
	CPKMatrixD Sigma, Kuu_inverse, R_inv, L_inv;
	CPKVectorD alpha, R_inv_diag, L_diag;

	// Label attributes.
	CPKVectorD noise_vector, y, e_noise_one, f_noise_one, s_noise_one;
	CPKVectorD inv_e_noise_one, inv_f_noise_one, inv_s_noise_one;


	CPKVectorD likelihood_gradient;


	/////////////////////////////



	std::vector<double> hyperparameters;

	// Kernel attributes.
	std::vector<Kernel*> kernels;
	std::vector<CPKMatrixD> Kuu_kernels, Kuf_kernels;
	std::vector<CPKMatrixD> Kuf_e_noise_Kfu, Kuf_f_noise_Kfu, Kuf_s_noise_Kfu;
	int n_kernels;
	std::vector<std::vector <int> > CUR_buffer; //[kernel][type] envs added to a kernel since its last prune
	int CUR_buffer_threshold; // applied to each kernel individually
	int CUR_method; // CUR method: 1 = Kuu, 2 = KnK (noise-weighted Kuf-row Gram), 3 = Kuu + KnK (normalized)
	bool CUR_seq_scores; // update the scores after each removed env (sequential greedy selection)
	int avg_env_per_type; // CUR per-type cap mean-anchored by system composition (0 = all types capped at min_env_per_type)
	int min_env_per_type; // lower bound for the per-type cap
	double eps_floor; // floor for the CUR score regularizer
	double tie_rel_tol; // CUR scores within this relative tolerance are ties, resolved oldest-first
	std::vector<int> counts_per_type; // number of atoms per type in the system, to weight the per-type cap
	double Kuu_jitter;
	bool new_restart;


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
	std::vector<int> label_count;
	int n_energy_labels, n_force_labels, n_stress_labels, n_sparse, n_labels, n_strucs;
	double energy_noise, force_noise, stress_noise;

	// Likelihood attributes.
	double log_marginal_likelihood, data_fit, complexity_penalty, trace_term, constant_term;

	std::vector<unsigned int> m_iaEnvsAdded;

	double m_fEnergyUnitFactor;

	// RNG used by add_random_environments(). Left unseeded it falls back to the fixed
	// mt19937 default seed, so the selection is reproducible across runs; call
	// m_oRandom.srand( seed ) to draw a different stream
	CPKRandom m_oRandom;


};



#endif


