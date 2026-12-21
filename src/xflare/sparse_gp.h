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

#include <cstdint>
#include <vector>

#ifdef PK_NDP_FAST_BRANCH
	#include "sparse_gp_fast.h"
#endif



// CUR method: scoring matrix used to rank the redundancy of sparse environments
#define XFLARE_CUR_NONE          0  // No CUR
#define XFLARE_CUR_KUU           1  // Kuu
#define XFLARE_CUR_KNK           2  // KnK (noise-weighted Kuf-row Gram)
#define XFLARE_CUR_KUU_KNK       3  // Kuu + KnK (normalized)

// Frame cap method: score used to rank the reference frames for removal
#define XFLARE_FRAME_CAP_SCALED_LOCAL  1  // sum over the frame's envs of ( c * rho )^(1/root), rho once the frame is gone
#define XFLARE_FRAME_CAP_FEWEST_ENVS   2  // number of sparse envs of the frame

// Solver method: matrix decomposition used to update the model
#define XFLARE_SOLVER_QR          1  // Householder QR of A = [ D^1/2 Kfu ; L^T ], with L L^T = Kuu + jitter
#define XFLARE_SOLVER_CHOLESKY_M  2  // Cholesky of M = A^T A = Kuu + jitter + Kuf D Kfu = Sigma^-1
#define XFLARE_SOLVER_CHOLESKY_C  3  // Cholesky of C = I + B^T B, with B = D^1/2 Kfu L^-T and L L^T = Kuu + jitter, M = L C L^T is never formed






class CXF_SparseGP {
public:

	CXF_SparseGP( CPKInstance & inst, std::vector<CXF_Kernel*> kernels,
		std::vector<CXF_Descriptor*> descriptors, double energy_noise,
		double force_noise, double stress_noise );

	void initialize_sparse_descriptors( const CXF_Structure & structure );

	void add_all_environments( const CXF_Structure & structure, bool cur );

	void add_specific_environments( const CXF_Structure & structure, const std::vector<std::vector<int> > & atoms,
		bool cur, bool no_kernel_update = false );

	void add_random_environments( const CXF_Structure & structure, const std::vector<int> & n_added,
		bool cur );

	void add_uncertain_environments( const CXF_Structure & structure, const std::vector<int> & n_added,
		const std::vector<double> & uncert_threshold, bool cur );

	void add_uncertain_environments( const CXF_Structure & structure, const std::vector<int> & n_added,
		bool cur );

	void add_mix_environments( const CXF_Structure & structure, const std::vector<int> & n_added,
		const std::vector<double> & uncert_threshold, const std::vector<std::vector<int> > & atoms, bool cur );

	std::vector<CPKLAVectorD> compute_cluster_uncertainties( const CXF_Structure & structure );

	std::vector<std::vector<int> > sort_clusters_by_uncertainty( const CXF_Structure & structure,
		std::vector<CPKLAVectorD> & variances );

	std::vector<std::vector<int> > sort_clusters_by_uncertainty( const CXF_Structure & structure );

	void add_training_structure(
		const CXF_Structure & structure, const std::vector<int> atom_indices = {-1}, double rel_e_noise = 1,
		double rel_f_noise = 1, double rel_s_noise = 1, bool no_kernel_update = false
	);

	void update_Kuu( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors );

	void update_Kuf( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors );

	void stack_Kuu();

	#ifdef UNUSED_CODE
		void stack_Kuf();
	#endif

	CPKLAMatrixD Kuu_jittered() const;

	std::vector<int> Kuu_diagonal_blocks() const;

	void CUR_Kuu_legacy( const int max_n = 200, const double cutoff = 1.0e-10 );

	void CUR_Kuu( const std::vector<bool> & prune_kernel = {} );

	void CUR_KnK( const std::vector<bool> & prune_kernel = {} );

	void CUR_Kuu_KnK( const std::vector<bool> & prune_kernel = {} );

	void run_CUR( const std::vector<bool> & prune_kernel = {} );

	std::vector<bool> CUR_full_buffer() const;

	bool frame_buffer_full() const;

	void cap_reference_frames();

	std::vector<int> CUR_type_caps( const int ikernel );

	void cap_sparse_envs( const int ikernel, const std::vector<double> & scores,
		const std::vector<int> & caps );

	void remove_sparse_envs( const std::vector<int> & id_discard, const int ikernel, const char *label = "CUR",
		const bool reset_buffer = true );

	void remove_reference_strucs( const std::vector<int> & id_discard );

	void update_matrices_QR( bool silent=true );

	void update_matrices_Cholesky_M( bool silent=true, bool use_cache=true );

	void update_matrices_Cholesky_C( bool silent=true, bool use_cache=true );

	void predict_mean( CXF_Structure & structure, bool loc_unc_already_computed=false );

	void predict_local_uncertainties( CXF_Structure & structure );

	void predict_SOR( CXF_Structure & structure );

	void predict_DTC( CXF_Structure & structure );

	// envs_struc of the sparse set vs the structure, stacked over the kernels as the rows of Kuu
	void stack_envs_struc( const CXF_Structure & structure, CPKLAMatrixD & kernel_mat );

	// True if structure.m_kernel_mat matches the current sparse set and hyperparameters
	bool has_kernel_mat( const CXF_Structure & structure ) const;

	// Stores stack_envs_struc() in structure.m_kernel_mat; the predictions and add_training_structure() use it
	void keep_kernel_mat( CXF_Structure & structure );

	void free_kernel_mat( CXF_Structure & structure );

	void compute_likelihood_stable();

	double compute_likelihood_gradient_stable();

	double label_leverage_sum( const CPKLAVectorD & noise_one ) const;

	bool KnK_cache_usable() const;

	void KnK_check_sizes() const;

	void precompute_KnK();

	void KnK_cache_clear();

	#ifdef UNUSED_CODE
	void compute_KnK( bool precomputed = false );

	CPKLAMatrixD compute_dKnK( int i );
	#endif

	CPKLAMatrixD KnK_noise_product( const CPKLAMatrixD & A, const CPKLAMatrixD & B, const CPKLAVectorD & noise_one );

	CPKLAMatrixD KnK_block( int i, int j ) const;

	void KnK_update_labels( std::vector<int> & cols, double sign );

	void KnK_insert_envs( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors );

	void KnK_remove_envs( int ikernel, std::vector<int> & id_keep );

	bool C_mat_cache_usable() const;

	double C_mat_max_diagonal( const std::vector<double> & hyps ) const;

	void C_mat_check_sizes() const;

	void precompute_C_mat();

	void C_mat_cache_clear();

	void C_mat_update_labels( std::vector<int> & cols, double sign );

	void C_mat_insert_envs( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors );

	void C_mat_remove_envs( int ikernel, std::vector<int> & id_keep );

	void C_mat_transform_rows( CPKLAMatrixD & X, const std::vector<int> & n_old, const std::vector<int> & n_lead,
			const std::vector<std::vector<int> > & keep, const std::vector<CPKLAMatrixD> & V, const std::vector<CPKLAMatrixD> & T );

	void C_mat_noise_product_add( CPKLAMatrixD & C, double sign, const CPKLAMatrixD & A, const CPKLAMatrixD & B, const CPKLAVectorD & noise_one );

	void compute_likelihood();

	double compute_likelihood_gradient( const std::vector<double> & hyperparameters );

	void set_hyperparameters( std::vector<double> hyps );

	void write_mapping_coefficients( std::string file_name, std::string contributor, int kernel_index );

	void write_varmap_coefficients( std::string file_name, std::string contributor, int kernel_index );

	void write_sparse_descriptors( std::string file_name, std::string contributor );

	void write_L_inverse( std::string file_name, std::string contributor );

	// Some code branches may have caches for faster prediction
	// which need to be rebuilt if the model changes
	void InvalidateEnvCaches();


	/***********************************************************************************************/


	CPKInstance & m_IN;
	CPKLinAlg & m_LA;


	/////////////////////////////


	CPKLAMatrixD m_Kuu;

	//CPKLAMatrixD m_Kuf; // Never built: the solvers work on m_Kuf_kernels

	//CPKLAMatrixD m_KnK_e, m_KnK_f, m_KnK_s; // Only compute_KnK() filled them

	// Solution attributes.
	CPKLAMatrixD m_R_inv, m_L_inv;
	//CPKLAMatrixD m_Sigma; // = R_inv * R_inv^T, formed in compute_likelihood_gradient_stable(), its only user
	//CPKLAMatrixD m_Kuu_inverse; // Never built: predict_DTC() uses L_inv, compute_likelihood*() build their own
	CPKLAVectorD m_alpha, m_R_inv_diag, m_L_diag;

	// Label attributes.
	CPKLAVectorD m_noise_vector, m_y, m_e_noise_one, m_f_noise_one, m_s_noise_one;
	CPKLAVectorD m_inv_e_noise_one, m_inv_f_noise_one, m_inv_s_noise_one;


	CPKLAVectorD m_likelihood_gradient;


	/////////////////////////////



	std::vector<double> m_hyperparameters;

	// Kernel attributes.
	std::vector<CXF_Kernel*> m_kernels;
	std::vector<CXF_Descriptor*> m_oaDescriptors; // MB: Added on 23.11.2026
	std::vector<CPKLAMatrixD> m_Kuu_kernels, m_Kuf_kernels;
	std::vector<CPKLAMatrixD> m_Kuf_e_noise_Kfu, m_Kuf_f_noise_Kfu, m_Kuf_s_noise_Kfu;
	// C_mat cache of update_matrices_Cholesky_C(), normalized by sigma and noise like the KnK cache
	std::vector<std::vector<CPKLAMatrixD> > m_C_mat_L;            //[kernel][type] chol( Kuu / sig^2 + jitter I )
	std::vector<CPKLAMatrixD> m_C_mat_e, m_C_mat_f, m_C_mat_s;    //[i * nk + j] B^T_i diag( noise_one ) B^T_j^T
	std::vector<CPKLAVectorD> m_C_vec_e, m_C_vec_f, m_C_vec_s;    //[kernel] B^T_i ( noise_one * y )
	int m_n_kernels;
	std::vector<std::vector <int> > m_CUR_buffer; //[kernel][type] envs added to a kernel since its last prune
	std::vector<int> m_CUR_buffer_threshold; //[kernel] envs a kernel must collect before it is pruned
	int m_CUR_method; // CUR method: 1 = Kuu, 2 = KnK (noise-weighted Kuf-row Gram), 3 = Kuu + KnK (normalized)
	bool m_CUR_seq_scores; // update the scores after each removed env (sequential greedy selection)
	std::vector<int> m_avg_env_per_type; //[kernel] CUR per-type cap mean-anchored by system composition (0 = all types capped at min_env_per_type)
	std::vector<int> m_min_env_per_type; //[kernel] lower bound for the per-type cap
	double m_eps_floor; // floor for the CUR score regularizer
	double m_tie_rel_tol; // CUR scores within this relative tolerance are ties, resolved oldest-first
	int m_frame_cap; // maximum number of reference frames kept (0 = no cap)
	int m_frame_buffer; // frames above m_frame_cap that trigger a pass of cap_reference_frames()
	int m_frame_cap_method; // frame cap method: 1 = scaled_local, 2 = fewest_envs
	int m_frame_cap_root; // root n of the scaled_local frame score
	double m_frame_tie_rel_tol; // frame scores within this relative tolerance are ties, resolved oldest-first
	std::vector<std::vector<double> > m_frame_cap_scale; //[kernel][atom] selector scale factors c of the scaled_local frame score (empty = 1)
	std::vector<int> m_counts_per_type; // number of atoms per type in the system, to weight the per-type cap
	std::vector<std::string> m_type_names; // species names, to label the per-type CUR output
	int m_alpha_refine_steps; // maximum refinement steps of alpha in update_matrices_Cholesky_M() (0 = off)
	double m_Kuu_jitter; // relative to sigma^2 of each kernel
	bool m_new_restart;


	// Training and sparse points.
	std::vector<CXF_ClusterDescriptor> m_sparse_descriptors;
	std::vector<const CXF_Structure*> m_training_structures;
	std::vector<std::vector<std::vector<int> > > m_sparse_indices; //[kernel][frame][atom id]
	std::vector<std::vector<int> > m_training_atom_indices;
	std::vector<int> m_removed_frames; // frame ids dropped by the last run_CUR or frame cap (ascending, numbered before the drops)
	std::vector<int> m_ref_frame_ids; // stable id per training frame (parallel to training_structures), assigned at add time
	int m_frame_id_counter; // monotonic source of ref_frame_ids
	//std::vector<std::vector<std::vector<int> > > m_cumulative_envs_count;  //[kernel][structure][count_per_type]
	//std::vector<std::vector<std::vector<int> > > m_cumulative_training_type_count; //[kernel][structure][types]

	// Label attributes.
	std::vector<int> m_label_count;
	int m_n_energy_labels, m_n_force_labels, m_n_stress_labels, m_n_sparse, m_n_labels, m_n_strucs;
	int m_n_labels_dropped; // label columns dropped by remove_reference_strucs() so far
	int m_n_labels_dropped_last; // m_n_labels_dropped at the last build of the C_mat cache
	int m_n_labels_cached; // label columns in the C_mat cache
	double m_energy_noise, m_force_noise, m_stress_noise;

	// Likelihood attributes.
	double m_log_marginal_likelihood, m_data_fit, m_complexity_penalty, m_trace_term, m_constant_term;

	std::vector<unsigned int> m_iaEnvsAdded;

	// RNG used by add_random_environments(). Left unseeded it falls back to the fixed
	// mt19937 default seed, so the selection is reproducible across runs; call
	// m_oRandom.srand( seed ) to draw a different stream
	CPKRandom m_oRandom;


	#ifdef PK_NDP_FAST_BRANCH
		CXF_FastPredContext m_fast_pred;
	#endif

	bool m_bBranchLoadFast;
	bool m_bBranchPredMeanFast;
	bool m_bBranchPredVarFast;
	bool m_bBranchTrainFast;
};










#endif


