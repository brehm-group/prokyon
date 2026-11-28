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

// Solver method: matrix decomposition used to update the model
#define XFLARE_SOLVER_QR         1  // Householder QR of A matrix
#define XFLARE_SOLVER_CHOLESKY   2  // Cholesky of M matrix




#ifdef PK_MB_FAST_PREDICT_B2_NDP


	class CXF_LInvSpeciesCache {
	public:

		explicit CXF_LInvSpeciesCache( CPKInstance & inst ) : m_IN( inst ) {
		}

		void build( const CPKLAMatrixD & L_inv, const std::vector<CXF_ClusterDescriptor> & sparse_descriptors );

		void PrintBufferSize() const;

 		/*************************************************************************/

		struct RowStrip {
			explicit RowStrip( CPKInstance & inst ) : L_strip( inst ) {
			}
			int r0 = 0;    // starting row in species block
			int mr = 0;    // strip height (<= MB)
			int k_len = 0; // active columns = r0 + mr (lower-triangular)
			CPKLAMatrixD L_strip; // (mr x k_len), column-major
		};

		struct SpeciesBlock {
			int n_sparse = 0;
			std::vector<RowStrip> strips;
		};

		struct KernelBlock {
			explicit KernelBlock( CPKInstance & inst ) : dense_fallback( inst ) {
			}
			bool is_block_lower_tri = true;
			int n_types = 0;
			int n_clusters = 0;
			std::vector<int> c_sparse;
			std::vector<SpeciesBlock> by_species;
			CPKLAMatrixD dense_fallback; // empty unless !is_block_lower_tri
		};

 		/*************************************************************************/

		CPKInstance & m_IN;

		static constexpr int MB = 128; // row-strip height (~32-48 KB Q_strip in L1/L2)

		std::vector<KernelBlock> by_kernel;

	};









	// -----------------------------------------------------------------------------
	// 1. Transposed (n_cols x mb) compressed block cache (built once per envs)
	// -----------------------------------------------------------------------------
	class CXF_PredCache {
	public:

		explicit CXF_PredCache( CPKInstance & inst ) : m_IN( inst ) {
		}

		void build(const CXF_ClusterDescriptor & envs, int nos_, int N_, int lmax_);

		void PrintBufferSize() const;

		/*************************************************************************/

		struct PairBlock {
			explicit PairBlock( CPKInstance & inst ) : E_sub_T( inst ) {
			}
			int s1 = 0, s2 = 0, n_cols = 0;
			std::vector<int> orig_cols;
			std::vector<int> e_rows;
			CPKLAMatrixD E_sub_T; // (n_cols x e_rows.size()), column-major
		};

		struct SpeciesCache {
			int n_sparse = 0;
			std::vector<PairBlock> blocks;
		};

		/*************************************************************************/

		CPKInstance & m_IN;

		int nos = 0, N = 0, lmax = 0, n_l = 0, n_radial = 0, n_blocks = 0;
		std::vector<SpeciesCache> by_species;

	};



	// -----------------------------------------------------------------------------
	// 2. Persistent workspace (reused across all structures)
	// -----------------------------------------------------------------------------
	class CXF_PredWorkspace {
	public:

		explicit CXF_PredWorkspace( CPKInstance & inst ) : m_IN( inst ) {
		}

		~CXF_PredWorkspace() {
		}

		CXF_PredWorkspace( const CXF_PredWorkspace & ) = delete;

		CXF_PredWorkspace & operator = ( const CXF_PredWorkspace & ) = delete;

		void PrintBufferSize() const;

		/*************************************************************************/

		CPKInstance & m_IN;

		CPKUninitializedAlignedBuffer dot_buf;       // kernel 0 dot_vals (preserved for reuse_dot)
		CPKUninitializedAlignedBuffer extra_dot_buf; // only allocated if m_n_kernels > 1
		CPKUninitializedAlignedBuffer W_buf;         // K_s^T during variance; W during mean prediction
		CPKUninitializedAlignedBuffer S_buf;
		CPKUninitializedAlignedBuffer W_sub_buf;
		CPKUninitializedAlignedBuffer V_buf;
		CPKUninitializedAlignedBuffer thr_pred_buf;
		CPKUninitializedAlignedBuffer thr_q_buf;

		// Metadata saved by compute_b2_dot_vals() for reuse_dot = true
		int cached_n_types = 0;
		size_t cached_total_dot = 0;
		std::vector<int> cached_n_sparse;
		std::vector<int> cached_n_struc;
		std::vector<size_t> cached_dot_off;
		std::vector<std::vector<uint8_t>> cached_valid_atom;
		std::vector<std::vector<uint64_t>> cached_sbv_mask;
	};


#endif // PK_MB_FAST_PREDICT_B2_NDP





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

	#ifndef PK_XFLARE_NO_KUF
		void stack_Kuf();
	#endif

	CPKLAMatrixD Kuu_jittered() const;

	void CUR_Kuu_legacy( const int max_n = 200, const double cutoff = 1.0e-10 );

	void CUR_Kuu( const std::vector<bool> & prune_kernel = {} );

	void CUR_KnK( const std::vector<bool> & prune_kernel = {} );

	void CUR_Kuu_KnK( const std::vector<bool> & prune_kernel = {} );

	void run_CUR( const std::vector<bool> & prune_kernel = {} );

	std::vector<bool> CUR_full_buffer() const;

	std::vector<int> CUR_type_caps( const int ikernel );

	void cap_sparse_envs( const int ikernel, const std::vector<double> & scores,
		const std::vector<int> & caps );

	void remove_sparse_envs( const std::vector<int> & id_discard, const int ikernel );

	void remove_reference_strucs( const std::vector<int> & id_discard );

	void update_matrices_QR( bool silent=true );

	void update_matrices_Cholesky( bool silent=true );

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

	double compute_likelihood_gradient_stable( bool precomputed_KnK = false );

	bool KnK_cache_usable() const;

	void KnK_check_sizes() const;

	void precompute_KnK();

	void KnK_cache_clear();

	void compute_KnK( bool precomputed = false );

	CPKLAMatrixD compute_dKnK( int i );

	CPKLAMatrixD KnK_noise_product( const CPKLAMatrixD & A, const CPKLAMatrixD & B, const CPKLAVectorD & noise_one );

	CPKLAMatrixD KnK_block( int i, int j ) const;

	void KnK_update_labels( std::vector<int> & cols, double sign );

	void KnK_insert_envs( const std::vector<CXF_ClusterDescriptor> & cluster_descriptors );

	void KnK_remove_envs( int ikernel, std::vector<int> & id_keep );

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


	#ifdef PK_MB_FAST_PREDICT_B2_NDP

		void compute_b2_dot_vals( const CXF_PredCache & pred_cache, const CXF_DescriptorValues & struc,
			bool use_extra_dot_buf = false );

		CPKLAVectorD compute_uncertainties_from_dots(
				CPKInstance & inst,
				const CXF_ClusterDescriptor & envs,
				const CXF_DescriptorValues & struc,
				const double sig_sq,
				const CXF_LInvSpeciesCache::KernelBlock & kb,
				const double * dot_ptr,
				const std::vector<size_t> & dot_off,
				const size_t total_dot
		);

		std::vector<CPKLAVectorD> compute_cluster_uncertainties_fast_ndp( const CXF_Structure & structure );

		CPKLAVectorD envs_struc_predict_mean_ndp_b2(
				const CXF_ClusterDescriptor & envs,
				const CXF_DescriptorValues & struc,
				const std::vector<double> & hyps,
				const CPKLAVectorD & alpha,
				bool reuse_dot = false
		);

	#endif


	/***********************************************************************************************/


	CPKInstance & m_IN;
	CPKLinAlg & m_LA;


	/////////////////////////////


	CPKLAMatrixD m_Kuu;

	#ifndef PK_XFLARE_NO_KUF
		CPKLAMatrixD m_Kuf;
	#endif

	CPKLAMatrixD m_KnK_e, m_KnK_f, m_KnK_s;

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
	int m_n_kernels;
	std::vector<std::vector <int> > m_CUR_buffer; //[kernel][type] envs added to a kernel since its last prune
	std::vector<int> m_CUR_buffer_threshold; //[kernel] envs a kernel must collect before it is pruned
	int m_CUR_method; // CUR method: 1 = Kuu, 2 = KnK (noise-weighted Kuf-row Gram), 3 = Kuu + KnK (normalized)
	bool m_CUR_seq_scores; // update the scores after each removed env (sequential greedy selection)
	int m_avg_env_per_type; // CUR per-type cap mean-anchored by system composition (0 = all types capped at min_env_per_type)
	int m_min_env_per_type; // lower bound for the per-type cap
	double m_eps_floor; // floor for the CUR score regularizer
	double m_tie_rel_tol; // CUR scores within this relative tolerance are ties, resolved oldest-first
	std::vector<int> m_counts_per_type; // number of atoms per type in the system, to weight the per-type cap
	std::vector<std::string> m_type_names; // species names, to label the per-type CUR output
	double m_Kuu_jitter; // relative to sigma^2 of each kernel
	bool m_new_restart;


	// Training and sparse points.
	std::vector<CXF_ClusterDescriptor> m_sparse_descriptors;
	std::vector<const CXF_Structure*> m_training_structures;
	std::vector<std::vector<std::vector<int> > > m_sparse_indices; //[kernel][frame][atom id]
	std::vector<std::vector<int> > m_training_atom_indices;
	std::vector<int> m_removed_frames; // frame ids dropped by the last cur_Kuu (ascending)
	std::vector<int> m_ref_frame_ids; // stable id per training frame (parallel to training_structures), assigned at add time
	int m_frame_id_counter; // monotonic source of ref_frame_ids
	//std::vector<std::vector<std::vector<int> > > m_cumulative_envs_count;  //[kernel][structure][count_per_type]
	//std::vector<std::vector<std::vector<int> > > m_cumulative_training_type_count; //[kernel][structure][types]

	// Label attributes.
	std::vector<int> m_label_count;
	int m_n_energy_labels, m_n_force_labels, m_n_stress_labels, m_n_sparse, m_n_labels, m_n_strucs;
	double m_energy_noise, m_force_noise, m_stress_noise;

	// Likelihood attributes.
	double m_log_marginal_likelihood, m_data_fit, m_complexity_penalty, m_trace_term, m_constant_term;

	std::vector<unsigned int> m_iaEnvsAdded;

	// RNG used by add_random_environments(). Left unseeded it falls back to the fixed
	// mt19937 default seed, so the selection is reproducible across runs; call
	// m_oRandom.srand( seed ) to draw a different stream
	CPKRandom m_oRandom;



	#ifdef PK_MB_FAST_PREDICT_B2_NDP

		std::vector<CXF_PredCache*> m_oaPredCache;
		CXF_PredWorkspace m_oPredWorkspace;
		CXF_LInvSpeciesCache m_oLInvCache;

		bool m_bPredCacheInvalid;
		bool m_bLInvCacheInvalid;
		bool m_bBranch_One_NDP_B2;

	#endif


	#ifdef PK_NDP_FAST_BRANCH
		CXF_FastPredContext m_fast_pred;
	#endif
};










#endif


