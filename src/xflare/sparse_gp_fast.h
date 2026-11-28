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


#ifndef INC__SPARSE_GP_FAST_H
#define INC__SPARSE_GP_FAST_H


// This file must always be the first include
#include "../core/pk_global.h"

#include "../core/pk_linalg.h"




#include <memory>
#include <vector>

// Forward declarations only: no Eigen and no heavy project headers here.
class CXF_SparseGP;
class CXF_Structure;
class CXF_ClusterDescriptor;
class CXF_DescriptorValues;


/**
 * Self-contained fast multi-kernel prediction context for NormalizedDotProduct
 * kernels paired with ACE B1, B2, and/or B3 descriptors.
 *
 * Owned as a member of CXF_SparseGP (e.g., `CXF_FastPredContext m_fast_pred;`).
 * Copying a CXF_SparseGP safely constructs a fresh, empty/dirty context rather
 * than deep-copying multi-gigabyte descriptor caches.
 */
class CXF_FastPredContext {
public:
	explicit CXF_FastPredContext( CPKInstance & inst );
	~CXF_FastPredContext();

	CXF_FastPredContext(const CXF_FastPredContext & other);

	CXF_FastPredContext(CXF_FastPredContext && other) noexcept;

	CXF_FastPredContext & operator=(CXF_FastPredContext && other) = delete;
	CXF_FastPredContext & operator=(const CXF_FastPredContext & other) = delete;

	// Returns true iff every kernel is "NormalizedDotProduct" and every
	// descriptor is "B1", "B2", or "B3". Use this in CXF_SparseGP to switch
	// cleanly between the fast and original code branches.
	static bool is_supported(const CXF_SparseGP & gp);

	// Call when sparse environments are added, removed, or reordered.
	// Pass k >= 0 to invalidate only kernel k's descriptor cache; k < 0 invalidates all.
	void invalidate_sparse_cache(int k = -1);

	// Call when m_L_inv or kernel hyperparameters change, but sparse environments did not.
	void invalidate_linv_cache();

	// Call when model structure changes completely (e.g., loading a new model).
	void invalidate_all();

	// Free all cached model matrices (does not affect the sparse GP itself).
	void clear_caches();

	// Fast multi-kernel cluster uncertainty prediction (NormalizedDotProduct).
	// Populates per-kernel dot_slots so a subsequent predict_mean(..., true)
	// can reuse dot_vals across all kernels.
	std::vector<CPKLAVectorD> compute_cluster_uncertainties(
			const CXF_SparseGP & gp,
			const CXF_Structure & structure
	);

	// Fast multi-kernel mean energy, force (and optional #ifdef PREDICT_STRESS)
	// prediction. Writes result into test_structure.m_mean_efs.
	void predict_mean(
			const CXF_SparseGP & gp,
			CXF_Structure & test_structure,
			bool reuse_dot = false
	);

	// -------------------------------------------------------------------------
	// Fast NormalizedDotProduct envs_struc() for training (Regimes 1 & 2)
	// -------------------------------------------------------------------------

	// Regime 1: all existing cached sparse environments (gp.m_sparse_descriptors[k])
	// against `struc`. Set `reuse_dot = true` if compute_cluster_uncertainties() or
	// predict_mean() was already called on this exact frame.
	CPKLAMatrixD envs_struc_cached(
			const CXF_SparseGP & gp,
			int k,
			const CXF_DescriptorValues & struc,
			bool reuse_dot = false
	);

	// Regime 2: build a compact ad-hoc cache once for `new_envs` (newly added
	// reference environments), then call envs_struc_adhoc() repeatedly across
	// all existing training structures without disturbing prediction dot_slots.
	void prepare_adhoc_envs(
			const CXF_SparseGP & gp,
			int k,
			const CXF_ClusterDescriptor & new_envs
	);

	CPKLAMatrixD envs_struc_adhoc(
			const CXF_SparseGP & gp,
			int k,
			const CXF_ClusterDescriptor & new_envs,
			const CXF_DescriptorValues & struc
	);

	// Free ad-hoc cache for kernel k (or all kernels if k < 0).
	void clear_adhoc_envs(int k = -1);



private:
	CPKInstance & m_IN;
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};






#if 0


// Old


#include <memory>
#include <vector>

// Forward declarations only: no Eigen and no heavy project headers here.
class CXF_SparseGP;
class CXF_Structure;

/**
 * Self-contained fast multi-kernel prediction context for NormalizedDotProduct
 * kernels paired with ACE B1, B2, and/or B3 descriptors.
 *
 * Owned as a member of CXF_SparseGP (e.g., `CXF_FastPredContext m_fast_pred;`).
 * Copying a CXF_SparseGP safely constructs a fresh, empty/dirty context rather
 * than deep-copying multi-gigabyte descriptor caches.
 */
class CXF_FastPredContext {
public:
	explicit CXF_FastPredContext( CPKInstance & inst );
	~CXF_FastPredContext();

	CXF_FastPredContext(const CXF_FastPredContext & other);

	CXF_FastPredContext(CXF_FastPredContext && other) noexcept;

	CXF_FastPredContext & operator=(CXF_FastPredContext && other) = delete;
	CXF_FastPredContext & operator=(const CXF_FastPredContext & other) = delete;

	// Returns true iff every kernel is "NormalizedDotProduct" and every
	// descriptor is "B1", "B2", or "B3". Use this in CXF_SparseGP to switch
	// cleanly between the fast and original code branches.
	static bool is_supported(const CXF_SparseGP & gp);

	// Call when sparse environments are added, removed, or reordered.
	// Pass k >= 0 to invalidate only kernel k's descriptor cache; k < 0 invalidates all.
	void invalidate_sparse_cache(int k = -1);

	// Call when m_L_inv or kernel hyperparameters change, but sparse environments did not.
	void invalidate_linv_cache();

	// Call when model structure changes completely (e.g., loading a new model).
	void invalidate_all();

	// Free all cached model matrices (does not affect the sparse GP itself).
	void clear_caches();

	// Fast multi-kernel cluster uncertainty prediction (NormalizedDotProduct).
	// Populates per-kernel dot_slots so a subsequent predict_mean(..., true)
	// can reuse dot_vals across all kernels.
	std::vector<CPKLAVectorD> compute_cluster_uncertainties(
			const CXF_SparseGP & gp,
			const CXF_Structure & structure
	);

	// Fast multi-kernel mean energy, force (and optional #ifdef PREDICT_STRESS)
	// prediction. Writes result into test_structure.m_mean_efs.
	void predict_mean(
			const CXF_SparseGP & gp,
			CXF_Structure & test_structure,
			bool reuse_dot = false
	);

private:
	CPKInstance & m_IN;
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};



#endif





#endif





