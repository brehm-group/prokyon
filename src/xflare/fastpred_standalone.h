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


#ifndef INC__FASTPRED_STANDALONE_H
#define INC__FASTPRED_STANDALONE_H


// This file must always be the first include
#include "../core/pk_global.h"




#define CXF_FASTPOT_WITH_FLARE




/**
 * CXF_FastPotential — Standalone, self-contained fast mean-prediction engine
 * ("Option 3") for FLARE-style NormalizedDotProduct (power = 2, extensible to
 * higher integer powers) ACE B1 / B2 / B3 potentials.
 *
 * Compile-time switches:
 *   - CXF_FASTPOT_WITH_FLARE   : Enable CPKInstance & m_IN integration,
 *                                build_from_sparse_gp(), and predict(CXF_Structure&)
 *   - CXF_FASTPOT_USE_CBLAS    : Use CBLAS (cblas_dgemm / cblas_sgemm, e.g. OpenBLAS)
 *   - CXF_FASTPOT_CBLAS_HEADER : Custom CBLAS header path (default: <cblas.h>)
 *   - CXF_FASTPOT_USE_BF16     : Enable native BF16 GEMM (cblas_sbgemm) in rough mode
 *   - CXF_FASTPOT_USE_EIGEN    : Fallback GEMM backend when CBLAS is disabled
 *   - CXF_FASTPOT_USE_OMP      : Enable OpenMP parallelism (auto-enabled if _OPENMP)
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>


#ifdef CXF_FASTPOT_WITH_FLARE
	#include "../core/pk_linalg.h"
	class CPKInstance;
	class CXF_SparseGP;
	class CXF_Structure;
#endif


enum class FastPotKernelRegime : uint8_t {
	Auto         = 0, // Automatic selection per kernel/species based on FLOPs & memory
	BlockBeta    = 1, // Regime I:   exact two-sided block-sparse beta_s (B1, compact B2)
	SpectralQ    = 2, // Regime II:  orthonormal Q_s * Lambda_s * Q_s^T (large B2, rough mode)
	BlockSparseE = 3, // Regime III: block-sparse dual E_sub_T (exact power >= 3, high-D B3)
	LinearW      = 4, // Regime IV:  exact single-vector collapse w_s (power == 1)
	SubspaceDual = 5  // Regime V:   Active-Subspace U_s + compact FP64 dual C_s (compressed power >= 3)
};


enum class FastPotDescKind : uint8_t {
	Unknown = 0,
	B1      = 1,
	B2      = 2,
	B3      = 3
};


struct FastPotBuildOptions {
	// Target RMS force approximation tolerance in kJ mol^-1 A^-1.
	//   <= 0.0 : High-accuracy mode (default; matches FP64 GP to < 1e-3 kJ mol^-1 A^-1).
	//   >  0.0 : Adaptive rough mode (data-weighted spectral pruning, weak block
	//            pruning, and optional ScaledFloat16 disk / BF16 compute).
	double force_tol = 0.0;

	// High-accuracy SpectralQ settings (used when force_tol <= 0.0):
	double eig_abs_tol      = 1.0e-4; // Drop |lambda_r| < eig_abs_tol (kJ mol^-1)
	double fp64_head_thresh = 50.0;   // Keep |lambda_r| > thresh in FP64
	int    max_fp64_head    = 64;     // Cap on FP64 head modes per species

	// Cubic Hermite radial spline intervals per species pair (0 = exact analytic eval).
	int spline_grid_points = 256;

	// Storage / compute precision options (engaged automatically when force_tol > 0.0):
	bool enable_scaled_fp16_disk = true;
	bool enable_bf16_compute     = false; // Requires CXF_FASTPOT_USE_BF16

	// Override automatic regime selection (default: Auto).
	FastPotKernelRegime force_regime = FastPotKernelRegime::Auto;

	// Print build diagnostics via m_IN.pkiprintf() (or stdout standalone).
	bool verbose = false;
};


struct FastPotKernelReport {
	int                 kernel_index = 0;
	FastPotDescKind     desc_kind    = FastPotDescKind::Unknown;
	int                 power        = 2;
	int                 n_desc_total = 0;
	std::vector<FastPotKernelRegime> regime_by_species;
	std::vector<int>    orig_rank_by_species;
	std::vector<int>    kept_rank_by_species;
	std::vector<int>    total_blocks_by_species;
	std::vector<int>    kept_blocks_by_species;
	bool                uses_fp16_disk    = false;
	bool                uses_bf16_compute = false;
	size_t              ram_bytes         = 0;
	size_t              est_file_bytes    = 0;
};


struct FastPotBuildReport {
	bool   success       = false;
	double build_time_ms = 0.0;
	size_t total_ram_bytes      = 0;
	size_t total_est_file_bytes = 0;

	// Populated when a calibration structure is passed to build_from_sparse_gp().
	bool   calibrated                = false;
	double calib_energy_err_per_atom = 0.0; // |E_fast - E_ref| / N_atoms
	double calib_force_rmse          = 0.0; // RMS force error vs. reference
	double calib_force_max_err       = 0.0; // Max component force error

	std::vector<FastPotKernelReport> kernels;
	std::string message;
};


/**
 * Zero-copy view of a precomputed neighbor list for predict_from_neighbors().
 *
 * Compatible directly with:
 *   - FLARE CXF_Structure: column-major m_relative_positions -> rel_stride = 1,
 *     n_force_atoms = n_atoms, neigh_species = m_neighbor_species.data().
 *   - LAMMPS / external MD engines: ghost atoms supported via n_force_atoms >= n_atoms,
 *     interleaved (r, x, y, z) buffers supported via rel_stride = 4.
 */
struct FastPotNeighborView {
	int n_atoms       = 0; // Local/central atoms (0 .. n_atoms - 1)
	int n_force_atoms = 0; // Size of output force array / 3 (>= n_atoms; 0 => n_atoms)
	double volume     = 0.0; // Cell volume for stress normalization (optional)

	const int *species = nullptr; // [n_atoms], species id in [0, n_species - 1]

	// CSR neighbor list of length n_atoms + 1 and total_neighbors = neigh_offsets[n_atoms]
	const int *neigh_offsets = nullptr; // [n_atoms + 1]
	const int *neigh_indices = nullptr; // [total_neighbors], in [0, n_force_atoms - 1]
	const int *neigh_species = nullptr; // [total_neighbors] (optional if species covers all)

	// Relative vectors (r, dx, dy, dz) from central atom i to neighbor j (r_j - r_i).
	// Entry k is read at ptr[k * rel_stride].
	const double *rel_r = nullptr;
	const double *rel_x = nullptr;
	const double *rel_y = nullptr;
	const double *rel_z = nullptr;
	std::ptrdiff_t rel_stride = 1;
};


/**
 * Lightweight global diagnostics from the most recent ZBL evaluation.
 */
struct FastPotZBLStats {
	double total_energy     = 0.0; // Total ZBL repulsion energy [kJ mol^-1]
	double max_pair_energy  = 0.0; // Highest single-pair ZBL energy [kJ mol^-1]
	int    num_capped_pairs = 0;   // Pairs below r_min safeguard (linear continuation)
};


/**
 * Standalone fast potential class (Option 3).
 *
 * Threading model: internally OpenMP-parallel per call and reuses internal scratch
 * buffers across MD steps (zero per-step heap allocations). Do not invoke predict*()
 * concurrently on the same CXF_FastPotential instance from multiple host threads.
 */
class CXF_FastPotential {
public:

#ifdef CXF_FASTPOT_WITH_FLARE
	explicit CXF_FastPotential( CPKInstance & inst );
#else
	CXF_FastPotential();
#endif

	~CXF_FastPotential();

	CXF_FastPotential( CXF_FastPotential && other ) noexcept;

#ifdef CXF_FASTPOT_WITH_FLARE
	CXF_FastPotential & operator = ( CXF_FastPotential && other ) = delete;
#else
	CXF_FastPotential & operator = ( CXF_FastPotential && other ) noexcept;
#endif

	CXF_FastPotential( const CXF_FastPotential & ) = delete;
	CXF_FastPotential & operator = ( const CXF_FastPotential & ) = delete;

	// Model state & metadata
	void   clear();
	bool   is_loaded() const;
	int    n_kernels() const;
	int    n_species() const;
	double max_cutoff() const;
	size_t estimated_ram_bytes() const;
	size_t estimated_file_bytes() const;

	// Optional element metadata (e.g., atomic numbers Z for LAMMPS species mapping)
	void set_species_atomic_numbers( const std::vector<int> & atomic_numbers );
	const std::vector<int> & species_atomic_numbers() const;

	// -------------------------------------------------------------------------
	// Optional short-range ZBL repulsion (distance-cutoff matrix mode)
	// Any species with Z <= 0 or cutoff_matrix(a, b) <= 0 disables that pair.
	// -------------------------------------------------------------------------
	void set_zbl(
			const std::vector<int> & species_Z,
			const double *           cutoff_matrix,
			int                      n_species,
			double                   max_pair_energy = 1.0e6,
			int                      poly_order      = 5
		);
	void   clear_zbl();
	bool   has_zbl() const;
	double zbl_max_cutoff() const;
	const FastPotZBLStats & last_zbl_stats() const;

	// -------------------------------------------------------------------------
	// Neighbor-list mode for predict_from_positions():
	//   - Snapshot mode (default, skin <= 0.0): stateless; rebuilds the fast
	//     cell-packed neighbor list on every call. Safe for random snapshots
	//     and arbitrary changes in atom count or ordering.
	//   - MD mode (skin > 0.0): enables exact displacement-tracked Verlet skin
	//     caching (expects constant atom ordering across steps; auto-rebuilds
	//     on n_atoms/species/periodicity/cutoff change or when
	//     d_(1) + d_(2) + cell_strain >= skin).
	// -------------------------------------------------------------------------
	void   set_verlet_skin( double skin );
	double verlet_skin() const;
	void   reset_verlet_cache();
	size_t verlet_rebuild_count() const;
	size_t verlet_reuse_count() const;

	// Human-readable summary of kernels, regimes, ranks, and memory footprint
	std::string summary_string() const;

	// -------------------------------------------------------------------------
	// Primary standalone prediction APIs (zero FLARE dependency)
	// -------------------------------------------------------------------------

	/**
	 * Predict total energy, atomic forces, and optional 6-component stress tensor
	 * from a precomputed neighbor list.
	 *
	 * @param nlist      Zero-copy neighbor view.
	 * @param out_energy Total potential energy (overwritten).
	 * @param out_forces Flat array [3 * n_force_atoms] (zeroed and filled).
	 * @param out_stress Optional flat array [6] in upper-triangular order
	 *                   (xx, xy, xz, yy, yz, zz) matching FLARE convention:
	 *                   stress_ab = -(1 / V) * sum_{i,j} f_{ij,a} * r_{ij,b}.
	 *                   Pass nullptr to skip stress computation.
	 */
	void predict_from_neighbors(
			const FastPotNeighborView & nlist,
			double & out_energy,
			double * out_forces,
			double * out_stress = nullptr
		);

	/**
	 * Convenience standalone predictor from raw atomic positions and box vectors.
	 * Builds an internal linked-cell neighbor list using max_cutoff().
	 */
	void predict_from_positions(
			const double * cell_cols_3x3,
			bool           periodic,
			int            n_atoms,
			const int *    species,
			const double * positions_xyz,
			double &       out_energy,
			double *       out_forces,
			double *       out_stress = nullptr
		);

	// -------------------------------------------------------------------------
	// Compact self-contained binary I/O (populated once data layout settles)
	// -------------------------------------------------------------------------
	bool save_binary( const std::string & path, std::string * err_msg = nullptr ) const;
	bool load_binary( const std::string & path, std::string * err_msg = nullptr );

#ifdef CXF_FASTPOT_WITH_FLARE
	// -------------------------------------------------------------------------
	// FLARE integration bridge (compiled only inside the main ML codebase)
	// -------------------------------------------------------------------------

	FastPotBuildReport build_from_sparse_gp(
			const CXF_SparseGP &        gp,
			const FastPotBuildOptions & opts        = FastPotBuildOptions(),
			const CXF_Structure *       calib_struc = nullptr
		);

	void set_zbl(
			const std::vector<int> & species_Z,
			const CPKLAMatrixD &     bondlenmatrix,
			double                   max_pair_energy = 1.0e6,
			int                      poly_order      = 5
		);

	/**
	 * Predict energy, forces (and optional stress) directly into structure.m_mean_efs
	 * (length 1 + 3 * structure.m_noa + 6). Requires only structure.compute_neighbors()
	 * — structure.compute_descriptors() is NOT needed.
	 */
	void predict( CXF_Structure & structure, bool compute_stress = false );
#endif

private:

#ifdef CXF_FASTPOT_WITH_FLARE
	CPKInstance & m_IN;
#endif
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};







// Standalone ZBL verification (central FD on forces & stress, path parity) and timing test
#ifdef CXF_FASTPOT_WITH_FLARE
bool RunFastPotZBLTest(
		CPKInstance & inst,
		int           n_atoms        = 1000,
		int           n_species      = 7,
		int           n_fd_atoms     = 8,
		int           n_timing_iters = 10,
		unsigned int  seed           = 42
	);
#else
bool RunFastPotZBLTest(
		int           n_atoms        = 1000,
		int           n_species      = 7,
		int           n_fd_atoms     = 8,
		int           n_timing_iters = 10,
		unsigned int  seed           = 42
	);
#endif




#ifdef CXF_FASTPOT_WITH_FLARE
// Diagnostic for arbitrary NormalizedDotProduct power (>= 1) on a B2 kernel:
// reports block sparsity, mode-1 HOSVD & Active-Subspace spectra, FP32 vs.
// FP64-head precision, SubspaceCore3 crossover counts, and actual E/F errors
// on calib_struc (optional).
void DiagnoseFastPotPowerSpectrum(
		CPKInstance &         inst,
		const CXF_SparseGP &  gp,
		const CXF_Structure * calib_struc = nullptr,
		int                   kernel_idx  = 0
	);
#endif




#endif



