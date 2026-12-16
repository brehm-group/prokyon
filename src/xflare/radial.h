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


#ifndef INC__RADIAL_H
#define INC__RADIAL_H


// This file must always be the first include
#include "../core/pk_global.h"


#include "../core/pk_linalg.h"
#include "cutoffs.h"

#include <functional>
#include <vector>
#include <string>



// Radial basis sets.
void fourier(
	std::vector<double> & basis_vals,
	std::vector<double> & basis_derivs, double r, int N,
	const std::vector<double> & radial_hyps
);



void fourier_quarter(
	std::vector<double> & basis_vals,
	std::vector<double> & basis_derivs, double r, int N,
	const std::vector<double> & radial_hyps
);



void fourier_half(
	std::vector<double> & basis_vals,
	std::vector<double> & basis_derivs, double r, int N,
	const std::vector<double> & radial_hyps
);



void bessel(
	std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
	double r, int N, const std::vector<double> & radial_hyps
);



void equispaced_gaussians(
	std::vector<double> & basis_vals,
	std::vector<double> & basis_derivs, double r, int N,
	const std::vector<double> & radial_hyps
);



void chebyshev(
	std::vector<double> & basis_vals,
	std::vector<double> & basis_derivs, double r, int N,
	const std::vector<double> & radial_hyps
);



void positive_chebyshev(
	std::vector<double> & basis_vals,
	std::vector<double> & basis_derivs, double r, int N,
	const std::vector<double> & radial_hyps
);



// The weighted Chebyshev radial basis set is based on Eqs. 21-24 of Drautz,
// Ralf. "Atomic cluster expansion for accurate and transferable interatomic
// potentials." Physical Review B 99.1 (2019): 014104. Atoms closer to the
// central atom are given exponentially more weight.
void weighted_chebyshev(
	std::vector<double> & basis_vals,
	std::vector<double> & basis_derivs, double r, int N,
	const std::vector<double> & radial_hyps
);



void weighted_positive_chebyshev(
	std::vector<double> & basis_vals,
	std::vector<double> & basis_derivs, double r,
	int N, const std::vector<double> & radial_hyps
);



void set_radial_basis(
	const std::string & basis_name,
	std::function <void(std::vector<double> &, std::vector<double> &, double, int, const std::vector<double> & )> & radial_pointer
);



void calculate_radial(
	CPKInstance & inst,
	std::vector<double> & comb_vals, std::vector<double> & comb_x,
	std::vector<double> & comb_y, std::vector<double> & comb_z,
	std::function<void(std::vector<double> &, std::vector<double> &, double, int, const std::vector<double> & )> basis_function,
	std::function<void(std::vector<double> &, double, double, const std::vector<double> & )> cutoff_function,
	double x, double y, double z, double r, double rcut, int N,
	const std::vector<double> & radial_hyps, const std::vector<double> & cutoff_hyps
);




double agnesi_a_coeff( double p, double q );



void agnesi_precompute_pair(
	double r0, double r_cut, double p, double q,
	double & y_rc, double & inv_span, double & a
);



void chebyshev_agnesi_core(
	std::vector<double> & g, std::vector<double> & gx, double r, int N,
	double r0, double y_rc, double inv_span, double p, double q, double a
);



void chebyshev_agnesi(
	std::vector<double> & g, std::vector<double> & gx,
	double r, int N, const std::vector<double> & radial_hyps
);




// Agnesi transformation parameters for each pair of species (central, neighbor)
struct CXF_AgnesiParams {

	// Exponents p and q of the transformation (the ACE defaults)
	static constexpr double default_p = 2.0;
	static constexpr double default_q = 4.0;

	explicit CXF_AgnesiParams( CPKInstance & inst ) : r0( inst ), y_rc( inst ), inv_span( inst ), m_IN( inst ) {
	}

	// Checks the r0 matrix and computes y_rc and inv_span for the given cutoff matrix
	void Init(
		const CPKLAMatrixD & r0_mat, const CPKLAMatrixD & cutoffs,
		double agnesi_p, double agnesi_q, const char *desc_name
	);

	bool enabled = false;
	double p = default_p;
	double q = default_q;
	double a = agnesi_a_coeff( p, q );
	CPKLAMatrixD r0;
	CPKLAMatrixD y_rc;
	CPKLAMatrixD inv_span;
	CPKInstance & m_IN;
};






/******************************************************************************
****                                                                       ****
****    Code to automatically adjust the Agnesi r0 parameter so that       ****
****    the spatial resolution of the basis on the distance interval       ****
****    [ r_min, r_cut ] becomes optimal. For atom distances below         ****
****    r_min, nothing bad happens, just the resolution is not as good.    ****
****                                                                       ****
******************************************************************************/



// Automatically determines the Agnesi transform scale parameter r0 for a given
// species pair using a lambda-free, rank-revealing QR spatial-resolution analysis
// of the actual radial basis functions on [0, r_cut].
//
// Core idea:
//   Moving r0 to larger values transfers radial resolution out of the unphysical
//   zone [0, r_min) into the active interaction range [r_min, r_cut]. This solver
//   chooses the LARGEST r0 that still respects three independent physical limits:
//
//     r0 = min( r_bowl(beta), r_detach(rho_max), r_cap(f_min) )
//
// Parameters:
//   r_min            Closest physically relevant distance for the pair (Angstrom).
//   r_cut            Outer cutoff radius (Angstrom).
//   N                Number of Chebyshev radial basis functions (T_0 .. T_{N-1}).
//   p, q             Generalized Agnesi exponents (q > p > 0 and q > 1, typically p=2, q=4).
//   cutoff_type      Cutoff envelope family applied to the radial basis.
//   cutoff_hyps      Hyperparameters forwarded to the cutoff function
//                    (ignored for Quadratic and None; {p_cut} for Polynomial;
//                     {alpha, k} for RationalHermite).
//
//   beta             Bowl-ratio limit (default 1.50, typical range 1.15 .. 1.80).
//                    Limits how far up the steep left resolution wall r_min may sit:
//                      w_QR(r_min) <= beta * min_{r in [r_min, r_upper]} w_QR(r)
//                    where w_QR(r) is the local spatial resolution width (Gaussian-
//                    equivalent FWHM).
//                    - Larger beta  -> allows r_min further up the left slope -> LARGER r0
//                      (sharper outer-range resolution, slightly coarser right at r_min).
//                    - Smaller beta -> keeps r_min closer to the flat valley floor -> SMALLER r0.
//
//   rho_max          Boundary-detachment correlation limit (default 0.15, typical range 0.00 .. 0.30).
//                    Requires the normalized delta-peak approximation centered at r_min
//                    to drop to at most rho_max somewhere on (0, r_min]:
//                      min_{r in (0, r_min]} rho_QR(r, r_min) <= rho_max
//                    Prevents the delta peak at r_min from fusing with the r = 0 boundary
//                    (primarily active at small N, e.g. N <= 8, or large q).
//                    - Larger rho_max  -> weaker separation requirement -> LARGER r0
//                      (do not approach 0.50, where the half-max merges into r = 0).
//                    - Smaller rho_max -> stricter separation from r = 0 -> SMALLER r0.
//
//   f_min            Relative cutoff attenuation ceiling (default 0.30, typical range 0.15 .. 0.50).
//                    Prevents r0 from drifting into the heavily damped outer cutoff tail
//                    (primarily active for large r_min or fast-decaying cutoffs like Quadratic):
//                      f_cut(r0) >= f_min * f_cut(r_min)
//                    Ignored when cutoff_type == CutoffType::None.
//                    - Smaller f_min -> lets r0 move further into the outer tail -> LARGER r0.
//                    - Larger f_min  -> keeps r0 closer to the unattenuated interior -> SMALLER r0.
//
//   use_force_basis  If true (default), analyzes the Force-derivative basis R'_n(r)
//                    (stricter left-wall behavior, recommended for force-trained models).
//                    If false, analyzes the Energy value basis R_n(r).
//
// Define DEBUG_AUTO_R0 before compiling radial.cpp to print detailed
// diagnostic output for every call.
double compute_agnesi_auto_r0(
	CPKInstance & inst,
	double r_min,
	double r_cut,
	int N,
	double p,
	double q,
	CutoffType cutoff_type,
	const std::vector<double> & cutoff_hyps,
	double beta = 1.50,
	double rho_max = 0.15,
	double f_min = 0.30,
	bool use_force_basis = true
);





/*********************************************************************************
****                                                                          ****
****    Stand-alone code to plot different kinds of radial basis functions    ****
****                                                                          ****
*********************************************************************************/



void PlotRadBasis_Chebyshev(
		const char *fname,
		double r_max,
		int n_res,
		int n_bas,
		double r_cut,
		const char *cutoff_function,
		std::vector<double> cutoff_hyps
	);


void PlotRadBasis_Agnesi(
		const char *fname,
		double r_max,
		int n_res,
		int n_bas,
		double r_cut,
		double agnesi_r0,
		double agnesi_p,
		double agnesi_q,
		const char *cutoff_function,
		std::vector<double> cutoff_hyps
	);


void PlotAllRadBases();




#endif
