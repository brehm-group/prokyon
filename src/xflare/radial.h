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


#ifndef INC__RADIAL_H
#define INC__RADIAL_H


// This file must always be the first include
#include "../core/pk_global.h"


#include "../core/pk_linalg.h"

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
