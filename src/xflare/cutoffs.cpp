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


// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_XFLARE
#define PK_COMPILATION_LANG_CPP
#include "../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE


#include "cutoffs.h"

#include "../core/pk_tools.h"
#include "../core/pk_math.h"

#include <cmath>
#include <iostream>




// This polynomial cutoff was introduced in Klicpera et al. arXiv:2003.03123.
void polynomial_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps ) {

	if (r > rcut) {
		rcut_vals[ 0 ] = 0;
		rcut_vals[ 1 ] = 0;
		return;
	}

	if (cutoff_hyps.size() != 1) {
		pkprintf_err( "\npolynomial_cutoff(): Error: Expected 1 hyperparameter, found " PK_PF_ST ".\n\n",
			cutoff_hyps.size() );
		PKABORT;
	}

	#if 0 // Original code

		const int p = (int)cutoff_hyps[ 0 ];
		const double d = r / rcut;
		const double c1 = (p + 1) * (p + 2) / 2.0;
		const double c2 = p * (p + 2);
		const double c3 = p * (p + 1) / 2;
		rcut_vals[ 0 ] = 1 - c1 * pow( d, p ) + c2 * pow( d, p + 1 ) - c3 * pow( d, p + 2 );

		const double c4 = c1 * p / rcut;
		const double c5 = c2 * (p + 1) / rcut;
		const double c6 = c3 * (p + 2) / rcut;
		rcut_vals[ 1 ] = -c4 * pow( d, p - 1 ) + c5 * pow( d, p ) - c6 * pow( d, p + 1 );

	#else // Both faster and more accurate (see r --> rcut)

		const int p = (int)cutoff_hyps[ 0 ];
		const double d = r / rcut;

		// Fast integer power d^(p - 1) without std::pow
		double d_pm1 = 1.0;
		double base = d;
		int exp = p - 1;
		while (exp > 0) {
		  if (exp & 1) d_pm1 *= base;
		  base *= base;
		  exp >>= 1;
		}
		const double d_p = d_pm1 * d;

		const double c1 = 0.5 * (p + 1) * (p + 2);
		const double c2 = (double)(p * (p + 2));
		const double c3 = 0.5 * p * (p + 1);
		const double c4 = c1 * p / rcut;
		const double one_minus_d = 1.0 - d;

		// Horner scheme for f_c(r) and factorized derivative f_c'(r)
		rcut_vals[ 0 ] = 1.0 - d_p * (c1 - d * (c2 - c3 * d));
		rcut_vals[ 1 ] = -c4 * d_pm1 * one_minus_d * one_minus_d;

	#endif
}




void power_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps ) {

	if (r > rcut) {
		rcut_vals[ 0 ] = 0;
		rcut_vals[ 1 ] = 0;
		return;
	}

	if (cutoff_hyps.size() != 1) {
		pkprintf_err( "\npower_cutoff(): Error: Expected 1 hyperparameter, found " PK_PF_ST ".\n\n",
			cutoff_hyps.size() );
		PKABORT;
	}

	const double pow_val = cutoff_hyps[ 0 ];
	const double rdiff = rcut - r;
	rcut_vals[ 0 ] = pow( rdiff, pow_val );
	rcut_vals[ 1 ] = -pow_val * pow( rdiff, pow_val - 1 );
}




void quadratic_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps ) {

	UNUSED(cutoff_hyps);

	if (r > rcut) {
		rcut_vals[ 0 ] = 0;
		rcut_vals[ 1 ] = 0;
		return;
	}

	const double rdiff = r - rcut;
	rcut_vals[ 0 ] = rdiff * rdiff;
	rcut_vals[ 1 ] = 2 * rdiff;
}




void cos_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps ) {

	UNUSED(cutoff_hyps);

	// Calculate the cosine cutoff function and its gradient.
	if (r > rcut) {
		rcut_vals[ 0 ] = 0;
		rcut_vals[ 1 ] = 0;
		return;
	}

	const double cutoff_val = (1.0 / 2.0) * (cos( Pi * r / rcut ) + 1.0);
	const double cutoff_derv = -Pi * sin( Pi * r / rcut ) / (2.0 * rcut);

	rcut_vals[ 0 ] = cutoff_val;
	rcut_vals[ 1 ] = cutoff_derv;
}




void hard_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps ) {

	UNUSED(cutoff_hyps);

	if (r > rcut) {
		rcut_vals[ 0 ] = 0;
		rcut_vals[ 1 ] = 0;
		return;
	}

	rcut_vals[ 0 ] = 1;
	rcut_vals[ 1 ] = 0;
}




// Evaluates the C2 Rational-Hermite cutoff and its radial derivative.
// cutoff_hyps[0] = alpha in [0, 1] (0: quadratic-like, 1: polynomial-like)
// cutoff_hyps[1] = k > 0           (default 0.6; higher = more inner-shell focus)
void rational_hermite_cutoff( std::vector<double> & rcut_vals,
							  double r, double rcut,
							  const std::vector<double> & cutoff_hyps
							  /* double *d2f_dr2 = nullptr */  // Second derivative, if needed
) {

	// Equation: u = kx / (1+(k-1)x),   v = 1-u,   f = v^3 [1 + alpha u(3+6u)]

	if (r >= rcut) {
		rcut_vals[ 0 ] = 0.0;
		rcut_vals[ 1 ] = 0.0;
		//if (d2f_dr2 != NULL) // Second derivative, if needed
		//	*d2f_dr2 = 0.0;
		return;
	}

	if (cutoff_hyps.size() != 2) {
		pkprintf_err( "\nrational_hermite_cutoff(): Error: Expected 2 hyperparameters, found " PK_PF_ST ".\n\n",
			cutoff_hyps.size() );
		PKABORT;
	}

	const double alpha = cutoff_hyps[ 0 ];
	const double k     = cutoff_hyps[ 1 ];

	// Enforce domain for strict monotonicity and C2 smoothness on [0, rcut]
	if ((alpha < 0.0) || (alpha > 1.0) || (k <= 0.0)) {
		pkprintf_err( "\nrational_hermite_cutoff(): Error: Requires alpha in [0, 1] and k > 0.\n\n" );
		PKABORT;
	}

	const double inv_rc = 1.0 / rcut;
	const double x      = r * inv_rc;
	const double d      = 1.0 + (k - 1.0) * x;
	const double inv_d  = 1.0 / d;

	const double u  = k * x * inv_d;
	const double v  = (1.0 - x) * inv_d;  // Exact (1 - u), cancellation-free near rcut
	const double v2 = v * v;
	const double u2 = u * u;

	// g(u) and g'(u)
	const double poly = 1.0 + alpha * u * (3.0 + 6.0 * u);
	rcut_vals[ 0 ] = v2 * v * poly;

	const double dg_du = -3.0 * v2 * ((1.0 - alpha) + 10.0 * alpha * u2);
	const double du_dx = k * inv_d * inv_d;
	rcut_vals[ 1 ] = dg_du * du_dx * inv_rc;

	/*
	if (d2f_dr2 != NULL) { // Second derivative, if needed
		const double d2g_du2 = 6.0 * v * ((1.0 - alpha) - 10.0 * alpha * u * (1.0 - 2.0 * u));
		const double d2u_dx2 = -2.0 * k * (k - 1.0) * inv_d * inv_d * inv_d;
		*d2f_dr2 = (d2g_du2 * du_dx * du_dx + dg_du * d2u_dx2) * inv_rc * inv_rc;
	}
	*/
}




void set_cutoff(
		const std::string & cutoff_function,
		std::function<void(std::vector<double> &, double, double, const std::vector<double> & )> & cutoff_pointer
	) {

	// Set the cutoff function.
	if (cutoff_function == "quadratic") {
		cutoff_pointer = quadratic_cutoff;
	} else if (cutoff_function == "hard") {
		cutoff_pointer = hard_cutoff;
	} else if (cutoff_function == "cosine") {
		cutoff_pointer = cos_cutoff;
	} else if (cutoff_function == "polynomial") {
		cutoff_pointer = polynomial_cutoff;
	} else if (cutoff_function == "power") {
		cutoff_pointer = power_cutoff;
	} else if (cutoff_function == "rational_hermite") {
		cutoff_pointer = rational_hermite_cutoff;
	} else {
		pkprintf_err( "\nset_cutoff(): Error: Unknown cutoff mode \"%s\".\n\n", cutoff_function.c_str() );
		PKABORT;
	}
}




// END  #ifdef PK_BUILD_xxx
#endif


