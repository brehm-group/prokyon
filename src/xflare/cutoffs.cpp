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

		const int p = (int)cutoff_hyps[0];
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
		rcut_vals[0] = 1.0 - d_p * (c1 - d * (c2 - c3 * d));
		rcut_vals[1] = -c4 * d_pm1 * one_minus_d * one_minus_d;

	#endif
}




void power_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps ) {

	if (r > rcut) {
		rcut_vals[ 0 ] = 0;
		rcut_vals[ 1 ] = 0;
		return;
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
	} else {
		pkprintf_err( "\nset_cutoff(): Error: Unknown cutoff mode \"%s\".\n\n", cutoff_function.c_str() );
		PKABORT;
	}
}




// END  #ifdef PK_BUILD_xxx
#endif


