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


#include "radial.h"

#include "../core/pk_math.h"
#include "../core/pk_instance.h"
#include "cutoffs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <vector>





void fourier(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	const double c = 1.0 / (r2 - r1);
	const double x = (r - r1) * c;
	const double fourier_factor = radial_hyps[ 2 ];

	int cos_count = 1;
	int sin_count = 1;
	for (int n = 0; n < N; n++) {
		if (n == 0) {
			basis_vals[ n ] = 1;
			basis_derivs[ n ] = 0;
		} else if ((n % 2) == 1) {
			double c2 = (Pi * fourier_factor) * cos_count;
			basis_vals[ n ] = cos( c2 * x );
			basis_derivs[ n ] = -sin( c2 * x ) * c2 * c;
			cos_count ++;
		} else if ((n % 2) == 0) {
			double c2 = (Pi * fourier_factor) * sin_count;
			basis_vals[ n ] = sin( c2 * x );
			basis_derivs[ n ] = cos( c2 * x ) * c2 * c;
			sin_count ++;
		}
	}
}




void fourier_quarter(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	const double c = 1.0 / (r2 - r1);
	const double x = (r - r1) * c;

	int cos_count = 1;
	int sin_count = 1;
	for (int n = 0; n < N; n++) {
		if (n == 0) {
			basis_vals[ n ] = 1;
			basis_derivs[ n ] = 0;
		} else if ((n % 2) == 1) {
			double c2 = (Pi / 2) * cos_count;
			basis_vals[ n ] = cos( c2 * x );
			basis_derivs[ n ] = -sin( c2 * x ) * c2 * c;
			cos_count ++;
		} else if ((n % 2) == 0) {
			double c2 = (Pi / 2) * sin_count;
			basis_vals[ n ] = sin( c2 * x );
			basis_derivs[ n ] = cos( c2 * x ) * c2 * c;
			sin_count ++;
		}
	}
}




void fourier_half(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	const double c = 1.0 / (r2 - r1);
	const double x = (r - r1) * c;

	int cos_count = 1;
	int sin_count = 1;
	for (int n = 0; n < N; n++) {
		if (n == 0) {
			basis_vals[ n ] = 1;
			basis_derivs[ n ] = 0;
		} else if ((n % 2) == 1) {
			double c2 = Pi * cos_count;
			basis_vals[ n ] = cos( c2 * x );
			basis_derivs[ n ] = -sin( c2 * x ) * c2 * c;
			cos_count ++;
		} else if ((n % 2) == 0) {
			double c2 = Pi * sin_count;
			basis_vals[ n ] = sin( c2 * x );
			basis_derivs[ n ] = cos( c2 * x ) * c2 * c;
			sin_count ++;
		}
	}
}




void bessel(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	const double c = r2 - r1;
	const double c1 = sqrt( 2.0 / c );
	const double d = r - r1;

	for (int n = 0; n < N; n++) {
		double c2 = Pi * (n + 1) * d;
		double c3 = c2 / c;
		double c4 = c * d * d;
		basis_vals[ n ] = c1 * sin( c3 ) / d;
		basis_derivs[ n ] = c1 * (c2 * cos( c3 ) - c * sin( c3 )) / c4;
	}
}




void chebyshev(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	#if 0 // Probably wrong... Chebyshev polynomials are defined on [-1,1], not [0,1]...
		const double c = 1.0 / (r2 - r1);
		const double x = (r - r1) * c;
	#else // That would fix it.
		const double c = 2.0 / (r2 - r1);
		const double x = (r - r1) * c - 1.0; // maps [r1, r2] -> [-1, 1]
	#endif

	for (int n = 0; n < N; n++) {
		if (n == 0) {
			basis_vals[ n ] = 1;
			basis_derivs[ n ] = 0;
		} else if (n == 1) {
			basis_vals[ n ] = x;
			basis_derivs[ n ] = c;
		} else {
			// TODO: Check if using Chebyshev polynomials of the second kind improves the derivative.
			basis_vals[ n ] = 2.0 * x * basis_vals[ n - 1 ] - basis_vals[ n - 2 ];
			basis_derivs[ n ] = 2.0 * basis_vals[ n - 1 ] * c + 2.0 * x * basis_derivs[ n - 1 ] - basis_derivs[ n - 2 ];
		}
	}
}




void positive_chebyshev(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	std::vector<double> cheby_vals = std::vector<double>( N, 0 );
	std::vector<double> cheby_derivs = std::vector<double>( N, 0 );

	#if 0 // Chebyshev polynomials are defined on [-1,1], not [0,1]...
		const double c = 1.0 / (r2 - r1);
		const double x = (r - r1) * c;
	#else // That would fix it.
		const double c = 2.0 / (r2 - r1);
		const double x = (r - r1) * c - 1.0; // maps [r1, r2] -> [-1, 1]
	#endif
	const double half = 1.0 / 2.0;

	for (int n = 0; n < N; n++) {
		if (n == 0) {
			cheby_vals[ n ] = 1.0;
			cheby_derivs[ n ] = 0;

			basis_vals[ n ] = 1.0;
			basis_derivs[ n ] = 0;
		} else if (n == 1) {
			cheby_vals[ n ] = x;
			cheby_derivs[ n ] = c;

			basis_vals[ n ] = half * (1.0 - x);
			basis_derivs[ n ] = -half * c;
		} else {
			// The recursion runs on T_n, not on the basis values (1 - T_n) / 2
			cheby_vals[ n ] = 2.0 * x * cheby_vals[ n - 1 ] - cheby_vals[ n - 2 ];
			cheby_derivs[ n ] = 2.0 * cheby_vals[ n - 1 ] * c + 2.0 * x * cheby_derivs[ n - 1 ] - cheby_derivs[ n - 2 ];

			basis_vals[ n ] = half * (1.0 - cheby_vals[ n ]);
			basis_derivs[ n ] = -half * cheby_derivs[ n ];
		}
	}
}




void weighted_chebyshev(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	const double lambda = radial_hyps[ 2 ];
	const double c = 1.0 / (r2 - r1);
	const double x = (r - r1) * c;
	const double exp_const = exp( -lambda * (x - 1.0) );
	const double lambda_const = exp( lambda ) - 1.0;
	const double x_weighted = 1.0 - 2.0 * (exp_const - 1.0) / lambda_const;
	const double dx_dr = 2.0 * c * lambda * exp_const / lambda_const;
	//double half = 1.0 / 2.0;

	std::vector<double> cheby_vals = std::vector<double>( N, 0 );
	std::vector<double> cheby_derivs = std::vector<double>( N, 0 );

	for (int n = 0; n < N; n++) {
		if (n == 0) {
			cheby_vals[ n ] = 1.0;
			cheby_derivs[ n ] = 0;

			basis_vals[ n ] = 1.0;
			basis_derivs[ n ] = 0;
		} else if (n == 1) {
			cheby_vals[ n ] = x_weighted;
			cheby_derivs[ n ] = 1.0;

			basis_vals[ n ] = cheby_vals[ n ];
			basis_derivs[ n ] = cheby_derivs[ n ] * dx_dr;
		} else {
			cheby_vals[ n ] = 2.0 * x_weighted * cheby_vals[ n - 1 ] - cheby_vals[ n - 2 ];
			cheby_derivs[ n ] = 2.0 * cheby_vals[ n - 1 ] + 2 * x_weighted * cheby_derivs[ n - 1 ] - cheby_derivs[ n - 2 ];

			basis_vals[ n ] = cheby_vals[ n ];
			basis_derivs[ n ] = cheby_derivs[ n ] * dx_dr;
		}
	}
}




void weighted_positive_chebyshev(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	const double lambda = radial_hyps[ 2 ];
	const double c = 1.0 / (r2 - r1);
	const double x = (r - r1) * c;
	const double exp_const = exp( -lambda * (x - 1) );
	const double lambda_const = exp( lambda ) - 1;
	const double x_weighted = 1.0 - 2.0 * (exp_const - 1) / lambda_const;
	const double dx_dr = 2.0 * c * lambda * exp_const / lambda_const;
	const double half = 1.0 / 2.0;

	std::vector<double> cheby_vals = std::vector<double>( N, 0 );
	std::vector<double> cheby_derivs = std::vector<double>( N, 0 );

	for (int n = 0; n < N; n++) {
		if (n == 0) {
			cheby_vals[ n ] = 1;
			cheby_derivs[ n ] = 0;

			basis_vals[ n ] = 1;
			basis_derivs[ n ] = 0;
		} else if (n == 1) {
			cheby_vals[ n ] = x_weighted;
			cheby_derivs[ n ] = 1;

			basis_vals[ n ] = half * (1 - x_weighted);
			basis_derivs[ n ] = -half * dx_dr;
		} else {
			cheby_vals[ n ] = 2 * x_weighted * cheby_vals[ n - 1 ] - cheby_vals[ n - 2 ];
			cheby_derivs[ n ] = 2 * cheby_vals[ n - 1 ] + 2 * x_weighted * cheby_derivs[ n - 1 ] - cheby_derivs[ n - 2 ];

			basis_vals[ n ] = half * (1 - cheby_vals[ n ]);
			basis_derivs[ n ] = -half * cheby_derivs[ n ] * dx_dr;
		}
	}
}




void equispaced_gaussians(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	// Define Gaussian hyperparameters (width and locations of first and final
	// gaussians)
	const double sigma = radial_hyps[ 0 ];
	const double first_gauss = radial_hyps[ 1 ];
	const double final_gauss = radial_hyps[ 2 ];
	const double gauss_sep = final_gauss - first_gauss;

	// Calculate equispaced Gaussians and their gradients.
	const double norm_factor = 1.0 / (sigma * sqrt( 2.0 * Pi ));
	const double sig2 = 1.0 / (sigma * sigma);
	const double half_sig2 = sig2 / 2.0;

	double mean_val;
	double exp_arg;
	double mean_diff;
	double gn_val;
	//double gn_derv;

	for (int n = 0; n < N; n++) {
		mean_val = first_gauss + (n * gauss_sep / (N - 1));
		mean_diff = r - mean_val;
		exp_arg = -half_sig2 * mean_diff * mean_diff;
		gn_val = norm_factor * exp( exp_arg );
		basis_vals[ n ] = gn_val;
		basis_derivs[ n ] = -sig2 * gn_val * mean_diff;
	}
}




void calculate_radial(
		CPKInstance & inst,
		std::vector<double> & comb_vals, std::vector<double> & comb_x,
		std::vector<double> & comb_y, std::vector<double> & comb_z,
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, const std::vector<double> & )> basis_function,
		std::function<void(std::vector<double> &, double, double, const std::vector<double> & )> cutoff_function,
		double x, double y, double z, double r, double rcut, int N,
		const std::vector<double> & radial_hyps, const std::vector<double> & cutoff_hyps
	) {

	UNUSED( inst ); // In case the timers are switched off

	PK_TIMER_START_2B( inst, XFLARE_calculate_radial );

	// Calculate cutoff values.
	std::vector<double> rcut_vals( 2, 0 );

	cutoff_function( rcut_vals, r, rcut, cutoff_hyps );

	// Calculate radial basis values.
	std::vector<double> basis_vals = std::vector<double>( N, 0 );
	std::vector<double> basis_derivs = std::vector<double>( N, 0 );

	basis_function( basis_vals, basis_derivs, r, N, radial_hyps );

	// Store the product.
	const double xrel = x / r;
	const double yrel = y / r;
	const double zrel = z / r;

	for (int n = 0; n < N; n++) {
		comb_vals[ n ] = basis_vals[ n ] * rcut_vals[ 0 ];
		comb_x[ n ] = basis_derivs[ n ] * xrel * rcut_vals[ 0 ] + basis_vals[ n ] * xrel * rcut_vals[ 1 ];
		comb_y[ n ] = basis_derivs[ n ] * yrel * rcut_vals[ 0 ] + basis_vals[ n ] * yrel * rcut_vals[ 1 ];
		comb_z[ n ] = basis_derivs[ n ] * zrel * rcut_vals[ 0 ] + basis_vals[ n ] * zrel * rcut_vals[ 1 ];
	}

	PK_TIMER_STOP_2B( inst, XFLARE_calculate_radial );
}




void set_radial_basis(
		const std::string & basis_name, std::function <void(std::vector<double> &,
		std::vector<double> &, double, int, const std::vector<double> & )> & radial_pointer
	) {

	// Set the radial basis.
	if (basis_name == "chebyshev") {
		radial_pointer = chebyshev;
	} else if (basis_name == "weighted_chebyshev") {
		radial_pointer = weighted_chebyshev;
	} else if (basis_name == "equispaced_gaussians") {
		radial_pointer = equispaced_gaussians;
	} else if (basis_name == "weighted_positive_chebyshev") {
		radial_pointer = weighted_positive_chebyshev;
	} else if (basis_name == "positive_chebyshev") {
		radial_pointer = positive_chebyshev;
	} else if (basis_name == "bessel") {
		radial_pointer = bessel;
	} else if (basis_name == "fourier_quarter") {
		radial_pointer = fourier_quarter;
	} else if (basis_name == "fourier_half") {
		radial_pointer = fourier_half;
	} else if (basis_name == "fourier") {
		radial_pointer = fourier;
	} else {
		pkprintf_err( "\nset_radial_basis(): Error: Unknown basis type \"%s\".\n\n", basis_name.c_str() );
		PKABORT;
	}
}




double agnesi_a_coeff( double p, double q ) {

	if ((p <= 0.0) || (q <= p) || (q <= 1.0)) {
		pkprintf_err( "\nagnesi_a_coeff(): Error: Exponents need to fulfill q > p > 0 and q > 1 (found p=%.3f, q=%.3f).\n\n",
			p, q );
		PKABORT;
	}

	return 2.0 * (2.0 * p * q - p - q) / (p * p + q * q + p + q);
}




void agnesi_precompute_pair(
		double r0, double r_cut, double p, double q,
		double & y_rc, double & inv_span, double & a
	) {

	if ((r0 <= 0.0) || (r_cut <= 0.0)) {
		pkprintf_err( "\nagnesi_precompute_pair(): Error: r0 and r_cut need to be positive (found %f and %f).\n\n",
			r0, r_cut );
		PKABORT;
	}

	a = agnesi_a_coeff( p, q );

	const double u_c = r_cut / r0;
	double g_c = 0.0;

	if ((p == 2.0) && (q == 4.0)) {
		const double u2 = u_c * u_c;
		g_c = (u2 * u2) / (1.0 + u2);
	} else
		g_c = pow( u_c, q ) / (1.0 + pow( u_c, q - p ));

	y_rc = 1.0 / (1.0 + a * g_c);
	inv_span = 2.0 / (1.0 - y_rc);
}




void chebyshev_agnesi_core(
		std::vector<double> & g, std::vector<double> & gx, double r, int N,
		double r0, double y_rc, double inv_span, double p, double q, double a
	) {

	if (N <= 0)
		return;

	double x = -1.0;
	double dx_dr = 0.0;

	if (r > 0.0) {

		const double u = r / r0;
		double y = 1.0;
		double gp_u = 0.0;

		if ((p == 2.0) && (q == 4.0)) {
			// Fast path without std::pow
			const double u2 = u * u;
			const double u3 = u2 * u;
			const double u4 = u2 * u2;
			const double inv_denom = 1.0 / (1.0 + u2);

			y = 1.0 / (1.0 + a * u4 * inv_denom);
			gp_u = 2.0 * u3 * (2.0 + u2) * inv_denom * inv_denom;
		} else {
			// Generic case (q > p > 0, q > 1)
			const double d = q - p;
			const double u_d = pow( u, d );
			const double u_qm1 = pow( u, q - 1.0 );
			const double u_q = u_qm1 * u;
			const double inv_denom = 1.0 / (1.0 + u_d);

			y = 1.0 / (1.0 + a * u_q * inv_denom);
			gp_u = u_qm1 * (q + p * u_d) * inv_denom * inv_denom;
		}

		x = 1.0 - inv_span * (y - y_rc);
		dx_dr = inv_span * (a / r0) * (y * y) * gp_u;
	}

	// Chebyshev recursion for T_n(x) and dT_n/dx
	g[ 0 ] = 1.0;
	gx[ 0 ] = 0.0;

	if (N > 1) {
		g[ 1 ] = x;
		gx[ 1 ] = 1.0;
	}

	for (int n = 2; n < N; n++) {
		g[ n ] = 2.0 * x * g[ n - 1 ] - g[ n - 2 ];
		gx[ n ] = 2.0 * g[ n - 1 ] + 2.0 * x * gx[ n - 1 ] - gx[ n - 2 ];
	}

	// Chain rule: dT_n/dr = (dT_n/dx) * (dx/dr)
	for (int n = 0; n < N; n++)
		gx[ n ] *= dx_dr;
}




void chebyshev_agnesi(
		std::vector<double> & g, std::vector<double> & gx,
		double r, int N, const std::vector<double> & radial_hyps
	) {

	double r0 = 0.0, y_rc = 0.0, inv_span = 0.0, a = 0.0;
	double p = CXF_AgnesiParams::default_p, q = CXF_AgnesiParams::default_q;

	if (radial_hyps.size() == 6) {
		// Fast path from single_bond_multiple_cutoffs (all pre-computed)
		r0       = radial_hyps[ 0 ];
		y_rc     = radial_hyps[ 1 ];
		inv_span = radial_hyps[ 2 ];
		p        = radial_hyps[ 3 ];
		q        = radial_hyps[ 4 ];
		a        = radial_hyps[ 5 ];
	} else if ((radial_hyps.size() == 2) || (radial_hyps.size() == 4)) {
		// Fallback for single calls or unit tests: {r0, r_cut} or {r0, r_cut, p, q}
		r0 = radial_hyps[ 0 ];
		const double r_cut = radial_hyps[ 1 ];
		if (radial_hyps.size() == 4) {
			p = radial_hyps[ 2 ];
			q = radial_hyps[ 3 ];
		}
		agnesi_precompute_pair( r0, r_cut, p, q, y_rc, inv_span, a );
	} else {
		pkprintf_err( "\nchebyshev_agnesi(): Error: Expected 2, 4, or 6 entries in radial_hyps (found " PK_PF_ST ").\n\n",
			radial_hyps.size() );
		PKABORT;
	}

	chebyshev_agnesi_core( g, gx, r, N, r0, y_rc, inv_span, p, q, a );
}




void CXF_AgnesiParams::Init(
		const CPKLAMatrixD & r0_mat, const CPKLAMatrixD & cutoffs,
		double agnesi_p, double agnesi_q, const char *desc_name
	) {

	const int n_species = cutoffs.GetRows();

	if ((r0_mat.GetRows() != n_species) || (r0_mat.GetCols() != n_species)) {
		m_IN.pkiprintf_err( "\nCXF_AgnesiParams::Init(): Error: %s expects a %d x %d r0 matrix, but a %d x %d one was given.\n\n",
			desc_name, n_species, n_species, r0_mat.GetRows(), r0_mat.GetCols() );
		PKABORT;
	}

	r0 = r0_mat;
	p = agnesi_p;
	q = agnesi_q;
	a = agnesi_a_coeff( p, q );
	y_rc.Resize( n_species, n_species );
	inv_span.Resize( n_species, n_species );

	for (int s1 = 0; s1 < n_species; s1++) {
		for (int s2 = 0; s2 < n_species; s2++) {
			double a_dummy = 0.0;
			agnesi_precompute_pair( r0( s1, s2 ), cutoffs( s1, s2 ), p, q, y_rc( s1, s2 ), inv_span( s1, s2 ), a_dummy );
		}
	}

	enabled = true;
}







/******************************************************************************
****                                                                       ****
****    Code to automatically adjust the Agnesi r0 parameter so that       ****
****    the spatial resolution of the basis on the distance interval       ****
****    [ r_min, r_cut ] becomes optimal. For atom distances below         ****
****    r_min, nothing bad happens, just the resolution is not as good.    ****
****                                                                       ****
******************************************************************************/



// Debug printout
//#define DEBUG_AUTO_R0



namespace {

// Gaussian FWHM-to-sigma factor: 2 * sqrt(2 * ln(2))
const double FWHM_GAUSS_FACTOR = 2.3548200450309493;

// Relative pivot tolerance for rank-revealing QR (matches Eigen::ColPivHouseholderQR)
const double QR_RANK_TOL = 1.0e-12;




double dot_vec( const std::vector<double> & a, const std::vector<double> & b ) {

	double s = 0.0;
	const int n = (int)a.size();
	for (int i = 0; i < n; i++)
		s += a[ i ] * b[ i ];
	return s;
}




// Dispatches to the project's existing cutoff implementations.
void eval_cutoff(
		CutoffType cutoff_type, double r, double r_cut,
		const std::vector<double> & cutoff_hyps,
		double & f, double & df
	) {

	if (cutoff_type == CutoffType::None) {
		f = 1.0;
		df = 0.0;
		return;
	}

	if (r >= r_cut) {
		f = 0.0;
		df = 0.0;
		return;
	}

	std::vector<double> vals( 2, 0.0 );

	// Call the cutoff functions directly from "cutoffs.cpp"

	switch( cutoff_type ) {
		case CutoffType::Quadratic:
			quadratic_cutoff( vals, r, r_cut, cutoff_hyps );
			break;
		case CutoffType::Polynomial:
			polynomial_cutoff( vals, r, r_cut, cutoff_hyps );
			break;
		case CutoffType::RationalHermite:
			rational_hermite_cutoff( vals, r, r_cut, cutoff_hyps );
			break;
		case CutoffType::None:
			break;
	}

	f = vals[ 0 ];
	df = vals[ 1 ];
}




// Holds the exact lambda=0 orthonormalized radial basis for a single trial r0.
// Built via column-equilibrated, column-pivoted Householder QR on a Moebius-stretched
// quadrature grid, so there is no Gram matrix (G = A^T A) and no ridge parameter lambda.
struct QrBasis {


	QrBasis( CPKInstance & inst ) : m_IN( inst ), R( inst ) {
	}


	// Evaluates the active radial basis vector b(r) (Force R'_n or Energy R_n).
	void eval_basis( double r, std::vector<double> & b ) const {

		std::vector<double> g( N, 0.0 );
		std::vector<double> gx( N, 0.0 );
		chebyshev_agnesi_core( g, gx, r, N, r0, y_rc, inv_span, p, q, a );

		double f = 1.0;
		double df = 0.0;
		eval_cutoff( cutoff_type, r, r_cut, *cutoff_hyps, f, df );

		b.resize( dim );

		if (!use_force_basis) {
			for (int n = 0; n < N; n++)
				b[ n ] = f * g[ n ];
		} else {
			// Force-derivative basis: d/dr [ f(r) * T_n(x(r)) ] = f'(r)*T_n + f(r)*dT_n/dr.
			// When cutoff is None, n = 0 is dropped because d/dr(1) == 0 identically.
			for (int n = start_idx; n < N; n++)
				b[ n - start_idx ] = df * g[ n ] + f * gx[ n ];
		}
	}



	// Builds the QR factorization on a Moebius-stretched quadrature grid concentrating
	// half its nodes in [0, r_mid] so oscillations near small r0 are always resolved.
	void build(
			double trial_r0, double r_cut_in, int N_in, double p_in, double q_in,
			CutoffType cut_type, const std::vector<double> & cut_hyps,
			bool force_basis, int num_quad = 96
		) {

		r_cut = r_cut_in;
		N = N_in;
		p = p_in;
		q = q_in;
		r0 = trial_r0;
		cutoff_type = cut_type;
		cutoff_hyps = &cut_hyps;
		use_force_basis = force_basis;

		agnesi_precompute_pair( r0, r_cut, p, q, y_rc, inv_span, a );

		start_idx = (use_force_basis && (cutoff_type == CutoffType::None)) ? 1 : 0;
		dim = N - start_idx;
		rank = 0;
		norm_thresh = 1.0e-30;

		if (dim <= 0)
			return;

		// Smooth Moebius-stretched midpoint quadrature over [0, r_cut]
		const double r_mid = std::min( std::max( 1.3 * r0, 0.03 * r_cut ), 0.5 * r_cut );
		const double c_map = r_mid / std::max( r_cut - r_mid, 1e-12 );
		const double dt = 1.0 / num_quad;

		std::vector<double> q_rs( num_quad, 0.0 );
		CPKLAMatrixD A( m_IN, num_quad, dim );
		std::vector<double> b( dim, 0.0 );

		for (int i = 0; i < num_quad; i++) {

			const double t = (i + 0.5) * dt;
			const double denom = 1.0 + (c_map - 1.0) * t;
			const double r = (r_cut * c_map * t) / denom;
			const double dr_dt = (r_cut * c_map) / (denom * denom);
			const double sqrt_w = std::sqrt( dr_dt * dt );

			q_rs[ i ] = r;
			eval_basis( r, b );
			for (int j = 0; j < dim; j++)
				A( i, j ) = sqrt_w * b[ j ];
		}

		// Column equilibration: normalize each column to unit L2 norm before QR
		col_scale.assign( dim, 0.0 );

		for (int j = 0; j < dim; j++) {
			double sq = 0.0;
			for (int i = 0; i < num_quad; i++) {
				const double val = A( i, j );
				sq += val * val;
			}
			const double nrm = std::sqrt( sq );
			if (nrm > 1e-15) {
				const double inv = 1.0 / nrm;
				col_scale[ j ] = inv;
				for (int i = 0; i < num_quad; i++)
					A( i, j ) *= inv;
			}
		}

		// Rank-revealing column-pivoted Householder QR: A_tilde * P = Q * R
		rank = A.ColPivQR( R, perm, QR_RANK_TOL );

		// Establish zero-mask threshold from max ||v(r)|| on quadrature nodes
		double max_v_norm = 0.0;
		std::vector<double> v;

		for (int i = 0; i < num_quad; i += 2) {
			if (!eval_v( q_rs[ i ], v ))
				continue;
			const double nrm = std::sqrt( dot_vec( v, v ) );
			if (nrm > max_v_norm)
				max_v_norm = nrm;
		}

		norm_thresh = std::max( max_v_norm * 1.0e-10, 1.0e-30 );
	}



	// Evaluates the whitened basis vector v(r) solving R_1^T * v(r) = (P^T D b(r))_{0..rank-1}.
	bool eval_v( double r, std::vector<double> & v ) const {

		if (rank <= 0)
			return false;

		std::vector<double> b;
		eval_basis( r, b );

		v.resize( rank );

		for (int k = 0; k < rank; k++) {
			const int orig_idx = perm[ k ];
			double sum = col_scale[ orig_idx ] * b[ orig_idx ];
			for (int m = 0; m < k; m++)
				sum -= R( m, k ) * v[ m ];
			v[ k ] = sum / R( k, k );
		}

		return true;
	}



	// Evaluates the unit feature vector v_hat(r) = v(r) / ||v(r)||.
	bool eval_v_hat( double r, std::vector<double> & v_hat ) const {

		if (!eval_v( r, v_hat ))
			return false;

		const double nrm = std::sqrt( dot_vec( v_hat, v_hat ) );

		if ((nrm <= norm_thresh) || !std::isfinite( nrm ))
			return false;

		const double inv = 1.0 / nrm;

		for (int k = 0; k < rank; k++)
			v_hat[ k ] *= inv;

		return true;
	}



	// Exact lambda=0 local curvature width: w_QR(r) = 2.35482 / ||d v_hat(r) / dr||.
	// Returns -1.0 if r is out of bounds or the basis norm vanishes locally.
	double eval_width( double r ) const {

		if ((rank < 2) || (r <= 0.0) || (r >= r_cut))
			return -1.0;

		const double h = std::min( 2e-5 * r_cut, std::min( 0.25 * r, 0.25 * (r_cut - r) ) );

		if (h <= 1e-12)
			return -1.0;

		std::vector<double> vm, vp;

		if (!eval_v_hat( r - h, vm ) || !eval_v_hat( r + h, vp ))
			return -1.0;

		const double inv_2h = 0.5 / h;
		double sum_sq = 0.0;

		for (int k = 0; k < rank; k++) {
			const double d = (vp[ k ] - vm[ k ]) * inv_2h;
			sum_sq += d * d;
		}

		const double deriv_norm = std::sqrt( sum_sq );

		if ((deriv_norm <= 1.0e-8) || !std::isfinite( deriv_norm ))
			return -1.0;

		return FWHM_GAUSS_FACTOR / deriv_norm;
	}


	/***************************************************************************************/


	CPKInstance & m_IN;

	double r_cut;
	int N;
	double p;
	double q;
	double r0;
	double y_rc;
	double inv_span;
	double a;

	CutoffType cutoff_type;
	const std::vector<double> *cutoff_hyps;
	bool use_force_basis;

	int start_idx;
	int dim;
	int rank;
	double norm_thresh;

	std::vector<double> col_scale;
	std::vector<int> perm;
	CPKLAMatrixD R;
};




// Upper limit of the active physical basin [r_min, r_upper], excluding the heavily
// damped outer cutoff tail (where f_cut drops below 15% of f_cut(r_min)).
double get_basin_upper_bound(
		double r_min, double r_cut, CutoffType cutoff_type,
		const std::vector<double> & cutoff_hyps
	) {

	if (cutoff_type == CutoffType::None)
		return std::max( r_min, 0.90 * r_cut );

	double f_min_ref = 0.0;
	double df_unused = 0.0;
	eval_cutoff( cutoff_type, r_min, r_cut, cutoff_hyps, f_min_ref, df_unused );

	if (f_min_ref <= 1.0e-12)
		return std::min( r_min + 0.05 * r_cut, 0.94 * r_cut );

	const double target = 0.15 * f_min_ref;
	double a = r_min;
	double b = r_cut;

	for (int iter = 0; iter < 24; iter++) {
		const double mid = 0.5 * (a + b);
		double f_mid = 0.0;
		eval_cutoff( cutoff_type, mid, r_cut, cutoff_hyps, f_mid, df_unused );
		if (f_mid >= target)
			a = mid;
		else
			b = mid;
	}

	return std::min( std::max( a, r_min ), 0.94 * r_cut );
}




// Limit 1 metric: bowl ratio w_QR(r_min) / min_{r in [r_min, r_upper]} w_QR(r).
void eval_bowl_stats(
		const QrBasis & qr, double r_min, double r_upper,
		double & bowl_ratio, double & w_at_min
	) {

	const double inf = std::numeric_limits<double>::infinity();
	const double w0 = qr.eval_width( r_min );

	if ((w0 <= 0.0) || !std::isfinite( w0 )) {
		bowl_ratio = inf;
		w_at_min = inf;
		return;
	}

	w_at_min = w0;

	if (r_upper <= r_min + 1e-6) {
		bowl_ratio = 1.0;
		return;
	}

	double min_w = w0;
	const int K = 48;
	const double span = r_upper - r_min;

	for (int i = 1; i <= K; i++) {
		const double r = r_min + (i / (double)K) * span;
		const double w = qr.eval_width( r );
		if ((w > 0.0) && std::isfinite( w ) && (w < min_w))
			min_w = w;
	}

	bowl_ratio = w0 / std::max( min_w, 1e-12 );
}




// Limit 2 metric: boundary detachment min_{r in (0, r_min]} rho_QR(r, r_min).
double eval_detach_rho( const QrBasis & qr, double r_min ) {

	std::vector<double> vh_min;

	if (!qr.eval_v_hat( r_min, vh_min ))
		return 1.0;

	const int M = 28;
	std::vector<double> probes;
	probes.reserve( M + 2 );
	probes.push_back( 0.005 * r_min );
	probes.push_back( 0.02 * r_min );

	for (int i = 1; i < M; i++)
		probes.push_back( (i / (double)M) * r_min );

	double min_rho = 1.0;
	std::vector<double> vh;
	const int num_probes = (int)probes.size();

	for (int i = 0; i < num_probes; i++) {
		if (!qr.eval_v_hat( probes[ i ], vh ))
			continue;
		const double rho = dot_vec( vh, vh_min );
		if (rho < min_rho)
			min_rho = rho;
	}

	return min_rho;
}




// Limit 3: relative cutoff ceiling f_cut(r_cap) = f_min * f_cut(r_min).
double solve_cutoff_cap(
		double r_min, double r_cut, CutoffType cutoff_type,
		const std::vector<double> & cutoff_hyps,
		double f_min, double r0_lo, double r0_hi
	) {

	if (cutoff_type == CutoffType::None)
		return r0_hi;

	double f_at_min = 0.0;
	double df_unused = 0.0;
	eval_cutoff( cutoff_type, r_min, r_cut, cutoff_hyps, f_at_min, df_unused );

	if (f_at_min <= 1.0e-12)
		return std::min( std::max( r_min, r0_lo ), r0_hi );

	const double f_target = f_min * f_at_min;
	double a = r_min;
	double b = r_cut;

	for (int iter = 0; iter < 30; iter++) {
		const double mid = 0.5 * (a + b);
		double f_mid = 0.0;
		eval_cutoff( cutoff_type, mid, r_cut, cutoff_hyps, f_mid, df_unused );
		if (f_mid >= f_target)
			a = mid;
		else
			b = mid;
	}

	return std::min( std::max( a, r0_lo ), r0_hi );
}




struct CoarseSample {
	double r0;
	double bowl;
	double w_at_min;
	double detach;
};


} // namespace




double compute_agnesi_auto_r0(
		CPKInstance & inst,
		double r_min,
		double r_cut,
		int N,
		double p,
		double q,
		CutoffType cutoff_type,
		const std::vector<double> & cutoff_hyps,
		double beta,
		double rho_max,
		double f_min,
		bool use_force_basis
	) {

	// Search interval [r0_lo, r0_hi] for r0
	const double r0_lo = std::min( 0.25, 0.25 * r_cut );
	const double r0_hi = std::max( r0_lo + 0.05, r_cut - 0.10 );

	// Clamp r_min strictly inside (0, r_cut)
	const double r_min_safe = std::min( std::max( r_min, 1.0e-3 * r_cut ), r_cut - 1.0e-2 * r_cut );

	if (N < 2)
		return std::min( std::max( r_min_safe, r0_lo ), r0_hi );

	const double r_upper = get_basin_upper_bound( r_min_safe, r_cut, cutoff_type, cutoff_hyps );
	const double r_cap = solve_cutoff_cap( r_min_safe, r_cut, cutoff_type, cutoff_hyps, f_min, r0_lo, r0_hi );


	// Helper lambdas to evaluate a single trial r0
	auto eval_bowl_only = [&]( double trial_r0 ) -> double {
		QrBasis qr( inst );
		qr.build( trial_r0, r_cut, N, p, q, cutoff_type, cutoff_hyps, use_force_basis );
		double bowl = 0.0, w_at_min = 0.0;
		eval_bowl_stats( qr, r_min_safe, r_upper, bowl, w_at_min );
		return bowl;
	};

	auto eval_detach_only = [&]( double trial_r0 ) -> double {
		QrBasis qr( inst );
		qr.build( trial_r0, r_cut, N, p, q, cutoff_type, cutoff_hyps, use_force_basis );
		return eval_detach_rho( qr, r_min_safe );
	};


	// Build log-spaced coarse grid on [r0_lo, r0_hi] (dense at small r0) plus r_min_safe
	// About 0.02 A apart near r0 = 1.8 A: resolves the stretches where the bowl ratio exceeds beta,
	// and matches the length scale of the soft crossing below
	const int N_LOG = 28 * 8;
	std::vector<double> r_grid;
	r_grid.reserve( N_LOG + 2 );
	const double log_ratio = std::log( r0_hi / r0_lo );

	for (int i = 0; i <= N_LOG; i++)
		r_grid.push_back( r0_lo * std::exp( (i / (double)N_LOG) * log_ratio ) );

	const double r_min_clamped = std::min( std::max( r_min_safe, r0_lo ), r0_hi );
	bool has_r_min = false;

	for (int i = 0; i < (int)r_grid.size(); i++) {
		if (std::fabs( r_grid[ i ] - r_min_clamped ) <= 1e-4) {
			has_r_min = true;
			break;
		}
	}

	if (!has_r_min) {
		r_grid.push_back( r_min_clamped );
		std::sort( r_grid.begin(), r_grid.end() );
	}

	const int M = (int)r_grid.size() - 1;
	std::vector<CoarseSample> grid( M + 1 );

	for (int i = 0; i <= M; i++) {
		QrBasis qr( inst );
		qr.build( r_grid[ i ], r_cut, N, p, q, cutoff_type, cutoff_hyps, use_force_basis );
		grid[ i ].r0 = r_grid[ i ];
		eval_bowl_stats( qr, r_min_safe, r_upper, grid[ i ].bowl, grid[ i ].w_at_min );
		grid[ i ].detach = eval_detach_rho( qr, r_min_safe );
	}


	// Anchor at the r0 giving the tightest resolution at r_min.
	// Searching rightward from this anchor avoids non-monotonic small-r0 shoulder traps.
	int anchor_idx = 0;
	double best_w_at_min = std::numeric_limits<double>::infinity();

	for (int i = 0; i <= M; i++) {
		if (grid[ i ].w_at_min < best_w_at_min) {
			best_w_at_min = grid[ i ].w_at_min;
			anchor_idx = i;
		}
	}


	// Limit 1 (r_bowl): largest r0 >= anchor where bowl_ratio <= beta
	double r_bowl = r0_hi;

	if (grid[ anchor_idx ].bowl <= beta) {

		// First crossing of beta, refined by bisection; jumps where a bump of the bowl ratio crosses beta
		/*
		int cross_idx = -1;
		for (int i = anchor_idx + 1; i <= M; i++) {
			if (grid[ i ].bowl > beta) {
				cross_idx = i;
				break;
			}
		}

		if (cross_idx == -1)
			r_bowl = r0_hi;
		else {
			double a = grid[ cross_idx - 1 ].r0;
			double b = grid[ cross_idx ].r0;
			for (int iter = 0; iter < 18; iter++) {
				const double mid = 0.5 * (a + b);
				if (eval_bowl_only( mid ) <= beta)
					a = mid;
				else
					b = mid;
			}
			r_bowl = a;
		}
		*/

		/*
		// Soft first crossing: walk up from the anchor and stop with a chance that rises smoothly as the
		// bowl ratio nears beta; r_bowl is the expected stopping point, continuous in the bowl ratios
		const double soft_tau = 0.01; // Width of the transition, in units of the bowl ratio
		const double soft_len = 0.02; // Mean walking distance at bowl ratio = beta (Angstrom)
		double survive = 1.0;
		r_bowl = grid[ anchor_idx ].r0;
		for (int i = anchor_idx; i < M; i++) {
			const double h = grid[ i + 1 ].r0 - grid[ i ].r0;
			const double hazard = std::exp( std::min( (grid[ i ].bowl - beta) / soft_tau, 50.0 ) ) / soft_len;
			r_bowl += survive * -std::expm1( -h * hazard ) / hazard; // Expected advance in this interval, h for a tiny hazard
			survive *= std::exp( -h * hazard );
			if (survive < 1.0e-12)
				break;
		}
		*/

		// Soft first crossing: walk up from the anchor and stop with a chance that rises smoothly once the
		// bowl ratio exceeds beta; r_bowl is the expected stopping point, continuous in the bowl ratios
		const double soft_tau = 0.01; // Width of the transition above beta, in units of the bowl ratio
		const double soft_len = 0.02; // Mean walking distance at bowl ratio = beta + ln(2)*soft_tau (Angstrom)
		double survive = 1.0;
		r_bowl = grid[ anchor_idx ].r0;
		for (int i = anchor_idx; i < M; i++) {
			const double h = grid[ i + 1 ].r0 - grid[ i ].r0;
			const double bowl_mid = 0.5 * (grid[ i ].bowl + grid[ i + 1 ].bowl);
			if (bowl_mid <= beta) {
				r_bowl += survive * h;
				continue;
			}
			const double excess = std::min( (bowl_mid - beta) / soft_tau, 50.0 );
			const double hazard = std::expm1( excess ) / soft_len;
			const double x = h * hazard;
			r_bowl += survive * ((x > 1.0e-8) ? (-std::expm1( -x ) / hazard) : (h * (1.0 - 0.5 * x)));
			survive *= std::exp( -x );
			if (survive < 1.0e-12)
				break;
		}

	} else {

		// Fallback if even the anchor exceeds a very tight beta
		int last_feas_idx = -1;
		const double w_ceiling = std::isfinite( best_w_at_min )
			? 1.5 * best_w_at_min
			: std::numeric_limits<double>::infinity();
		for (int i = M; i >= 0; i--) {
			if ((grid[ i ].bowl <= beta) && (grid[ i ].w_at_min <= w_ceiling)) {
				last_feas_idx = i;
				break;
			}
		}
		if (last_feas_idx == M) {
			r_bowl = r0_hi;
		} else if (last_feas_idx >= 0) {
			double a = grid[ last_feas_idx ].r0;
			double b = grid[ last_feas_idx + 1 ].r0;
			for (int iter = 0; iter < 18; iter++) {
				const double mid = 0.5 * (a + b);
				if (eval_bowl_only( mid ) <= beta)
					a = mid;
				else
					b = mid;
			}
			r_bowl = a;
		} else {
			// Golden-section minimization of bowl ratio around anchor
			double a = grid[ std::max( 0, anchor_idx - 1 ) ].r0;
			double b = grid[ std::min( M, anchor_idx + 1 ) ].r0;
			const double phi = 0.5 * (std::sqrt( 5.0 ) - 1.0);
			double c = b - phi * (b - a);
			double d = a + phi * (b - a);
			double fc = eval_bowl_only( c );
			double fd = eval_bowl_only( d );
			for (int iter = 0; iter < 16; iter++) {
				if (fc < fd) {
					b = d;
					d = c;
					fd = fc;
					c = b - phi * (b - a);
					fc = eval_bowl_only( c );
				} else {
					a = c;
					c = d;
					fc = fd;
					d = a + phi * (b - a);
					fd = eval_bowl_only( d );
				}
			}
			r_bowl = 0.5 * (a + b);
		}
	}


	// Limit 2 (r_detach): largest r0 where min_{r <= r_min} rho_QR(r, r_min) <= rho_max
	double r_detach = r0_lo;
	int last_det_idx = -1;
	for (int i = M; i >= 0; i--) {
		if (grid[ i ].detach <= rho_max) {
			last_det_idx = i;
			break;
		}
	}
	if (last_det_idx == M)
		r_detach = r0_hi;
	else if (last_det_idx >= 0) {
		double a = grid[ last_det_idx ].r0;
		double b = grid[ last_det_idx + 1 ].r0;
		for (int iter = 0; iter < 18; iter++) {
			const double mid = 0.5 * (a + b);
			if (eval_detach_only( mid ) <= rho_max)
				a = mid;
			else
				b = mid;
		}
		r_detach = a;
	} else
		r_detach = r0_lo;


	// Combine the three limits: take the tightest (minimum)
	double r_auto = r_bowl;
	const char * bind_name = "bowl";

	if (r_detach < r_auto) {
		r_auto = r_detach;
		bind_name = "detach";
	}

	if (r_cap < r_auto) {
		r_auto = r_cap;
		bind_name = "cap";
	}

	if (r_auto <= r0_lo + 1.0e-4) {
		r_auto = r0_lo;
		bind_name = "min-bound";
	} else if ((r_auto >= r0_hi - 1.0e-4) && (cutoff_type == CutoffType::None)) {
		r_auto = r0_hi;
		bind_name = "max-bound";
	}

	#ifdef DEBUG_AUTO_R0
		{
			QrBasis qr_final( inst );
			qr_final.build( r_auto, r_cut, N, p, q, cutoff_type, cutoff_hyps, use_force_basis );
			double bowl_final = 0.0, w_min_final = 0.0;
			eval_bowl_stats( qr_final, r_min_safe, r_upper, bowl_final, w_min_final );
			const double det_final = eval_detach_rho( qr_final, r_min_safe );

			double f_rel_final = 1.0;
			if (cutoff_type != CutoffType::None) {
				double f_r0 = 0.0, f_rmin = 0.0, df_unused = 0.0;
				eval_cutoff( cutoff_type, r_auto, r_cut, cutoff_hyps, f_r0, df_unused );
				eval_cutoff( cutoff_type, r_min_safe, r_cut, cutoff_hyps, f_rmin, df_unused );
				f_rel_final = f_r0 / std::max( f_rmin, 1e-12 );
			}

			inst.pkiprintf(
				"[AUTO_R0] r_min=%.3f r_cut=%.3f N=%d p=%.2f q=%.2f mode=%s\n"
				"          limits: r_bowl=%.4f (beta=%.2f), r_detach=%.4f (rho_max=%.2f), r_cap=%.4f (f_min=%.2f)\n"
				"          selected r0=%.4f A (bound by %s) | at r_min: w_QR=%.4f A, bowl=%.2fx, rho_det=%.3f, f_rel=%.3f, rank=%d/%d\n",
				r_min_safe, r_cut, N, p, q, use_force_basis ? "force" : "energy",
				r_bowl, beta, r_detach, rho_max, r_cap, f_min,
				r_auto, bind_name, w_min_final, bowl_final, det_final, f_rel_final,
				qr_final.rank, qr_final.dim
			);
		}
	#else
		(void)bind_name;
	#endif

	return r_auto;
}






/*********************************************************************************
****                                                                          ****
****    Stand-alone code to plot different kinds of radial basis functions    ****
****                                                                          ****
*********************************************************************************/


// Moved to cutoffs.h

//enum class CutoffType {
//	None,       // f_c(r) = 1 for r <= r_cut
//	Quadratic,  // FLARE default: f_c(r) = (r_cut - r)^2
//	Polynomial, // Klicpera/DimeNet: C2-smooth polynomial with exponent cutoff_p
//	RationalHermite
//};




namespace {

double eval_cutoff_factor( double r, double r_cut, CutoffType cutoff_type,
								 const std::vector<double> cutoff_hyps ) {

	if (cutoff_type == CutoffType::None)
		return (r <= r_cut) ? 1.0 : 0.0;

	if (r >= r_cut)
		return 0.0;

	std::vector<double> rcut_vals( 2, 0 );

	if (cutoff_type == CutoffType::Quadratic)
		quadratic_cutoff( rcut_vals, r, r_cut, cutoff_hyps );
	else if (cutoff_type == CutoffType::Polynomial)
		polynomial_cutoff( rcut_vals, r, r_cut, cutoff_hyps );
	else if (cutoff_type == CutoffType::RationalHermite)
		rational_hermite_cutoff( rcut_vals, r, r_cut, cutoff_hyps );
	else {
		PKABORT;
	}

	return rcut_vals[ 0 ];
}




std::vector<double> eval_scaled_chebyshev( double x, double fc, int N ) {

	std::vector<double> vals( N, 0.0 );

	if ((N <= 0) || (fc == 0.0))
		return vals;

	vals[ 0 ] = 1.0;

	if (N > 1)
		vals[ 1 ] = x;

	for (int n = 2; n < N; n++)
		vals[ n ] = 2.0 * x * vals[ n - 1 ] - vals[ n - 2 ];

	if (fc != 1.0)
		for (int n = 0; n < N; n++)
			vals[ n ] *= fc;

	return vals;
}



} // namespace




// 1. Agnesi-Chebyshev basis functions (selectable cutoff)
std::vector<double> eval_agnesi_chebyshev_basis(
	double r, int N, double r_cut, double r0,
	double agnesi_p = 2.0, double agnesi_q = 4.0,
	CutoffType cutoff_type = CutoffType::Quadratic,
	std::vector<double> cutoff_hyps = std::vector<double>() ) {

	if (N <= 0)
		return {};

	if (r < 0.0) {
		pkprintf_err( "\neval_agnesi_chebyshev_basis(): Error: Atom distance r must be >= 0.\n\n" );
		PKABORT;
	}

	if ((r_cut <= 0.0) || (r0 <= 0.0)) {
		pkprintf_err( "\neval_agnesi_chebyshev_basis(): Error: r_cut and r0 must be strictly positive.\n\n" );
	}

	if ((agnesi_p <= 0.0) || (agnesi_q <= agnesi_p) || (agnesi_q <= 1.0)) {
		pkprintf_err( "\neval_agnesi_chebyshev_basis(): Error: Agnesi exponents must fulfill q > p > 0 and q > 1.\n\n" );
		PKABORT;
	}

	double fc = eval_cutoff_factor( r, r_cut, cutoff_type, cutoff_hyps );

	if (fc == 0.0)
		return std::vector<double>( N, 0.0 );

	double a = 2.0 * (2.0 * agnesi_p * agnesi_q - agnesi_p - agnesi_q) /
				(agnesi_p * agnesi_p + agnesi_q * agnesi_q + agnesi_p + agnesi_q);

	double u_c = r_cut / r0;
	double g_c = std::pow( u_c, agnesi_q ) / (1.0 + std::pow( u_c, agnesi_q - agnesi_p ));
	double y_rc = 1.0 / (1.0 + a * g_c);

	double x = -1.0;

	if (r > 0.0) {
		double u = r / r0;
		double g_u = std::pow( u, agnesi_q ) / (1.0 + std::pow( u, agnesi_q - agnesi_p ));
		double y = 1.0 / (1.0 + a * g_u);
		x = 1.0 - 2.0 * (y - y_rc) / (1.0 - y_rc);
	}

	return eval_scaled_chebyshev( x, fc, N );
}




// 2. Standard Chebyshev basis functions on [r_min, r_cut] (selectable cutoff)
std::vector<double> eval_chebyshev_basis(
	double r, int N, double r_cut, double r_min = 0.0,
	CutoffType cutoff_type = CutoffType::Quadratic,
	std::vector<double> cutoff_hyps = std::vector<double>() ) {

	if (N <= 0)
		return {};

	if (r < 0.0) {
		pkprintf_err( "\neval_chebyshev_basis(): Error: Atom distance r must be >= 0.\n\n" );
		PKABORT;
	}

	if ((r_cut <= r_min) || (r_min < 0.0)) {
		pkprintf_err( "\neval_chebyshev_basis(): Error: 0 <= r_min < r_cut must hold.\n\n" );
		PKABORT;
	}

	double fc = eval_cutoff_factor( r, r_cut, cutoff_type, cutoff_hyps );

	if (fc == 0.0)
		return std::vector<double>( N, 0.0 );

	#if 0 // Probably wrong... Chebyshev polynomials are defined on [-1,1], not [0,1]...
		// x in [0, 1], as in chebyshev() of the descriptors
		double x = (r - r_min) / (r_cut - r_min);
	#else // That would fix it.
		double x = 2.0 * (r - r_min) / (r_cut - r_min) - 1.0;
	#endif

	return eval_scaled_chebyshev( x, fc, N );
}




void PlotRadBasis_Chebyshev(
	const char *fname,
	double r_max,
	int n_res,
	int n_bas,
	double r_cut,
	const char *cutoff_function,
	std::vector<double> cutoff_hyps
) {

	constexpr double r_min = 0.0;

	CutoffType ct;
	double nfac=1.0;

	if (cutoff_function == NULL)
		ct = CutoffType::None;
	else if (strcmp_nocase( cutoff_function, "quadratic" ) == 0)
		ct = CutoffType::Quadratic;
	else if (strcmp_nocase( cutoff_function, "polynomial" ) == 0)
		ct = CutoffType::Polynomial;
	else if (strcmp_nocase( cutoff_function, "rational_hermite" ) == 0)
		ct = CutoffType::RationalHermite;
	else {
		pkprintf_err( "\nPlotRadBasis_Chebyshev(): Error: Unknown cutoff function \"%s\".\n\n", cutoff_function );
		PKABORT;
	}

	FILE *a = OpenFileWrite( fname, false );

	fprintf( a, "# Distance" );
	for (int zc=0;zc<n_bas;zc++)
		fprintf( a, ";  g_%d", zc );
	fprintf( a, "\n" );

	for (int zr=0;zr<n_res;zr++) {

		const double r = r_min + ((double)zr/(n_res-1))*(r_max-r_min);

		std::vector<double> dat = eval_chebyshev_basis(
			r,
			n_bas,
			r_cut,
			0.0,
			ct,
			cutoff_hyps
		);

		if (zr == 0)
			nfac = 1.0 / dat[ 0 ];

		fprintf( a, "%f", r );

		for (int zc=0;zc<(int)dat.size();zc++)
			fprintf( a, ";  %f", nfac * dat[ zc ] );

		fprintf( a, "\n" );
	}

	fclose( a );
}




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
) {

	constexpr double r_min = 0.0;

	CutoffType ct;
	double nfac=1.0;

	if (cutoff_function == NULL)
		ct = CutoffType::None;
	else if (strcmp_nocase( cutoff_function, "quadratic" ) == 0)
		ct = CutoffType::Quadratic;
	else if (strcmp_nocase( cutoff_function, "polynomial" ) == 0)
		ct = CutoffType::Polynomial;
	else if (strcmp_nocase( cutoff_function, "rational_hermite" ) == 0)
		ct = CutoffType::RationalHermite;
	else {
		pkprintf_err( "\nPlotRadBasis_Agnesi(): Error: Unknown cutoff function \"%s\".\n\n", cutoff_function );
		PKABORT;
	}

	FILE *a = OpenFileWrite( fname, false );

	fprintf( a, "# Distance" );
	for (int zc=0;zc<n_bas;zc++)
		fprintf( a, ";  g_%d", zc );
	fprintf( a, "\n" );

	for (int zr=0;zr<n_res;zr++) {

		const double r = r_min + ((double)zr/(n_res-1))*(r_max-r_min);

		std::vector<double> dat = eval_agnesi_chebyshev_basis(
			r,
			n_bas,
			r_cut,
			agnesi_r0,
			agnesi_p,
			agnesi_q,
			ct,
			cutoff_hyps
		);

		if (zr == 0)
			nfac = 1.0 / dat[ 0 ];

		fprintf( a, "%f", r );

		for (int zc=0;zc<(int)dat.size();zc++)
			fprintf( a, ";  %f", nfac * dat[ zc ] );

		fprintf( a, "\n" );
	}

	fclose( a );
}




void PlotAllRadBases() {

	constexpr double r_cut = 3.7;
	constexpr double plotrange = 4.0;
	constexpr double agnesi_r0 = 1.5;
	constexpr int nbas = 12;
	constexpr int resolution = 200;
	constexpr double agnesi_p = 2.0;
	constexpr double agnesi_q = 4.0;


	int z;
	const char *fname;
	const char *cutoff_func;
	std::vector<double> cutoff_hyps;


	for (z=0;z<8;z++) {

		switch( z ) {
			case 0:
				fname = "radbasis_chebyshev_none.csv";
				cutoff_func = NULL;
				cutoff_hyps = {};
				break;
			case 1:
				fname = "radbasis_chebyshev_quadratic.csv";
				cutoff_func = "quadratic";
				cutoff_hyps = {};
				break;
			case 2:
				fname = "radbasis_chebyshev_polynomial.csv";
				cutoff_func = "polynomial";
				cutoff_hyps = { 6.0 };
				break;
			case 3:
				fname = "radbasis_chebyshev_rh.csv";
				cutoff_func = "rational_hermite";
				cutoff_hyps = { 1.0, 1.8 };
				break;
			case 4:
				fname = "radbasis_agnesi_none.csv";
				cutoff_func = NULL;
				cutoff_hyps = {};
				break;
			case 5:
				fname = "radbasis_agnesi_quadratic.csv";
				cutoff_func = "quadratic";
				cutoff_hyps = {};
				break;
			case 6:
				fname = "radbasis_agnesi_polynomial.csv";
				cutoff_func = "polynomial";
				cutoff_hyps = { 6.0 };
				break;
			case 7:
				fname = "radbasis_agnesi_rh.csv";
				cutoff_func = "rational_hermite";
				cutoff_hyps = { 1.0, 1.8 };
				break;
			default:
				PKABORT;
		}

		if (z < 4)
			PlotRadBasis_Chebyshev(
				fname,
				plotrange,
				resolution,
				nbas,
				r_cut,
				cutoff_func,
				cutoff_hyps
			);
		else
			PlotRadBasis_Agnesi(
				fname,
				plotrange,
				resolution,
				nbas,
				r_cut,
				agnesi_r0,
				agnesi_p,
				agnesi_q,
				cutoff_func,
				cutoff_hyps
			);
	}
}




// END  #ifdef PK_BUILD_xxx
#endif


