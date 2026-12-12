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

#include <cmath>
#include <iostream>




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






/*********************************************************************************
****                                                                          ****
****    Stand-alone code to plot different kinds of radial basis functions    ****
****                                                                          ****
*********************************************************************************/



enum class CutoffType {
	None,       // f_c(r) = 1 for r <= r_cut
	Quadratic,  // FLARE default: f_c(r) = (r_cut - r)^2
	Polynomial, // Klicpera/DimeNet: C2-smooth polynomial with exponent cutoff_p
	RationalHermite
};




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


