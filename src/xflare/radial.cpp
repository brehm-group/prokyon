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

#include <cmath>
#include <iostream>




void fourier(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, std::vector<double> radial_hyps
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
		double r, int N, std::vector<double> radial_hyps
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
		double r, int N, std::vector<double> radial_hyps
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
		double r, int N, std::vector<double> radial_hyps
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
		double r, int N, std::vector<double> radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	const double c = 1.0 / (r2 - r1);
	const double x = (r - r1) * c;

	for (int n = 0; n < N; n++) {
		if (n == 0) {
			basis_vals[ n ] = 1;
			basis_derivs[ n ] = 0;
		} else if (n == 1) {
			basis_vals[ n ] = x;
			basis_derivs[ n ] = c;
		} else {
			// TODO: Check if using Chebyshev polynomials of the second kind improves
			// the derivative.
			basis_vals[ n ] = 2.0 * x * basis_vals[ n - 1 ] - basis_vals[ n - 2 ];
			basis_derivs[ n ] = 2.0 * basis_vals[ n - 1 ] * c + 2.0 * x * basis_derivs[ n - 1 ] - basis_derivs[ n - 2 ];
		}
	}
}




void positive_chebyshev(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, std::vector<double> radial_hyps
	) {

	const double r1 = radial_hyps[ 0 ];
	const double r2 = radial_hyps[ 1 ];

	// If r is ouside the support of the radial basis set, return.
	if ((r < r1) || (r > r2))
		return;

	std::vector<double> cheby_vals = std::vector<double>( N, 0 );
	std::vector<double> cheby_derivs = std::vector<double>( N, 0 );

	const double c = 1.0 / (r2 - r1);
	const double x = (r - r1) * c;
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
			cheby_vals[ n ] = 2.0 * x * basis_vals[ n - 1 ] - basis_vals[ n - 2 ];
			cheby_derivs[ n ] = 2.0 * basis_vals[ n - 1 ] * c + 2.0 * x * basis_derivs[ n - 1 ] - basis_derivs[ n - 2 ];

			basis_vals[ n ] = half * (1.0 - cheby_vals[ n ]);
			basis_derivs[ n ] = -half * cheby_derivs[ n ];
		}
	}
}




void weighted_chebyshev(
		std::vector<double> & basis_vals, std::vector<double> & basis_derivs,
		double r, int N, std::vector<double> radial_hyps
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
		double r, int N, std::vector<double> radial_hyps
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
		double r, int N, std::vector<double> radial_hyps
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
		std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)> basis_function,
		std::function<void(std::vector<double> &, double, double, std::vector<double>)> cutoff_function,
		double x, double y, double z, double r, double rcut, int N,
		std::vector<double> radial_hyps, std::vector<double> cutoff_hyps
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
		std::vector<double> &, double, int, std::vector<double>)> & radial_pointer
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




// END  #ifdef PK_BUILD_xxx
#endif


