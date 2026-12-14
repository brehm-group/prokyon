#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>

#include "../test_instance.h"
#include "../../src/core/pk_math.h"
#include "../../src/xflare/cutoffs.h"
#include "../../src/xflare/radial.h"



class RadialTest : public ::testing::Test {
protected:
	CPKInstance & m_IN = g_IN;

	// Parameters used across tests
	double r = 2.5;
	int N = 10;
	double delta = 1e-8;
	double tolerance = 1e-6;  // Finite difference may require larger tolerance (1e-4)

	// Helper function to check out-of-bounds distances
	void check_support(
			std::function<void(std::vector<double>&, std::vector<double>&, double, int, std::vector<double>)> basis_func,
			std::vector<double> hyps
		) {
		// Initialize with dummy data, not zeros!
		// This proves the function either sets it to zero, or safely ignores it
		std::vector<double> g(N, 9.9), gderv(N, 9.9);

		double r1 = hyps[0];
		double r2 = hyps[1];

		// Check r < r1 (r1 - 1.0)
		basis_func(g, gderv, r1 - 1.0, N, hyps);
		for (int n = 0; n < N; n++) {
			EXPECT_EQ(g[n], 9.9);
			EXPECT_EQ(gderv[n], 9.9);
		}

		// Check r > r2 (r2 + 1.0)
		basis_func(g, gderv, r2 + 1.0, N, hyps);
		for (int n = 0; n < N; n++) {
			EXPECT_EQ(g[n], 9.9);
			EXPECT_EQ(gderv[n], 9.9);
		}
	}

	// Helper function to test radial basis derivative using Central Finite Difference
	void check_derivatives(
			std::function<void(std::vector<double>&, std::vector<double>&, double, int, std::vector<double>)> basis_func,
			std::vector<double> hyps
		) {
		std::vector<double> g(N, 0), gderv(N, 0);
		std::vector<double> g_frwd(N, 0), g_bkwd(N, 0);

		// Dummy vector for derivative in forward and backward calls
		std::vector<double> dummy(N, 0);

		// Analytical at r
		basis_func(g, gderv, r, N, hyps);

		// Analytical forward and backward
		basis_func(g_frwd, dummy, r + delta, N, hyps);
		basis_func(g_bkwd, dummy, r - delta, N, hyps);

		// std::string filename = "test_radial_dervs.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << "Analytical, Numerical, Difference\n";
		// out_file << std::fixed << std::setprecision(15);

		for (int n = 0; n < N; n++) {
			// Central Finite Difference: f'(x) = [f(x+δ) - f(x-δ)] / 2δ
			double num_derv = (g_frwd[n] - g_bkwd[n]) / (2.0 * delta);
			EXPECT_NEAR(num_derv, gderv[n], tolerance) << "Derivative mismatch at index " << n;
			// out_file << gderv[n] << ", " << num_derv <<  ", " << std::abs(gderv[n] - num_derv) << "\n";
		}

		// out_file << "\n";
		// out_file.close();
	}
};


// ------------------------------------------------------------
// Boundary support tests
// ------------------------------------------------------------
TEST_F(RadialTest, BoundarySupport) {
	// Check all functions that have hard [r1, r2] boundaries
	check_support(fourier, {2.0, 4.0, 1.0});
	check_support(fourier_quarter, {2.0, 4.0});
	check_support(bessel, {2.0, 4.0});
	check_support(chebyshev, {2.0, 4.0});
	check_support(positive_chebyshev, {2.0, 4.0});
	check_support(weighted_chebyshev, {2.0, 4.0, 5.0});
}


// ------------------------------------------------------------
// Radial basis gradient tests
// ------------------------------------------------------------
TEST_F(RadialTest, FourierGradients) {
	check_derivatives(fourier, {0.0, 4.0, 1.0}); // r1, r2, fourier_factor
}

TEST_F(RadialTest, FourierQuarterGradients) {
	check_derivatives(fourier_quarter, {0.0, 4.0});
}

TEST_F(RadialTest, FourierHalfGradients) {
	check_derivatives(fourier_half, {0.0, 4.0});
}

TEST_F(RadialTest, BesselGradients) {
	check_derivatives(bessel, {0.0, 4.0});
}

TEST_F(RadialTest, ChebyshevGradients) {
	check_derivatives(chebyshev, {2.0, 4.0});
}

TEST_F(RadialTest, PositiveChebyshevGradients) {
	check_derivatives(positive_chebyshev, {2.0, 4.0});
}

// positive_chebyshev() is (1 - T_n) / 2 of chebyshev() on the same support, whichever x mapping both use;
// the gradient test alone does not see a wrong recursion that values and derivatives share
TEST_F(RadialTest, PositiveChebyshevMatchesChebyshev) {
	const std::vector<double> hyps = {0.5, 4.0};
	std::vector<double> t(N), tx(N), g(N), gx(N);

	for (double rr : {0.5, 0.9, 1.7, 2.25, 3.1, 4.0}) {
		chebyshev(t, tx, rr, N, hyps);
		positive_chebyshev(g, gx, rr, N, hyps);

		EXPECT_DOUBLE_EQ(g[0], 1.0) << "r = " << rr;
		EXPECT_DOUBLE_EQ(gx[0], 0.0) << "r = " << rr;
		for (int n = 1; n < N; n++) {
			EXPECT_NEAR(g[n], 0.5 * (1.0 - t[n]), 1e-12) << "r = " << rr << ", n = " << n;
			EXPECT_NEAR(gx[n], -0.5 * tx[n], 1e-10) << "r = " << rr << ", n = " << n;
		}
	}
}

TEST_F(RadialTest, WeightedChebyshevGradients) {
	check_derivatives(weighted_chebyshev, {2.0, 4.0, 5.0}); // r1, r2, lambda
}

TEST_F(RadialTest, WeightedPositiveChebyshevGradients) {
	check_derivatives(weighted_positive_chebyshev, {2.0, 4.0, 5.0}); // r1, r2, lambda
}

TEST_F(RadialTest, EquispacedGaussiansGradients) {
	check_derivatives(equispaced_gaussians, {1.0, 1.0, 6.0}); // sigma, first_gauss, final_gauss
}

TEST_F(RadialTest, ChebyshevAgnesiGradients) {
	check_derivatives(chebyshev_agnesi, {1.4, 4.0});           // r0, r_cut (p = 2, q = 4)
	check_derivatives(chebyshev_agnesi, {1.4, 4.0, 1.5, 3.5}); // r0, r_cut, p, q
}


// ------------------------------------------------------------
// Agnesi-transformed Chebyshev basis
// ------------------------------------------------------------

// The transformed distance in [-1, 1], written out independently of radial.cpp
static double agnesi_x_reference(double r, double r0, double r_cut, double p, double q) {
	const double a = 2.0 * (2.0 * p * q - p - q) / (p * p + q * q + p + q);
	auto y = [&](double rr) {
		const double u = rr / r0;
		return 1.0 / (1.0 + a * std::pow(u, q) / (1.0 + std::pow(u, q - p)));
	};
	return 1.0 - 2.0 * (y(r) - y(r_cut)) / (1.0 - y(r_cut));
}


// T_n(x) = cos(n acos x) of the transformed distance, for the p = 2, q = 4 shortcut and the general formula
TEST_F(RadialTest, ChebyshevAgnesiValues) {
	const double r0 = 1.4, r_cut = 4.0;
	std::vector<double> g(N), gx(N);

	for (const auto & pq : std::vector<std::pair<double, double>>{ {2.0, 4.0}, {1.5, 3.5} }) {
		const std::vector<double> hyps = {r0, r_cut, pq.first, pq.second};

		for (double rr : {0.3, 1.0, 1.4, 2.5, 3.7}) {
			const double x = agnesi_x_reference(rr, r0, r_cut, pq.first, pq.second);
			chebyshev_agnesi(g, gx, rr, N, hyps);
			for (int n = 0; n < N; n++)
				EXPECT_NEAR(g[n], std::cos(n * std::acos(x)), 1e-12)
					<< "p = " << pq.first << ", q = " << pq.second << ", r = " << rr << ", n = " << n;
		}

		// x(0) = -1 and x(r_cut) = 1
		chebyshev_agnesi(g, gx, 0.0, N, hyps);
		for (int n = 0; n < N; n++)
			EXPECT_NEAR(g[n], (n % 2 == 0) ? 1.0 : -1.0, 1e-12) << "r = 0, n = " << n;

		chebyshev_agnesi(g, gx, r_cut, N, hyps);
		for (int n = 0; n < N; n++)
			EXPECT_NEAR(g[n], 1.0, 1e-12) << "r = r_cut, n = " << n;
	}
}


// x = T_1 rises monotonically from -1 to 1 over [0, r_cut]
TEST_F(RadialTest, ChebyshevAgnesiMonotonic) {
	const double r_cut = 4.0;
	std::vector<double> g(N), gx(N);
	double x_prev = -2.0;

	for (int i = 0; i <= 400; i++) {
		chebyshev_agnesi(g, gx, r_cut * i / 400.0, N, {1.4, r_cut});
		EXPECT_GT(g[1], x_prev) << "step " << i;
		EXPECT_GE(g[1], -1.0 - 1e-14);
		EXPECT_LE(g[1], 1.0 + 1e-14);
		x_prev = g[1];
	}
}


// The six precomputed entries the single bonds pass give the same values as {r0, r_cut, p, q}
TEST_F(RadialTest, ChebyshevAgnesiPrecomputedHyps) {
	const double r0 = 1.4, r_cut = 4.0, p = 1.5, q = 3.5;
	double y_rc, inv_span, a;
	agnesi_precompute_pair(r0, r_cut, p, q, y_rc, inv_span, a);

	std::vector<double> g4(N), gx4(N), g6(N), gx6(N), g2(N), gx2(N), g24(N), gx24(N);
	chebyshev_agnesi(g4, gx4, r, N, {r0, r_cut, p, q});
	chebyshev_agnesi(g6, gx6, r, N, {r0, y_rc, inv_span, p, q, a});
	// {r0, r_cut} defaults to p = 2, q = 4
	chebyshev_agnesi(g2, gx2, r, N, {r0, r_cut});
	chebyshev_agnesi(g24, gx24, r, N, {r0, r_cut, 2.0, 4.0});

	for (int n = 0; n < N; n++) {
		EXPECT_DOUBLE_EQ(g4[n], g6[n]) << "n = " << n;
		EXPECT_DOUBLE_EQ(gx4[n], gx6[n]) << "n = " << n;
		EXPECT_DOUBLE_EQ(g2[n], g24[n]) << "n = " << n;
		EXPECT_DOUBLE_EQ(gx2[n], gx24[n]) << "n = " << n;
	}
}


TEST_F(RadialTest, AgnesiCoefficient) {
	EXPECT_DOUBLE_EQ(agnesi_a_coeff(2.0, 4.0), 10.0 / 13.0);
}


TEST_F(RadialTest, AgnesiRejectsInvalidInput) {
	GTEST_FLAG_SET(death_test_style, "threadsafe");

	double y_rc, inv_span, a;
	std::vector<double> g(N), gx(N);

	EXPECT_DEATH((void)agnesi_a_coeff(4.0, 2.0), "");  // q <= p
	EXPECT_DEATH((void)agnesi_a_coeff(0.5, 0.9), "");  // q <= 1
	EXPECT_DEATH(agnesi_precompute_pair(0.0, 4.0, 2.0, 4.0, y_rc, inv_span, a), "");  // r0 <= 0
	EXPECT_DEATH(chebyshev_agnesi(g, gx, r, N, {1.4, 4.0, 2.0}), "");  // 3 entries
}


// ------------------------------------------------------------
// Combined gradients test ('calculate_radial')
// ------------------------------------------------------------
TEST_F(RadialTest, CalculateRadialGradients) {
	/*
	-------------------------------------------------------------------------------
	The 'calculate_radial' function calculates the Cartesian gradients (x, y, z)
	of a combined radial basis and cutoff function.
	Because the input functions only provide derivatives with respect to distance 'r',
	this function uses the Product Rule and the Chain Rule to project them onto the
	Cartesian axes.

	B(r) is the radial basis function  -> basis_vals[n], basis_derivs[n]
	C(r) is the cutoff function        -> rcut_vals[0], rcut_vals[1]

	1. The Combined Value:

	The total feature value is the basis multiplied by the cutoff:
	Value = B(r) * C(r)

	2. The Chain Rule:

	The derivative w.r.t 'x':
	d/dx = (d/dr) * (dr/dx)

	Since distance r = sqrt(x^2 + y^2 + z^2), the derivative dr/dx is:
	dr/dx = x/r

	3. The Product Rule:

	The derivative of the combined value with respect to 'r':
	d/dr [B(r) * C(r)] = B'(r)*C(r) + B(r)*C'(r)

	4. Cartesian Derivative:

	Multiply the Product Rule result by the Chain Rule result:
	d/dx [Value] = [ B'(r)*C(r) + B(r)*C'(r) ] * (x/r)
	-------------------------------------------------------------------------------
	*/

	double x = 2.19, y = 1.23, z = -0.24;
	double rcut = 7.0;

	// Set the basis and cutoff functions
	std::function<void(std::vector<double> &, std::vector<double> &, double, int, std::vector<double>)>
		basis_function = equispaced_gaussians;
	std::function<void(std::vector<double> &, double, double, std::vector<double>)>
		cutoff_function = polynomial_cutoff;

	std::vector<double> radial_hyps = {1.0, 1.0, 6.0}; // Gaussian hyps
	std::vector<double> cutoff_hyps = {6.0};           // Polynomial hyps

	std::vector<double> g(N, 0), gx(N, 0), gy(N, 0), gz(N, 0);
	std::vector<double> g_x_frwd(N, 0), g_x_bkwd(N, 0);
	std::vector<double> g_y_frwd(N, 0), g_y_bkwd(N, 0);
	std::vector<double> g_z_frwd(N, 0), g_z_bkwd(N, 0);

	// Dummy vector for shifted (forward and backward) calls
	std::vector<double> dummy(N, 0);

	// Calculate at actual position
	calculate_radial(m_IN, g, gx, gy, gz, basis_function, cutoff_function,
					 x, y, z,
					 std::sqrt(x*x + y*y + z*z),
					 rcut, N, radial_hyps, cutoff_hyps);

	// X-shift
	calculate_radial(m_IN, g_x_frwd, dummy, dummy, dummy, basis_function, cutoff_function,
					 x + delta, y, z,
					 std::sqrt((x+delta)*(x+delta) + y*y + z*z),
					 rcut, N, radial_hyps, cutoff_hyps);

	calculate_radial(m_IN, g_x_bkwd, dummy, dummy, dummy, basis_function, cutoff_function,
					 x - delta, y, z,
					 std::sqrt((x-delta)*(x-delta) + y*y + z*z),
					 rcut, N, radial_hyps, cutoff_hyps);

	// Y-shift
	calculate_radial(m_IN, g_y_frwd, dummy, dummy, dummy, basis_function, cutoff_function,
					 x, y + delta, z,
					 std::sqrt(x*x + (y+delta)*(y+delta) + z*z),
					 rcut, N, radial_hyps, cutoff_hyps);

	calculate_radial(m_IN, g_y_bkwd, dummy, dummy, dummy, basis_function, cutoff_function,
					 x, y - delta, z,
					 std::sqrt(x*x + (y-delta)*(y-delta) + z*z),
					 rcut, N, radial_hyps, cutoff_hyps);

	// Z-shift
	calculate_radial(m_IN, g_z_frwd, dummy, dummy, dummy, basis_function, cutoff_function,
					 x, y, z + delta,
					 std::sqrt(x*x + y*y + (z+delta)*(z+delta)),
					 rcut, N, radial_hyps, cutoff_hyps);

	calculate_radial(m_IN, g_z_bkwd, dummy, dummy, dummy, basis_function, cutoff_function,
					 x, y, z - delta,
					 std::sqrt(x*x + y*y + (z-delta)*(z-delta)),
					 rcut, N, radial_hyps, cutoff_hyps);

	// std::string filename = "test_calc_radial.csv";
	// std::ofstream out_file(filename, std::ios::app);
	// out_file << "Analytical, Numerical, Difference\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int n = 0; n < N; n++) {
		double num_x = (g_x_frwd[n] - g_x_bkwd[n]) / (2.0 * delta);
		double num_y = (g_y_frwd[n] - g_y_bkwd[n]) / (2.0 * delta);
		double num_z = (g_z_frwd[n] - g_z_bkwd[n]) / (2.0 * delta);

		EXPECT_NEAR( num_x, gx[n], tolerance );
		EXPECT_NEAR( num_y, gy[n], tolerance );
		EXPECT_NEAR( num_z, gz[n], tolerance );

		// out_file << gx[n] << ", " << num_x <<  ", " << std::abs(gx[n] - num_x) << "\n";
		// out_file << gy[n] << ", " << num_y <<  ", " << std::abs(gy[n] - num_y) << "\n";
		// out_file << gz[n] << ", " << num_z <<  ", " << std::abs(gz[n] - num_z) << "\n";
	}
	// out_file.close();
}


// ------------------------------------------------------------
// Radial basis export (export_radial_basis)
// ------------------------------------------------------------

// Compares a CSV of PlotRadBasis_*() (a header, then "r;  g_0;  g_1; ...", n_res rows on [0, r_max]) with the
// descriptors' basis times the cutoff function, scaled as the export scales it (f_0 = 1 at r = 0)
static void ExpectExportMatches( const char *fname, int N, double r_max, int n_res, double r_cut,
		const char *cutoff_name, const std::vector<double> & cutoff_hyps,
		const std::function<void(std::vector<double> &, std::vector<double> &, double)> & basis ) {

	std::function<void(std::vector<double> &, double, double, const std::vector<double> &)> cutoff;
	if (cutoff_name != NULL)
		set_cutoff( cutoff_name, cutoff );

	auto basis_times_cutoff = [&]( double r ) {
		std::vector<double> g( N, 0.0 ), gx( N, 0.0 ), rcut_vals( 2, 1.0 );
		basis( g, gx, r );
		if (cutoff_name != NULL)
			cutoff( rcut_vals, r, r_cut, cutoff_hyps );
		for (int n = 0; n < N; n++)
			g[ n ] *= rcut_vals[ 0 ];
		return g;
	};

	const double scale = 1.0 / basis_times_cutoff( 0.0 )[ 0 ];
	const std::string label = (cutoff_name != NULL) ? cutoff_name : "no cutoff";

	std::ifstream in( fname );
	std::string line;
	int row = 0;

	// Header: the distance and one column per basis function
	ASSERT_TRUE( (bool)std::getline( in, line ) ) << label;
	EXPECT_EQ( line.rfind( "# Distance;  g_0", 0 ), 0u ) << label << ": " << line;
	EXPECT_EQ( (int)std::count( line.begin(), line.end(), ';' ), N ) << label << ": " << line;

	while (std::getline( in, line )) {

		std::vector<double> vals;
		std::stringstream ss( line );
		std::string tok;
		while (std::getline( ss, tok, ';' ))
			vals.push_back( std::stod( tok ) );

		ASSERT_EQ( (int)vals.size(), N + 1 ) << label << ", row " << row;

		// The distance of the row as the export computes it, the CSV holds only 6 decimals
		const double r = ((double)row / (n_res - 1)) * r_max;
		const std::vector<double> g = basis_times_cutoff( r );

		for (int n = 0; n < N; n++)
			EXPECT_NEAR( vals[ 1 + n ], scale * g[ n ], 1e-5 ) << label << ", r = " << r << ", n = " << n;

		row++;
	}

	EXPECT_EQ( row, n_res ) << label;
}


static const std::vector<std::pair<const char*, std::vector<double> > > g_export_cutoffs = {
	{ NULL, {} }, { "quadratic", {} }, { "polynomial", { 5.0 } }, { "rational_hermite", { 0.5, 1.4 } }
};


// The export shows the descriptors' Chebyshev basis for every cutoff function
TEST_F(RadialTest, ExportChebyshevMatchesBasis) {
	const char *fname = "test-radial-export-chebyshev.csv"; // Own name: ctest may run the export tests at the same time
	const double r_cut = 3.5;
	const int n_res = 50;

	for (const auto & c : g_export_cutoffs) {
		remove( fname ); // OpenFileWrite() would keep a backup of an earlier file
		PlotRadBasis_Chebyshev( fname, r_cut, n_res, N, r_cut, c.first, c.second );
		ExpectExportMatches( fname, N, r_cut, n_res, r_cut, c.first, c.second,
			[&]( std::vector<double> & g, std::vector<double> & gx, double rr ) {
				chebyshev( g, gx, rr, N, { 0.0, r_cut } );
			} );
		remove( fname );
	}
}


// The export shows the descriptors' Agnesi basis for every cutoff function
TEST_F(RadialTest, ExportAgnesiMatchesBasis) {
	const char *fname = "test-radial-export-agnesi.csv"; // Own name: ctest may run the export tests at the same time
	const double r_cut = 3.5, r0 = 1.2, p = 2.0, q = 4.0;
	const int n_res = 50;

	for (const auto & c : g_export_cutoffs) {
		remove( fname );
		PlotRadBasis_Agnesi( fname, r_cut, n_res, N, r_cut, r0, p, q, c.first, c.second );
		ExpectExportMatches( fname, N, r_cut, n_res, r_cut, c.first, c.second,
			[&]( std::vector<double> & g, std::vector<double> & gx, double rr ) {
				chebyshev_agnesi( g, gx, rr, N, { r0, r_cut, p, q } );
			} );
		remove( fname );
	}
}
