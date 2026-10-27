#include <gtest/gtest.h>

#include <fstream>
#include <iomanip>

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

TEST_F(RadialTest, WeightedChebyshevGradients) {
	check_derivatives(weighted_chebyshev, {2.0, 4.0, 5.0}); // r1, r2, lambda
}

TEST_F(RadialTest, WeightedPositiveChebyshevGradients) {
	check_derivatives(weighted_positive_chebyshev, {2.0, 4.0, 5.0}); // r1, r2, lambda
}

TEST_F(RadialTest, EquispacedGaussiansGradients) {
	check_derivatives(equispaced_gaussians, {1.0, 1.0, 6.0}); // sigma, first_gauss, final_gauss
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
