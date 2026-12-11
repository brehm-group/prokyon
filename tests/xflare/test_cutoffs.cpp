#include <gtest/gtest.h>

#include "../../src/core/pk_math.h"
#include "../../src/xflare/cutoffs.h"



class CutoffTest : public ::testing::Test {
protected:
	std::vector<double> rcut_vals;
	std::vector<double> rcut_vals_frwd;
	std::vector<double> rcut_vals_bkwd;
	std::vector<double> cutoff_hyps;
	double rcut;
	double delta;
	double tolerance;

	void SetUp() override {
		rcut_vals = { -1.0, -1.0 };
		rcut_vals_frwd = { 0.0, 0.0 };
		rcut_vals_bkwd = { 0.0, 0.0 };
		rcut = 2.0;
		delta = 1e-8;
		tolerance = 1e-12;
	}

	// Helper function to test cutoff function derivative using Central Finite Difference
	void check_derivative(
			std::function<void(std::vector<double>&, double, double, std::vector<double>)> cutoff_func,
			double r, std::vector<double> hyps
		) {
		// Analytical derivative at r
		cutoff_func(rcut_vals, r, rcut, hyps);
		// Function values forward and backward
		cutoff_func(rcut_vals_frwd, r + delta, rcut, hyps);
		cutoff_func(rcut_vals_bkwd, r - delta, rcut, hyps);
		// Central Finite Difference: f'(x) = [f(x+δ) - f(x-δ)] / 2δ
		double num_derv = (rcut_vals_frwd[0] - rcut_vals_bkwd[0]) / (2.0 * delta);

		EXPECT_NEAR(num_derv, rcut_vals[1], 1e-6);
	}
};


// Test all cutoff functions for r > rcut
TEST_F(CutoffTest, BeyondCutoff) {
	double r = 2.5;
	cutoff_hyps = { 2.0 }; // Dummy param

	polynomial_cutoff(rcut_vals, r, rcut, cutoff_hyps);
	EXPECT_DOUBLE_EQ(rcut_vals[0], 0.0);
	EXPECT_DOUBLE_EQ(rcut_vals[1], 0.0);

	power_cutoff(rcut_vals, r, rcut, cutoff_hyps);
	EXPECT_DOUBLE_EQ(rcut_vals[0], 0.0);
	EXPECT_DOUBLE_EQ(rcut_vals[1], 0.0);

	quadratic_cutoff(rcut_vals, r, rcut, cutoff_hyps);
	EXPECT_DOUBLE_EQ(rcut_vals[0], 0.0);
	EXPECT_DOUBLE_EQ(rcut_vals[1], 0.0);

	cos_cutoff(rcut_vals, r, rcut, cutoff_hyps);
	EXPECT_DOUBLE_EQ(rcut_vals[0], 0.0);
	EXPECT_DOUBLE_EQ(rcut_vals[1], 0.0);

	hard_cutoff(rcut_vals, r, rcut, cutoff_hyps);
	EXPECT_DOUBLE_EQ(rcut_vals[0], 0.0);
	EXPECT_DOUBLE_EQ(rcut_vals[1], 0.0);

	rational_hermite_cutoff(rcut_vals, r, rcut, { 0.5, 1.4 });
	EXPECT_DOUBLE_EQ(rcut_vals[0], 0.0);
	EXPECT_DOUBLE_EQ(rcut_vals[1], 0.0);
}


// Polynomial cutoff
TEST_F(CutoffTest, PolynomialCutoff) {
	double r = 1.0;
	cutoff_hyps = { 2.0 }; // Polynomial degree (p)

	polynomial_cutoff(rcut_vals, r, rcut, cutoff_hyps);

	// d = 1.0 / 2.0 = 0.5
	// c1 = ((2 + 1) * (2 + 2)) / 2 = 6
	// c2 = 2 * (2 + 2) = 8
	// c3 = 2 * (2 + 1) / 2 = 3
	// f(r) = 1 - 6(0.5^2) + 8(0.5^3) - 3(0.5^4) = 0.3125
	EXPECT_NEAR(rcut_vals[0], 0.3125, tolerance);
	// c4 = (6 * 2) / 2.0 = 6
	// c5 = (8 * (2 + 1)) / 2.0 = 12
	// c6 = (3 * (2 + 2)) / 2.0 = 6
	// f'(r) = -6(0.5^1) + 12(0.5^2) - 6(0.5^3) = -0.75
	//EXPECT_NEAR(rcut_vals[1], -0.75, tolerance);
	check_derivative(polynomial_cutoff, r, cutoff_hyps);
}


// Polynomial cutoff for every exponent: f(0) = 1, f(rcut) = f'(rcut) = 0, and f' inside the cutoff
TEST_F(CutoffTest, PolynomialCutoffExponents) {
	for (int p = 1; p <= 9; p++) {
		cutoff_hyps = { (double)p };

		polynomial_cutoff(rcut_vals, 0.0, rcut, cutoff_hyps);
		EXPECT_NEAR(rcut_vals[0], 1.0, tolerance) << "p = " << p;

		polynomial_cutoff(rcut_vals, rcut, rcut, cutoff_hyps);
		EXPECT_NEAR(rcut_vals[0], 0.0, tolerance) << "p = " << p;
		EXPECT_NEAR(rcut_vals[1], 0.0, tolerance) << "p = " << p;

		for (double r : {0.3, 0.9, 1.5, 1.9})
			check_derivative(polynomial_cutoff, r, cutoff_hyps);
	}
}


// Power cutoff
TEST_F(CutoffTest, PowerCutoff) {
	double r = 1.0;
	cutoff_hyps = { 3.0 }; // Power (p)

	power_cutoff(rcut_vals, r, rcut, cutoff_hyps);

	// f(r) = (2.0 - 1.0)^3 = 1.0
	EXPECT_NEAR(rcut_vals[0], 1.0, tolerance);
	// f'(r) = -3 * (2.0 - 1.0)^2 = -3.0
	//EXPECT_NEAR(rcut_vals[1], -3.0, tolerance);
	check_derivative(power_cutoff, r, cutoff_hyps);
}


// Quadratic cutoff
TEST_F(CutoffTest, QuadraticCutoff) {
	double r = 1.0;
	cutoff_hyps = {}; // Unused

	quadratic_cutoff(rcut_vals, r, rcut, cutoff_hyps);

	// f(r) = (1.0 - 2.0)^2 = 1.0
	EXPECT_NEAR(rcut_vals[0], 1.0, tolerance);
	// f'(r) = 2 * (r - rcut) = 2 * (1.0 - 2.0) = -2.0
	//EXPECT_NEAR(rcut_vals[1], -2.0, tolerance);
	check_derivative(quadratic_cutoff, r, cutoff_hyps);
}


// Cosine cutoff
TEST_F(CutoffTest, CosineCutoff) {
	double r = 1.0;
	cutoff_hyps = {}; // Unused

	cos_cutoff(rcut_vals, r, rcut, cutoff_hyps);

	// f(r) = (1.0 / 2.0) * (cos(Pi * 1.0 / 2.0) + 1.0) = 0.5 * (0 + 1) = 0.5
	EXPECT_NEAR(rcut_vals[0], 0.5, tolerance);
	// f'(r) = -Pi * sin(Pi * 1.0 / 2.0) / (2.0 * 2.0) = -Pi * 1.0 / 4.0
	//double expected_deriv = -Pi / 4.0;
	//EXPECT_NEAR(rcut_vals[1], expected_deriv, tolerance);
	check_derivative(cos_cutoff, r, cutoff_hyps);
}


// Hard cutoff
TEST_F(CutoffTest, HardCutoff) {
	double r = 1.5;
	cutoff_hyps = {}; // Unused

	hard_cutoff(rcut_vals, r, rcut, cutoff_hyps);

	// Always 1.0 inside, derivative always 0.0
	EXPECT_DOUBLE_EQ(rcut_vals[0], 1.0);
	EXPECT_DOUBLE_EQ(rcut_vals[1], 0.0);
}


// Rational Hermite cutoff: f(0) = 1, f'(0) = -3 (1 - alpha) k / rcut, f(rcut) = f'(rcut) = 0, and f' inside the cutoff
TEST_F(CutoffTest, RationalHermiteCutoff) {
	for (double alpha : {0.0, 0.5, 1.0}) {
		for (double k : {0.3, 0.6, 1.0, 1.8}) {
			cutoff_hyps = { alpha, k };

			rational_hermite_cutoff(rcut_vals, 0.0, rcut, cutoff_hyps);
			EXPECT_NEAR(rcut_vals[0], 1.0, tolerance) << "alpha = " << alpha << ", k = " << k;
			EXPECT_NEAR(rcut_vals[1], -3.0 * (1.0 - alpha) * k / rcut, tolerance) << "alpha = " << alpha << ", k = " << k;

			rational_hermite_cutoff(rcut_vals, rcut, rcut, cutoff_hyps);
			EXPECT_DOUBLE_EQ(rcut_vals[0], 0.0);
			EXPECT_DOUBLE_EQ(rcut_vals[1], 0.0);

			for (double r : {0.3, 0.9, 1.5, 1.9})
				check_derivative(rational_hermite_cutoff, r, cutoff_hyps);
		}
	}
}


// Rational Hermite cutoff without warping (k = 1): alpha = 1 is the polynomial cutoff with p = 3, alpha = 0 is (1 - r/rcut)^3
TEST_F(CutoffTest, RationalHermiteLimits) {
	std::vector<double> poly_vals = { 0.0, 0.0 };

	for (double r : {0.0, 0.3, 0.9, 1.5, 1.9}) {
		rational_hermite_cutoff(rcut_vals, r, rcut, { 1.0, 1.0 });
		polynomial_cutoff(poly_vals, r, rcut, { 3.0 });
		EXPECT_NEAR(rcut_vals[0], poly_vals[0], tolerance) << "r = " << r;
		EXPECT_NEAR(rcut_vals[1], poly_vals[1], tolerance) << "r = " << r;

		const double v = 1.0 - r / rcut;
		rational_hermite_cutoff(rcut_vals, r, rcut, { 0.0, 1.0 });
		EXPECT_NEAR(rcut_vals[0], v * v * v, tolerance) << "r = " << r;
		EXPECT_NEAR(rcut_vals[1], -3.0 * v * v / rcut, tolerance) << "r = " << r;
	}
}
