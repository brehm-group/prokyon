#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <iomanip>

#include "../test_instance.h"
#include "../../src/core/pk_math.h"
#include "../../src/core/pk_linalg.h"
#include "../../src/xflare/y_grad.h"



class YGradTestBase : public ::testing::Test {
protected:
	CPKInstance & m_IN = g_IN;
	CPKLinAlg & m_LA = g_IN.m_LA;

	double scale, tolerance;

	CPKLAVectorD vec{m_IN}, vec_rot{m_IN}, vec_scale{m_IN}, vec2{m_IN}, vec2_rot{m_IN};

	void SetUp() override {

		scale = 2.5;
		tolerance = 1e-12;

		// Define two arbitrary vectors
		vec = CPKLAVectorD::Zero(m_IN, 3);
		vec(0) = 2.16; vec(1) = 7.12; vec(2) = -3.14;

		vec2 = CPKLAVectorD::Zero(m_IN, 3);
		vec2(0) = 10.12; vec2(1) = -5.23; vec2(2) = 5.6;

		// Compound X, Y, and Z rotation
		double theta_x = 0.45, theta_y = -0.82, theta_z = 1.13;

		double cos_x = std::cos(theta_x), sin_x = std::sin(theta_x);
		double cos_y = std::cos(theta_y), sin_y = std::sin(theta_y);
		double cos_z = std::cos(theta_z), sin_z = std::sin(theta_z);

		// Rotation matrices
		CPKLAMatrixD Rx = CPKLAMatrixD::Zero(m_IN, 3, 3);
		Rx(0, 0) = 1.0; Rx(0, 1) =   0.0; Rx(0, 2) =    0.0;
		Rx(1, 0) = 0.0; Rx(1, 1) = cos_x; Rx(1, 2) = -sin_x;
		Rx(2, 0) = 0.0; Rx(2, 1) = sin_x; Rx(2, 2) =  cos_x;

		CPKLAMatrixD Ry = CPKLAMatrixD::Zero(m_IN, 3, 3);
		Ry(0, 0) =  cos_y; Ry(0, 1) = 0.0; Ry(0, 2) = sin_y;
		Ry(1, 0) =    0.0; Ry(1, 1) = 1.0; Ry(1, 2) =   0.0;
		Ry(2, 0) = -sin_y; Ry(2, 1) = 0.0; Ry(2, 2) = cos_y;

		CPKLAMatrixD Rz = CPKLAMatrixD::Zero(m_IN, 3, 3);
		Rz(0, 0) = cos_z; Rz(0, 1) = -sin_z; Rz(0, 2) = 0.0;
		Rz(1, 0) = sin_z; Rz(1, 1) =  cos_z; Rz(1, 2) = 0.0;
		Rz(2, 0) =   0.0; Rz(2, 1) =    0.0; Rz(2, 2) = 1.0;

		// Compound rotation matrix (R = Rx * Ry * Rz)
		CPKLAMatrixD rotation = LA_MatMatMatMul(Rx, Ry, Rz);

		// Rotated vector (vec_rot = R * vec)
		vec_rot = LA_MatVecMul(rotation, vec);

		// Rotated second vector (vec2_rot = R * vec2)
		vec2_rot = LA_MatVecMul(rotation, vec2);

		// Scaled vector (vec_scale = scale * vec)
		vec_scale = LA_VecScale(scale, vec);
	}
};


// ------------------------------------------------------------------------------------------------
// Real Spherical Harmonics
// ------------------------------------------------------------------------------------------------
class RealYGradTest : public YGradTestBase {
protected:
	int lmax, size;

	std::vector<double> Y, Yx, Yy, Yz;
	std::vector<double> Y_rot, Yx_rot, Yy_rot, Yz_rot;
	std::vector<double> Y_scale, Yx_scale, Yy_scale, Yz_scale;

	void SetUp() override {
		YGradTestBase::SetUp();

		lmax = 10; // real spherical harmonics are implemented up to l = 10
		size = (lmax + 1) * (lmax + 1);

		Y.assign(size, 0); Yx.assign(size, 0); Yy.assign(size, 0); Yz.assign(size, 0);
		Y_rot.assign(size, 0); Yx_rot.assign(size, 0); Yy_rot.assign(size, 0); Yz_rot.assign(size, 0);
		Y_scale.assign(size, 0); Yx_scale.assign(size, 0); Yy_scale.assign(size, 0); Yz_scale.assign(size, 0);

		get_Y(m_IN, Y, Yx, Yy, Yz, vec(0), vec(1), vec(2), lmax);
		get_Y(m_IN, Y_rot, Yx_rot, Yy_rot, Yz_rot, vec_rot(0), vec_rot(1), vec_rot(2), lmax);
		get_Y(m_IN, Y_scale, Yx_scale, Yy_scale, Yz_scale, vec_scale(0), vec_scale(1), vec_scale(2), lmax);
	}
};


// Test the Gradients
TEST_F(RealYGradTest, Gradients) {

	double delta     = 1e-6;
	double tolerance = 1e-8;

	std::vector<double> Y_frwd(size, 0), Y_bkwd(size, 0), dx(size, 0), dy(size, 0), dz(size, 0);

	// std::ofstream out_file("test_y_grad_real_dervs.csv", std::ios::app);
	// out_file << "Analytical, Numerical, Difference\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int comp = 0; comp < 3; comp++) {
		for (int i = 0; i < size; i++) {

			// Shift forward
			CPKLAVectorD pos_frwd = vec;
			pos_frwd(comp) += delta;
			get_Y(m_IN, Y_frwd, dx, dy, dz, pos_frwd(0), pos_frwd(1), pos_frwd(2), lmax);

			// Shift backward
			CPKLAVectorD pos_bkwd = vec;
			pos_bkwd(comp) -= delta;
			get_Y(m_IN, Y_bkwd, dx, dy, dz, pos_bkwd(0), pos_bkwd(1), pos_bkwd(2), lmax);

			// Numerical derivative using Central Finite Difference
			double num_derv = (Y_frwd[i] - Y_bkwd[i]) / (2.0 * delta);

			// Get the analytical derivatives
			double anal_derv = (comp == 0) ? Yx[i] : (comp == 1) ? Yy[i] : Yz[i];

			EXPECT_NEAR(num_derv, anal_derv, tolerance)
				<< "Gradient mismatch on component " << comp << ", feature " << i;

			// out_file << anal_derv << ", " << num_derv <<  ", " << std::abs(anal_derv - num_derv) << "\n";
		}
	}
	// out_file.close();
}


// The Addition Theorem
// For two vectors (r_1 and r_2), the sum of the products of their spherical harmonics
// over an angular momentum number l is strictly proportional to the angle between them.
// (when the values for all m are summed over, the result is invariant to 3D rotations)
TEST_F(RealYGradTest, AdditionTheorem) {

	std::vector<double> Y2(size, 0), Y2_rot(size, 0), dx(size, 0), dy(size, 0), dz(size, 0);

	// Compute spherical harmonics for the 2nd vector
	get_Y(m_IN, Y2, dx, dy, dz, vec2(0), vec2(1), vec2(2), lmax);

	// Compute spherical harmonics for the rotated 2nd vector
	get_Y(m_IN, Y2_rot, dx, dy, dz, vec2_rot(0), vec2_rot(1), vec2_rot(2), lmax);

	// std::ofstream out_file("test_y_grad_real_addition.csv", std::ios::app);
	// out_file << "Original, Rotated, Difference\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int l = 0; l <= lmax; l++) {

		double sum_original = 0, sum_rotated = 0;

		for (int m = 0; m < (2 * l + 1); m++) {
			int idx = l * l + m;

			sum_original += Y[idx] * Y2[idx];
			sum_rotated  += Y_rot[idx] * Y2_rot[idx];
		}

		EXPECT_NEAR(sum_original, sum_rotated, tolerance)
			<< "Addition theorem failed at l = " << l;

		// out_file << sum_original << ", " << sum_rotated <<  ", " << std::abs(sum_original - sum_rotated) << "\n";
	}
	// out_file.close();
}


// The Unsöld's Theorem
// Special case of the addition theorem for r_1 = r_2
TEST_F(RealYGradTest, UnsoldsTheorem) {

	// std::ofstream out_file("test_y_grad_real_unsolds.csv", std::ios::app);
	// out_file << "Original, Rotated\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int l = 0; l <= lmax; l++) {

		double sum = 0;

		for (int m = 0; m < (2 * l + 1); m++) {
			int idx = l * l + m;

			sum += Y[idx] * Y[idx];
		}

		EXPECT_NEAR(sum, (2.0 * l + 1.0) / (4.0 * Pi), tolerance)
			<< "Unsöld's theorem violated at l = " << l;

		// out_file << sum << ", " << (2.0 * l + 1.0) / (4.0 * Pi) << "\n";
	}
	// out_file.close();
}


// Rotational Invariance
// The sum of the squares (power spectrum) of all the harmonics for a specific l is invariant under rotation
TEST_F(RealYGradTest, RotationalInvariance) {

	// std::ofstream out_file("test_y_grad_real_rot_inv.csv", std::ios::app);
	// out_file << "Original, Rotated\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int l = 0; l <= lmax; l++) {

		double pow_original = 0, pow_rotated = 0;
		double grad_pow_original = 0, grad_pow_rotated = 0;

		for (int m = 0; m < (2 * l + 1); m++) {
			int idx = l * l + m;

			pow_original += Y[idx] * Y[idx];
			pow_rotated  += Y_rot[idx] * Y_rot[idx];

			grad_pow_original += Yx[idx] * Yx[idx] + Yy[idx] * Yy[idx] + Yz[idx] * Yz[idx];
			grad_pow_rotated  += Yx_rot[idx] * Yx_rot[idx] + Yy_rot[idx] * Yy_rot[idx] + Yz_rot[idx] * Yz_rot[idx];
		}

		EXPECT_NEAR(pow_original, pow_rotated, tolerance)
			<< "Y_lm power spectrum changed after rotation at l=" << l;

		EXPECT_NEAR(grad_pow_original, grad_pow_rotated, tolerance)
			<< "Gradient power spectrum changed after rotation at l=" << l;

		// out_file << pow_original << ", " << pow_rotated << "\n";
		// out_file << grad_pow_original << ", " << grad_pow_rotated << "\n";
	}
	// out_file.close();
}


// Scale Invariance
// This only checks if Y_lm values are radially independent
TEST_F(RealYGradTest, ScaleInvariance) {

	for (int i = 0; i < size; i++) {

		// Y is scale invariant
		EXPECT_NEAR(Y[i], Y_scale[i], tolerance);

		// Spatial derivatives scale by 1/scale
		EXPECT_NEAR(Yx[i] / scale, Yx_scale[i], tolerance);
		EXPECT_NEAR(Yy[i] / scale, Yy_scale[i], tolerance);
		EXPECT_NEAR(Yz[i] / scale, Yz_scale[i], tolerance);
	}
}


// ------------------------------------------------------------------------------------------------
// Complex Spherical Harmonics
// ------------------------------------------------------------------------------------------------
class ComplexYGradTest : public YGradTestBase {
protected:
	int lmax, size;

	CPKLAVectorC Y{m_IN}, Yx{m_IN}, Yy{m_IN}, Yz{m_IN};
	CPKLAVectorC Y_rot{m_IN}, Yx_rot{m_IN}, Yy_rot{m_IN}, Yz_rot{m_IN};
	CPKLAVectorC Y_scale{m_IN}, Yx_scale{m_IN}, Yy_scale{m_IN}, Yz_scale{m_IN};

	void SetUp() override {
		YGradTestBase::SetUp();

		lmax = 6; // complex spherical harmonics are implemented up to l = 6
		size = (lmax + 1) * (lmax + 1);

		get_complex_Y(m_IN, Y, Yx, Yy, Yz, vec(0), vec(1), vec(2), lmax);
		get_complex_Y(m_IN, Y_rot, Yx_rot, Yy_rot, Yz_rot, vec_rot(0), vec_rot(1), vec_rot(2), lmax);
		get_complex_Y(m_IN, Y_scale, Yx_scale, Yy_scale, Yz_scale, vec_scale(0), vec_scale(1), vec_scale(2), lmax);
	}
};


// Test the Gradients
TEST_F(ComplexYGradTest, Gradients) {

	double delta     = 1e-6;
	double tolerance = 1e-8;

	CPKLAVectorC Y_frwd(m_IN), Y_bkwd(m_IN), dx(m_IN), dy(m_IN), dz(m_IN);

	// std::ofstream out_file("test_y_grad_cmplx_dervs.csv", std::ios::app);
	// out_file << "Analytical, Numerical, Difference\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int comp = 0; comp < 3; comp++) {
		for (int i = 0; i < size; i++) {

			// Shift forward
			CPKLAVectorD pos_frwd = vec;
			pos_frwd(comp) += delta;
			get_complex_Y(m_IN, Y_frwd, dx, dy, dz, pos_frwd(0), pos_frwd(1), pos_frwd(2), lmax);

			// Shift backward
			CPKLAVectorD pos_bkwd = vec;
			pos_bkwd(comp) -= delta;
			get_complex_Y(m_IN, Y_bkwd, dx, dy, dz, pos_bkwd(0), pos_bkwd(1), pos_bkwd(2), lmax);

			// Numerical derivative using Central Finite Difference
			double num_derv_real = (Y_frwd(i).real() - Y_bkwd(i).real()) / (2.0 * delta);
			double num_derv_imag = (Y_frwd(i).imag() - Y_bkwd(i).imag()) / (2.0 * delta);

			// Get the analytical derivatives
			double anal_derv_real = (comp == 0) ? Yx(i).real() : (comp == 1) ? Yy(i).real() : Yz(i).real();
			double anal_derv_imag = (comp == 0) ? Yx(i).imag() : (comp == 1) ? Yy(i).imag() : Yz(i).imag();

			EXPECT_NEAR(num_derv_real, anal_derv_real, tolerance)
				<< "Gradient (Real) mismatch on component " << comp << ", feature " << i;
			EXPECT_NEAR(num_derv_imag, anal_derv_imag, tolerance)
				<< "Gradient (Imag) mismatch on component " << comp << ", feature " << i;

			// out_file << anal_derv_real << ", " << num_derv_real <<  ", " << std::abs(anal_derv_real - num_derv_real) << "\n";
			// out_file << anal_derv_imag << ", " << num_derv_imag <<  ", " << std::abs(anal_derv_imag - num_derv_imag) << "\n";
		}
	}
	// out_file.close();
}


// The Addition Theorem
TEST_F(ComplexYGradTest, AdditionTheorem) {

	CPKLAVectorC Y2(m_IN), Y2_rot(m_IN), dx(m_IN), dy(m_IN), dz(m_IN);

	// Compute spherical harmonics for the 2nd vector
	get_complex_Y(m_IN, Y2, dx, dy, dz, vec2(0), vec2(1), vec2(2), lmax);

	// Compute spherical harmonics for the rotated 2nd vector
	get_complex_Y(m_IN, Y2_rot, dx, dy, dz, vec2_rot(0), vec2_rot(1), vec2_rot(2), lmax);

	// std::ofstream out_file("test_y_grad_cmplx_addition.csv", std::ios::app);
	// out_file << "Original, Rotated, Difference\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int l = 0; l <= lmax; l++) {

		std::complex<double> sum_original(0, 0), sum_rotated(0, 0);

		for (int m = 0; m < (2 * l + 1); m++) {
			int idx = l * l + m;

			// For complex harmonics, we need the conjugate
			sum_original += std::conj(Y(idx)) * Y2(idx);
			sum_rotated  += std::conj(Y_rot(idx)) * Y2_rot(idx);
		}

		EXPECT_NEAR(sum_original.real(), sum_rotated.real(), tolerance)
			<< "Addition Theorem failed (Real Part) at l = " << l;
		EXPECT_NEAR(sum_original.imag(), sum_rotated.imag(), tolerance)
			<< "Addition Theorem failed (Imag Part) at l = " << l;

		// out_file << sum_original.real() << ", " << sum_rotated.real() <<  ", " << std::abs(sum_original.real() - sum_rotated.real()) << "\n";
		// out_file << sum_original.imag() << ", " << sum_rotated.imag() <<  ", " << std::abs(sum_original.imag() - sum_rotated.imag()) << "\n";
	}
	// out_file.close();
}


// The Unsöld's Theorem
TEST_F(ComplexYGradTest, UnsoldsTheorem) {

	// std::ofstream out_file("test_y_grad_cmplx_unsolds.csv", std::ios::app);
	// out_file << "Original, Rotated\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int l = 0; l <= lmax; l++) {

		double sum = 0;

		for (int m = 0; m < (2 * l + 1); m++) {
			int idx = l * l + m;
			// std::norm calculates magnitude squared (real^2 + imag^2)
			sum += std::norm(Y(idx));
		}

		EXPECT_NEAR(sum, (2.0 * l + 1.0) / (4.0 * Pi), tolerance)
			<< "Unsöld's theorem violated at l = " << l;

		// out_file << sum << ", " << (2.0 * l + 1.0) / (4.0 * Pi) << "\n";
	}
	// out_file.close();
}


// Rotational Invariance
TEST_F(ComplexYGradTest, RotationalInvariance) {

	// std::ofstream out_file("test_y_grad_cmplx_rot_inv.csv", std::ios::app);
	// out_file << "Original, Rotated\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int l = 0; l <= lmax; l++) {

		double pow_original = 0, pow_rotated = 0;
		double grad_pow_original = 0, grad_pow_rotated = 0;

		for (int m = 0; m < (2 * l + 1); m++) {
			int idx = l * l + m;

			pow_original += std::norm(Y(idx));
			pow_rotated  += std::norm(Y_rot(idx));

			grad_pow_original += std::norm(Yx(idx)) + std::norm(Yy(idx)) + std::norm(Yz(idx));
			grad_pow_rotated  += std::norm(Yx_rot(idx)) + std::norm(Yy_rot(idx)) + std::norm(Yz_rot(idx));
		}

		EXPECT_NEAR(pow_original, pow_rotated, tolerance)
			<< "Y_lm power spectrum changed after rotation at l=" << l;

		EXPECT_NEAR(grad_pow_original, grad_pow_rotated, tolerance)
			<< "Gradient power spectrum changed after rotation at l=" << l;

		// out_file << pow_original << ", " << pow_rotated << "\n";
		// out_file << grad_pow_original << ", " << grad_pow_rotated << "\n";
	}
	// out_file.close();
}


// Scale Invariance
TEST_F(ComplexYGradTest, ScaleInvariance) {

	for (int i = 0; i < size; i++) {

		// Y is scale invariant
		EXPECT_NEAR(Y(i).real(), Y_scale(i).real(), tolerance);
		EXPECT_NEAR(Y(i).imag(), Y_scale(i).imag(), tolerance);

		// Spatial derivatives scale by 1/scale
		EXPECT_NEAR(Yx(i).real() / scale, Yx_scale(i).real(), tolerance);
		EXPECT_NEAR(Yx(i).imag() / scale, Yx_scale(i).imag(), tolerance);

		EXPECT_NEAR(Yy(i).real() / scale, Yy_scale(i).real(), tolerance);
		EXPECT_NEAR(Yy(i).imag() / scale, Yy_scale(i).imag(), tolerance);

		EXPECT_NEAR(Yz(i).real() / scale, Yz_scale(i).real(), tolerance);
		EXPECT_NEAR(Yz(i).imag() / scale, Yz_scale(i).imag(), tolerance);
	}
}


// Complex Conjugate Symmetry
// For complex spherical harmonics: Y_l{-m} = (-1)^m * (Y_lm)*
TEST_F(ComplexYGradTest, ConjugateSymmetry) {

	// std::ofstream out_file("test_y_grad_cmplx_con_sym.csv", std::ios::app);
	// out_file << "Y_lm, Y_lm*\n";
	// out_file << std::fixed << std::setprecision(15);

	for (int l = 1; l <= lmax; l++) {
		for (int m = 1; m <= l; m++) {

			int idx_pos = l * l + l + m;
			int idx_neg = l * l + l - m;

			double phase = (m % 2 == 0) ? 1.0 : -1.0;

			// Real parts match (with phase)
			EXPECT_NEAR(Y(idx_neg).real(), phase * Y(idx_pos).real(), tolerance)
				<< "Conjugate symmetry failed (Real) at l=" << l << ", m=" << m;

			// Imaginary parts are inverted (with phase)
			EXPECT_NEAR(Y(idx_neg).imag(), phase * -Y(idx_pos).imag(), tolerance)
				<< "Conjugate symmetry failed (Imag) at l=" << l << ", m=" << m;

			// out_file << Y(idx_neg).real() << ", " << phase *  Y(idx_pos).real() << "\n";
			// out_file << Y(idx_neg).imag() << ", " << phase * -Y(idx_pos).imag() << "\n";
		}
	}
	// out_file.close();
}
