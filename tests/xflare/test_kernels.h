#ifndef TEST_KERNELS_H
#define TEST_KERNELS_H


#include <gtest/gtest.h>
#include <cfloat>
#include <random>
#include <fstream>
#include <iomanip>

#include "test_descriptors.h"
// #include "../../src/xflare/descriptors/b1.h"
#include "../../src/xflare/descriptors/b2.h"
// #include "../../src/xflare/descriptors/b3.h"
#include "../../src/xflare/kernels/kernel.h"



class KernelTest : public DescriptorTest {
protected:
	CXF_B2* descriptor = nullptr;

	CXF_Structure* struc_1 = nullptr; // 1st structure
	CXF_Structure* struc_2 = nullptr; // 2nd structure
	CXF_DescriptorValues* desc_1 = nullptr;  // descriptor values for 1st structure
	CXF_DescriptorValues* desc_2 = nullptr;  // descriptor values for 2nd structure
	CXF_ClusterDescriptor envs{m_IN};  // descriptor values for sparse environments

	// The descriptor the whole fixture is built on. Overridable so that a derived fixture
	// can swap in a differently configured one and reuse every check below unchanged.
	virtual CXF_B2* make_descriptor( const std::vector<int> & descriptor_settings ) {
		return new CXF_B2( m_IN, radial_basis, cutoff_function, radial_hyps, cutoff_hyps, descriptor_settings );
	}

	void SetUp() override {
		// 1. The parent setups to initialize baseline structure, and radial/cutoff functions
		DescriptorTest::SetUp();

		// 2. Initialize a baseline (B2) Descriptor
		int N    = 6; // Number of radial functions
		int lmax = 2; // Maximum spherical harmonic degree
		std::vector<int> descriptor_settings = {nos, N, lmax};

		descriptor = make_descriptor(descriptor_settings);

		std::vector<CXF_Descriptor*> calcs = {descriptor};

		// 3. The baseline Structure from StructureTest
		struc_1 = new CXF_Structure(m_IN, cell, species, positions, cutoff, calcs);

		// 4. A second Structure by randomly perturbing every atom of the baseline structure
		std::vector<CPKVector3> perturbed_positions = positions;
		double delta = 0.4; // Å

		// 4.1. Initialize a deterministic random number generator
		std::mt19937 rng(42);
		std::uniform_int_distribution<int> coord(0, 2); // Pick a coordinate (x, y, z)
		std::uniform_int_distribution<int> dirct(0, 1); // Pick a direction

		// 4.2. Shift one random coordinate by + or - delta
		for (size_t atom = 0; atom < perturbed_positions.size(); ++atom) {
			int random_coord = coord(rng);
			double random_direction = (dirct(rng) == 0) ? 1.0 : -1.0;

			perturbed_positions[atom][random_coord] += random_direction * delta;
		}

		// 4.3. Instantiate the second Structure using the perturbed positions
		struc_2 = new CXF_Structure(m_IN, cell, species, perturbed_positions, cutoff, calcs);

		// 5. Compute the descriptor values for both structures
		desc_1 = new CXF_DescriptorValues(descriptor->compute_struc(*struc_1));
		desc_2 = new CXF_DescriptorValues(descriptor->compute_struc(*struc_2));

		// 6. Populate the sparse environments using the baseline structure
		envs.add_all_clusters(*desc_1);
	}

	void TearDown() override {
		// Clean up the memory after each test run!
		delete desc_1;
		delete desc_2;
		delete struc_1;
		delete struc_2;
		delete descriptor;
	}

	// Helper function for perturbing atom positions
	CXF_Structure perturb_position(const CXF_Structure& base, int atom_idx, int coord, double delta) {
		std::vector<CPKVector3> new_positions = base.m_positions;

		new_positions[atom_idx][coord] += delta;

		std::vector<CXF_Descriptor*> calcs = {descriptor};
		return CXF_Structure(m_IN, base.m_cell, base.m_species, new_positions, base.m_cutoff, calcs);
	}

	// Helper function for perturbing cell vectors
	CXF_Structure perturb_strain(const CXF_Structure& base, int m, int n, double delta) {
		std::vector<CPKVector3> new_positions = base.m_positions;
		CPKMatrix3 new_cell = base.m_cell;

		// Cell vectors are the columns, so the strain acts on component m of each one
		new_cell(m, 0) += base.m_cell(n, 0) * delta;
		new_cell(m, 1) += base.m_cell(n, 1) * delta;
		new_cell(m, 2) += base.m_cell(n, 2) * delta;

		for (int k = 0; k < base.m_noa; k++) {
			new_positions[k][m] += base.m_positions[k][n] * delta;
		}

		std::vector<CXF_Descriptor*> calcs = {descriptor};
		return CXF_Structure(m_IN, new_cell, base.m_species, new_positions, base.m_cutoff, calcs);
	}

	// Helper function for row 0 of struc_struc(struc1, struc2): the energy of struc1 is the sum over its
	// environments, so envs_struc gives it without the force and stress rows that make struc_struc slow
	template <typename KernelType>
	CPKLAVectorD energy_row(KernelType& kernel, const CXF_DescriptorValues& struc1, const CXF_DescriptorValues& struc2) {
		CXF_ClusterDescriptor envs_1{m_IN};
		envs_1.add_all_clusters(struc1);
		CPKLAMatrixD K = kernel.envs_struc(envs_1, struc2, kernel.m_kernel_hyperparameters);

		CPKLAVectorD row = CPKLAVectorD::Zero(m_IN, K.GetCols());
		for (int i = 0; i < K.GetRows(); i++)
			for (int j = 0; j < K.GetCols(); j++)
				row(j) += K(i, j);
		return row;
	}


	// ------------------------------------------------------------
	// Kff Covariance Matrix Symmetry
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_Kff_symmetry(KernelType& kernel) {
		CPKLAMatrixD K_AB = kernel.struc_struc(*desc_1, *desc_2, kernel.m_kernel_hyperparameters);
		CPKLAMatrixD K_BA = kernel.struc_struc(*desc_2, *desc_1, kernel.m_kernel_hyperparameters);

		ASSERT_EQ(K_AB.GetRows(), K_BA.GetCols()) << "Matrix dimension mismatch (Rows).";
		ASSERT_EQ(K_AB.GetCols(), K_BA.GetRows()) << "Matrix dimension mismatch (Cols).";

		// std::string filename = "test_kff_sym.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << std::fixed << std::setprecision(15);
		// out_file << "K_AB, K_BA\n";

		// The transpose of K(A, B) must exactly equal K(B, A)
		for (int i = 0; i < K_AB.GetRows(); i++) {
			for (int j = 0; j < K_AB.GetCols(); j++) {
				EXPECT_NEAR(K_AB(i, j), K_BA(j, i), tolerance)
					<< "Symmetry failed at (" << i << "," << j << ")";
				// out_file << K_AB(i, j) << ", " << K_BA(j, i) << "\n";
			}
		}
		// out_file.close();
	}


	// ------------------------------------------------------------
	// Kuu Covariance Matrix Symmetry
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_Kuu_symmetry(KernelType& kernel) {
		CXF_ClusterDescriptor envs_2(m_IN);
		envs_2.add_all_clusters(*desc_2);

		CPKLAMatrixD K_AB = kernel.envs_envs(envs, envs_2, kernel.m_kernel_hyperparameters);
		CPKLAMatrixD K_BA = kernel.envs_envs(envs_2, envs, kernel.m_kernel_hyperparameters);

		ASSERT_EQ(K_AB.GetRows(), K_BA.GetCols()) << "Matrix dimension mismatch (Rows).";
		ASSERT_EQ(K_AB.GetCols(), K_BA.GetRows()) << "Matrix dimension mismatch (Cols).";

		// std::string filename = "test_kuu_sym.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << std::fixed << std::setprecision(15);
		// out_file << "K_AB, K_BA\n";

		// The transpose of K(A, B) must exactly equal K(B, A)
		for (int i = 0; i < K_AB.GetRows(); i++) {
			for (int j = 0; j < K_AB.GetCols(); j++) {
				EXPECT_NEAR(K_AB(i, j), K_BA(j, i), tolerance)
					<< "Symmetry failed at (" << i << "," << j << ")";
				// out_file << K_AB(i, j) << ", " << K_BA(j, i) << "\n";
			}
		}
		// out_file.close();
	}


	// ------------------------------------------------------------
	// Kuu vs Kff (Total Energy)
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_Kuu_matches_Kff(KernelType& kernel) {
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_1, kernel.m_kernel_hyperparameters);
		CPKLAMatrixD K_uu = kernel.envs_envs(envs, envs, kernel.m_kernel_hyperparameters);

		double envs_sum = 0.0;
		for (int i = 0; i < K_uu.GetRows(); i++) {
			for (int j = 0; j < K_uu.GetCols(); j++) {
				envs_sum += K_uu(i, j);
			}
		}

		// The sum of all environment kernels (K_uu) should be equal to the Total Energy kernel K_ff(0,0)
		EXPECT_NEAR(envs_sum, K_ff(0, 0), tolerance)
			<< "Sum of sparse atom environments does not match Total Energy kernel K(0,0)";
	}


	// ------------------------------------------------------------
	// Kuf vs Kff (Force/Stress)
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_Kuf_matches_Kff(KernelType& kernel) {
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_1, kernel.m_kernel_hyperparameters);
		CPKLAMatrixD K_uf = kernel.envs_struc(envs, *desc_1, kernel.m_kernel_hyperparameters);

		// The sum of envs_struc elements must match the first row of struc_struc
		for (int j = 0; j < K_uf.GetCols(); j++) {
			double col_sum = 0.0;
			for (int i = 0; i < K_uf.GetRows(); i++) {
				col_sum += K_uf(i, j);
			}
			EXPECT_NEAR(col_sum, K_ff(0, j), tolerance)
				<< "Envs-Struc column sum mismatch at column index " << j;
		}
	}


	// ------------------------------------------------------------
	// Empty Sparse Environments
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_empty_sparse_envs(KernelType& kernel) {
		// Pull the atoms apart so that no sparse environment has neighbors
		const double scale = 6.0;

		std::vector<CPKVector3> spread_positions;
		for (const auto& pos : positions)
			spread_positions.push_back(CPKVector3(pos[0] * scale, pos[1] * scale, pos[2] * scale));

		CPKMatrix3 spread_cell;
		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++)
				spread_cell(i, j) = cell(i, j) * scale;

		std::vector<CXF_Descriptor*> calcs = {descriptor};
		CXF_Structure iso_struc(m_IN, spread_cell, species, spread_positions, cutoff, calcs);
		CXF_DescriptorValues iso_desc = descriptor->compute_struc(iso_struc);
		ASSERT_EQ(iso_desc.m_n_neighbor_total, 0) << "Neighbors found despite isolating atoms!";

		CXF_ClusterDescriptor iso_envs{m_IN};
		iso_envs.add_all_clusters(iso_desc);

		// Free a non-zero block of the result's size, so that an uninitialized result reuses it
		{
			CPKLAMatrixD junk = CPKLAMatrixD::Constant(m_IN, iso_envs.m_n_clusters, 1 + 3 * desc_1->m_n_atoms + 6, 1.0);
		}

		CPKLAMatrixD K_uf = kernel.envs_struc(iso_envs, *desc_1, kernel.m_kernel_hyperparameters);

		// Rows of sparse environments without neighbors must be exactly zero
		for (int i = 0; i < K_uf.GetRows(); i++)
			for (int j = 0; j < K_uf.GetCols(); j++)
				EXPECT_EQ(K_uf(i, j), 0.0)
					<< "Non-zero entry for empty sparse environment " << i << " at column " << j;
	}


	// ------------------------------------------------------------
	// Self-Kernel vs Diagonal of Kff
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_self_kernel_diagonal(KernelType& kernel) {
		CPKLAVectorD K_self = kernel.self_kernel_struc(*desc_1, kernel.m_kernel_hyperparameters);
		CPKLAMatrixD K_full = kernel.struc_struc(*desc_1, *desc_1, kernel.m_kernel_hyperparameters);

		ASSERT_EQ(K_self.GetDim(), K_full.GetRows())
			<< "Self kernel size does not match structure dimension.";

		// std::string filename = "test_kff_diag.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << std::fixed << std::setprecision(15);
		// out_file << "K_self, K_ff\n";

		// The K_self vector must be exactly equal to the diagonal of the full matrix
		for(int i = 0; i < K_self.GetDim(); i++) {
			EXPECT_NEAR(K_self(i), K_full(i, i), tolerance)
				<< "Self-kernel mismatch at index " << i;
			// out_file << K_self(i) << ", " << K_full(i, i) << "\n";
		}
		// out_file.close();
	}


	// ------------------------------------------------------------
	// Energy-Force Finite Difference
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_energy_force_fd(KernelType& kernel) {
#ifdef SKIP_FD_TESTS
		GTEST_SKIP() << "Finite differences need full-precision storage";
#endif
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_2, kernel.m_kernel_hyperparameters);

		double delta         = 1e-5;
		double abs_tolerance = 1e-6;
		double rel_tolerance = 1e-6;

		// std::string filename = "test_kff_enr_frc_fd.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << std::fixed << std::setprecision(15);
		// out_file << "Analytical, Numerical, Difference\n";

		// Loop over every atom (a) and every Cartesian coordinate (m) in Structure 2
		for (int a = 0; a < struc_2->m_noa; a++) {
			for (int m = 0; m < 3; m++) {
				// Perturb atom position in Structure 2
				CXF_Structure struc_frwd = perturb_position(*struc_2, a, m,  delta);
				CXF_Structure struc_bkwd = perturb_position(*struc_2, a, m, -delta);

				// Compute the perturbed descriptors
				CXF_DescriptorValues desc_frwd = descriptor->compute_struc(struc_frwd);
				CXF_DescriptorValues desc_bkwd = descriptor->compute_struc(struc_bkwd);

				// Compute the energy row of the covariance matrix of the perturbed structures
				CPKLAVectorD K_frwd = energy_row(kernel, *desc_1, desc_frwd);
				CPKLAVectorD K_bkwd = energy_row(kernel, *desc_1, desc_bkwd);

				// Calculate the numerical derivative of Energy kernel (Central Finite Difference)
				double num_val = -(K_frwd(0) - K_bkwd(0)) / (2.0 * delta);

				// Get the analytical values from the K_ff matrix
				// Note: Index: 0 is Energy, Forces start at index 1 and each atom has 3 coords
				double anal_val = K_ff(0, 1 + 3 * a + m);

				double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_val);

				EXPECT_NEAR(num_val, anal_val, tolerance)
					<< "Energy-Force FD mismatch at atom " << a << ", coordinate " << m;
				// out_file << anal_val << ", " << num_val <<  ", " << std::abs(anal_val - num_val) << "\n";
			} // m
		} // a
		// out_file.close();
	}


	// ------------------------------------------------------------
	// Energy-Stress Finite Difference
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_energy_stress_fd(KernelType& kernel) {
#ifdef SKIP_FD_TESTS
		GTEST_SKIP() << "Finite differences need full-precision storage";
#endif
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_2, kernel.m_kernel_hyperparameters);

		double delta         = 1e-5;
		double abs_tolerance = 1e-6;
		double rel_tolerance = 1e-6;

		int strain_idx = 0;
		// Loop over strain components (xx, xy, xz, yy, yz, zz)
		for (int i = 0; i < 3; i++) {
			for (int j = i; j < 3; j++) {
				// Perturb cell vector in Structure 2
				CXF_Structure struc_frwd = perturb_strain(*struc_2, i, j,  delta);
				CXF_Structure struc_bkwd = perturb_strain(*struc_2, i, j, -delta);

				// Compute the perturbed descriptors
				CXF_DescriptorValues desc_frwd = descriptor->compute_struc(struc_frwd);
				CXF_DescriptorValues desc_bkwd = descriptor->compute_struc(struc_bkwd);

				// Compute kernels
				CPKLAVectorD K_frwd = energy_row(kernel, *desc_1, desc_frwd);
				CPKLAVectorD K_bkwd = energy_row(kernel, *desc_1, desc_bkwd);

				// Calculate the numerical derivative of Energy kernel
				double num_val = -(K_frwd(0) - K_bkwd(0)) / (2.0 * delta);

				// Stress components are located after the Forces (1 + 3*noa)
				// Note: Analytical stresses must be multiplied by the cell Volume to match FD values!
				double anal_val = K_ff(0, 1 + 3 * struc_2->m_noa + strain_idx) * struc_2->m_volume;

				double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_val);

				EXPECT_NEAR(num_val, anal_val, tolerance)
					<< "Energy-Stress FD mismatch at strain component " << strain_idx;

				strain_idx++;
			} // j
		} // i
	}


	// ------------------------------------------------------------
	// Force-Force Finite Difference (single-perturbation)
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_force_force_fd(KernelType& kernel) {
#ifdef SKIP_FD_TESTS
		GTEST_SKIP() << "Finite differences need full-precision storage";
#endif
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_2, kernel.m_kernel_hyperparameters);

		// Only Structure 1 is perturbed. The Structure 2 force derivatives are analytical
		// ones from the K_ff (already validated by `check_energy_force_fd`),
		// so this reduces to a single first-order central difference instead of a full
		// mixed 2nd derivative
		double delta         = 1e-5;
		double abs_tolerance = 1e-6;
		double rel_tolerance = 1e-6;

		// Loop over every atom in Structure 1
		for (int a = 0; a < struc_1->m_noa; a++) {
			for (int m = 0; m < 3; m++) { // x, y, z
				// Perturb atom position in Structure 1
				CXF_Structure struc_frwd = perturb_position(*struc_1, a, m,  delta);
				CXF_Structure struc_bkwd = perturb_position(*struc_1, a, m, -delta);

				// Compute the perturbed descriptors
				CXF_DescriptorValues desc_frwd = descriptor->compute_struc(struc_frwd);
				CXF_DescriptorValues desc_bkwd = descriptor->compute_struc(struc_bkwd);

				// Energy rows of the kernel matrices between perturbed Structure 1 and Structure 2
				CPKLAVectorD K_frwd = energy_row(kernel, desc_frwd, *desc_2);
				CPKLAVectorD K_bkwd = energy_row(kernel, desc_bkwd, *desc_2);

				int i = 3 * a + m;

				// Loop over every atom in Structure 2
				for (int b = 0; b < struc_2->m_noa; b++) {
					for (int n = 0; n < 3; n++) { // x, y, z
						int j   = 3 * b + n;
						int col = 1 + j;

						// Differentiate the analytical Structure 2 force w.r.t. the
						// Structure 1 perturbation (central finite difference)
						double num_val = -(K_frwd(col) - K_bkwd(col)) / (2.0 * delta);

						// Analytical value from the K_ff matrix
						double anal_val = K_ff(1 + i, col);

						// A few ulps of the kernel values, amplified by 1/delta (large for DP kernels on dense structures)
						double fd_noise  = 4.0 * DBL_EPSILON * std::max(std::abs(K_frwd(col)), std::abs(K_bkwd(col))) / delta;
						double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_val) + fd_noise;

						EXPECT_NEAR(num_val, anal_val, tolerance)
							<< "Force-Force FD mismatch at Struc 1 Atom " << a << " (coord " << m
							<< ") vs Struc 2 Atom " << b << " (coord " << n << ")";
					} // n
				} // b
			} // m
		} // a
	}


	// ------------------------------------------------------------
	// Force-Force Finite Difference (full mixed 2nd-derivative)
	// ------------------------------------------------------------
	/*
	template <typename KernelType>
	void check_force_force_fd(KernelType& kernel) {
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_2, kernel.m_kernel_hyperparameters);

		// For finite difference tests involving a 2nd derivative, we need a looser tolerance
		// to pass in the case of (ICM) Normalized Dot Product and Squared Exponential kernels
		double delta         = 1e-4;
		double abs_tolerance = 1e-5;
		double rel_tolerance = 1e-5;

		// Precompute the perturbed descriptors once (indexed by 3 * atom + coord)
		std::vector<CXF_DescriptorValues> desc_frwd_1, desc_bkwd_1, desc_frwd_2, desc_bkwd_2;
		for (int a = 0; a < struc_1->m_noa; a++) {
			for (int m = 0; m < 3; m++) {
				// Perturb atom position in Structure 1
				CXF_Structure struc_frwd = perturb_position(*struc_1, a, m,  delta);
				CXF_Structure struc_bkwd = perturb_position(*struc_1, a, m, -delta);
				// Compute the perturbed descriptors
				desc_frwd_1.push_back(descriptor->compute_struc(struc_frwd));
				desc_bkwd_1.push_back(descriptor->compute_struc(struc_bkwd));
			}
		}

		for (int b = 0; b < struc_2->m_noa; b++) {
			for (int n = 0; n < 3; n++) {
				// Perturb atom position in Structure 2
				CXF_Structure struc_frwd = perturb_position(*struc_2, b, n,  delta);
				CXF_Structure struc_bkwd = perturb_position(*struc_2, b, n, -delta);
				// Compute the perturbed descriptors
				desc_frwd_2.push_back(descriptor->compute_struc(struc_frwd));
				desc_bkwd_2.push_back(descriptor->compute_struc(struc_bkwd));
			}
		}

		// Loop over every atom in Structure 1
		for (int a = 0; a < struc_1->m_noa; a++) {
			for (int m = 0; m < 3; m++) { // x, y, z
				int i = 3 * a + m;

				// Loop over every atom in Structure 2
				for (int b = 0; b < struc_2->m_noa; b++) {
					for (int n = 0; n < 3; n++) { // x, y, z
						int j = 3 * b + n;

						// Compute kernels
						CPKLAMatrixD K_frwd_frwd = kernel.struc_struc(desc_frwd_1[i], desc_frwd_2[j], kernel.m_kernel_hyperparameters);
						CPKLAMatrixD K_bkwd_bkwd = kernel.struc_struc(desc_bkwd_1[i], desc_bkwd_2[j], kernel.m_kernel_hyperparameters);

						CPKLAMatrixD K_frwd_bkwd = kernel.struc_struc(desc_frwd_1[i], desc_bkwd_2[j], kernel.m_kernel_hyperparameters);
						CPKLAMatrixD K_bkwd_frwd = kernel.struc_struc(desc_bkwd_1[i], desc_frwd_2[j], kernel.m_kernel_hyperparameters);

						// Central finite difference for a second derivative
						double num_val = (K_frwd_frwd(0, 0) + K_bkwd_bkwd(0, 0) - K_frwd_bkwd(0, 0) - K_bkwd_frwd(0, 0)) / (4.0 * delta * delta);

						// Analytical value from the K_ff matrix
						double anal_val = K_ff(1 + i, 1 + j);

						double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_val);

						EXPECT_NEAR(num_val, anal_val, tolerance)
							<< "Force-Force FD mismatch at Struc 1 Atom " << a << " (coord " << m
							<< ") vs Struc 2 Atom " << b << " (coord " << n << ")";
					} // n
				} // b
			} // m
		} // a
	}
	*/


	// ------------------------------------------------------------
	// Force-Stress Finite Difference (single-perturbation)
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_force_stress_fd(KernelType& kernel) {
#ifdef SKIP_FD_TESTS
		GTEST_SKIP() << "Finite differences need full-precision storage";
#endif
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_2, kernel.m_kernel_hyperparameters);

		// Only Structure 1 is perturbed. The Structure 2 stress derivatives are analytical
		// ones from the K_ff (already validated by `check_energy_stress_fd`),
		// so this reduces to a single first-order central difference instead of a full
		// mixed 2nd derivative.
		double delta         = 1e-5;
		double abs_tolerance = 1e-6;
		double rel_tolerance = 1e-6;

		// Loop over every atom in Structure 1
		for (int a = 0; a < struc_1->m_noa; a++) {
			for (int m = 0; m < 3; m++) { // x, y, z
				// Perturb atom position in Structure 1
				CXF_Structure struc_frwd = perturb_position(*struc_1, a, m,  delta);
				CXF_Structure struc_bkwd = perturb_position(*struc_1, a, m, -delta);

				// Compute the perturbed descriptors
				CXF_DescriptorValues desc_frwd = descriptor->compute_struc(struc_frwd);
				CXF_DescriptorValues desc_bkwd = descriptor->compute_struc(struc_bkwd);

				// Energy rows of the kernel matrices between perturbed Structure 1 and Structure 2
				CPKLAVectorD K_frwd = energy_row(kernel, desc_frwd, *desc_2);
				CPKLAVectorD K_bkwd = energy_row(kernel, desc_bkwd, *desc_2);

				int idx = 3 * a + m;

				int strain_idx = 0;
				// Loop over strain components
				for (int i = 0; i < 3; i++) {
					for (int j = i; j < 3; j++) {
						int col = 1 + 3 * struc_2->m_noa + strain_idx;

						// Differentiate the analytical struc_2 stress w.r.t. the
						// Structure 1 perturbation (central finite difference).
						// Note: the stress entries carry a 1/volume factor, so both the
						// numerical and analytical values are scaled by struc_2->m_volume
						double num_val  = -(K_frwd(col) - K_bkwd(col)) / (2.0 * delta) * struc_2->m_volume;

						// Analytical value from the K_ff matrix
						double anal_val = K_ff(1 + idx, col) * struc_2->m_volume;

						double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_val);

						EXPECT_NEAR(num_val, anal_val, tolerance)
							<< "Force-Stress FD mismatch at Struc 1 Atom " << a << " (coord " << m
							<< ") vs Strain Component " << strain_idx;

						strain_idx++;
					} // j
				} // i
			} // m
		} // a
	}


	// ------------------------------------------------------------
	// Force-Stress Finite Difference (full mixed 2nd-derivative)
	// ------------------------------------------------------------
	/*
	template <typename KernelType>
	void check_force_stress_fd(KernelType& kernel) {
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_2, kernel.m_kernel_hyperparameters);

		double delta         = 1e-4;
		double abs_tolerance = 1e-5;
		double rel_tolerance = 1e-5;

		// Precompute the perturbed descriptors once. The struc_1 (position) descriptors
		// are indexed by 3 * atom + coord; the struc_2 (strain) descriptors by strain index
		std::vector<CXF_DescriptorValues> desc_frwd_1, desc_bkwd_1, desc_frwd_2, desc_bkwd_2;
		for (int a = 0; a < struc_1->m_noa; a++) {
			for (int m = 0; m < 3; m++) {
				// Perturb atom position in Structure 1
				CXF_Structure struc_frwd = perturb_position(*struc_1, a, m,  delta);
				CXF_Structure struc_bkwd = perturb_position(*struc_1, a, m, -delta);
				// Compute the perturbed descriptors
				desc_frwd_1.push_back(descriptor->compute_struc(struc_frwd));
				desc_bkwd_1.push_back(descriptor->compute_struc(struc_bkwd));
			}
		}

		for (int i = 0; i < 3; i++) {
			for (int j = i; j < 3; j++) {
				// Perturb cell vector in Structure 2
				CXF_Structure struc_frwd = perturb_strain(*struc_2, i, j,  delta);
				CXF_Structure struc_bkwd = perturb_strain(*struc_2, i, j, -delta);
				// Compute the perturbed descriptors
				desc_frwd_2.push_back(descriptor->compute_struc(struc_frwd));
				desc_bkwd_2.push_back(descriptor->compute_struc(struc_bkwd));
			}
		}

		// Loop over every atom in Structure 1
		for (int a = 0; a < struc_1->m_noa; a++) {
			for (int m = 0; m < 3; m++) { // x, y, z
				int idx = 3 * a + m;

				int strain_idx = 0;
				// Loop over strain components
				for (int i = 0; i < 3; i++) {
					for (int j = i; j < 3; j++) {
						// Compute kernels
						CPKLAMatrixD K_frwd_frwd = kernel.struc_struc(desc_frwd_1[idx], desc_frwd_2[strain_idx], kernel.m_kernel_hyperparameters);
						CPKLAMatrixD K_bkwd_bkwd = kernel.struc_struc(desc_bkwd_1[idx], desc_bkwd_2[strain_idx], kernel.m_kernel_hyperparameters);

						CPKLAMatrixD K_frwd_bkwd = kernel.struc_struc(desc_frwd_1[idx], desc_bkwd_2[strain_idx], kernel.m_kernel_hyperparameters);
						CPKLAMatrixD K_bkwd_frwd = kernel.struc_struc(desc_bkwd_1[idx], desc_frwd_2[strain_idx], kernel.m_kernel_hyperparameters);

						// Central finite difference for a second derivative
						double num_val = (K_frwd_frwd(0, 0) + K_bkwd_bkwd(0, 0) - K_frwd_bkwd(0, 0) - K_bkwd_frwd(0, 0)) / (4.0 * delta * delta);

						// Analytical value from the K_ff matrix
						double anal_val = K_ff(1 + idx, 1 + 3 * struc_2->m_noa + strain_idx) * struc_2->m_volume;

						double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_val);

						EXPECT_NEAR(num_val, anal_val, tolerance)
							<< "Force-Stress FD mismatch at Struc 1 Atom " << a << " (coord " << m
							<< ") vs Strain Component " << strain_idx;

						strain_idx++;
					} // j
				} // i
			} // m
		} // a
	}
	*/


	// ------------------------------------------------------------
	// Stress-Stress Finite Difference
	// ------------------------------------------------------------
	template <typename KernelType>
	void check_stress_stress_fd(KernelType& kernel) {
#ifdef SKIP_FD_TESTS
		GTEST_SKIP() << "Finite differences need full-precision storage";
#endif
		CPKLAMatrixD K_ff = kernel.struc_struc(*desc_1, *desc_2, kernel.m_kernel_hyperparameters);

		double delta         = 1e-4;
		double abs_tolerance = 1e-5;
		double rel_tolerance = 1e-5;

		// Precompute the perturbed descriptors once, indexed by strain index
		std::vector<CXF_DescriptorValues> desc_frwd_1, desc_bkwd_1, desc_frwd_2, desc_bkwd_2;
		for (int i = 0; i < 3; i++) {
			for (int j = i; j < 3; j++) {
				// Perturb cell vector in Structure 1
				CXF_Structure struc_frwd_1 = perturb_strain(*struc_1, i, j,  delta);
				CXF_Structure struc_bkwd_1 = perturb_strain(*struc_1, i, j, -delta);
				// Compute the perturbed descriptors
				desc_frwd_1.push_back(descriptor->compute_struc(struc_frwd_1));
				desc_bkwd_1.push_back(descriptor->compute_struc(struc_bkwd_1));
				// Perturb cell vector in Structure 2
				CXF_Structure struc_frwd_2 = perturb_strain(*struc_2, i, j,  delta);
				CXF_Structure struc_bkwd_2 = perturb_strain(*struc_2, i, j, -delta);
				// Compute the perturbed descriptors
				desc_frwd_2.push_back(descriptor->compute_struc(struc_frwd_2));
				desc_bkwd_2.push_back(descriptor->compute_struc(struc_bkwd_2));
			}
		}

		int strain_idx_1 = 0;
		// Loop over strain components
		for (int i = 0; i < 3; i++) {
			for (int j = i; j < 3; j++) {

				int strain_idx_2 = 0;
				// Loop over strain components
				for (int k = 0; k < 3; k++) {
					for (int l = k; l < 3; l++) {
						// Compute kernels
						CPKLAVectorD K_frwd_frwd = energy_row(kernel, desc_frwd_1[strain_idx_1], desc_frwd_2[strain_idx_2]);
						CPKLAVectorD K_bkwd_bkwd = energy_row(kernel, desc_bkwd_1[strain_idx_1], desc_bkwd_2[strain_idx_2]);

						CPKLAVectorD K_frwd_bkwd = energy_row(kernel, desc_frwd_1[strain_idx_1], desc_bkwd_2[strain_idx_2]);
						CPKLAVectorD K_bkwd_frwd = energy_row(kernel, desc_bkwd_1[strain_idx_1], desc_frwd_2[strain_idx_2]);

						// Central finite difference for a second derivative
						double num_val = (K_frwd_frwd(0) + K_bkwd_bkwd(0) - K_frwd_bkwd(0) - K_bkwd_frwd(0)) / (4.0 * delta * delta);

						// Analytical value from the K_ff matrix
						// Note: Must be scaled by the cell volumes of both structures!
						double anal_val = K_ff(1 + 3 * struc_1->m_noa + strain_idx_1, 1 + 3 * struc_2->m_noa + strain_idx_2) *
										  struc_1->m_volume * struc_2->m_volume;

						double tolerance = abs_tolerance + rel_tolerance * std::abs(anal_val);

						EXPECT_NEAR(num_val, anal_val, tolerance) << "Stress-Stress FD mismatch.";
						strain_idx_2++;
					} // l
				} // k
				strain_idx_1++;
			} // j
		} // i
	}


	// ------------------------------------------------------------
	// Envs-Envs Hyperparameter Gradient Finite Difference
	// ------------------------------------------------------------
	// fd_noise_ulps > 0 adds that many ulps of the kernel values, amplified by 1/delta, to the tolerance.
	template <typename KernelType>
	void check_envs_envs_grad_fd(KernelType& kernel, double fd_noise_ulps = 0.0) {
		std::vector<double> base_hyps = kernel.m_kernel_hyperparameters;

		// Get the analytical gradient vector
		std::vector<CPKLAMatrixD> exact_grads = kernel.envs_envs_grad(envs, envs, base_hyps);

		double delta     = 1e-5;
		double tolerance = 1e-6;

		int n_hyps = base_hyps.size();

		// std::string filename = "test_kuu_hyps_grad.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << std::fixed << std::setprecision(15);
		// out_file << "Analytical, Numerical, Difference\n";

		// Loop through every hyperparameter
		for (int h = 0; h < n_hyps; h++) {

			std::vector<double> hyps_frwd = base_hyps;
			std::vector<double> hyps_bkwd = base_hyps;

			hyps_frwd[h] += delta;
			hyps_bkwd[h] -= delta;

			// Compute the shifted Envs-Envs matrices
			CPKLAMatrixD K_frwd = kernel.envs_envs(envs, envs, hyps_frwd);
			CPKLAMatrixD K_bkwd = kernel.envs_envs(envs, envs, hyps_bkwd);

			// Verify every element in the matrix matches the analytical gradient
			for (int i = 0; i < exact_grads[h + 1].GetRows(); i++) {
				for (int j = 0; j < exact_grads[h + 1].GetCols(); j++) {
					// Central finite difference
					double num_val  = (K_frwd(i, j) - K_bkwd(i, j)) / (2.0 * delta);

					// The exact gradient for hyperparameter 0 is stored at vector index 1
					double anal_val = exact_grads[h + 1](i, j);

					double fd_noise = fd_noise_ulps * DBL_EPSILON * std::max(std::abs(K_frwd(i, j)), std::abs(K_bkwd(i, j))) / delta;

					EXPECT_NEAR(num_val, anal_val, tolerance + fd_noise)
						<< "envs_envs_grad mismatch at hyperparameter " << h
						<< ", matrix element (" << i << ", " << j << ")";
					// out_file << anal_val << ", " << num_val <<  ", " << std::abs(anal_val - num_val) << "\n";
				} // j
			} // i

		}
		// out_file.close();
	}


	// ------------------------------------------------------------
	// Envs-Struc Hyperparameter Gradient Finite Difference
	// ------------------------------------------------------------
	// fd_noise_ulps > 0 adds that many ulps of the kernel values, amplified by 1/delta, to the tolerance.
	template <typename KernelType>
	void check_envs_struc_grad_fd(KernelType& kernel, double fd_noise_ulps = 0.0) {
		std::vector<double> base_hyps = kernel.m_kernel_hyperparameters;

		// Get the analytical gradient vector
		// Note: Pass struc as the 4th argument for NormDotProductTest!?
		std::vector<CPKLAMatrixD> exact_grads = kernel.envs_struc_grad(envs, *desc_2, base_hyps/*, struc_2*/);

		double delta     = 1e-5;
		double tolerance = 1e-6;

		int n_hyps = base_hyps.size();

		// std::string filename = "test_kuf_hyps_grad.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << std::fixed << std::setprecision(15);
		// out_file << "Analytical, Numerical, Difference\n";

		// Loop through every hyperparameter
		for (int h = 0; h < n_hyps; h++) {

			std::vector<double> hyps_frwd = base_hyps;
			std::vector<double> hyps_bkwd = base_hyps;

			hyps_frwd[h] += delta;
			hyps_bkwd[h] -= delta;

			// Compute the shifted Envs-Struc matrices
			CPKLAMatrixD K_frwd = kernel.envs_struc(envs, *desc_2, hyps_frwd);
			CPKLAMatrixD K_bkwd = kernel.envs_struc(envs, *desc_2, hyps_bkwd);

			// Verify every element in the matrix matches the analytical gradient
			for (int i = 0; i < exact_grads[h + 1].GetRows(); i++) {
				for (int j = 0; j < exact_grads[h + 1].GetCols(); j++) {
					// Central finite difference
					double num_val  = (K_frwd(i, j) - K_bkwd(i, j)) / (2.0 * delta);

					double anal_val = exact_grads[h + 1](i, j);

					double fd_noise = fd_noise_ulps * DBL_EPSILON * std::max(std::abs(K_frwd(i, j)), std::abs(K_bkwd(i, j))) / delta;

					EXPECT_NEAR(num_val, anal_val, tolerance + fd_noise)
						<< "envs_struc_grad mismatch at hyperparameter " << h
						<< ", matrix element (" << i << ", " << j << ")";
					// out_file << anal_val << ", " << num_val <<  ", " << std::abs(anal_val - num_val) << "\n";
				} // j
			} // i

		}
		// out_file.close();
	}


	// ------------------------------------------------------------
	// Kuu Hyperparameter Gradient Finite Difference
	// ------------------------------------------------------------
	// fd_noise_ulps > 0 adds that many ulps of the kernel values, amplified by 1/delta, to the tolerance.
	template <typename KernelType>
	void check_kuu_grad_fd(KernelType& kernel, double fd_noise_ulps = 0.0) {
		std::vector<double> base_hyps = kernel.m_kernel_hyperparameters;

		// Compute the base Kuu matrix
		CPKLAMatrixD Kuu_exact = kernel.envs_envs(envs, envs, base_hyps);

		// Get the analytical gradient vector
		std::vector<CPKLAMatrixD> exact_grads = kernel.Kuu_grad(envs, Kuu_exact, base_hyps);

		double delta     = 1e-5;
		double tolerance = 1e-6;

		int n_hyps = base_hyps.size();

		// Loop through every hyperparameter
		for (int h = 0; h < n_hyps; h++) {

			std::vector<double> hyps_frwd = base_hyps;
			std::vector<double> hyps_bkwd = base_hyps;

			hyps_frwd[h] += delta;
			hyps_bkwd[h] -= delta;

			// Compute the shifted Kuu matrices
			CPKLAMatrixD Kuu_frwd = kernel.envs_envs(envs, envs, hyps_frwd);
			CPKLAMatrixD Kuu_bkwd = kernel.envs_envs(envs, envs, hyps_bkwd);

			// Verify every element in the matrix matches the analytical gradient
			for (int i = 0; i < Kuu_exact.GetRows(); i++) {
				for (int j = 0; j < Kuu_exact.GetCols(); j++) {
					// Central finite difference
					double num_val  = (Kuu_frwd(i, j) - Kuu_bkwd(i, j)) / (2.0 * delta);

					// The gradient for hyperparameter 0 is stored at vector index 1!
					double anal_val = exact_grads[h + 1](i, j);

					double fd_noise = fd_noise_ulps * DBL_EPSILON * std::max(std::abs(Kuu_frwd(i, j)), std::abs(Kuu_bkwd(i, j))) / delta;

					EXPECT_NEAR(num_val, anal_val, tolerance + fd_noise)
						<< "Kuu_grad mismatch at hyperparameter " << h
						<< ", matrix element (" << i << ", " << j << ")";
				} // j
			} // i

		}
	}


	// ------------------------------------------------------------
	// Kuf Hyperparameter Gradient Finite Difference
	// ------------------------------------------------------------
	// fd_noise_ulps > 0 adds that many ulps of the kernel values, amplified by 1/delta, to the tolerance.
	template <typename KernelType>
	void check_kuf_grad_fd(KernelType& kernel, double fd_noise_ulps = 0.0) {
		std::vector<double> base_hyps = kernel.m_kernel_hyperparameters;

		// Compute the base Kuf matrix
		CPKLAMatrixD Kuf_exact = kernel.envs_struc(envs, *desc_2, base_hyps);

		// Kuf_grad requires a vector of Structure pointers
		std::vector<const CXF_Structure*> strucs = {struc_2};
		// We only have 1 kernel
		int kernel_index = 0;

		// Get the analytical gradient vector
		std::vector<CPKLAMatrixD> exact_grads = kernel.Kuf_grad(envs, strucs, kernel_index, Kuf_exact, base_hyps);

		double delta     = 1e-5;
		double tolerance = 1e-6;

		int n_hyps = base_hyps.size();

		// Loop through every hyperparameter
		for (int h = 0; h < n_hyps; h++) {

			std::vector<double> hyps_frwd = base_hyps;
			std::vector<double> hyps_bkwd = base_hyps;

			hyps_frwd[h] += delta;
			hyps_bkwd[h] -= delta;

			// Compute the shifted Kuf matrices
			CPKLAMatrixD Kuf_frwd = kernel.envs_struc(envs, *desc_2, hyps_frwd);
			CPKLAMatrixD Kuf_bkwd = kernel.envs_struc(envs, *desc_2, hyps_bkwd);

			// Verify every element in the matrix matches the analytical gradient
			for (int i = 0; i < Kuf_exact.GetRows(); i++) {
				for (int j = 0; j < Kuf_exact.GetCols(); j++) {
					// Central finite difference
					double num_val  = (Kuf_frwd(i, j) - Kuf_bkwd(i, j)) / (2.0 * delta);

					// The gradient for hyperparameter 0 is stored at vector index 1!
					double anal_val = exact_grads[h + 1](i, j);

					double fd_noise = fd_noise_ulps * DBL_EPSILON * std::max(std::abs(Kuf_frwd(i, j)), std::abs(Kuf_bkwd(i, j))) / delta;

					EXPECT_NEAR(num_val, anal_val, tolerance + fd_noise)
						<< "Kuf_grad mismatch at hyperparameter " << h
						<< ", matrix element (" << i << ", " << j << ")";
				} // j
			} // i

		}
	}


};



#endif