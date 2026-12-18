#ifndef TEST_DESCRIPTORS_H
#define TEST_DESCRIPTORS_H


#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <random>

#include "test_structure.h"
#include "../../src/xflare/structure.h"
#include "../../src/xflare/descriptors/descriptor.h"



#ifdef PK_NDP_FAST_BRANCH
	// The fast branch sums in an order that changes between runs, so checks of bitwise equal results hold only to
	// round-off there. Relative to the largest entry, the deviations reached 1.2e-14 over 20 runs at 1-8 threads.
	constexpr double fast_branch_tolerance = 1.0e-12;
#endif

// Finite differences of positions are dominated by the rounding of values stored in reduced precision
#if (defined(PK_XFLARE_LOWPREC_DESC_VALS) && (PK_XFLARE_LOWPREC_DESC_VALS < 64)) || (defined(PK_XFLARE_LOWPREC_FORCE_DERVS) && (PK_XFLARE_LOWPREC_FORCE_DERVS < 64))
	#define SKIP_FD_TESTS
#endif



// Convert between CPKLAMatrixD and the storage type of m_descriptors
#ifdef PK_XFLARE_LOWPREC_DESC_VALS
	inline CPKLAMatrixD desc_to_d( const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & m ) {
		return m.ToMatrixD();
	}
	inline CPKLAMatrixCustom<CPKCustomFloat_DescVals> desc_from_d( const CPKLAMatrixD & m ) {
		CPKLAMatrixCustom<CPKCustomFloat_DescVals> out( g_IN, m.GetRows(), m.GetCols() );
		for (int r = 0; r < m.GetRows(); r++)
			for (int c = 0; c < m.GetCols(); c++)
				out( r, c ).store( m( r, c ) );
		return out;
	}
#else
	inline const CPKLAMatrixD & desc_to_d( const CPKLAMatrixD & m ) {
		return m;
	}
	inline const CPKLAMatrixD & desc_from_d( const CPKLAMatrixD & m ) {
		return m;
	}
#endif



class DescriptorTest : public StructureTest {
protected:
	std::string radial_basis;
	std::string cutoff_function;
	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;

	double tolerance;

	void SetUp() override {
		StructureTest::SetUp();

		radial_basis    = "chebyshev";
		cutoff_function = "polynomial";

		radial_hyps = {0.0, cutoff};
		cutoff_hyps = {cutoff};

		tolerance = 1e-10;
	}


	// Helper Functions -------------------------------------------

	// The species actually occurring in the test structure, ascending.
	std::vector<int> present_species() const {
		std::vector<int> present(species);
		std::sort(present.begin(), present.end());
		present.erase(std::unique(present.begin(), present.end()), present.end());
		return present;
	}


	// A "per neighbor type" cutoff matrix: each species present has its own visibility range,
	// whatever the central atom is.
	// The matrix is deliberately non-symmetric -- species A sees B at a range at which B does
	// not see A.
	// The largest entry stays equal to the fixture cutoff, since a descriptor may not reach
	// past the neighbor list the Structure is built with.
	CPKLAMatrixD asymmetric_cutoffs() const {
		const std::vector<int> present = present_species();
		const int n_present = (int)present.size();

		CPKLAMatrixD cutoffs = CPKLAMatrixD::Constant(m_IN, nos, nos, cutoff);

		for (int k = 0; k < n_present; k++) {
			const double range = cutoff * (1.0 - 0.3 * k / (double)std::max(1, n_present - 1));
			for (int i = 0; i < nos; i++)
				cutoffs(i, present[k]) = range;
		}

		return cutoffs;
	}


	// ------------------------------------------------------------
	// Descriptor Dimensionality
	// ------------------------------------------------------------
	template <typename DescriptorType>
	void check_dimensionality(DescriptorType& desc, int expected_n_d) {
		std::vector<CXF_Descriptor*> calcs = {&desc};
		CXF_Structure struc(m_IN, cell, species, positions, cutoff, calcs);
		CXF_DescriptorValues desc_vals = desc.compute_struc(struc);

		EXPECT_EQ(desc_vals.m_n_descriptors, expected_n_d) << "Total descriptor size mismatch.";

		for (int s = 0; s < desc_vals.m_n_types; s++) {
			if (desc_vals.m_n_clusters_by_type[s] > 0) {
				EXPECT_EQ(desc_vals.m_descriptors[s].GetCols(), expected_n_d)
					<< "Matrix column dimension mismatch for species " << s;
			}
		}
	}


	// ------------------------------------------------------------
	// Isolated Atoms
	// ------------------------------------------------------------
	template <typename DescriptorType>
	void check_isolated_atom(DescriptorType& desc) {
		std::vector<CXF_Descriptor*> calcs = {&desc};

		// Pull the atoms apart so that none of them sees another
		const double scale = 6.0;

		std::vector<CPKVector3> spread_positions;
		for (const auto& pos : positions)
			spread_positions.push_back(CPKVector3(pos[0] * scale, pos[1] * scale, pos[2] * scale));

		CPKMatrix3 spread_cell;
		for (int i = 0; i < 3; i++)
			for (int j = 0; j < 3; j++)
				spread_cell(i, j) = cell(i, j) * scale;

		CXF_Structure struc(m_IN, spread_cell, species, spread_positions, cutoff, calcs);
		CXF_DescriptorValues desc_vals = desc.compute_struc(struc);

		// Global check: no neighbors anywhere
		EXPECT_EQ(desc_vals.m_n_neighbor_total, 0) << "Neighbors found despite isolating atoms!";

		// Test ALL atoms across ALL species
		for (int s = 0; s < desc_vals.m_n_types; s++) {
			for (int a = 0; a < desc_vals.m_n_clusters_by_type[s]; a++) {

				// The norm must be exactly zero
				EXPECT_DOUBLE_EQ(desc_vals.m_descriptor_norms[s](a), 0.0)
					<< "Norm is non-zero for isolated atom of species " << s;

				// Every single feature must be exactly zero
				for (int n = 0; n < desc_vals.m_n_descriptors; n++) {
					EXPECT_DOUBLE_EQ((double)desc_vals.m_descriptors[s](a, n), 0.0)
						<< "Feature " << n << " is non-zero for isolated atom of species " << s;
				} //n
			} // cluster
		} // species
	}


	// ------------------------------------------------------------
	// Translational Invariance
	// ------------------------------------------------------------
	template <typename DescriptorType>
	void check_translational_invariance(DescriptorType& desc) {
		std::vector<CXF_Descriptor*> calcs = {&desc};

		// Original structure
		CXF_Structure struc_original(m_IN, cell, species, positions, cutoff, calcs);
		CXF_DescriptorValues desc_original = desc.compute_struc(struc_original);

		// Shift all atoms by an arbitrary 3D vector
		std::vector<CPKVector3> shifted_positions;
		CPKVector3 shift(10.5, -5.2, 3.14);
		for (const auto& pos : positions) {
			shifted_positions.push_back(CPKVector3(pos[0] + shift[0], pos[1] + shift[1], pos[2] + shift[2]));
		}

		// Shifted structure
		CXF_Structure struc_shifted(m_IN, cell, species, shifted_positions, cutoff, calcs);
		CXF_DescriptorValues desc_shifted = desc.compute_struc(struc_shifted);

		// std::string filename = "test_desc_trans_inv.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << "Original, Shifted, Difference\n";
		// out_file << std::fixed << std::setprecision(15);

		// Compare original and shifted descriptor values
		// out_file << desc_original.m_n_types << "\n";
		for (int s = 0; s < desc_original.m_n_types; s++) {
			// out_file << desc_original.m_n_clusters_by_type[s] << "\n";
			for (int a = 0; a < desc_original.m_n_clusters_by_type[s]; a++) {
				// out_file << desc_original.m_n_descriptors << "\n";
				for (int n = 0; n < desc_original.m_n_descriptors; n++) {
					EXPECT_NEAR((double)desc_original.m_descriptors[s](a, n), (double)desc_shifted.m_descriptors[s](a, n), tolerance)
						<< "Mismatch for species " << s << ", atom " << a << " at feature " << n;

					// out_file << desc_original.m_descriptors[s](a, n) << ", " << desc_shifted.m_descriptors[s](a, n)
					// 	<<  ", " << std::abs(desc_original.m_descriptors[s](a, n) - desc_shifted.m_descriptors[s](a, n)) << "\n";
				} // n
			} // cluster
		} // species

		// out_file.close();
	}


	// ------------------------------------------------------------
	// Rotational Invariance
	// ------------------------------------------------------------
	template <typename DescriptorType>
	void check_rotational_invariance(DescriptorType& desc) {
		std::vector<CXF_Descriptor*> calcs = {&desc};

		// Original structure
		CXF_Structure struc_original(m_IN, cell, species, positions, cutoff, calcs);
		CXF_DescriptorValues desc_original = desc.compute_struc(struc_original);

		// Compound rotation angles
		double theta_z = 45.0 * Pi / 180.0;
		double theta_x = 30.0 * Pi / 180.0;

		// Rotate the atoms
		std::vector<CPKVector3> rotated_positions;
		for (const auto& pos : positions) {
			double x = pos[0]; double y = pos[1]; double z = pos[2];

			// Z-axis rotate
			double x1 = x * std::cos(theta_z) - y * std::sin(theta_z);
			double y1 = x * std::sin(theta_z) + y * std::cos(theta_z);
			double z1 = z;

			// X-axis rotate
			double x2 = x1;
			double y2 = y1 * std::cos(theta_x) - z1 * std::sin(theta_x);
			double z2 = y1 * std::sin(theta_x) + z1 * std::cos(theta_x);

			rotated_positions.push_back(CPKVector3(x2, y2, z2));
		}

		// Rotate the cell vectors
		CPKMatrix3 rotated_cell;
		for (int i = 0; i < 3; i++) {
			double x = cell(0, i); double y = cell(1, i); double z = cell(2, i);

			double x1 = x * std::cos(theta_z) - y * std::sin(theta_z);
			double y1 = x * std::sin(theta_z) + y * std::cos(theta_z);
			double z1 = z;

			double x2 = x1;
			double y2 = y1 * std::cos(theta_x) - z1 * std::sin(theta_x);
			double z2 = y1 * std::sin(theta_x) + z1 * std::cos(theta_x);

			rotated_cell(0, i) = x2;
			rotated_cell(1, i) = y2;
			rotated_cell(2, i) = z2;
		}

		// Rotated structure
		CXF_Structure struc_rotated(m_IN, rotated_cell, species, rotated_positions, cutoff, calcs);
		CXF_DescriptorValues desc_rotated = desc.compute_struc(struc_rotated);

		// std::string filename = "test_desc_rot_inv.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << "Original, Rotated, Difference\n";
		// out_file << std::fixed << std::setprecision(15);

		// Compare original and rotated descriptor values
		for (int s = 0; s < desc_original.m_n_types; s++) {
			for (int a = 0; a < desc_original.m_n_clusters_by_type[s]; a++) {
				for (int n = 0; n < desc_original.m_n_descriptors; n++) {
					EXPECT_NEAR((double)desc_original.m_descriptors[s](a, n), (double)desc_rotated.m_descriptors[s](a, n), tolerance)
						<< "Mismatch for species " << s << ", atom " << a << " at feature " << n;

					// out_file << desc_original.m_descriptors[s](a, n) << ", " << desc_rotated.m_descriptors[s](a, n)
					// 	<<  ", " << std::abs(desc_original.m_descriptors[s](a, n) - desc_rotated.m_descriptors[s](a, n)) << "\n";
				} // n
			} // cluster
		} // species

		// out_file.close();
	}


	// ------------------------------------------------------------
	// Permutation Invariance
	// ------------------------------------------------------------
	template <typename DescriptorType>
	void check_permutational_invariance(DescriptorType& desc) {
		std::vector<CXF_Descriptor*> calcs = {&desc};

		// Original structure
		CXF_Structure struc_original(m_IN, cell, species, positions, cutoff, calcs);
		CXF_DescriptorValues desc_original = desc.compute_struc(struc_original);

		// Swap Atom 1 and Atom 2 (both are Species 1)
		std::vector<CPKVector3> swapped_positions = positions;
		std::swap(swapped_positions[1], swapped_positions[2]);

		// Permuted structure
		CXF_Structure struc_swapped(m_IN, cell, species, swapped_positions, cutoff, calcs);
		CXF_DescriptorValues desc_swapped = desc.compute_struc(struc_swapped);

		// Test all atoms of Species 0
		int s = species[0];
		for (int a = 0; a < desc_original.m_n_clusters_by_type[s]; a++) {
			for (int n = 0; n < desc_original.m_n_descriptors; n++) {
				EXPECT_NEAR((double)desc_original.m_descriptors[s](a, n), (double)desc_swapped.m_descriptors[s](a, n), tolerance)
					<< "Mismatch for atom " << a << " at feature " << n;
			} // n
		} // cluster
	}


	// ------------------------------------------------------------
	// Descriptor Gradient
	// ------------------------------------------------------------
	template <typename DescriptorType>
	void check_gradient(DescriptorType& desc) {
#ifdef SKIP_FD_TESTS
		GTEST_SKIP() << "Finite differences need full-precision storage";
#endif
		std::vector<CXF_Descriptor*> calcs = {&desc};

		CXF_Structure struc_original(m_IN, cell, species, positions, cutoff, calcs);
		CXF_DescriptorValues desc_original = desc.compute_struc(struc_original);

		int n_d = desc_original.m_n_descriptors;

		double delta     = 1e-6;
		double tolerance = 1e-8;

		// std::string filename = "test_desc_grad.csv";
		// std::ofstream out_file(filename, std::ios::app);
		// out_file << "Analytical, Numerical, Difference\n";
		// out_file << std::fixed << std::setprecision(15);

#ifdef PK_XFLARE_LOWMEM
		// Analytical derivatives of every species, transposed to (n_d) x (n_neighbors * 3) for contiguous reads
		// over the features. check_force_dervs() ties them to compute_force_dot().
		std::vector<CPKLAMatrixD> force_dervs;
#endif
		// The unique neighbors of every cluster, by species
		std::vector<std::vector<std::vector<int>>> unique_by_cluster(desc_original.m_n_types);

		for (int s = 0; s < desc_original.m_n_types; s++) {

#ifdef PK_XFLARE_LOWMEM
			if (desc_original.m_n_clusters_by_type[s] == 0)
				force_dervs.push_back(CPKLAMatrixD(m_IN));
			else
				force_dervs.push_back(desc.compute_force_dervs(desc_original, s).Transpose());
#endif

			for (int a = 0; a < desc_original.m_n_clusters_by_type[s]; a++) {

				int n_neighbors = desc_original.m_neighbor_counts[s][a];
				int cum_neighbors = desc_original.m_cumulative_neighbor_counts[s][a];
				int central_atom_idx = desc_original.m_atom_indices[s][a];

				std::vector<int> unique_neighbors;

				// Include central atom as a neighbor (in case cutoff > cell)
				unique_neighbors.push_back(central_atom_idx);

				// Identify all unique neighbors
				// This is IMPORTANT if central atom sees both a neighbor and its image (cutoff > half-cell)
				for (int neighbor_idx = 0; neighbor_idx < n_neighbors; neighbor_idx++) {

					int force_idx = cum_neighbors + neighbor_idx;
					int global_idx = desc_original.m_neighbor_indices[s][force_idx];

					int real_global_idx = global_idx % static_cast<int>(positions.size());

					// Add to list if not already present
					if (
						std::find(
							unique_neighbors.begin(), unique_neighbors.end(), real_global_idx
							) == unique_neighbors.end()
						)
						unique_neighbors.push_back(real_global_idx);
				} // neighbor

				unique_by_cluster[s].push_back(unique_neighbors);
			} // cluster
		} // species

		// One displacement per atom and component serves every cluster that sees the atom
		for (int real_global_idx = 0; real_global_idx < (int)positions.size(); real_global_idx++) {

			for (int comp = 0; comp < 3; comp++) {

				// Shift neighbor forward; the Structure computes its descriptors
				std::vector<CPKVector3> pos_frwd = positions;
				pos_frwd[real_global_idx][comp] += delta;
				CXF_Structure struc_frwd(m_IN, cell, species, pos_frwd, cutoff, calcs);
				const CXF_DescriptorValues & desc_frwd = struc_frwd.m_descriptors[0];

				// Shift neighbor backward
				std::vector<CPKVector3> pos_bkwd = positions;
				pos_bkwd[real_global_idx][comp] -= delta;
				CXF_Structure struc_bkwd(m_IN, cell, species, pos_bkwd, cutoff, calcs);
				const CXF_DescriptorValues & desc_bkwd = struc_bkwd.m_descriptors[0];

				for (int s = 0; s < desc_original.m_n_types; s++) {

					for (int a = 0; a < desc_original.m_n_clusters_by_type[s]; a++) {

						const std::vector<int> & unique_neighbors = unique_by_cluster[s][a];

						if (std::find(unique_neighbors.begin(), unique_neighbors.end(), real_global_idx) == unique_neighbors.end())
							continue;

						int n_neighbors = desc_original.m_neighbor_counts[s][a];
						int cum_neighbors = desc_original.m_cumulative_neighbor_counts[s][a];
						int central_atom_idx = desc_original.m_atom_indices[s][a];

						for (int n = 0; n < n_d; n++) {

							// Compute numerical derivative using Central Finite Difference
							double num_derv = ((double)desc_frwd.m_descriptors[s](a, n) - (double)desc_bkwd.m_descriptors[s](a, n)) / (2.0 * delta);

							// Aggregate analytical derivatives for all images of a neighbor
							double anal_derv = 0.0;

							for (int neighbor_idx = 0; neighbor_idx < n_neighbors; neighbor_idx++) {

								int force_idx = cum_neighbors + neighbor_idx;
								int global_idx = desc_original.m_neighbor_indices[s][force_idx];

								int neighbor_real_idx = global_idx % static_cast<int>(positions.size());

								double G_j = 0.0;
#ifdef PK_XFLARE_LOWMEM
								G_j = force_dervs[s](n, force_idx * 3 + comp);
#else
								G_j = desc_original.m_descriptor_force_dervs[s](force_idx * 3 + comp, n);
#endif

								// The atom being shifted is a neighbor
								if (neighbor_real_idx == real_global_idx)
									anal_derv += G_j;

								// The atom being shifted is the central atom!
								if (real_global_idx == central_atom_idx)
									anal_derv -= G_j;
							} // neighbor

							EXPECT_NEAR(num_derv, anal_derv, tolerance)
								<< "Gradient mismatch for species " << s << ", atom " << a
								<< " at neighbor " << real_global_idx << ", component " << comp << ", feature " << n;

							// out_file << anal_derv << ", " << num_derv <<  ", " << std::abs(anal_derv - num_derv) << "\n";
						} // n
					} // cluster
				} // species
			} // comp
		} // shifted atom

		// out_file.close();
	}


#ifdef PK_XFLARE_LOWMEM
	// ------------------------------------------------------------
	// Force Derivatives
	// ------------------------------------------------------------
	// compute_force_dot() of any env must equal env * compute_force_dervs()^T, and check_gradient() compares
	// compute_force_dervs() to finite differences. Random integer envs are exact at any precision; more of them
	// than one force_dot chunk, and not a multiple of 8, so that the chunk loop and its remainder run.
	template <typename DescriptorType>
	void check_force_dervs(DescriptorType& desc) {
		std::vector<CXF_Descriptor*> calcs = {&desc};

		CXF_Structure struc(m_IN, cell, species, positions, cutoff, calcs);
		CXF_DescriptorValues desc_vals = desc.compute_struc(struc);

		int n_d = desc_vals.m_n_descriptors;

		const int n_envs = 203;
		std::mt19937 rng(42);
		std::uniform_int_distribution<int> dist(-4, 4);

		CPKLAMatrixD envs = CPKLAMatrixD::Zero(m_IN, n_envs, n_d);
		std::vector<double> envs_norm(n_envs, 0.0);
		for (int r = 0; r < n_envs; r++) {
			for (int n = 0; n < n_d; n++) {
				envs(r, n) = dist(rng);
				envs_norm[r] += envs(r, n) * envs(r, n);
			}
			envs_norm[r] = std::sqrt(envs_norm[r]);
		}

		for (int s = 0; s < desc_vals.m_n_types; s++) {

			if (desc_vals.m_n_clusters_by_type[s] == 0)
				continue;

			CPKLAMatrixD force_dervs = desc.compute_force_dervs(desc_vals, s);
			CPKLAMatrixD force_dot = desc.compute_force_dot(desc_from_d(envs), desc_vals, s);
			CPKLAMatrixD reference = LA_MatMatMul_NT(envs, force_dervs);

			ASSERT_EQ(force_dervs.GetCols(), n_d);
			ASSERT_EQ(force_dot.GetRows(), n_envs);
			ASSERT_EQ(force_dot.GetCols(), force_dervs.GetRows());

			for (int i = 0; i < force_dervs.GetRows(); i++) {

				double dervs_norm = 0.0;
				for (int n = 0; n < n_d; n++)
					dervs_norm += force_dervs(i, n) * force_dervs(i, n);
				dervs_norm = std::sqrt(dervs_norm);

				// The round-off of a dot product is bounded by the norms of its two vectors
				for (int r = 0; r < n_envs; r++)
					EXPECT_NEAR(force_dot(r, i), reference(r, i), 1e-12 * envs_norm[r] * dervs_norm)
						<< "Force derivative mismatch for species " << s << ", row " << i << ", env " << r;
			}
		} // species
	}
#endif


	// ------------------------------------------------------------
	// Normalization
	// ------------------------------------------------------------
	// Checks a normalizing descriptor against its unnormalized counterpart.
	template <typename NormalizedType, typename UnnormalizedType>
	void check_normalization(NormalizedType& norm_desc, UnnormalizedType& raw_desc) {

		std::vector<CXF_Descriptor*> norm_calcs = {&norm_desc};
		std::vector<CXF_Descriptor*> raw_calcs  = {&raw_desc};

		CXF_Structure struc_norm(m_IN, cell, species, positions, cutoff, norm_calcs);
		CXF_Structure struc_raw(m_IN, cell, species, positions, cutoff, raw_calcs);

		CXF_DescriptorValues desc_norm = norm_desc.compute_struc(struc_norm);
		CXF_DescriptorValues desc_raw  = raw_desc.compute_struc(struc_raw);

		ASSERT_EQ(desc_norm.m_n_types, desc_raw.m_n_types)
			<< "The two descriptors disagree on the number of species.";
		ASSERT_EQ(desc_norm.m_n_descriptors, desc_raw.m_n_descriptors)
			<< "The two descriptors disagree on the feature count.";

		// A normalized descriptor has to retain the norm it divided by, otherwise the
		// on-demand force derivatives have no way to reconstruct it.
		ASSERT_EQ(static_cast<int>(desc_norm.m_unnormalized_norms.size()), desc_norm.m_n_types)
			<< "unnormalized_norms was not populated by compute_struc().";

		const int n_d = desc_norm.m_n_descriptors;
		const double empty_thresh = 1.0e-8;
#if (defined(PK_XFLARE_LOWPREC_DESC_VALS) && (PK_XFLARE_LOWPREC_DESC_VALS == 32)) || (defined(PK_XFLARE_LOWPREC_FORCE_DERVS) && (PK_XFLARE_LOWPREC_FORCE_DERVS == 32))
		const double tolerance = 1e-6; // Single-precision storage: errors up to ~4e-8
#else
		const double tolerance = 1e-10;
#endif

		for (int s = 0; s < desc_norm.m_n_types; s++) {

			ASSERT_EQ(desc_norm.m_n_clusters_by_type[s], desc_raw.m_n_clusters_by_type[s])
				<< "Cluster count mismatch for species " << s;

			if (desc_norm.m_n_clusters_by_type[s] == 0)
				continue;

			for (int a = 0; a < desc_norm.m_n_clusters_by_type[s]; a++) {

				// Both descriptors must enumerate atoms in the same order for the rows to line up.
				ASSERT_EQ(desc_norm.m_atom_indices[s][a], desc_raw.m_atom_indices[s][a])
					<< "Atom ordering differs for species " << s << ", cluster " << a;

				// Norm of the unnormalized descriptor, recomputed here from its own features
				// rather than trusted from descriptor_norms.
				double raw_norm_sq = 0.0;
				for (int n = 0; n < n_d; n++)
					raw_norm_sq += (double)desc_raw.m_descriptors[s](a, n) * (double)desc_raw.m_descriptors[s](a, n);
				const double raw_norm = std::sqrt(raw_norm_sq);

				// An atom with no neighbors has no direction to normalize. Both descriptors
				// must then report an all-zero row, and the norm must be zero rather than one
				// so the kernels skip it.
				if (raw_norm < empty_thresh) {
					EXPECT_DOUBLE_EQ(desc_norm.m_descriptor_norms[s](a), 0.0)
						<< "Empty environment reports a non-zero norm, species " << s << ", cluster " << a;
					EXPECT_DOUBLE_EQ(desc_norm.m_unnormalized_norms[s](a), 0.0)
						<< "Empty environment reports a non-zero unnormalized norm, species " << s << ", cluster " << a;
					for (int n = 0; n < n_d; n++)
						EXPECT_DOUBLE_EQ((double)desc_norm.m_descriptors[s](a, n), 0.0)
							<< "Empty environment has feature " << n << " non-zero, species " << s;
					continue;
				}

				// 1. The retained norm is the norm of the unnormalized descriptor.
				EXPECT_NEAR(desc_norm.m_unnormalized_norms[s](a), raw_norm, tolerance * raw_norm)
					<< "unnormalized_norms does not match ||B||, species " << s << ", cluster " << a;

				// 2. The stored features are a unit vector.
				double norm_sq = 0.0;
				for (int n = 0; n < n_d; n++)
					norm_sq += (double)desc_norm.m_descriptors[s](a, n) * (double)desc_norm.m_descriptors[s](a, n);
				EXPECT_NEAR(std::sqrt(norm_sq), 1.0, tolerance)
					<< "Stored descriptor is not unit length, species " << s << ", cluster " << a;

				// 3. descriptor_norms is what the kernels divide by, so it has to agree with
				// the descriptors actually stored.
				EXPECT_NEAR(desc_norm.m_descriptor_norms[s](a), 1.0, tolerance)
					<< "descriptor_norms disagrees with the stored descriptor, species " << s << ", cluster " << a;

				// 4. Direction is preserved: scaling back by the retained norm reproduces the
				// unnormalized descriptor feature by feature. Catches a normalization that
				// used the wrong atom's norm, or that perturbed the direction.
				for (int n = 0; n < n_d; n++) {
					const double restored = (double)desc_norm.m_descriptors[s](a, n) * desc_norm.m_unnormalized_norms[s](a);
					EXPECT_NEAR(restored, (double)desc_raw.m_descriptors[s](a, n), tolerance * raw_norm)
						<< "Rescaled feature " << n << " does not reproduce the unnormalized "
						<< "descriptor, species " << s << ", cluster " << a;
				}
			} // cluster

			// 5. ||B_hat|| is 1 for every configuration, so differentiating gives 2 * B_hat . grad B_hat == 0.
			// That is an exact identity, so it pins the quotient rule and it is what lets the force dot products
			// below be left at zero.
#ifdef PK_XFLARE_LOWMEM
			// Layout: (n_neighbors * 3) x (n_d)
			CPKLAMatrixD grad = norm_desc.compute_force_dervs(desc_norm, s);
#endif
			for (int a = 0; a < desc_norm.m_n_clusters_by_type[s]; a++) {

				if (desc_norm.m_descriptor_norms[s](a) < empty_thresh)
					continue;

				const int n_neighbors   = desc_norm.m_neighbor_counts[s][a];
				const int cum_neighbors = desc_norm.m_cumulative_neighbor_counts[s][a];

				for (int neighbor_idx = 0; neighbor_idx < n_neighbors; neighbor_idx++) {
					for (int comp = 0; comp < 3; comp++) {

						const int force_row = (cum_neighbors + neighbor_idx) * 3 + comp;

						double dot = 0.0, grad_norm_sq = 0.0;
						for (int n = 0; n < n_d; n++) {
#ifdef PK_XFLARE_LOWMEM
							const double g = grad(force_row, n);
#else
							const double g = desc_norm.m_descriptor_force_dervs[s](force_row, n);
#endif
							dot += g * (double)desc_norm.m_descriptors[s](a, n);
							grad_norm_sq += g * g;
						}

						// Scale the bound by ||grad B_hat||: the gradient magnitude grows as
						// 1/||B||, so a fixed absolute bound would be meaningless.
						const double bound = tolerance * std::max(1.0, std::sqrt(grad_norm_sq));

						EXPECT_NEAR(dot, 0.0, bound)
							<< "grad B_hat is not orthogonal to B_hat, species " << s
							<< ", cluster " << a << ", force row " << force_row;
					} // comp
				} // neighbor
			} // cluster

			// 6. The same identity means the stored force dot products, B_hat . grad B_hat,
			// must vanish. Both descriptor paths rely on this.
			for (int k = 0; k < desc_norm.m_descriptor_force_dots[s].GetDim(); k++)
				EXPECT_NEAR(desc_norm.m_descriptor_force_dots[s](k), 0.0, tolerance)
					<< "Non-zero force dot product for a normalized descriptor, species " << s << ", entry " << k;

		} // species
	}

};



#endif