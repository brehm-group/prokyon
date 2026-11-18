#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "test_instance.h"
#include "../src/core/pk_linalg.h"



namespace {

// The LA_* macros call m_LA
CPKInstance & m_IN = g_IN;
CPKLinAlg & m_LA = g_IN.m_LA;


// A deterministic n x m matrix with entries in [-1, 1)
CPKLAMatrixD random_matrix(int n, int m, unsigned seed) {
	std::mt19937 rng(seed);
	std::uniform_real_distribution<double> dist(-1.0, 1.0);

	CPKLAMatrixD a = CPKLAMatrixD::Zero(m_IN, n, m);
	for (int i = 0; i < n; i++)
		for (int j = 0; j < m; j++)
			a(i, j) = dist(rng);
	return a;
}


// A symmetric PSD Gram matrix, M = A * A^T
CPKLAMatrixD random_psd(int n, int rank, unsigned seed) {
	return LA_MatMatMul_NT(random_matrix(n, rank, seed), random_matrix(n, rank, seed));
}


// The reference score CUR used before the Cholesky path:
// diag((M + shift*I)^-1)_e = sum_i eigvec(e,i)^2 / (max(eigval_i, 0) + shift)
CPKLAVectorD diag_inverse_via_eigen(const CPKLAMatrixD& m, double shift) {
	CPKLAVectorD eigvals(m_IN);
	CPKLAMatrixD eigvecs(m_IN);
	LA_SelfAdjointEigenSolver(m, eigvecs, eigvals);

	CPKLAVectorD out = CPKLAVectorD::Zero(m_IN, m.GetRows());
	for (int i = 0; i < eigvals.GetDim(); i++) {
		const double w = 1.0 / (std::max(eigvals(i), 0.0) + shift);
		for (int e = 0; e < m.GetRows(); e++)
			out(e) += eigvecs(e, i) * eigvecs(e, i) * w;
	}
	return out;
}


double largest_eigenvalue(const CPKLAMatrixD& m) {
	CPKLAVectorD eigvals(m_IN);
	CPKLAMatrixD eigvecs(m_IN);
	LA_SelfAdjointEigenSolver(m, eigvecs, eigvals);

	double lmax = eigvals(0);
	for (int i = 1; i < eigvals.GetDim(); i++)
		if (eigvals(i) > lmax)
			lmax = eigvals(i);
	return lmax;
}


// A Gram matrix a * a^T whose duplicate rows make exact duplicate environments
CPKLAMatrixD gram(const CPKLAMatrixD& a) {
	return LA_MatMatMul_NT(a, a);
}

} // namespace



// ------------------------------------------------------------
// LA_MatMaxAbsRowSum (Gershgorin Bound)
// ------------------------------------------------------------
// CUR scales its regularizer by this value, so what matters is that it is an
// upper bound on the largest eigenvalue and that it is tight at both extremes.

TEST(LinalgMaxAbsRowSum, Identity) {
	EXPECT_DOUBLE_EQ(LA_MatMaxAbsRowSum(CPKLAMatrixD::Identity(m_IN, 8, 8)), 1.0);
}


TEST(LinalgMaxAbsRowSum, AllOnes) {
	// The all-ones matrix has lambda_max == n, so the bound is exact here too
	const int n = 8;
	EXPECT_DOUBLE_EQ(LA_MatMaxAbsRowSum(CPKLAMatrixD::Constant(m_IN, n, n, 1.0)), (double)n);
}


TEST(LinalgMaxAbsRowSum, UsesAbsoluteValues) {
	// Off-diagonal signs must not cancel: row 0 sums to |2| + |-3| + |1| == 6
	CPKLAMatrixD m = CPKLAMatrixD::Zero(m_IN, 3, 3);
	m(0, 0) =  2.0; m(0, 1) = -3.0; m(0, 2) =  1.0;
	m(1, 0) = -3.0; m(1, 1) =  1.0; m(1, 2) =  0.0;
	m(2, 0) =  1.0; m(2, 1) =  0.0; m(2, 2) =  1.0;

	EXPECT_DOUBLE_EQ(LA_MatMaxAbsRowSum(m), 6.0);
}


TEST(LinalgMaxAbsRowSum, EmptyMatrix) {
	CPKLAMatrixD m(m_IN); // 0 x 0
	EXPECT_DOUBLE_EQ(LA_MatMaxAbsRowSum(m), 0.0);
}


TEST(LinalgMaxAbsRowSum, BoundsLargestEigenvalue) {
	// The `LA_MatMaxAbsRowSum` should return the upper bound on lambda_max
	for (unsigned seed = 1; seed <= 4; seed++) {
		const CPKLAMatrixD m = random_psd(40, 25, seed);
		const double bound = LA_MatMaxAbsRowSum(m);
		const double lmax  = largest_eigenvalue(m);

		EXPECT_GE(bound, lmax) << "Gershgorin bound is below lambda_max, seed " << seed;

		// A PSD matrix always satisfies max_diag <= lambda_max <= bound, so a
		// diagonal-based scale can be orders of magnitude too small.
		double max_diag = 0.0;
		for (int i = 0; i < m.GetRows(); i++)
			if (m(i, i) > max_diag)
				max_diag = m(i, i);
		EXPECT_LE(max_diag, lmax + 1.0e-12) << "seed " << seed;
	}
}



// ------------------------------------------------------------
// LA_DiagRegInverse (Cholesky Diag-Inverse)
// ------------------------------------------------------------
// Given the same shift, the Cholesky path must reproduce the eigendecomposition.

TEST(LinalgDiagInverseSPD, MatchesEigendecomp) {
	const CPKLAMatrixD m = random_psd(30, 30, 7); // well conditioned
	const double shift = 1.0e-6 * LA_MatMaxAbsRowSum(m);

	const CPKLAVectorD chol = LA_DiagRegInverse(m, shift);
	const CPKLAVectorD eig  = diag_inverse_via_eigen(m, shift);

	ASSERT_EQ(chol.GetDim(), eig.GetDim());
	for (int i = 0; i < chol.GetDim(); i++)
		EXPECT_NEAR(chol(i), eig(i), 1.0e-9 * std::fabs(eig(i)))
			<< "Cholesky and eigendecomposition disagree at " << i;
}


TEST(LinalgDiagInverseSPD, MatchesEigendecompRankDeficient) {
	// The case CUR actually hits: duplicate sparse envs make M singular, so the
	// score is dominated by the near-zero spectrum and the shift sets its weight.
	const int n = 24;
	// `A` must be at least as wide as it is tall, so that the only null directions of M = A * A^T
	// are the two the duplicate rows create. A narrower `A` would be rank deficient on its own.
	CPKLAMatrixD A = random_matrix(n, n, 3);
	for (int j = 0; j < A.GetCols(); j++) { // rows 0 and 1, and rows n-2 and n-1, become identical
		A(1, j) = A(0, j);
		A(n - 1, j) = A(n - 2, j);
	}
	const CPKLAMatrixD M = LA_MatMatMul_NT(A, A);

	const double shift = 1.0e-6 * LA_MatMaxAbsRowSum(M);

	const CPKLAVectorD chol = LA_DiagRegInverse(M, shift);
	const CPKLAVectorD eig  = diag_inverse_via_eigen(M, shift);

	ASSERT_EQ(chol.GetDim(), eig.GetDim());
	for (int i = 0; i < chol.GetDim(); i++)
		EXPECT_NEAR(chol(i), eig(i), 1.0e-6 * std::fabs(eig(i)))
			<< "Cholesky and eigendecomposition disagree at " << i;

	// The duplicated envs are the most redundant, so they must score highest
	for (int i = 2; i < n - 2; i++) {
		EXPECT_GT(chol(0), chol(i)) << "Duplicate row 0 did not outscore row " << i;
		EXPECT_GT(chol(1), chol(i)) << "Duplicate row 1 did not outscore row " << i;
	}
}


TEST(LinalgDiagInverseSPD, RetriesWhenCholeskyFails) {
	// A PSD matrix can come out numerically indefinite, in which case the shift
	// may not be enough to restore the Cholesky's positivity test. Rather than
	// abort, the shift is grown by 100x until the factorization succeeds.
	CPKLAMatrixD m = CPKLAMatrixD::Zero(m_IN, 3, 3);
	m(0, 0) =  1.0;
	m(1, 1) =  1.0;
	m(2, 2) = -1.0; // indefinite by far more than the shift

	// Shifts tried: 3e-5, 3e-3, 0.3, 30 -> the fourth succeeds (-1 + 30 == 29)
	const CPKLAVectorD d = LA_DiagRegInverse(m, 3.0e-5);

	ASSERT_EQ(d.GetDim(), 3);
	for (int i = 0; i < 3; i++) {
		EXPECT_TRUE(std::isfinite(d(i))) << "Entry " << i << " is not finite";
		EXPECT_GT(d(i), 0.0) << "Entry " << i << " is not positive";
	}
	EXPECT_NEAR(d(0), 1.0 / 31.0, 1.0e-6);
	EXPECT_NEAR(d(1), 1.0 / 31.0, 1.0e-6);
	EXPECT_NEAR(d(2), 1.0 / 29.0, 1.0e-6);
}



// ------------------------------------------------------------
// LA_DiagRegInvSeqDiscard (Sequential Greedy Selection)
// ------------------------------------------------------------
// Greedy removal by largest diag((M + shift*I)^-1), with the survivors re-scored
// after every removal via rank-one downdates of the inverse. The distinguishing
// behavior against one-shot scoring: a duplicate group loses exactly the copies
// it must, never all of them.

TEST(LinalgSeqDiscard, OneCopyPerPair) {
	// Envs {0,1} and {2,3} are duplicate pairs; 4 and 5 are unique
	CPKLAMatrixD a = random_matrix(6, 12, 11);
	for (int j = 0; j < a.GetCols(); j++) {
		a(1, j) = a(0, j);
		a(3, j) = a(2, j);
	}
	const CPKLAMatrixD m = gram(a);
	const double shift = 1.0e-6 * LA_MatMaxAbsRowSum(m);

	// One group, capped at 4 -> two removals
	const std::vector<int> env_type(6, 0);
	const std::vector<int> caps(1, 4);

	const std::vector<int> discard = LA_DiagRegInvSeqDiscard(m, shift, env_type, caps, 1.0e-2);

	// One copy per pair, the oldest of each: sequential re-scoring collapses the
	// partner's score after the first removal, so the second removal moves to the
	// other pair (one-shot scoring could delete both copies of one pair)
	ASSERT_EQ((int)discard.size(), 2);
	EXPECT_EQ(discard[0], 0);
	EXPECT_EQ(discard[1], 2);
}


TEST(LinalgSeqDiscard, TripletAndPair) {
	// Envs {0,1,2} are a duplicate triplet, {3,4} a pair; 5, 6, 7 are unique
	CPKLAMatrixD a = random_matrix(8, 16, 12);
	for (int j = 0; j < a.GetCols(); j++) {
		a(1, j) = a(0, j);
		a(2, j) = a(0, j);
		a(4, j) = a(3, j);
	}
	const CPKLAMatrixD m = gram(a);
	const double shift = 1.0e-6 * LA_MatMaxAbsRowSum(m);

	// One group, capped at 5 -> three removals
	const std::vector<int> env_type(8, 0);
	const std::vector<int> caps(1, 5);

	const std::vector<int> discard = LA_DiagRegInvSeqDiscard(m, shift, env_type, caps, 1.0e-2);

	// Two copies from the triplet and one from the pair
	// (a one-shot ranking deletes the whole triplet, ids {0,1,2},
	// erasing that environment while the pair stays duplicated)
	ASSERT_EQ((int)discard.size(), 3);
	EXPECT_EQ(discard[0], 0);
	EXPECT_EQ(discard[1], 1);
	EXPECT_EQ(discard[2], 3);
}


TEST(LinalgSeqDiscard, RespectsCaps) {
	// Group 0: envs {0,1,2}, with {0,1} duplicates; group 1: envs {3,4}, duplicates
	CPKLAMatrixD a = random_matrix(5, 10, 13);
	for (int j = 0; j < a.GetCols(); j++) {
		a(1, j) = a(0, j);
		a(4, j) = a(3, j);
	}
	const CPKLAMatrixD m = gram(a);
	const double shift = 1.0e-6 * LA_MatMaxAbsRowSum(m);

	std::vector<int> env_type = {0, 0, 0, 1, 1};

	// Group 0 is over its cap by one; group 1 is AT its cap and must lose nothing,
	// even though it holds the most redundant envs of the whole set
	std::vector<int> caps = {2, 2};
	const std::vector<int> discard = LA_DiagRegInvSeqDiscard(m, shift, env_type, caps, 1.0e-2);
	ASSERT_EQ((int)discard.size(), 1);
	EXPECT_EQ(discard[0], 0);

	// No group over its cap -> nothing to do
	caps = {3, 2};
	EXPECT_TRUE(LA_DiagRegInvSeqDiscard(m, shift, env_type, caps, 1.0e-2).empty());
}



// ------------------------------------------------------------
// LA_MatDiagMatMul_NNT( A, d ) (Symmetric Product)
// ------------------------------------------------------------
// A * diag(d) * A^T goes through a rank update (with BLAS and d >= 0) or the general product.
// Both must agree with the three-argument form, and the result is exactly symmetric.

namespace {

void check_symmetric_product(const CPKLAMatrixD& a, const CPKLAVectorD& d) {
	const CPKLAMatrixD sym = LA_MatDiagMatMul_NNT(a, d);
	const CPKLAMatrixD gen = LA_MatDiagMatMul_NNT(a, d, a);

	ASSERT_EQ(sym.GetRows(), a.GetRows());
	ASSERT_EQ(sym.GetCols(), a.GetRows());

	double scale = 0.0;
	for (int i = 0; i < gen.GetRows(); i++)
		for (int j = 0; j < gen.GetCols(); j++)
			scale = std::max(scale, std::abs(gen(i, j)));

	for (int i = 0; i < sym.GetRows(); i++) {
		for (int j = 0; j < sym.GetCols(); j++) {
			EXPECT_NEAR(sym(i, j), gen(i, j), 1.0e-13 * scale) << "at (" << i << ", " << j << ")";
			EXPECT_EQ(sym(i, j), sym(j, i)) << "not symmetric at (" << i << ", " << j << ")";
		}
	}
}

} // namespace


TEST(LinalgMatDiagMatMulSym, NonNegativeWeights) {
	const CPKLAMatrixD a = random_matrix(7, 23, 17);
	CPKLAVectorD d = CPKLAVectorD::Zero(m_IN, 23);
	for (int i = 0; i < d.GetDim(); i++)
		d(i) = (i % 3 == 0) ? 0.0 : 0.5 + i; // zero weights as for the labels of the other noise types
	check_symmetric_product(a, d);
}


TEST(LinalgMatDiagMatMulSym, NegativeWeight) {
	const CPKLAMatrixD a = random_matrix(7, 23, 19);
	CPKLAVectorD d = CPKLAVectorD::Constant(m_IN, 23, 1.0);
	d(5) = -2.0;
	check_symmetric_product(a, d);
}


// E.g. no stress labels. Large enough for Eigen's multithreaded blocking, which divides by the empty depth.
TEST(LinalgMatDiagMatMulSym, NoColumns) {
	const int n = 600;
	const CPKLAMatrixD a = CPKLAMatrixD::Zero(m_IN, n, 0);
	const CPKLAVectorD d = CPKLAVectorD::Zero(m_IN, 0);
	const CPKLAMatrixD sym = LA_MatDiagMatMul_NNT(a, d);
	ASSERT_EQ(sym.GetRows(), n);
	ASSERT_EQ(sym.GetCols(), n);
	double amax = 0.0;
	for (int i = 0; i < n; i++)
		for (int j = 0; j < n; j++)
			amax = std::max(amax, std::abs(sym(i, j)));
	EXPECT_EQ(amax, 0.0);
}



// ------------------------------------------------------------
// InsertRows (In-Place Row Insert)
// ------------------------------------------------------------
// update_Kuf() inserts the rows of new sparse environments after the old rows of each type.
// The old entries must land bit for bit at their new rows, in every column.

namespace {

void check_insert_rows(const std::vector<int>& n_old, const std::vector<int>& n_new, int cols, unsigned seed) {
	int r_old = 0, r_new = 0;
	for (size_t g = 0; g < n_old.size(); g++) {
		r_old += n_old[g];
		r_new += n_old[g] + n_new[g];
	}

	const CPKLAMatrixD a = random_matrix(r_old, cols, seed);
	CPKLAMatrixD b = a;
	b.InsertRows(n_old, n_new);

	ASSERT_EQ(b.GetRows(), r_new);
	ASSERT_EQ(b.GetCols(), cols);

	int src = 0, dst = 0;
	for (size_t g = 0; g < n_old.size(); g++) {
		for (int r = 0; r < n_old[g]; r++)
			for (int c = 0; c < cols; c++)
				EXPECT_EQ(b(dst + r, c), a(src + r, c)) << "group " << g << ", old row " << r << ", column " << c;
		src += n_old[g];
		dst += n_old[g] + n_new[g];
	}
}

} // namespace


TEST(LinalgInsertRows, KeepsOldEntries) {
	check_insert_rows({5, 3, 7}, {2, 4, 1}, 11, 23);
}


TEST(LinalgInsertRows, EmptyGroups) {
	// A type without old envs, and types without new envs
	check_insert_rows({0, 6, 4, 0}, {3, 0, 2, 5}, 9, 29);
}


TEST(LinalgInsertRows, NoOldRows) {
	// The first environments of a kernel
	check_insert_rows({0, 0}, {4, 3}, 6, 31);
}


TEST(LinalgInsertRows, NoColumns) {
	// Environments added before any training frame
	check_insert_rows({3, 2}, {1, 4}, 0, 37);
}


TEST(LinalgInsertRows, NothingNew) {
	check_insert_rows({4, 5}, {0, 0}, 7, 41);
}


TEST(LinalgInsertRows, LargeMatrix) {
	// Above glibc's mmap threshold, where realloc grows the block by mremap
	check_insert_rows({120, 180}, {7, 13}, 2000, 43);
}


TEST(LinalgInsertRows, ManyWaves) {
	// Few new rows: about 100 one-column waves at the bottom, several hundred wide ones above
	check_insert_rows({100, 150, 50}, {1, 2, 0}, 4000, 47);
}


TEST(LinalgInsertRows, LargeShift) {
	// More new rows than old: every wave is wide from the first column on
	check_insert_rows({2, 3}, {10, 7}, 500, 53);
}
