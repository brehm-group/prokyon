#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#ifdef _OPENMP
	#include <omp.h>
#endif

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
// LA_SeqDiscardGroups (Sequential Greedy Removal of Groups)
// ------------------------------------------------------------
// Greedy removal of whole groups (the reference frames) by the lowest sum of ( weight * rho )^(1/root),
// rho the normalized uncertainty of an index once its whole group is gone, rescored after every removal.

namespace {

// The score of group g from scratch: per block, rho_e = ( A_ee - A_eR A_RR^-1 A_Re ) / M_ee with
// A = M + shift*I and R the alive indices outside g
double group_score_brute(const std::vector<CPKLAMatrixD>& blocks, const std::vector<double>& shifts,
		const std::vector<std::vector<int> >& group, const std::vector<std::vector<double> >& weight,
		const std::vector<std::vector<char> >& alive, int g, int root) {

	double s = 0.0;
	for (int b = 0; b < (int)blocks.size(); b++) {
		std::vector<int> S, R;
		for (int i = 0; i < blocks[b].GetRows(); i++) {
			if (!alive[b][i])
				continue;
			if (group[b][i] == g)
				S.push_back(i);
			else
				R.push_back(i);
		}
		if (S.empty())
			continue;

		CPKLAMatrixD A = blocks[b];
		for (int i = 0; i < A.GetRows(); i++)
			A(i, i) += shifts[b];

		CPKLAMatrixD A_RR_inv(m_IN);
		if (!R.empty())
			A_RR_inv = LA_MatKeepRowsCols(A, R, R).Inverse();

		for (int e : S) {
			double v = A(e, e);
			for (int p = 0; p < (int)R.size(); p++)
				for (int q = 0; q < (int)R.size(); q++)
					v -= A(e, R[p]) * A_RR_inv(p, q) * A(R[q], e);
			const double x = weight[b][e] * v / blocks[b](e, e);
			if (x > 0.0)
				s += std::pow(x, 1.0 / root);
		}
	}
	return s;
}


// The greedy removal with every score from scratch, by the rules of LA_SeqDiscardGroups
std::vector<int> seq_discard_groups_brute(const std::vector<CPKLAMatrixD>& blocks, const std::vector<double>& shifts,
		const std::vector<std::vector<int> >& group, const std::vector<std::vector<double> >& weight,
		const std::vector<char>& removable, int n_remove, int root, double tie_rel_tol) {

	const int n_groups = (int)removable.size();
	std::vector<std::vector<char> > alive(blocks.size());
	for (int b = 0; b < (int)blocks.size(); b++)
		alive[b].assign(blocks[b].GetRows(), 1);

	std::vector<char> gone(n_groups, 0);
	std::vector<int> removed;

	while ((int)removed.size() < n_remove) {
		std::vector<double> score(n_groups, -1.0);
		double smin = -1.0;
		for (int g = 0; g < n_groups; g++) {
			if (!removable[g] || gone[g])
				continue;
			bool last = false;
			for (int b = 0; b < (int)blocks.size(); b++) {
				int n_g = 0, n_alive = 0;
				for (int i = 0; i < blocks[b].GetRows(); i++) {
					if (!alive[b][i])
						continue;
					n_alive++;
					if (group[b][i] == g)
						n_g++;
				}
				if ((n_g > 0) && (n_g == n_alive))
					last = true;
			}
			if (last)
				continue;
			score[g] = group_score_brute(blocks, shifts, group, weight, alive, g, root);
			if ((smin < 0.0) || (score[g] < smin))
				smin = score[g];
		}
		if (smin < 0.0)
			break;

		int g_rm = -1;
		for (int g = 0; g < n_groups; g++) {
			if ((score[g] >= 0.0) && (score[g] <= smin * (1.0 + tie_rel_tol))) {
				g_rm = g;
				break;
			}
		}
		for (int b = 0; b < (int)blocks.size(); b++)
			for (int i = 0; i < blocks[b].GetRows(); i++)
				if (group[b][i] == g_rm)
					alive[b][i] = 0;
		gone[g_rm] = 1;
		removed.push_back(g_rm);
	}

	std::sort(removed.begin(), removed.end());
	return removed;
}


std::vector<double> shifts_of(const std::vector<CPKLAMatrixD>& blocks) {
	std::vector<double> shifts;
	for (int b = 0; b < (int)blocks.size(); b++)
		shifts.push_back(1.0e-6 * LA_MatMaxAbsRowSum(blocks[b]));
	return shifts;
}


// LA_SeqDiscardGroups on separate blocks, each read at offset 0
std::vector<int> seq_discard_groups(const std::vector<CPKLAMatrixD>& blocks, const std::vector<double>& shifts,
		const std::vector<std::vector<int> >& group, const std::vector<std::vector<double> >& weight,
		const std::vector<char>& removable, int n_remove, int root, double tie_rel_tol) {

	std::vector<const CPKLAMatrixD*> mats;
	for (const CPKLAMatrixD& m : blocks)
		mats.push_back(&m);
	return LA_SeqDiscardGroups(mats, std::vector<int>(blocks.size(), 0), shifts, group, weight, removable, n_remove, root, tie_rel_tol);
}

} // namespace


TEST(LinalgSeqDiscardGroups, MatchesBruteForce) {
	// Two blocks (types), groups 0..5 (frames) over both, group 5 is the newest; group 1 is only in block 0
	const std::vector<CPKLAMatrixD> blocks = { random_psd(14, 20, 21), random_psd(9, 12, 22) };
	const std::vector<double> shifts = shifts_of(blocks);

	std::vector<std::vector<int> > group(2);
	for (int i = 0; i < 14; i++)
		group[0].push_back(i % 6);
	for (int i = 0; i < 9; i++)
		group[1].push_back(std::vector<int>{0, 2, 3, 4, 5}[i % 5]);

	std::mt19937 rng(23);
	std::uniform_real_distribution<double> dist(0.5, 2.0);
	std::vector<std::vector<double> > weight(2);
	for (int b = 0; b < 2; b++)
		for (int i = 0; i < blocks[b].GetRows(); i++)
			weight[b].push_back(dist(rng));
	weight[0][3] = 0.0; // adds nothing

	const std::vector<char> removable = {1, 1, 1, 1, 1, 0};

	// Each n_remove is a prefix of the greedy sequence, so together they check its order
	for (int root : {1, 2, 4}) {
		for (int n_remove = 1; n_remove <= 4; n_remove++) {
			const std::vector<int> removed = seq_discard_groups(blocks, shifts, group, weight, removable, n_remove, root, 1.0e-2);
			const std::vector<int> expected = seq_discard_groups_brute(blocks, shifts, group, weight, removable, n_remove, root, 1.0e-2);
			EXPECT_EQ(removed, expected) << "root " << root << ", n_remove " << n_remove;
		}
	}
}


TEST(LinalgSeqDiscardGroups, ReadsBlocksInPlace) {
	// The blocks of MatchesBruteForce at offsets 3 and 19 of one 30 x 30 matrix, all of whose other entries are 7
	const std::vector<CPKLAMatrixD> blocks = { random_psd(14, 20, 21), random_psd(9, 12, 22) };
	const std::vector<int> offsets = {3, 19};
	CPKLAMatrixD big = CPKLAMatrixD::Constant(m_IN, 30, 30, 7.0);
	for (int b = 0; b < 2; b++)
		for (int i = 0; i < blocks[b].GetRows(); i++)
			for (int j = 0; j < blocks[b].GetCols(); j++)
				big(offsets[b] + i, offsets[b] + j) = blocks[b](i, j);

	// The in-place bound sees only the block, to the last bit
	const std::vector<double> shifts = shifts_of(blocks);
	for (int b = 0; b < 2; b++)
		EXPECT_EQ(1.0e-6 * LA_MatMaxAbsRowSum(big, offsets[b], blocks[b].GetRows()), shifts[b]) << "block " << b;

	std::vector<std::vector<int> > group(2);
	for (int i = 0; i < 14; i++)
		group[0].push_back(i % 6);
	for (int i = 0; i < 9; i++)
		group[1].push_back(std::vector<int>{0, 2, 3, 4, 5}[i % 5]);
	std::vector<std::vector<double> > weight(2);
	for (int b = 0; b < 2; b++)
		for (int i = 0; i < blocks[b].GetRows(); i++)
			weight[b].push_back(1.0 + 0.1 * i);
	const std::vector<char> removable = {1, 1, 1, 1, 1, 0};

	const std::vector<const CPKLAMatrixD*> mats = { &big, &big };
	for (int root : {1, 2, 4}) {
		for (int n_remove = 1; n_remove <= 4; n_remove++) {
			const std::vector<int> in_place = LA_SeqDiscardGroups(mats, offsets, shifts, group, weight, removable, n_remove, root, 1.0e-2);
			const std::vector<int> separate = seq_discard_groups(blocks, shifts, group, weight, removable, n_remove, root, 1.0e-2);
			EXPECT_EQ(in_place, separate) << "root " << root << ", n_remove " << n_remove;
		}
	}
}


TEST(LinalgSeqDiscardGroups, KeepsLastIndexOfBlock) {
	// Block 0 holds groups 0 and 1 only, block 1 the newest group 2
	const std::vector<CPKLAMatrixD> blocks = { random_psd(4, 8, 31), random_psd(2, 4, 32) };
	const std::vector<std::vector<int> > group = { {0, 0, 1, 1}, {2, 2} };
	const std::vector<std::vector<double> > weight = { std::vector<double>(4, 1.0), std::vector<double>(2, 1.0) };
	const std::vector<char> removable = {1, 1, 0};

	// After the first removal the other group holds all of block 0, so it stays
	const std::vector<int> removed = seq_discard_groups(blocks, shifts_of(blocks), group, weight, removable, 2, 4, 1.0e-2);
	ASSERT_EQ((int)removed.size(), 1);
	EXPECT_TRUE((removed[0] == 0) || (removed[0] == 1));
}


TEST(LinalgSeqDiscardGroups, EmptyGroupGoesFirst) {
	// Group 1 has no index, so it costs nothing and goes before the older group 0
	const std::vector<CPKLAMatrixD> blocks = { random_psd(4, 8, 41) };
	const std::vector<std::vector<int> > group = { {0, 0, 2, 2} };
	const std::vector<std::vector<double> > weight = { std::vector<double>(4, 1.0) };
	const std::vector<char> removable = {1, 1, 0};

	const std::vector<int> removed = seq_discard_groups(blocks, shifts_of(blocks), group, weight, removable, 1, 4, 1.0e-2);
	ASSERT_EQ((int)removed.size(), 1);
	EXPECT_EQ(removed[0], 1);
}


TEST(LinalgSeqDiscardGroups, DuplicateGroupsLoseOneCopy) {
	// Groups 0 and 1 hold the same two envs; group 2 is close to the newest group 3
	CPKLAMatrixD a = random_matrix(8, 16, 51);
	const CPKLAMatrixD p = random_matrix(2, 16, 52);
	for (int j = 0; j < a.GetCols(); j++) {
		a(2, j) = a(0, j);
		a(3, j) = a(1, j);
		a(4, j) = a(6, j) + 3.0e-2 * p(0, j);
		a(5, j) = a(7, j) + 3.0e-2 * p(1, j);
	}
	const std::vector<CPKLAMatrixD> blocks = { gram(a) };
	const std::vector<std::vector<int> > group = { {0, 0, 1, 1, 2, 2, 3, 3} };
	const std::vector<std::vector<double> > weight = { std::vector<double>(8, 1.0) };
	const std::vector<char> removable = {1, 1, 1, 0};

	// The copies tie and the older goes ...
	std::vector<int> removed = seq_discard_groups(blocks, shifts_of(blocks), group, weight, removable, 1, 4, 1.0e-2);
	EXPECT_EQ(removed, std::vector<int>({0}));

	// ... then the other copy is unique, and group 2 goes instead
	removed = seq_discard_groups(blocks, shifts_of(blocks), group, weight, removable, 2, 4, 1.0e-2);
	EXPECT_EQ(removed, std::vector<int>({0, 2}));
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



// ------------------------------------------------------------
// ReplaceRows (In-Place Row Replacement)
// ------------------------------------------------------------
// C_mat_remove_envs() keeps the leading rows of each type and drops the others.
// The kept rows and the new rows must land bit for bit at their new rows, in every column.

namespace {

void check_replace_rows(const std::vector<int>& n_old, const std::vector<int>& n_keep, const std::vector<int>& n_rows, int cols, unsigned seed) {
	int r_old = 0, r_new = 0;
	std::vector<CPKLAMatrixD> rows;
	for (size_t g = 0; g < n_old.size(); g++) {
		r_old += n_old[g];
		r_new += n_keep[g] + n_rows[g];
		rows.push_back((n_rows[g] > 0) ? random_matrix(n_rows[g], cols, seed + 1 + (unsigned)g) : CPKLAMatrixD(m_IN));
	}

	const CPKLAMatrixD a = random_matrix(r_old, cols, seed);
	CPKLAMatrixD b = a;
	b.ReplaceRows(n_old, n_keep, rows);

	ASSERT_EQ(b.GetRows(), r_new);
	ASSERT_EQ(b.GetCols(), cols);

	int src = 0, dst = 0;
	for (size_t g = 0; g < n_old.size(); g++) {
		for (int r = 0; r < n_keep[g]; r++)
			for (int c = 0; c < cols; c++)
				EXPECT_EQ(b(dst + r, c), a(src + r, c)) << "group " << g << ", kept row " << r << ", column " << c;
		dst += n_keep[g];
		for (int r = 0; r < n_rows[g]; r++)
			for (int c = 0; c < cols; c++)
				EXPECT_EQ(b(dst + r, c), rows[g](r, c)) << "group " << g << ", new row " << r << ", column " << c;
		dst += n_rows[g];
		src += n_old[g];
	}
}

} // namespace


TEST(LinalgReplaceRows, MixedGroups) {
	// A type without a removal, one where only its last rows go, and one with mixed rows
	check_replace_rows({6, 5, 7}, {6, 2, 3}, {0, 0, 3}, 11, 59);
}


TEST(LinalgReplaceRows, EmptyGroups) {
	check_replace_rows({0, 4, 0, 3}, {0, 1, 0, 3}, {0, 2, 0, 0}, 9, 61);
}


TEST(LinalgReplaceRows, NoColumns) {
	check_replace_rows({3, 2}, {1, 2}, {1, 0}, 0, 67);
}


TEST(LinalgReplaceRows, SameSize) {
	// As many mixed rows as removed ones: nothing moves, every column in one wave
	check_replace_rows({4, 5}, {1, 5}, {3, 0}, 13, 71);
}


TEST(LinalgReplaceRows, AllRemoved) {
	check_replace_rows({3, 2}, {0, 0}, {0, 0}, 7, 73);
}


TEST(LinalgReplaceRows, ManyWaves) {
	// One row less in 300: hundreds of one-column waves at the top, wide ones further on
	check_replace_rows({100, 150, 50}, {100, 148, 50}, {0, 1, 0}, 4000, 79);
}


TEST(LinalgReplaceRows, LargeShrink) {
	// Most rows go: every wave is wide from the second column on
	check_replace_rows({30, 40}, {2, 3}, {1, 0}, 500, 83);
}


TEST(LinalgReplaceRows, LargeMatrix) {
	// Above glibc's mmap threshold, where realloc shrinks the block by mremap
	check_replace_rows({120, 180}, {100, 170}, {5, 0}, 2000, 89);
}



// ------------------------------------------------------------
// LA_MatInsertRowsCols
// ------------------------------------------------------------
// C_mat_insert_envs() expands the C blocks by the new environments of the row and the column kernel.
// The old entries must land bit for bit at their new rows and columns.

namespace {

void check_insert_rows_cols(const std::vector<int>& n_old_r, const std::vector<int>& n_new_r,
		const std::vector<int>& n_old_c, const std::vector<int>& n_new_c, unsigned seed) {
	int r_old = 0, r_new = 0, c_old = 0, c_new = 0;
	for (size_t g = 0; g < n_old_r.size(); g++) {
		r_old += n_old_r[g];
		r_new += n_old_r[g] + n_new_r[g];
	}
	for (size_t h = 0; h < n_old_c.size(); h++) {
		c_old += n_old_c[h];
		c_new += n_old_c[h] + n_new_c[h];
	}

	const CPKLAMatrixD a = random_matrix(r_old, c_old, seed);
	const CPKLAMatrixD b = LA_MatInsertRowsCols(a, n_old_r, n_new_r, n_old_c, n_new_c);

	ASSERT_EQ(b.GetRows(), r_new);
	ASSERT_EQ(b.GetCols(), c_new);

	int src_c = 0, dst_c = 0;
	for (size_t h = 0; h < n_old_c.size(); h++) {
		for (int c = 0; c < n_old_c[h]; c++) {
			int src_r = 0, dst_r = 0;
			for (size_t g = 0; g < n_old_r.size(); g++) {
				for (int r = 0; r < n_old_r[g]; r++)
					EXPECT_EQ(b(dst_r + r, dst_c + c), a(src_r + r, src_c + c)) << "row group " << g << ", column group " << h;
				src_r += n_old_r[g];
				dst_r += n_old_r[g] + n_new_r[g];
			}
		}
		src_c += n_old_c[h];
		dst_c += n_old_c[h] + n_new_c[h];
	}
}

} // namespace


TEST(LinalgInsertRowsCols, DifferentGroups) {
	// Rows and columns from two kernels with their own types
	check_insert_rows_cols({2, 3, 1}, {1, 0, 2}, {3, 2}, {0, 4}, 97);
}


TEST(LinalgInsertRowsCols, EmptyGroups) {
	check_insert_rows_cols({0, 4, 3}, {2, 0, 1}, {0, 4, 3}, {2, 0, 1}, 101);
}


TEST(LinalgInsertRowsCols, NothingNew) {
	check_insert_rows_cols({4, 5}, {0, 0}, {4, 5}, {0, 0}, 103);
}


TEST(LinalgInsertRowsCols, LargeMatrix) {
	check_insert_rows_cols({300, 500, 200}, {3, 0, 7}, {300, 500, 200}, {3, 0, 7}, 107);
}



// ------------------------------------------------------------
// LA_MatDiagMatMul_NNT_Add
// ------------------------------------------------------------
// The C_mat label updates add the products into C directly. They must match the product added
// to C afterwards up to rounding, and the symmetric form must leave C exactly symmetric.

namespace {

double max_abs(const CPKLAMatrixD& a) {
	double m = 0.0;
	for (int i = 0; i < a.GetRows(); i++)
		for (int j = 0; j < a.GetCols(); j++)
			m = std::max(m, std::abs(a(i, j)));
	return m;
}

void check_diag_product_add(const CPKLAMatrixD& a, const CPKLAVectorD& d, const CPKLAMatrixD& b, double alpha) {
	const CPKLAMatrixD c0 = random_matrix(a.GetRows(), b.GetRows(), 109);
	CPKLAMatrixD c = c0;
	LA_MatDiagMatMul_NNT_Add(c, alpha, a, d, b);
	const CPKLAMatrixD ref = LA_MatAdd(c0, LA_MatScale(alpha, LA_MatDiagMatMul_NNT(a, d, b)));
	EXPECT_LE(max_abs(LA_MatDiff(c, ref)), 1.0e-13 * max_abs(ref));
}

void check_sym_diag_product_add(const CPKLAMatrixD& a, const CPKLAVectorD& d, double alpha) {
	const CPKLAMatrixD c0 = random_psd(a.GetRows(), 5, 113);
	CPKLAMatrixD c = c0;
	LA_MatDiagMatMul_NNT_Add(c, alpha, a, d);
	const CPKLAMatrixD ref = LA_MatAdd(c0, LA_MatScale(alpha, LA_MatDiagMatMul_NNT(a, d)));
	EXPECT_LE(max_abs(LA_MatDiff(c, ref)), 1.0e-13 * max_abs(ref));
	for (int i = 0; i < c.GetRows(); i++)
		for (int j = 0; j < c.GetCols(); j++)
			EXPECT_EQ(c(i, j), c(j, i)) << "not symmetric at (" << i << ", " << j << ")";
}

CPKLAVectorD weights(int n) {
	CPKLAVectorD d = CPKLAVectorD::Zero(m_IN, n);
	for (int i = 0; i < n; i++)
		d(i) = (i % 3 == 0) ? 0.0 : 0.5 + i; // zero weights as for the labels of the other noise types
	return d;
}

} // namespace


TEST(LinalgMatDiagMatMulAdd, General) {
	const CPKLAMatrixD a = random_matrix(7, 23, 127);
	const CPKLAMatrixD b = random_matrix(5, 23, 131);
	check_diag_product_add(a, weights(23), b, 1.0);
	check_diag_product_add(a, weights(23), b, -1.0);
}


TEST(LinalgMatDiagMatMulAdd, Symmetric) {
	// dsyrk on the lower triangle, then the copy into the upper one
	const CPKLAMatrixD a = random_matrix(150, 23, 137);
	check_sym_diag_product_add(a, weights(23), 1.0);
	check_sym_diag_product_add(a, weights(23), -1.0);
}


TEST(LinalgMatDiagMatMulAdd, SymmetricNegativeWeight) {
	// The general product, then the copy into the upper one
	const CPKLAMatrixD a = random_matrix(150, 23, 139);
	CPKLAVectorD d = weights(23);
	d(4) = -2.0;
	check_sym_diag_product_add(a, d, 1.0);
}


TEST(LinalgMatDiagMatMulAdd, NoColumns) {
	// E.g. no stress labels: C stays as it is
	const CPKLAMatrixD a = CPKLAMatrixD::Zero(m_IN, 600, 0);
	const CPKLAVectorD d = CPKLAVectorD::Zero(m_IN, 0);
	const CPKLAMatrixD c0 = random_psd(600, 5, 149);
	CPKLAMatrixD c = c0;
	LA_MatDiagMatMul_NNT_Add(c, 1.0, a, d);
	EXPECT_EQ(max_abs(LA_MatDiff(c, c0)), 0.0);
	CPKLAMatrixD c2 = c0;
	LA_MatDiagMatMul_NNT_Add(c2, 1.0, a, d, a);
	EXPECT_EQ(max_abs(LA_MatDiff(c2, c0)), 0.0);
}



// ------------------------------------------------------------
// LA_AssignRows_ScaleDiff
// ------------------------------------------------------------
// C_mat_insert_envs() writes the new B^T rows with it. It must round as MatScale() followed by MatDiff(),
// and leave the other rows of dst as they are.

namespace {

void check_assign_rows(int dst_rows, int dst_row, int src_rows, int src_row, int n_rows, int cols, bool with_sub, unsigned seed) {
	const CPKLAMatrixD src = random_matrix(src_rows, cols, seed);
	const CPKLAMatrixD sub = with_sub ? random_matrix(n_rows, cols, seed + 1) : CPKLAMatrixD(m_IN);
	const CPKLAMatrixD dst0 = random_matrix(dst_rows, cols, seed + 2);
	const double scale = 1.0 / (1.7 * 1.7);

	CPKLAMatrixD dst = dst0;
	LA_AssignRows_ScaleDiff(dst, dst_row, src, src_row, n_rows, scale, sub);

	CPKLAMatrixD ref = dst0;
	CPKLAMatrixD rows = LA_MatScale(scale, src.GetBlock(src_row, 0, n_rows, cols));
	if (with_sub)
		rows = LA_MatDiff(rows, sub);
	ref.AssignBlock(rows, n_rows, cols, 0, 0, dst_row, 0);

	for (int i = 0; i < dst_rows; i++)
		for (int j = 0; j < cols; j++)
			EXPECT_EQ(dst(i, j), ref(i, j)) << "at (" << i << ", " << j << ")";
}

} // namespace


TEST(LinalgAssignRowsScaleDiff, WithSub) {
	check_assign_rows(20, 5, 17, 3, 6, 9, true, 151);
}


TEST(LinalgAssignRowsScaleDiff, ScaledCopy) {
	check_assign_rows(20, 0, 17, 11, 6, 9, false, 157);
}


TEST(LinalgAssignRowsScaleDiff, NoRows) {
	check_assign_rows(8, 3, 6, 2, 0, 5, false, 163);
}


TEST(LinalgAssignRowsScaleDiff, ManyColumns) {
	check_assign_rows(60, 17, 50, 9, 25, 4000, true, 167);
}



// ------------------------------------------------------------
// LA_AddBlocks_Scale
// ------------------------------------------------------------
// The cached Cholesky_C solve adds the scaled C_mat blocks into C with it. It must round as MatScale()
// followed by AddBlock() for each block, and with lower write nothing above the diagonal of the block.

namespace {

void check_add_blocks(int n_c, int dst_r, int dst_c, int nr, int nc, bool lower, unsigned seed) {
	const CPKLAMatrixD c0 = random_matrix(n_c, n_c, seed);
	const CPKLAMatrixD x1 = random_matrix(nr, nc, seed + 1);
	const CPKLAMatrixD x2 = random_matrix(nr, nc, seed + 2);
	const CPKLAMatrixD x3 = random_matrix(nr, nc, seed + 3);
	const std::vector<double> scale = {0.37, -2.9, 1.0 / 3.0};

	CPKLAMatrixD c = c0;
	LA_AddBlocks_Scale(c, dst_r, dst_c, {&x1, &x2, &x3}, scale, lower);

	CPKLAMatrixD ref = c0;
	ref.AddBlock(LA_MatScale(scale[0], x1), nr, nc, 0, 0, dst_r, dst_c);
	ref.AddBlock(LA_MatScale(scale[1], x2), nr, nc, 0, 0, dst_r, dst_c);
	ref.AddBlock(LA_MatScale(scale[2], x3), nr, nc, 0, 0, dst_r, dst_c);

	for (int i = 0; i < n_c; i++)
		for (int j = 0; j < n_c; j++) {
			const bool in_block = (i >= dst_r) && (i < dst_r + nr) && (j >= dst_c) && (j < dst_c + nc);
			const bool written = in_block && (!lower || (i - dst_r >= j - dst_c));
			EXPECT_EQ(c(i, j), written ? ref(i, j) : c0(i, j)) << "at (" << i << ", " << j << ")";
		}
}

} // namespace


TEST(LinalgAddBlocksScale, FullBlock) {
	check_add_blocks(20, 7, 3, 9, 6, false, 173);
}


TEST(LinalgAddBlocksScale, LowerBlock) {
	check_add_blocks(20, 4, 4, 11, 11, true, 179);
}


TEST(LinalgAddBlocksScale, LargeLowerBlock) {
	check_add_blocks(600, 0, 0, 600, 600, true, 181);
}



// ------------------------------------------------------------
// LA_MatTranspose
// ------------------------------------------------------------
// C_mat_remove_envs() transposes the C blocks with it. It must give Transpose() bit for bit, also with tiles
// that do not divide the matrix.

namespace {

void check_transpose(int r, int c, unsigned seed) {
	const CPKLAMatrixD a = random_matrix(r, c, seed);
	const CPKLAMatrixD t = LA_MatTranspose(a);
	const CPKLAMatrixD ref = a.Transpose();
	ASSERT_EQ(t.GetRows(), c);
	ASSERT_EQ(t.GetCols(), r);
	for (int i = 0; i < c; i++)
		for (int j = 0; j < r; j++)
			EXPECT_EQ(t(i, j), ref(i, j)) << "at (" << i << ", " << j << ")";
}

} // namespace


TEST(LinalgMatTranspose, Small) {
	check_transpose(13, 7, 191);
}


TEST(LinalgMatTranspose, LargeTiles) {
	// Above the 2 MB threshold, and neither size a multiple of the 64 x 64 tiles
	check_transpose(701, 450, 193);
}


TEST(LinalgMatTranspose, Empty) {
	check_transpose(0, 5, 197);
}




// ------------------------------------------------------------
// LA_QR_RemoveRows
// ------------------------------------------------------------
// C_mat_remove_envs() drops rows of a Cholesky factor L. The kept rows from row on, L_KS, are R^T Q^T, so R_T R_T^T = L_KS L_KS^T,
// and the new rows of X satisfy R_T X_new = L_KS X_old, as Kuf = L B^T does not change. The rows before row stay bit for bit.

namespace {

// removed: rows of L from row on, ascending
void check_qr_remove_rows(int n, int row, const std::vector<int>& removed, int cols, unsigned seed) {

	CPKLAMatrixD L = random_psd(n, n, seed);
	for (int i = 0; i < n; i++)
		L(i, i) += n;
	CPKLAMatrixD unused(m_IN);
	LA_Cholesky_Solve(L, CPKLAMatrixD::Zero(m_IN, n, 0), unused);

	const int s = n - row;
	std::vector<int> keep;
	for (int i = 0, z = 0; i < s; i++) {
		if ((z < (int)removed.size()) && (removed[z] == row + i))
			z++;
		else
			keep.push_back(i);
	}
	const int n_K = (int)keep.size();

	CPKLAMatrixD R_T(m_IN), V(m_IN), T(m_IN);
	LA_QR_RemoveRows(L, row, keep, R_T, V, T);
	ASSERT_EQ(R_T.GetRows(), n_K);
	ASSERT_EQ(R_T.GetCols(), n_K);
	ASSERT_EQ(V.GetRows(), s - n_K);
	ASSERT_EQ(V.GetCols(), n_K);

	for (int i = 0; i < n_K; i++) {
		EXPECT_GT(R_T(i, i), 0.0) << "diagonal " << i;
		for (int j = i + 1; j < n_K; j++)
			EXPECT_EQ(R_T(i, j), 0.0) << "above the diagonal at (" << i << ", " << j << ")";
	}

	CPKLAMatrixD L_KS = CPKLAMatrixD::Zero(m_IN, n_K, s);
	for (int j = 0; j < n_K; j++)
		for (int c = 0; c < s; c++)
			L_KS(j, c) = L(row + keep[j], row + c);

	const CPKLAMatrixD LL = LA_MatMatMul_NT(L_KS, L_KS);
	EXPECT_LE(max_abs(LA_MatDiff(LA_MatMatMul_NT(R_T, R_T), LL)), 1e-13 * max_abs(LL)) << "R_T R_T^T differs from L_KS L_KS^T";

	const CPKLAMatrixD X = random_matrix(n, cols, seed + 1);
	CPKLAMatrixD Y = X;
	LA_QR_RemoveRows_Apply(V, T, keep, Y, row);

	for (int i = 0; i < row; i++)
		for (int c = 0; c < cols; c++)
			EXPECT_EQ(Y(i, c), X(i, c)) << "row " << i << " before the block, column " << c;

	const CPKLAMatrixD rhs = LA_MatMatMul(L_KS, X.GetBlock(row, 0, s, cols));
	const double scale = std::max(max_abs(rhs), 1.0);
	EXPECT_LE(max_abs(LA_MatDiff(LA_MatMatMul(R_T, Y.GetBlock(row, 0, n_K, cols)), rhs)), 1e-13 * scale) << "R_T X_new differs from L_KS X_old";

	// The vector form on the first column
	if (cols > 0) {
		CPKLAVectorD x = CPKLAVectorD::Zero(m_IN, n);
		for (int i = 0; i < n; i++)
			x(i) = X(i, 0);
		LA_QR_RemoveRows_Apply(V, T, keep, x, row);
		for (int i = 0; i < row; i++)
			EXPECT_EQ(x(i), X(i, 0)) << "vector row " << i << " before the block";
		for (int i = 0; i < n_K; i++)
			EXPECT_NEAR(x(row + i), Y(row + i, 0), 1e-13 * scale) << "vector row " << row + i;
	}
}

} // namespace


TEST(LinalgQRRemoveRows, SmallOneBlock) {
	check_qr_remove_rows(20, 3, {3, 7, 8, 15}, 5, 199);
}


TEST(LinalgQRRemoveRows, ManyBlocks) {
	// 255 kept rows in four blocks of reflectors, 200 columns in three chunks and a part
	std::vector<int> removed;
	for (int i = 2; i < 300; i += 7)
		removed.push_back(i);
	check_qr_remove_rows(300, 2, removed, 200, 211);
}


TEST(LinalgQRRemoveRows, FirstRowsRemoved) {
	// Every reflector touches all removed rows
	check_qr_remove_rows(100, 0, {0, 1, 2}, 70, 223);
}


TEST(LinalgQRRemoveRows, OneKeptRow) {
	check_qr_remove_rows(10, 4, {4, 5, 6, 7, 8}, 3, 227);
}


TEST(LinalgQRRemoveRows, NoColumns) {
	check_qr_remove_rows(30, 1, {1, 10}, 0, 229);
}



// Reduced Precision Storage --------------------------------------

namespace {

using CustomMat = CPKLAMatrixCustom<CPKCustomFloat_DescVals>;


// The matrix rounded to the descriptor storage type
CustomMat to_custom(const CPKLAMatrixD& a) {
	CustomMat c(m_IN, a.GetRows(), a.GetCols());
	for (int i = 0; i < a.GetRows(); i++)
		for (int j = 0; j < a.GetCols(); j++)
			c(i, j).store(a(i, j));
	return c;
}


// The three overloads of A * B (transpose_b false) or A * B^T against the FP64 product of the rounded inputs
void check_custom_products(const CustomMat& a, const CustomMat& b, bool transpose_b, double rel_tol) {
	const CPKLAMatrixD ad = a.ToMatrixD();
	const CPKLAMatrixD bd = b.ToMatrixD();
	const CPKLAMatrixD ref = transpose_b ? LA_MatMatMul_NT(ad, bd) : LA_MatMatMul(ad, bd);

	std::vector<CPKLAMatrixD> c;
	if (transpose_b) {
		c.push_back(LA_MatMatMul_NT_Custom(ad, b));
		c.push_back(LA_MatMatMul_NT_Custom(a, bd));
		c.push_back(LA_MatMatMul_NT_Custom(a, b));
	} else {
		c.push_back(LA_MatMatMul_Custom(ad, b));
		c.push_back(LA_MatMatMul_Custom(a, bd));
		c.push_back(LA_MatMatMul_Custom(a, b));
	}
	for (int i = 0; i < (int)c.size(); i++) {
		ASSERT_EQ(c[i].GetRows(), ref.GetRows()) << "overload " << i;
		ASSERT_EQ(c[i].GetCols(), ref.GetCols()) << "overload " << i;
		EXPECT_LE(max_abs(LA_MatDiff(c[i], ref)), rel_tol * max_abs(ref)) << "overload " << i;
	}
}

} // namespace


TEST(LinalgCustomGemm, NonSquare) {
	check_custom_products(to_custom(random_matrix(7, 5, 301)), to_custom(random_matrix(5, 3, 307)), false, 1e-14);
	check_custom_products(to_custom(random_matrix(3, 5, 311)), to_custom(random_matrix(5, 7, 313)), false, 1e-14);
}


TEST(LinalgCustomGemm, TransposedSplitK) {
	// K = 4200 spans nine k-blocks of 512, so up to 8 threads share K
	const CustomMat a = to_custom(random_matrix(40, 4200, 317));
	const CustomMat b = to_custom(random_matrix(30, 4200, 331));
#ifdef _OPENMP
	const int saved_threads = omp_get_max_threads();
#endif
	for (int threads : {1, 2, 8}) {
#ifdef _OPENMP
		omp_set_num_threads(threads);
#endif
		SCOPED_TRACE(testing::Message() << threads << " threads");
		check_custom_products(a, b, true, 1e-12);
	}
#ifdef _OPENMP
	omp_set_num_threads(saved_threads);
#endif
}


TEST(LinalgCustomFloat, Fp16IsFinite) {
	// The 16 bit descriptor type, largest value 1023.5
	using F16 = CPKCustomFloat<16, 5, 6>;
	F16 x;
	x.store(F16::max_value());
	EXPECT_TRUE(x.is_finite());
	x.store(-F16::max_value());
	EXPECT_TRUE(x.is_finite());
	x.store(2.0 * F16::max_value());
	EXPECT_FALSE(x.is_finite());
	x.store(-2.0 * F16::max_value());
	EXPECT_FALSE(x.is_finite());
	x.store(std::numeric_limits<double>::infinity());
	EXPECT_FALSE(x.is_finite());
	x.store(std::numeric_limits<double>::quiet_NaN());
	EXPECT_FALSE(x.is_finite());
}


TEST(LinalgCustomFloat, HasNonFinite) {
	CustomMat a = to_custom(random_matrix(4, 3, 337));
	EXPECT_FALSE(a.HasNonFinite());
	a(2, 1).store(std::numeric_limits<double>::infinity());
	EXPECT_TRUE(a.HasNonFinite());
	a(2, 1).store(0.5);
	a(3, 2).store(std::numeric_limits<double>::quiet_NaN());
	EXPECT_TRUE(a.HasNonFinite());
	a(3, 2).store(0.5);
	EXPECT_FALSE(a.HasNonFinite());
	if constexpr (CPKCustomFloat_DescVals::_p1 == 16) {
		a(0, 0).store(2.0 * CPKCustomFloat_DescVals::max_value());
		EXPECT_TRUE(a.HasNonFinite());
	}

	// Real or imaginary part
	CPKLAMatrixComplexCustom<CPKCustomFloat_ForceDervs> c(m_IN, 2, 2);
	for (int i = 0; i < 2; i++)
		for (int j = 0; j < 2; j++) {
			c(i, j).re.store(0.25);
			c(i, j).im.store(-0.25);
		}
	EXPECT_FALSE(c.HasNonFinite());
	c(1, 0).im.store(std::numeric_limits<double>::quiet_NaN());
	EXPECT_TRUE(c.HasNonFinite());
	c(1, 0).im.store(0.0);
	c(0, 1).re.store(std::numeric_limits<double>::infinity());
	EXPECT_TRUE(c.HasNonFinite());
}

