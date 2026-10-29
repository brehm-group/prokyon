#include <gtest/gtest.h>

#include <cmath>

#include "../../src/core/pk_model_xflare_selector.h"



// Per-atom scaling factors c_a = sum( err_a^2 ) / sum( local_a ) over the stored reference frames

TEST(SelectorCalibrationTest, EmptyHistoryGivesNoFactors) {
	CPKXFlareLocalCalibration calib( 5 );
	std::vector<double> c( 3, 1.0 );

	EXPECT_EQ(calib.GetEntries(), 0);
	calib.ScaleFactorsPerAtom( c, 0 );
	EXPECT_TRUE(c.empty());

	// With first = 1, a single entry (the current frame of a selector) gives no factors either
	calib.Push( { 0.1 }, { 1.0 } );
	calib.ScaleFactorsPerAtom( c, 1 );
	EXPECT_TRUE(c.empty());
}


TEST(SelectorCalibrationTest, FactorsOverHistory) {
	CPKXFlareLocalCalibration calib( 2 );
	std::vector<double> c;

	calib.Push( { 0.1, 0.2 }, { 1.0, 2.0 } );
	calib.Push( { 0.3, 0.2 }, { 3.0, 0.0 } );
	calib.ScaleFactorsPerAtom( c, 0 );

	ASSERT_EQ(c.size(), 2u);
	EXPECT_NEAR(c[0], (1.0 + 9.0) / (0.1 + 0.3), 1e-12);
	EXPECT_NEAR(c[1], (4.0 + 0.0) / (0.2 + 0.2), 1e-12);
}


TEST(SelectorCalibrationTest, FirstSkipsNewestFrame) {
	CPKXFlareLocalCalibration calib( 3 );
	std::vector<double> c;

	calib.Push( { 0.1, 0.2 }, { 1.0, 2.0 } );
	calib.Push( { 0.3, 0.2 }, { 3.0, 0.0 } );
	calib.Push( { 5.0, 5.0 }, { 50.0, 50.0 } ); // The newest entry, left out with first = 1
	calib.ScaleFactorsPerAtom( c, 1 );

	ASSERT_EQ(c.size(), 2u);
	EXPECT_NEAR(c[0], (1.0 + 9.0) / (0.1 + 0.3), 1e-12);
	EXPECT_NEAR(c[1], (4.0 + 0.0) / (0.2 + 0.2), 1e-12);
}


TEST(SelectorCalibrationTest, DepthDropsOldestFrame) {
	CPKXFlareLocalCalibration calib( 2 );
	std::vector<double> c;

	calib.Push( { 1.0 }, { 10.0 } ); // Dropped by the third push
	calib.Push( { 1.0 }, { 1.0 } );
	calib.Push( { 1.0 }, { 1.0 } );
	calib.ScaleFactorsPerAtom( c, 0 );

	EXPECT_EQ(calib.GetEntries(), 2);
	ASSERT_EQ(c.size(), 1u);
	EXPECT_NEAR(c[0], 1.0, 1e-12);
}


TEST(SelectorCalibrationTest, ZeroLocalGivesZeroFactor) {
	CPKXFlareLocalCalibration calib( 5 );
	std::vector<double> c;

	// Atom 0 has no local uncertainty (e.g. no neighbors), which must not give NaN or inf
	calib.Push( { 0.0, 0.5 }, { 5.0, 1.0 } );
	calib.ScaleFactorsPerAtom( c, 0 );

	ASSERT_EQ(c.size(), 2u);
	EXPECT_FALSE(std::isnan(c[0]));
	EXPECT_DOUBLE_EQ(c[0], 0.0);
	EXPECT_NEAR(c[1], 2.0, 1e-12);
}


TEST(SelectorCalibrationTest, PerSpeciesFit) {
	std::vector<double> c;

	// Species 1 has no local uncertainty at all
	CPKXFlareLocalCalibration::ScaleFactorsPerSpecies( c, { 0.1, 0.3, 0.0 }, { 1.0, 1.0, 2.0 }, { 0, 0, 1 } );

	ASSERT_EQ(c.size(), 3u);
	EXPECT_NEAR(c[0], 2.0 / 0.4, 1e-12);
	EXPECT_NEAR(c[1], 2.0 / 0.4, 1e-12);
	EXPECT_DOUBLE_EQ(c[2], 0.0);
}



// Selection of atoms by score, together with the high-error atoms

class SelectByScoreTest : public ::testing::Test {
protected:
	std::vector<double> score;
	std::vector<int> iaenvs;

	void SetUp() override {
		score = { 0.5, 2.0, 0.0, 3.0, 1.0 };
	}
};


TEST_F(SelectByScoreTest, ThresholdSortedByScore) {
	CPKXFlareSelector::SelectByScore( iaenvs, score, 1.0, 0, {} );
	EXPECT_EQ(iaenvs, std::vector<int>({ 3, 1, 4 }));
}


TEST_F(SelectByScoreTest, MaxNEnvsCapsList) {
	CPKXFlareSelector::SelectByScore( iaenvs, score, 1.0, 2, {} );
	EXPECT_EQ(iaenvs, std::vector<int>({ 3, 1 }));
}


TEST_F(SelectByScoreTest, HighErrorAtomsDoNotUseBudget) {
	// Atom 3 is already in the high-error list, so the cap of 2 still admits atoms 1 and 4
	CPKXFlareSelector::SelectByScore( iaenvs, score, 1.0, 2, { 3 } );
	EXPECT_EQ(iaenvs, std::vector<int>({ 3, 1, 4 }));
}


TEST_F(SelectByScoreTest, ZeroThresholdTopK) {
	CPKXFlareSelector::SelectByScore( iaenvs, score, 0.0, 2, {} );
	EXPECT_EQ(iaenvs, std::vector<int>({ 3, 1 }));

	// A zero score is never selected
	CPKXFlareSelector::SelectByScore( iaenvs, score, 0.0, 10, {} );
	EXPECT_EQ(iaenvs, std::vector<int>({ 3, 1, 4, 0 }));
}


TEST_F(SelectByScoreTest, ZeroThresholdAndNoCapGivesOnlyHighError) {
	CPKXFlareSelector::SelectByScore( iaenvs, score, 0.0, 0, { 2 } );
	EXPECT_EQ(iaenvs, std::vector<int>({ 2 }));

	CPKXFlareSelector::SelectByScore( iaenvs, score, 0.0, 0, {} );
	EXPECT_TRUE(iaenvs.empty());
}



// The high-error atoms of the current frame

TEST(SelectHighErrorAtomsTest, ThresholdSortedAndCapped) {
	std::vector<int> atoms;
	const std::vector<double> err = { 25.0, 5.0, 40.0, 30.0, 21.0 };

	CPKXFlareSelector::SelectHighErrorAtoms( atoms, err, 20.0, 10 );
	EXPECT_EQ(atoms, std::vector<int>({ 2, 3, 0, 4 }));

	CPKXFlareSelector::SelectHighErrorAtoms( atoms, err, 20.0, 2 );
	EXPECT_EQ(atoms, std::vector<int>({ 2, 3 }));
}


TEST(SelectHighErrorAtomsTest, ZeroCountSelectsNone) {
	std::vector<int> atoms( 1, 7 );

	// nmax = 0 is the default high_err_nenvs and must not add atoms above the threshold
	CPKXFlareSelector::SelectHighErrorAtoms( atoms, { 25.0, 5.0, 40.0 }, 20.0, 0 );
	EXPECT_TRUE(atoms.empty());
}


TEST(SelectHighErrorAtomsTest, ZeroThresholdGivesLargestErrors) {
	std::vector<int> atoms;

	CPKXFlareSelector::SelectHighErrorAtoms( atoms, { 25.0, 5.0, 40.0 }, 0.0, 2 );
	EXPECT_EQ(atoms, std::vector<int>({ 2, 0 }));
}
