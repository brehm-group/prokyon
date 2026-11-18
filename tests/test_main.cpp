#include <gtest/gtest.h>

#include "test_instance.h"


CPKInstance g_IN;


int main(int argc, char **argv) {

	// Initialize Google Test
	::testing::InitGoogleTest(&argc, argv);

	// Initialize global state!
	// Not InitializeInstance(): its header printout would break gtest_discover_tests().
	#ifdef PK_TIMING_LEVEL
		g_IN.m_Timer.Initialize();
		#ifdef PK_TIMING_SECOND_TIMER
			g_IN.m_SecondTimer.Initialize( false );
		#endif
	#endif
	#ifdef PK_MEMLOG
		g_IN.m_MemLog.Initialize();
	#endif

	// Run the tests
	int result = RUN_ALL_TESTS();

	// Clean up global state?

	return result;
}
