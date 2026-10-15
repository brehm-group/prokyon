#include <gtest/gtest.h>

#include "../src/core/pk_timing.h"
#include "../src/core/pk_memlog.h"


int main(int argc, char **argv) {

	// Initialize Google Test
	::testing::InitGoogleTest(&argc, argv);

	// Initialize global state!
	PK_Timer_Init();
	#ifdef PK_MEMLOG
		PK_MemLog_Init();
	#endif

	// Run the tests
	int result = RUN_ALL_TESTS();

	// Clean up global state?

	return result;
}
