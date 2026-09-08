include(FetchContent)

set(gtest_force_shared_crt ON  CACHE BOOL "" FORCE)
set(BUILD_GMOCK            OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST          OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
	googletest
	GIT_REPOSITORY https://github.com/google/googletest.git
	GIT_TAG        v1.17.0  # v1.12.0 is the last release to support C++11
)
FetchContent_MakeAvailable(googletest)

# Only the test sources are listed here. Everything else arrives through
# prokyon_core, so the tests cannot drift out of sync with prokyon.omp.
add_executable(pktests
	test_main.cpp
	test_dummy.cpp
	test_linalg.cpp
	flare/test_cutoffs.cpp
	flare/test_radial.cpp
	flare/test_y_grad.cpp
	flare/test_structure.cpp
	flare/test_descriptor.cpp
	flare/test_desc_b1.cpp
	flare/test_desc_b2.cpp
	flare/test_desc_b2_norm.cpp
	flare/test_desc_b2_simple.cpp
	flare/test_desc_b3.cpp
	flare/test_desc_multicutoff.cpp
	flare/test_kern_dp.cpp
	flare/test_kern_ndp.cpp
	flare/test_kern_ndp_icm.cpp
	flare/test_kern_se.cpp
	flare/test_kern_multicutoff.cpp
	flare/test_sparse_gp.cpp
	flare/test_sgp_qr.cpp
	flare/test_sgp_chol.cpp
)

target_include_directories(pktests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(pktests PRIVATE prokyon_core gtest)

# Register tests
include(GoogleTest)
gtest_discover_tests(pktests)
