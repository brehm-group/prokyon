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
	xflare/test_cutoffs.cpp
	xflare/test_radial.cpp
	xflare/test_y_grad.cpp
	xflare/test_structure.cpp
	xflare/test_descriptor.cpp
	xflare/test_desc_b1.cpp
	xflare/test_desc_b2.cpp
	xflare/test_desc_b2_norm.cpp
	xflare/test_desc_b2_simple.cpp
	xflare/test_desc_b3.cpp
	xflare/test_desc_multicutoff.cpp
	xflare/test_desc_agnesi.cpp
	xflare/test_kern_dp.cpp
	xflare/test_kern_ndp.cpp
	xflare/test_kern_ndp_icm.cpp
	xflare/test_kern_se.cpp
	xflare/test_kern_multicutoff.cpp
	xflare/test_sparse_gp.cpp
	xflare/test_sgp_qr.cpp
	xflare/test_sgp_chol_m.cpp
	xflare/test_sgp_chol_c.cpp
	xflare/test_selector.cpp
	xflare/test_zbl.cpp
	xflare/test_zbl_random.cpp
)

target_include_directories(pktests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(pktests PRIVATE prokyon_core gtest)

# Register tests
include(GoogleTest)
gtest_discover_tests(pktests)
