include(FetchContent)

# Fetch GoogleTest from GitHub
FetchContent_Declare(
	googletest
	GIT_REPOSITORY https://github.com/google/googletest.git
	GIT_TAG        v1.17.0  # GoogleTest now (v1.17.x) requires at least C++17
#	GIT_TAG        v1.12.0  # This is the last release to support C++11
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Remove pktool.cpp from the sources list so we don't compile two main() functions
set(test_sources ${sources})
list(FILTER test_sources EXCLUDE REGEX ".*pktool\\.cpp$")

# Define the test executable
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
	flare/test_kern_dp.cpp
	flare/test_kern_ndp.cpp
	flare/test_kern_ndp_icm.cpp
	flare/test_kern_se.cpp
	flare/test_sparse_gp.cpp
	flare/test_sgp_qr.cpp
	flare/test_sgp_chol.cpp

	${CMAKE_SOURCE_DIR}/pk_engine.cpp
	${CMAKE_SOURCE_DIR}/pk_linalg_eigen.cpp
	${CMAKE_SOURCE_DIR}/pk_math.cpp
	${CMAKE_SOURCE_DIR}/pk_memlog.cpp
	${CMAKE_SOURCE_DIR}/pk_misc.cpp
	${CMAKE_SOURCE_DIR}/pk_model.cpp
	${CMAKE_SOURCE_DIR}/pk_model_flare.cpp
	${CMAKE_SOURCE_DIR}/pk_random.cpp
	${CMAKE_SOURCE_DIR}/pk_timing.cpp
	${CMAKE_SOURCE_DIR}/pk_tools.cpp

	${test_sources}
)

target_link_libraries(pktests PRIVATE gtest OpenMP::OpenMP_CXX ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${LAPACKE_LIBRARIES})
target_compile_definitions(pktests PRIVATE EIGEN_USE_BLAS EIGEN_USE_LAPACKE)
target_compile_options(pktests PRIVATE "-march=native")

# Register tests
include(GoogleTest)
gtest_discover_tests(pktests)