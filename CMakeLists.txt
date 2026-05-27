cmake_minimum_required(VERSION 3.14)
PROJECT(prokyon)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

set (CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/bin)
set (EXECUTABLE_OUTPUT_PATH ${CMAKE_SOURCE_DIR}/bin)
set (CMAKE_VERBOSE_MAKEFILE on)
set (CMAKE_BUILD_TYPE DEBUG)
# set (CMAKE_CXX_COMPILER g++)
# set (CMAKE_C_COMPILER gcc)

include_directories(${CMAKE_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/pktool)
include_directories(${CMAKE_SOURCE_DIR}/flare)
include_directories(${CMAKE_SOURCE_DIR}/flare/kernels)
include_directories(${CMAKE_SOURCE_DIR}/flare/descriptors)
include_directories(${CMAKE_SOURCE_DIR}/contrib/Eigen)
include_directories(${CMAKE_SOURCE_DIR}/contrib/l-bfgs-b-c)
include_directories(${CMAKE_SOURCE_DIR}/contrib/cg)

#include_directories(${CMAKE_SOURCE_DIR}/contrib/flare_lammps)

find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(LAPACKE REQUIRED)


add_definitions( "-g -Wundef -Wall -Wextra -Wformat -Wformat-security -pedantic -O3 -fsigned-char" )

file(GLOB_RECURSE sources
	${CMAKE_SOURCE_DIR}/flare/*.cpp
	${CMAKE_SOURCE_DIR}/contrib/l-bfgs-b-c/*.cpp
	${CMAKE_SOURCE_DIR}/contrib/cg/*.c
	${CMAKE_SOURCE_DIR}/pktool/*.cpp
)
list(FILTER sources EXCLUDE REGEX ".*notused.*")

# --- Standard Executable ---
ADD_EXECUTABLE(prokyon pktool/pktool.cpp pk_engine.cpp pk_linalg_eigen.cpp pk_math.cpp pk_memlog.cpp pk_misc.cpp pk_model.cpp pk_model_flare.cpp pk_random.cpp pk_timing.cpp pk_tools.cpp ${sources})
install(TARGETS prokyon RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX})

# --- OpenMP Executable ---
ADD_EXECUTABLE(prokyon.omp pktool/pktool.cpp pk_engine.cpp pk_linalg_eigen.cpp pk_math.cpp pk_memlog.cpp pk_misc.cpp pk_model.cpp pk_model_flare.cpp pk_random.cpp pk_timing.cpp pk_tools.cpp ${sources})
target_link_libraries(prokyon.omp PRIVATE OpenMP::OpenMP_CXX ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} ${LAPACKE_LIBRARIES})
target_compile_definitions(prokyon.omp PRIVATE EIGEN_USE_BLAS EIGEN_USE_LAPACKE)
target_compile_options(prokyon.omp PRIVATE "-march=native")
install(TARGETS prokyon.omp RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX})

# --- Testing Infrastructure ---
option(BUILD_TESTS "Build the unit tests" OFF)
if(BUILD_TESTS)
	enable_testing()
	add_subdirectory(tests)
endif()
