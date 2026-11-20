cmake_minimum_required(VERSION 3.18)
project(prokyon LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard")
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to Debug unless the user asked for something else (-DCMAKE_BUILD_TYPE=Release).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
	set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR} CACHE PATH "Install prefix" FORCE)
endif()

option(BUILD_TESTS      "Build the unit tests"                             OFF)
option(BUILD_SERIAL     "Build the serial prokyon binary"                  OFF)
option(USE_MARCH_NATIVE "Build prokyon.omp and pktests with -march=native"  ON)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

# Prefer OpenBLAS.
include(CheckFunctionExists)
find_package(OpenBLAS QUIET CONFIG)
set(PROKYON_BLAS_TARGET "")
if(TARGET OpenBLAS::OpenBLAS)
	set(PROKYON_BLAS_TARGET OpenBLAS::OpenBLAS)
elseif(OpenBLAS_FOUND AND OpenBLAS_LIBRARIES)
	set(CMAKE_REQUIRED_LIBRARIES ${OpenBLAS_LIBRARIES})
	check_function_exists(dgemm_ OPENBLAS_CONFIG_USABLE)
	unset(CMAKE_REQUIRED_LIBRARIES)
	if(OPENBLAS_CONFIG_USABLE)
		set(PROKYON_BLAS_TARGET ${OpenBLAS_LIBRARIES})
	endif()
endif()

# Fall back to BLAS/LAPACK/LAPACKE. Without them, Eigen uses its own code.
if(NOT PROKYON_BLAS_TARGET)
	find_package(BLAS)
	find_package(LAPACK)
	if(BLAS_FOUND AND LAPACK_FOUND)
		set(CMAKE_REQUIRED_LIBRARIES ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
		check_function_exists(LAPACKE_dgeqrf LAPACK_HAS_LAPACKE)
		unset(CMAKE_REQUIRED_LIBRARIES)
		if(LAPACK_HAS_LAPACKE)
			set(PROKYON_BLAS_TARGET ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
		else()
			find_library(LAPACKE_LIBRARY NAMES lapacke)
			if(LAPACKE_LIBRARY)
				set(PROKYON_BLAS_TARGET ${LAPACKE_LIBRARY} ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
			endif()
		endif()
	endif()
endif()

if(PROKYON_BLAS_TARGET)
	# OpenBLAS can also come in through the generic search (system libblas pointing to OpenBLAS).
	set(CMAKE_REQUIRED_LIBRARIES ${PROKYON_BLAS_TARGET})
	check_function_exists(openblas_get_config PROKYON_BLAS_IS_OPENBLAS)
	unset(CMAKE_REQUIRED_LIBRARIES)
	message(STATUS "Prokyon BLAS backend: ${PROKYON_BLAS_TARGET}")
else()
	message(STATUS "Prokyon BLAS backend: none found, Eigen uses its own code")
endif()

# ---------------------------------------------------------------------------
# Common settings shared by every target
# ---------------------------------------------------------------------------
add_library(prokyon_common INTERFACE)

target_include_directories(prokyon_common INTERFACE
	${CMAKE_SOURCE_DIR}/src
	${CMAKE_SOURCE_DIR}/src/core
	${CMAKE_SOURCE_DIR}/src/tools
	${CMAKE_SOURCE_DIR}/src/xflare
	${CMAKE_SOURCE_DIR}/src/xflare/kernels
	${CMAKE_SOURCE_DIR}/src/xflare/descriptors
	${CMAKE_SOURCE_DIR}/contrib/Eigen
	${CMAKE_SOURCE_DIR}/contrib/l-bfgs-b-c
	${CMAKE_SOURCE_DIR}/contrib/cg)

target_compile_options(prokyon_common INTERFACE
	-Wall -Wextra -Wundef -Wformat -Wformat-security -pedantic -fsigned-char
	# "DEBUG" mode with -O3. Debug keeps -g and the live asserts, but stays optimised.
	$<$<CONFIG:Debug>:-O3>)

# dladdr() in PrintOwnModule(): glibc before 2.34 has it in libdl
target_link_libraries(prokyon_common INTERFACE ${CMAKE_DL_LIBS})

# Probed once here so tests/CMakeLists.txt can reuse the result.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native PROKYON_HAS_MARCH_NATIVE)

# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
# Same set as make/Makefile. pk_config.h selects the tool (PK_BUILD_PKTOOL or
# PK_BUILD_OLD_PKTOOL), the other one compiles to nothing.
file(GLOB_RECURSE prokyon_sources CONFIGURE_DEPENDS
	${CMAKE_SOURCE_DIR}/src/core/*.cpp
	${CMAKE_SOURCE_DIR}/src/interface/*.cpp
	${CMAKE_SOURCE_DIR}/src/tools/*.cpp
	${CMAKE_SOURCE_DIR}/src/xflare/*.cpp
	${CMAKE_SOURCE_DIR}/contrib/l-bfgs-b-c/*.cpp
	${CMAKE_SOURCE_DIR}/contrib/cg/*.c)
list(FILTER prokyon_sources EXCLUDE REGEX ".*notused.*")

# The two files that can hold main().
set(prokyon_main_sources
	${CMAKE_SOURCE_DIR}/src/tools/pktool.cpp
	${CMAKE_SOURCE_DIR}/src/tools/old_pktool.cpp)

# Everything except the main() files. prokyon.omp and pktests build these with
# identical flags, so they are compiled once into an object library and shared.
set(prokyon_shared_sources ${prokyon_sources})
list(REMOVE_ITEM prokyon_shared_sources ${prokyon_main_sources})

# ----------------------------------------
# Warning suppressions
# ----------------------------------------
# Suppresses -Warray-bounds for the f2c 1-based indexing idiom (--iwa, then iwa[1..n]).
set_source_files_properties(
	${CMAKE_SOURCE_DIR}/contrib/l-bfgs-b-c/lbfgsbc.cpp
	PROPERTIES COMPILE_OPTIONS "-Wno-array-bounds")

# Suppresses the dead f_hi/df_hi/interpolate_qls warnings left by the commented-out interpolation.
set_source_files_properties(
	${CMAKE_SOURCE_DIR}/contrib/cg/cg.c
	PROPERTIES COMPILE_OPTIONS "-Wno-unused-but-set-parameter;-Wno-unused-function")

# Suppresses a GCC false positive in Eigen 5 builds without BLAS (SelfadjointMatrixVector.h, from SelfAdjointEigenSolver).
#set_source_files_properties(
#	${CMAKE_SOURCE_DIR}/src/core/pk_linalg_eigen.cpp
#	PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>")

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
# The serial build has its own flags (no OpenMP, no BLAS, no -march=native).
if(BUILD_SERIAL)
	add_executable(prokyon ${prokyon_sources})
	target_link_libraries(prokyon PRIVATE prokyon_common)
	# Keeps BLAS off even if PK_USE_BLAS is switched on in pk_config.h
	target_compile_definitions(prokyon PRIVATE PK_NO_BLAS)
endif()

# Objects shared by prokyon.omp and pktests, which keeps the tests byte-identical
# to the binary they test.
add_library(prokyon_core OBJECT ${prokyon_shared_sources})
target_link_libraries(prokyon_core PUBLIC
	prokyon_common
	OpenMP::OpenMP_CXX
	${PROKYON_BLAS_TARGET}
	Threads::Threads)
# target_compile_definitions(prokyon_core PUBLIC EIGEN_USE_BLAS EIGEN_USE_LAPACKE)
# These two are now defined inside of Prokyon when PK_USE_BLAS is defined.
if(PROKYON_BLAS_TARGET)
	target_compile_definitions(prokyon_core PUBLIC PK_USE_BLAS)
	if(PROKYON_BLAS_IS_OPENBLAS)
		target_compile_definitions(prokyon_core PUBLIC PK_USE_BLAS_OPENBLAS)
	endif()
endif()

if(USE_MARCH_NATIVE AND PROKYON_HAS_MARCH_NATIVE)
	target_compile_options(prokyon_core PUBLIC -march=native)
endif()

add_executable(prokyon.omp ${prokyon_main_sources})
target_link_libraries(prokyon.omp PRIVATE prokyon_core)

# These are the targets that actually get installed, so they are the ones that
# need to keep an RPATH to a non-system BLAS.
set(prokyon_install_targets prokyon.omp)
if(BUILD_SERIAL)
	list(APPEND prokyon_install_targets prokyon)
endif()
set_target_properties(${prokyon_install_targets} PROPERTIES
	INSTALL_RPATH_USE_LINK_PATH ON)

include(GNUInstallDirs)
install(TARGETS ${prokyon_install_targets} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# ---------------------------------------------------------------------------
if(BUILD_TESTS)
	enable_testing()
	add_subdirectory(tests)
endif()
