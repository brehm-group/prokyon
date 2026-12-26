cmake_minimum_required(VERSION 3.18)
project(prokyon VERSION 0.1.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard")
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to Release unless the user asked for something else (-DCMAKE_BUILD_TYPE=Debug).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
	set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR} CACHE PATH "Install prefix" FORCE)
endif()

option(BUILD_TESTS       "Build the unit tests"                                     OFF)
option(BUILD_OMP         "Build the OpenMP variant (prokyon.omp, libprokyon_omp)"    ON)
option(BUILD_SERIAL      "Build the serial variant (prokyon, libprokyon)"           OFF)
option(BUILD_EXECUTABLES "Build the executables of the chosen variants"             OFF)
option(BUILD_SHARED_LIB  "Build shared libraries (.so) of the chosen variants"       ON)
option(BUILD_STATIC_LIB  "Build static libraries (.a) of the chosen variants"        ON)
option(USE_MARCH_NATIVE  "Build the OpenMP variant and pktests with -march=native"   ON)

if(NOT ((BUILD_OMP OR BUILD_SERIAL) AND (BUILD_EXECUTABLES OR BUILD_SHARED_LIB OR BUILD_STATIC_LIB)) AND NOT BUILD_TESTS)
	message(FATAL_ERROR "Nothing to build: switch on BUILD_OMP or BUILD_SERIAL together with BUILD_EXECUTABLES, "
		"BUILD_SHARED_LIB or BUILD_STATIC_LIB, or switch on BUILD_TESTS.")
endif()

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

# Prefer OpenBLAS.
include(CheckFunctionExists)
find_package(OpenBLAS QUIET CONFIG)
set(PROKYON_BLAS_TARGET "")
set(prokyon_openblas "")
if(TARGET OpenBLAS::OpenBLAS)
	set(prokyon_openblas OpenBLAS::OpenBLAS)
elseif(OpenBLAS_FOUND AND OpenBLAS_LIBRARIES)
	set(prokyon_openblas ${OpenBLAS_LIBRARIES})
endif()
# OpenBLAS can be built without LAPACKE, then the generic search below looks for a separate one.
if(prokyon_openblas)
	set(CMAKE_REQUIRED_LIBRARIES ${prokyon_openblas})
	check_function_exists(dgemm_ OPENBLAS_HAS_BLAS)
	check_function_exists(LAPACKE_dgeqrf OPENBLAS_HAS_LAPACKE)
	unset(CMAKE_REQUIRED_LIBRARIES)
	if(OPENBLAS_HAS_BLAS AND OPENBLAS_HAS_LAPACKE)
		set(PROKYON_BLAS_TARGET ${prokyon_openblas})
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
# Prokyon's Eigen must not be mixed at run time with the Eigen of other libraries that were built with other flags
add_compile_definitions(Eigen=prokyon_Eigen)

add_library(prokyon_common INTERFACE)

target_include_directories(prokyon_common INTERFACE
	${CMAKE_SOURCE_DIR}/src
	${CMAKE_SOURCE_DIR}/src/core
	${CMAKE_SOURCE_DIR}/src/tools
	${CMAKE_SOURCE_DIR}/src/xflare
	${CMAKE_SOURCE_DIR}/src/xflare/kernels
	${CMAKE_SOURCE_DIR}/src/xflare/descriptors
	${CMAKE_SOURCE_DIR}/contrib/Eigen
	${CMAKE_SOURCE_DIR}/contrib/l-bfgs-b-c)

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
# Same set as make/Makefile. contrib/cg is unused and not built.
file(GLOB_RECURSE prokyon_sources CONFIGURE_DEPENDS
	${CMAKE_SOURCE_DIR}/src/core/*.cpp
	${CMAKE_SOURCE_DIR}/src/interface/*.cpp
	${CMAKE_SOURCE_DIR}/src/tools/*.cpp
	${CMAKE_SOURCE_DIR}/src/xflare/*.cpp
	${CMAKE_SOURCE_DIR}/contrib/l-bfgs-b-c/*.cpp)
list(FILTER prokyon_sources EXCLUDE REGEX ".*notused.*")

# The file that holds main().
set(prokyon_main_sources
	${CMAKE_SOURCE_DIR}/src/tools/pktool.cpp)

# Everything except the main() file. prokyon.omp and pktests build these with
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

# Suppresses a GCC false positive in Eigen 5 builds without BLAS (SelfadjointMatrixVector.h, from SelfAdjointEigenSolver).
#set_source_files_properties(
#	${CMAKE_SOURCE_DIR}/src/core/pk_linalg_eigen.cpp
#	PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>")

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
set(prokyon_install_targets "")

# The serial build has its own flags (no OpenMP, no BLAS, no -march=native).
if(BUILD_SERIAL AND BUILD_EXECUTABLES)
	add_executable(prokyon ${prokyon_sources})
	target_link_libraries(prokyon PRIVATE prokyon_common)
	# Keeps BLAS off even if PK_USE_BLAS is switched on in pk_config.h
	target_compile_definitions(prokyon PRIVATE PK_NO_BLAS)
	list(APPEND prokyon_install_targets prokyon)
endif()

# PIC objects for the serial libraries, with the flags of the serial binary.
if(BUILD_SERIAL AND (BUILD_SHARED_LIB OR BUILD_STATIC_LIB))
	add_library(prokyon_serial_pic OBJECT ${prokyon_shared_sources})
	set_target_properties(prokyon_serial_pic PROPERTIES POSITION_INDEPENDENT_CODE ON)
	target_link_libraries(prokyon_serial_pic PUBLIC prokyon_common)
	target_compile_definitions(prokyon_serial_pic PUBLIC PK_NO_BLAS)
endif()

# Settings of the OpenMP variant, shared by its objects and its PIC objects.
add_library(prokyon_omp_common INTERFACE)
target_link_libraries(prokyon_omp_common INTERFACE
	prokyon_common
	OpenMP::OpenMP_CXX
	${PROKYON_BLAS_TARGET}
	Threads::Threads)
# target_compile_definitions(prokyon_core PUBLIC EIGEN_USE_BLAS EIGEN_USE_LAPACKE)
# These two are now defined inside of Prokyon when PK_USE_BLAS is defined.
if(PROKYON_BLAS_TARGET)
	target_compile_definitions(prokyon_omp_common INTERFACE PK_USE_BLAS)
	if(PROKYON_BLAS_IS_OPENBLAS)
		target_compile_definitions(prokyon_omp_common INTERFACE PK_USE_BLAS_OPENBLAS)
	endif()
endif()

if(USE_MARCH_NATIVE AND PROKYON_HAS_MARCH_NATIVE)
	target_compile_options(prokyon_omp_common INTERFACE -march=native)
endif()

# Objects shared by prokyon.omp and pktests, which keeps the tests byte-identical to the binary they test.
if((BUILD_OMP AND BUILD_EXECUTABLES) OR BUILD_TESTS)
	add_library(prokyon_core OBJECT ${prokyon_shared_sources})
	target_link_libraries(prokyon_core PUBLIC prokyon_omp_common)
endif()

if(BUILD_OMP AND BUILD_EXECUTABLES)
	add_executable(prokyon.omp ${prokyon_main_sources})
	target_link_libraries(prokyon.omp PRIVATE prokyon_core)
	list(APPEND prokyon_install_targets prokyon.omp)
endif()

# PIC objects for the OpenMP libraries.
if(BUILD_OMP AND (BUILD_SHARED_LIB OR BUILD_STATIC_LIB))
	add_library(prokyon_omp_pic OBJECT ${prokyon_shared_sources})
	set_target_properties(prokyon_omp_pic PROPERTIES POSITION_INDEPENDENT_CODE ON)
	target_link_libraries(prokyon_omp_pic PUBLIC prokyon_omp_common)
endif()

# Libraries: libprokyon_omp from the OpenMP objects, libprokyon from the serial ones.
if(BUILD_OMP AND BUILD_SHARED_LIB)
	add_library(prokyon_omp_shared SHARED)
	target_link_libraries(prokyon_omp_shared PRIVATE prokyon_omp_pic)
	set_target_properties(prokyon_omp_shared PROPERTIES OUTPUT_NAME prokyon_omp)
	list(APPEND prokyon_install_targets prokyon_omp_shared)
endif()

if(BUILD_OMP AND BUILD_STATIC_LIB)
	add_library(prokyon_omp_static STATIC)
	target_link_libraries(prokyon_omp_static PRIVATE prokyon_omp_pic)
	set_target_properties(prokyon_omp_static PROPERTIES OUTPUT_NAME prokyon_omp)
	list(APPEND prokyon_install_targets prokyon_omp_static)
endif()

if(BUILD_SERIAL AND BUILD_SHARED_LIB)
	add_library(prokyon_serial_shared SHARED)
	target_link_libraries(prokyon_serial_shared PRIVATE prokyon_serial_pic)
	set_target_properties(prokyon_serial_shared PROPERTIES OUTPUT_NAME prokyon)
	list(APPEND prokyon_install_targets prokyon_serial_shared)
endif()

if(BUILD_SERIAL AND BUILD_STATIC_LIB)
	add_library(prokyon_serial_static STATIC)
	target_link_libraries(prokyon_serial_static PRIVATE prokyon_serial_pic)
	set_target_properties(prokyon_serial_static PROPERTIES OUTPUT_NAME prokyon)
	list(APPEND prokyon_install_targets prokyon_serial_static)
endif()

include(GNUInstallDirs)

# These are the targets that actually get installed, so they are the ones that
# need to keep an RPATH to a non-system BLAS.
if(prokyon_install_targets)
	set_target_properties(${prokyon_install_targets} PROPERTIES
		INSTALL_RPATH_USE_LINK_PATH ON)

	install(TARGETS ${prokyon_install_targets}
		RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
		LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
		ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

# The interface header, for host programs that link a library
if((BUILD_OMP OR BUILD_SERIAL) AND (BUILD_SHARED_LIB OR BUILD_STATIC_LIB))
	install(FILES ${CMAKE_SOURCE_DIR}/src/interface/pk_interface.h
		DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

# ---------------------------------------------------------------------------
if(BUILD_TESTS)
	enable_testing()
	add_subdirectory(tests)
endif()
