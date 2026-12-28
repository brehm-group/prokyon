cmake_minimum_required(VERSION 3.18)
project(prokyon VERSION 0.1.3 LANGUAGES C CXX)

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

# The Fortran module is only for host programs: without a Fortran compiler, everything else is still built.
if(NOT DEFINED BUILD_FORTRAN)
	include(CheckLanguage)
	check_language(Fortran)
endif()
if(CMAKE_Fortran_COMPILER)
	set(prokyon_have_fortran ON)
else()
	set(prokyon_have_fortran OFF)
endif()
option(BUILD_FORTRAN     "Build the Fortran module for host programs (default: if a Fortran compiler is found)" ${prokyon_have_fortran})

# Before the search for BLAS, which also looks at the Fortran compiler
if(BUILD_FORTRAN)
	enable_language(Fortran)
endif()

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
# Without the components, it would also need OpenMP in the Fortran compiler
find_package(OpenMP REQUIRED COMPONENTS C CXX)
find_package(Threads REQUIRED)

# Libraries given by the user are taken as they are.
if(BLAS_LIBRARIES OR LAPACK_LIBRARIES)
	set(prokyon_user_blas ON)
else()
	set(prokyon_user_blas OFF)
endif()

# FindBLAS takes MKL's threading layer from the Fortran compiler, and without one always the layer for Intel's OpenMP
# runtime. Two OpenMP runtimes in one process do not work, so take the layer for the runtime of the C++ compiler.
function(prokyon_match_mkl_threading var)
	set(libs "${${var}}")
	if(NOT libs MATCHES "mkl_(intel|gnu)_thread")
		return()
	endif()
	# With -fopenmp in CXXFLAGS, OpenMP_CXX_LIB_NAMES is empty and the runtime is among the implicit libraries
	set(runtime ${OpenMP_CXX_LIB_NAMES} ${CMAKE_CXX_IMPLICIT_LINK_LIBRARIES})
	if("gomp" IN_LIST runtime OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
		string(REPLACE "mkl_intel_thread" "mkl_gnu_thread" libs "${libs}")
		# The interface layer follows the Fortran compiler, only without one FindBLAS cannot know it
		if(NOT CMAKE_Fortran_COMPILER_LOADED)
			string(REPLACE "mkl_intel_lp64" "mkl_gf_lp64" libs "${libs}")
		endif()
	elseif("omp" IN_LIST runtime OR "iomp5" IN_LIST runtime)
		string(REPLACE "mkl_gnu_thread" "mkl_intel_thread" libs "${libs}")
		# Clang's libomp has the functions of Intel's runtime, except the atomic ones
		if("omp" IN_LIST runtime)
			include(CheckLibraryExists)
			check_library_exists(atomic __atomic_feraiseexcept "" PROKYON_HAS_LIBATOMIC)
			if(PROKYON_HAS_LIBATOMIC)
				list(APPEND libs -latomic)
			endif()
		endif()
	else()
		# Unknown runtime: keep the choice of FindBLAS
		return()
	endif()
	# The runtime itself comes with OpenMP::OpenMP_CXX
	list(FILTER libs EXCLUDE REGEX "(^|/|-l|lib)(iomp5|gomp)(\\.|$)")
	foreach(lib IN LISTS libs)
		if(IS_ABSOLUTE "${lib}" AND NOT EXISTS "${lib}")
			message(WARNING "MKL's threading layer does not fit the OpenMP runtime of the C++ compiler, and ${lib} "
				"was not found. Set BLAS_LIBRARIES and LAPACK_LIBRARIES to avoid two OpenMP runtimes in one process.")
			return()
		endif()
	endforeach()
	set(${var} "${libs}" PARENT_SCOPE)
endfunction()

# For the link checks below, which use the C compiler: with -fopenmp only in CXXFLAGS, the C++ list is empty
set(prokyon_openmp_libraries ${OpenMP_CXX_LIBRARIES} ${OpenMP_C_LIBRARIES})

# Prefer OpenBLAS.
include(CheckFunctionExists)
if(NOT prokyon_user_blas)
	find_package(OpenBLAS QUIET CONFIG)
endif()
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
	if(NOT prokyon_user_blas)
		prokyon_match_mkl_threading(BLAS_LIBRARIES)
		prokyon_match_mkl_threading(LAPACK_LIBRARIES)
	endif()
	if(BLAS_FOUND AND LAPACK_FOUND)
		set(CMAKE_REQUIRED_LIBRARIES ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES} ${prokyon_openmp_libraries})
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
	set(CMAKE_REQUIRED_LIBRARIES ${PROKYON_BLAS_TARGET} ${prokyon_openmp_libraries})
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

# A static library passes its own dependencies on to the host, so it takes only the objects of the internal library.
# prokyon-config.cmake defines prokyon::prokyon_blas.
if(BUILD_OMP AND BUILD_STATIC_LIB)
	add_library(prokyon_omp_static STATIC $<TARGET_OBJECTS:prokyon_omp_pic>)
	target_link_libraries(prokyon_omp_static PRIVATE OpenMP::OpenMP_CXX Threads::Threads ${CMAKE_DL_LIBS})
	if(PROKYON_BLAS_TARGET)
		target_link_libraries(prokyon_omp_static PRIVATE $<INSTALL_INTERFACE:prokyon::prokyon_blas>)
	endif()
	set_target_properties(prokyon_omp_static PROPERTIES OUTPUT_NAME prokyon_omp LINKER_LANGUAGE CXX)
	list(APPEND prokyon_install_targets prokyon_omp_static)
endif()

if(BUILD_SERIAL AND BUILD_SHARED_LIB)
	add_library(prokyon_serial_shared SHARED)
	target_link_libraries(prokyon_serial_shared PRIVATE prokyon_serial_pic)
	set_target_properties(prokyon_serial_shared PROPERTIES OUTPUT_NAME prokyon)
	list(APPEND prokyon_install_targets prokyon_serial_shared)
endif()

if(BUILD_SERIAL AND BUILD_STATIC_LIB)
	add_library(prokyon_serial_static STATIC $<TARGET_OBJECTS:prokyon_serial_pic>)
	target_link_libraries(prokyon_serial_static PRIVATE ${CMAKE_DL_LIBS})
	set_target_properties(prokyon_serial_static PROPERTIES OUTPUT_NAME prokyon LINKER_LANGUAGE CXX)
	list(APPEND prokyon_install_targets prokyon_serial_static)
endif()

# The Fortran module for host programs. It contains only interfaces, so its object file goes into no library.
if(BUILD_FORTRAN AND (BUILD_OMP OR BUILD_SERIAL) AND (BUILD_SHARED_LIB OR BUILD_STATIC_LIB))
	add_library(prokyon_fortran OBJECT ${CMAKE_SOURCE_DIR}/src/interface/prokyon.f90)
	set_target_properties(prokyon_fortran PROPERTIES Fortran_MODULE_DIRECTORY ${CMAKE_BINARY_DIR}/fortran)
endif()

# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------
include(GNUInstallDirs)

# These are the targets that actually get installed, so they are the ones that
# need to keep an RPATH to a non-system BLAS.
if(prokyon_install_targets)
	set_target_properties(${prokyon_install_targets} PROPERTIES
		INSTALL_RPATH_USE_LINK_PATH ON)

	# Only the libraries go into the CMake package
	set(prokyon_install_executables ${prokyon_install_targets})
	set(prokyon_install_libraries ${prokyon_install_targets})
	list(FILTER prokyon_install_executables EXCLUDE REGEX "_(shared|static)$")
	list(FILTER prokyon_install_libraries INCLUDE REGEX "_(shared|static)$")

	if(prokyon_install_executables)
		install(TARGETS ${prokyon_install_executables}
			RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
	endif()
endif()

# For host programs that link a library: the interface header, the Fortran module and the CMake package
if(prokyon_install_libraries)
	install(TARGETS ${prokyon_install_libraries} EXPORT prokyon-targets
		RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
		LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
		ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
		INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

	install(FILES ${CMAKE_SOURCE_DIR}/src/interface/pk_interface.h
		DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

	if(BUILD_FORTRAN)
		install(FILES ${CMAKE_BINARY_DIR}/fortran/prokyon.mod
			DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
	endif()

	# prokyon::prokyon_omp, prokyon::prokyon_omp_static, prokyon::prokyon and prokyon::prokyon_static
	foreach(lib IN LISTS prokyon_install_libraries)
		string(REPLACE "_serial" "" export_name ${lib})
		string(REPLACE "_shared" "" export_name ${export_name})
		set_target_properties(${lib} PROPERTIES EXPORT_NAME ${export_name})
	endforeach()

	set(prokyon_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/prokyon)
	install(EXPORT prokyon-targets NAMESPACE prokyon:: DESTINATION ${prokyon_cmake_dir})

	# A static OpenMP library needs the BLAS it was compiled for
	set(prokyon_blas_for_static "")
	if(BUILD_OMP AND BUILD_STATIC_LIB)
		set(prokyon_blas_for_static ${PROKYON_BLAS_TARGET})
	endif()

	include(CMakePackageConfigHelpers)
	configure_package_config_file(cmake/prokyon-config.cmake.in ${CMAKE_BINARY_DIR}/prokyon-config.cmake
		INSTALL_DESTINATION ${prokyon_cmake_dir}
		NO_SET_AND_CHECK_MACRO)
	# Below 1.0, a new minor version may change the interface
	write_basic_package_version_file(${CMAKE_BINARY_DIR}/prokyon-config-version.cmake
		COMPATIBILITY SameMinorVersion)
	install(FILES ${CMAKE_BINARY_DIR}/prokyon-config.cmake ${CMAKE_BINARY_DIR}/prokyon-config-version.cmake
		DESTINATION ${prokyon_cmake_dir})
endif()

# ---------------------------------------------------------------------------
if(BUILD_TESTS)
	enable_testing()
	add_subdirectory(tests)
endif()
