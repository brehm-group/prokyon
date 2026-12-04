/*########################################################################
######       ______               _                                 ######
######       | ___ \             | |                                ######
######       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ######
######       |  __/ | '__| / _ \ | |/ /| | | | / _ \ | '_ \         ######
######       | |    | |   | (_) ||   < | |_| || (_) || | | |        ######
######       |_|    |_|    \___/ |_|\_\ \__, | \___/ |_| |_|        ######
######                                   __/ |                      ######
######    On-the-fly Machine Learning   |___/                       ######
######        Force Field Library                                   ######
######                                                              ######
######    https://prokyon-lib.org/                                  ######
######                                                              ######
######    (c) Hossam Elgabarty, Omid Shayestehpour,                 ######
######        Robert Schade, Martin Brehm                           ######
######        2024 - 2026                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software under MIT license                           ######
######                                                              ######
########################################################################*/


//>>>HEADER


#ifndef INC__PK_CONFIG_H
#define INC__PK_CONFIG_H


// This file is always included as first include file



#define PK_SOURCE_VERSION "Dec 04 2026"



// Build the new stand-alone executable?
#define PK_BUILD_PKTOOL

// Build the old stand-alone executable? Mutually exclusive...
//#define PK_BUILD_OLD_PKTOOL

// Build the XFlare library?
#define PK_MODEL_XFLARE

// Compute SOR uncertainty along with prediction?
//#define PK_XFLARE_COMPUTE_SOR

// Compute DTC uncertainty along with prediction?
//#define PK_XFLARE_COMPUTE_DTC

// Use the Eigen linear algebra library?
#define PK_BUILD_EIGEN

// Use Hossam's low-memory implementation?
#define PK_XFLARE_LOWMEM

// MB 18.09.2025: Replace many Matrix-Vector products by one Matrix-Matrix product.
// Faster, but slightly more (local) memory usage.
#define LOWMEM_MATRIX

// MB 01.11.2026: Remove duplicate storage of Kuf and Kuf_kernels
#define PK_XFLARE_NO_KUF

// Store force_dervs in lower precision to save memory; possible values are 64, 32, and 16
#define PK_XFLARE_LOWPREC_FORCE_DERVS 32

// Store descriptor values in lower precision to save memory; possible values are 64, 32, and 16
#define PK_XFLARE_LOWPREC_DESC_VALS 32

// Robert's performance optimizations from Jan 2026
#define PK_OPT_RS

// MB's fast code branch for NDP kernels with B1/B2/B3 descriptors, requires LOWMEM
#define PK_NDP_FAST_BRANCH

// Support for stress tensor prediction
//#define PK_XFLARE_STRESS

// Use OpenMP parallelization?
#define PK_USE_OMP

// Support for color in the console output
#define PK_USE_CONSOLECOLOR

// Include the code tagged as unused
//#define UNUSED_CODE


// Use BLAS as backend for Eigen? For manual builds only:
// CMake injects these depending on the BLAS it finds; make/Makefile links no BLAS
#ifndef PK_USE_BLAS
	//#define PK_USE_BLAS
#endif

// Is the BLAS OpenBLAS? Enables the OpenBLAS-specific code
#ifndef PK_USE_BLAS_OPENBLAS
	//#define PK_USE_BLAS_OPENBLAS
#endif

// Set by builds that link no BLAS (CMake serial target)
#ifdef PK_NO_BLAS
	#undef PK_USE_BLAS
	#undef PK_USE_BLAS_OPENBLAS
#endif




// Legacy switches
//#define PK_MB_FAST_B2_FORCE_DOT




// Timing related

// Define timer level. Explanation:
// undefined - don't measure timing
// 1 - only measure high-level calls in Prokyon core, not in xFlare
// 2 - measure also calls inside xFlare, but not the basic math operations
// 3 - measure also basic math operations (matrix multiplication, etc.), but no block shuffling
// 4 - measure everything (performace hit expected)
// Level 3 should be the default value for release
#define PK_TIMING_LEVEL 3

// Measure also the self time (i.e. time in a function not spent in subroutines)?
#define PK_TIMING_SELF_TIME

// A debug feature to measure all the sub-timings of one specific function
//#define PK_TIMING_SECOND_TIMER PK_TIMER_XFLARE_ML_Predict



// MemLog related

#define PK_MEMLOG



// Which modules to build?

#define PK_BUILD_LMFIT




/********   Don't change anything below this line   ********/



// Detect C++ language standard

#ifdef _MSVC_LANG // New version of Visual Studio
	#if (_MSVC_LANG >= 202302L)
		#define PK_CPP_STD_23
	#endif
	#if (_MSVC_LANG >= 202002L)
		#define PK_CPP_STD_20
	#endif
	#if (_MSVC_LANG >= 201703L)
		#define PK_CPP_STD_17
	#endif
	#if (_MSVC_LANG >= 201402L)
		#define PK_CPP_STD_14
	#endif
	#if (_MSVC_LANG >= 201103L)
		#define PK_CPP_STD_11
	#endif
#elif defined(_MSC_VER) // Old version of Visual Studio
	// None of these standards...
#elif defined(__cplusplus) // Not Visual Studio
	#if (__cplusplus >= 202302L)
		#define PK_CPP_STD_23
	#endif
	#if (__cplusplus >= 202002L)
		#define PK_CPP_STD_20
	#endif
	#if (__cplusplus >= 201703L)
		#define PK_CPP_STD_17
	#endif
	#if (__cplusplus >= 201402L)
		#define PK_CPP_STD_14
	#endif
	#if (__cplusplus >= 201103L)
		#define PK_CPP_STD_11
	#endif
#endif



#if defined(PK_BUILD_PKTOOL) && defined(PK_BUILD_OLD_PKTOOL)
	#error Cannot build both old and new PKTool at the same time.
#endif



#if (defined(PK_XFLARE_LOWPREC_FORCE_DERVS) || defined(PK_XFLARE_LOWPREC_DESC_VALS)) && (!defined(PK_XFLARE_LOWMEM) || !defined(PK_OPT_RS))
	#error PK_XFLARE_LOWPREC_FORCE_DERVS and PK_XFLARE_LOWPREC_DESC_VALS require PK_XFLARE_LOWMEM and PK_OPT_RS.
#endif



#if defined(EIGEN_USE_BLAS) || defined(EIGEN_USE_LAPACKE)
	#error Don not define EIGEN_USE_BLAS or EIGEN_USE_LAPACKE from outside.\
           Instead, switch on PK_USE_BLAS in pk_config.h
#endif



#ifdef NDEBUG
	#define EIGEN_NO_DEBUG
#endif



// This file was included from the Prokyon code, not from some contributed external library
#if !defined(INC__PK_GLOBAL_H)


	#define PK_COMPILATION_UNIT_MAIN
	#define PK_COMPILATION_LANG_CPP
	#include "core/pk_global.h"


	#if !(defined(_MSC_VER) && (_MSC_VER < 1900))
		#define PK_STD_MATH
	#endif


	#include <stdio.h>    // For "sprintf()"
	#include <string.h>   // For "strcpy()"


	#define GET_REVISION_INFO( X, LEN )  { if (LEN == 0) strcpy( X, "\"" __FILE__ "\"" ); else sprintf( X, "File %-*s compiled at %s %s, source version %s.", LEN, "\"" __FILE__ "\"", __DATE__,  __TIME__, PK_SOURCE_VERSION ); }

	#define GET_SOURCE_VERSION( X )  strcpy( X, PK_SOURCE_VERSION )

#endif // defined(__PK_GLOBAL_H)



#if defined(PK_USE_OMP) && defined(_OPENMP)
	#include <omp.h>
#endif




#endif



