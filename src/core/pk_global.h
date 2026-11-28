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


#ifndef INC__PK_GLOBAL_H
#define INC__PK_GLOBAL_H


#ifndef INC__PK_CONFIG_H
	#include "../pk_config.h"
#endif



// Microsoft Visual Studio (Windows)
#ifdef _MSC_VER

	#define _CRT_SECURE_NO_WARNINGS
	#define _CRT_SECURE_NO_DEPRECATE
	#define _CRT_NONSTDC_NO_WARNINGS
	#define _CRT_NONSTDC_NO_DEPRECATE

	#pragma warning(disable:4206) // Warning "Empty compilation unit"

	#pragma comment( lib, "winmm.lib" )

#endif



#ifdef __clang__
	#pragma GCC diagnostic ignored "-Wempty-translation-unit"
#endif



#ifdef PK_COMPILATION_UNIT_MAIN

	// Microsoft Visual Studio (Windows)
	#ifdef _MSC_VER
		#pragma warning(disable:4146) // Warning "Unary minus operator applied to unsigned type"
		#pragma warning(disable:4702) // Warning "Unreachable Code"
		#pragma warning(disable:4786) // Warning "Debug Info truncated to 255 characters"
		#pragma warning(disable:4127) // Warning "Conditional expression is constant"
	#endif

#elif defined(PK_COMPILATION_UNIT_XFLARE)

	// Microsoft Visual Studio (Windows)
	#ifdef _MSC_VER
		#pragma warning(disable:4127) // Warning "Conditional expression is constant"
		#pragma warning(disable:4324) // Warning "Structure was padded due to alignment specifier"
	#endif

#elif defined(PK_COMPILATION_UNIT_L_BFGS_B_C)

	// ...

#elif defined(PK_COMPILATION_UNIT_LMFIT)

	#define UNUSED(a) (void)a

#elif defined(PK_COMPILATION_UNIT_CG)

	#ifdef __GNUC__
		#pragma GCC diagnostic ignored "-Wunused-function"
	#endif

	#define UNUSED(a) (void)a

#else

	#error "Unknown compilation unit."
	#include "aborting_compilation"

#endif



#if defined(__cplusplus) && defined(PK_COMPILATION_LANG_C)
	#error "This is a C source file and cannot be compiled with a C++ compiler."
	#include "aborting_compilation"
#endif


#if !defined(__cplusplus) && defined(PK_COMPILATION_LANG_CPP)
	#error "This is a C++ source file and needs to be compiled with a C++ compiler."
	#include "aborting_compilation"
#endif


#if defined(PK_COMPILATION_LANG_C) && defined(PK_COMPILATION_LANG_CPP)
	#error "Both LANG_C and LANG_CPP defined."
	#include "aborting_compilation"
#endif


#if !defined(PK_COMPILATION_LANG_C) && !defined(PK_COMPILATION_LANG_CPP)
	#error "Neither LANG_C nor LANG_CPP defined."
	#include "aborting_compilation"
#endif






#endif





