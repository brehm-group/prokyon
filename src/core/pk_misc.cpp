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


// This file must always be the first include
#include "../pk_config.h"


const char *GetRevisionInfo_pk_misc( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_misc() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_misc.h"

#include "pk_tools.h"
#include "pk_timing.h"
#include "pk_memlog.h"
#include "pk_instance.h"




int InitializeProkyon_Early() {

	// ...

	gpk_iPKInitialized = 1; // Set to "early"

	return PK_SUCCESS;
}




int FinalizeProkyon() {

	int z;

	for (z=0;z<(int)gpk_oaPKInstances.size();z++) {
		if (gpk_oaPKInstances[ z ] != NULL) {
			pkprintf_err( "\nprokyon_finalize(): Error: There are still open instances (ID %d).\n\n",
				gpk_oaPKInstances[ z ]->GetInstanceID() );
			return PK_ERR_INVALID_CALL;
		}
	}

	gpk_oaPKInstances.clear();

	gpk_iPKInitialized = 0;

	// ...

	return PK_SUCCESS;
}




int CreateProkyonInstance( CPKInstance **ppinst ) {

	if (ppinst == NULL) {
		pkprintf_err( "\nCreateProkyonInstance(): Error: ppinst == NULL.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	CPKInstance *pi = new CPKInstance();

	gpk_oaPKInstances.push_back( pi );

	pi->m_iInstanceID = (int)gpk_oaPKInstances.size();

	*ppinst = pi;

	return PK_SUCCESS;
}




int DestroyProkyonInstance( int instance ) {

	if ((instance < 1) || (instance > (int)gpk_oaPKInstances.size())) {
		pkprintf_err( "\nDestroyProkyonInstance(): Error: Invalid instance ID: %d.\n\n", instance );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (gpk_oaPKInstances[ instance-1 ] == NULL) {
		pkprintf_err( "\nDestroyProkyonInstance(): Error: Instance with ID %d is already released.\n\n", instance );
		return PK_ERR_INVALID_CALL;
	}

	if (!gpk_oaPKInstances[ instance-1 ]->IsInitialized()) {
		pkprintf_err( "\nDestroyProkyonInstance(): Error: Instance with ID %d is not initialized.\n\n", instance );
		return PK_ERR_INVALID_CALL;
	}

	gpk_oaPKInstances[ instance-1 ]->DestroyInstance();
	delete gpk_oaPKInstances[ instance-1 ];
	gpk_oaPKInstances[ instance-1 ] = NULL;

	return PK_SUCCESS;
}





// Keep this part at the end (includes may perturb the code above)


#ifdef _MSC_VER
	#include <windows.h>
	#include <direct.h>
	#include <io.h>
#endif


#if defined(PK_USE_CONSOLECOLOR) && defined(_MSC_VER)
	#include <wincon.h>
#endif


#ifdef _WIN64
	#include <intrin.h> // for __cpuid
#endif


#if defined(__linux__)
    #ifndef _GNU_SOURCE
		#define _GNU_SOURCE
    #endif
    #include <dlfcn.h>
    #include <link.h>
#elif defined(__APPLE__)
    #include <dlfcn.h>
    #include <mach-o/dyld.h>
#endif


#if defined(__linux__) || defined(__APPLE__)
	#include <unistd.h>
	#include <sys/resource.h>
	#include <sys/time.h>
#endif


#include <limits.h>
#include <time.h>



#if defined(PK_USE_BLAS) && defined(PK_USE_BLAS_OPENBLAS)
	// OpenBLAS functions to access info string
	extern "C" {
		char* openblas_get_config();
		int openblas_get_parallel();
		int openblas_get_num_threads();
		void openblas_set_num_threads( int num_threads );
	}
#endif




void PrintOwnModule( CPKInstance & inst ) {

	#if defined(__linux__) || defined(__APPLE__)

		static const int local_anchor = 0;

		inst.pkiprintf( PK_COL_WHITE, "  * " );
		inst.pkiprintf( "Prokyon location: " );

		Dl_info info{};
		bool is_main_exe = false;

		#if defined(__linux__)

			struct link_map *sym_map = nullptr;
			if ((dladdr1( &local_anchor, &info, reinterpret_cast<void**>( &sym_map ), RTLD_DL_LINKMAP ) == 0) ||
				(info.dli_fname == nullptr) || (sym_map == nullptr)) {
				inst.pkiprintf( "Unknown (probably fully static executable)\n" );
				return;
			}

			// In Linux's link_map list, the main executable always has an empty l_name ("")
			is_main_exe = ((sym_map->l_name != nullptr) && (sym_map->l_name[ 0 ] == '\0'));

		#elif defined(__APPLE__)

			if ((dladdr( &local_anchor, &info ) == 0) || (info.dli_fname == nullptr)) {
				inst.pkiprintf( "Unknown (probably fully static executable)\n" );
				return;
			}

			is_main_exe = (info.dli_fbase == reinterpret_cast<const void*>( _dyld_get_image_header( 0 ) ));

		#endif

		if (is_main_exe)
			inst.pkiprintf( "Main executable (\"%s\")\n", info.dli_fname );
		else
			inst.pkiprintf( "Shared library (\"%s\")\n", info.dli_fname );

	#else

		UNUSED( inst );

	#endif
}




void WriteHeader( CPKInstance & inst ) {

	bool b;
	struct tm *today;
	time_t ltime;
	char buf[ 256 ], host[ 256 ];
	char *cwd;
	int z, ti;
	std::vector<std::string> tsa;
	std::string ts;



	inst.pkiprintf( "\n" );
	inst.pkiprintf( "-------------------------------------------------------------------------------------------\n" );
	inst.pkiprintf( "\n" );
	inst.pkiprintf( "\n" );


	inst.pkiprintf( PK_COL_WHITE, "  ##################################################################\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##       ______               _                                 ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##       | ___ \\             | |                                ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##       |  __/ | '__| / _ \\ | |/ /| | | | / _ \\ | '_ \\         ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##       | |    | |   | (_) ||   < | |_| || (_) || | | |        ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##       |_|    |_|    \\___/ |_|\\_\\ \\__, | \\___/ |_| |_|        ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##                                   __/ |                      ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##    On-the-fly Machine Learning   |___/                       ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##        Force Field Library                                   ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##                                                              ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##    https://prokyon-lib.org/                                  ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##                                                              ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##    (c) Hossam Elgabarty, Omid Shayestehpour,                 ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##        Robert Schade, Martin Brehm                           ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##        2024 - 2026                                           ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##        Paderborn University, Germany                         ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##                                                              ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##    Free software under MIT license                           ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##                                                              ##\n" );
	inst.pkiprintf( PK_COL_WHITE, "  ##################################################################\n" );


	inst.pkiprintf( "\n" );
	inst.pkiprintf( "\n" );

//>>>BETA
	inst.pkiprintf( PK_COL_WHITE, "  * " );
	if (g_bBetaMode)
		inst.pkiprintf( PK_COL_RED, "Beta features activated." );
	else
		inst.pkiprintf( PK_COL_YELLOW, "Beta features included." );
	inst.pkiprintf( "\n" );
//<<<BETA


	inst.pkiprintf( PK_COL_WHITE, "  * " );
	inst.pkiprintf( "Source code version: %s,", PK_SOURCE_VERSION );
	inst.pkiprintf( " compiled at " );
	inst.pkiprintf( "%s %s", __DATE__, __TIME__ );
	inst.pkiprintf( ".\n" );

	inst.pkiprintf( PK_COL_WHITE, "  * " );
	inst.pkiprintf( "Timelog: " );
	#ifdef PK_TIMING_LEVEL
		inst.pkiprintf( PK_COL_GREEN, "ON (level %d)", PK_TIMING_LEVEL );
		#ifdef PK_TIMING_SECOND_TIMER
			inst.pkiprintf( PK_COL_GREEN, " + second timer (ID %d)", PK_TIMING_SECOND_TIMER );
		#endif
	#else
		inst.pkiprintf( PK_COL_RED, "OFF" );
	#endif
	inst.pkiprintf( ",  Memlog: " );
	#ifdef PK_MEMLOG
		inst.pkiprintf( PK_COL_GREEN, "ON" );
	#else
		inst.pkiprintf( PK_COL_RED, "OFF" );
	#endif
	inst.pkiprintf( "\n" );

	if (inst.GetHostSoftware() != PK_HOST_UNKNOWN) {
		inst.pkiprintf( PK_COL_WHITE, "  * " );
		inst.pkiprintf( "Operating mode: " );
		switch( inst.GetHostSoftware() ) {
			case PK_HOST_STANDALONE:  inst.pkiprintf( "Standalone" ); break;
			case PK_HOST_CP2K:        inst.pkiprintf( "Running inside CP2k host" ); break;
			default:                  inst.pkiprintf( PK_COL_RED, "Unknown host" );
		}
		inst.pkiprintf( "\n" );
	}

	//>>>>>>>>>>>>>>>  Features >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
	tsa.clear();
	#ifdef PK_MODEL_XFLARE
		tsa.push_back( "XFLARE" );
	#endif
	#ifdef PK_BUILD_PKTOOL
		tsa.push_back( "PKTOOL" );
	#endif
	#ifdef PK_XFLARE_LOWMEM
		tsa.push_back( "LOWMEM" );
	#endif
	#ifdef PK_XFLARE_COMPUTE_SOR
		tsa.push_back( "COMPUTE_SOR" );
	#endif
	#ifdef PK_XFLARE_COMPUTE_DTC
		tsa.push_back( "COMPUTE_DTC" );
	#endif
	#ifdef PK_NDP_FAST_BRANCH
		tsa.push_back( "NDP_FAST_BRANCH" );
	#endif
	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
		tsa.push_back( "FDERV_FP" TOSTRING( PK_XFLARE_LOWPREC_FORCE_DERVS ) );
	#endif
	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		tsa.push_back( "DVAL_FP" TOSTRING( PK_XFLARE_LOWPREC_DESC_VALS ) );
	#endif

	if (tsa.size() != 0) {
		inst.pkiprintf( PK_COL_WHITE, "  * " );
		inst.pkiprintf( "Enabled features:" );
		ti = 21;
		for (z=0;z<(int)tsa.size();z++) {
			if (tsa[ z ].length()+ti+2 > 88) {
				inst.pkiprintf( ",\n" );
				inst.pkiprintf( "%21s", "" );
				ti = 21;
			} else if (z != 0)
				inst.pkiprintf( "," );
			inst.pkiprintf( " %s", tsa[ z ].c_str() );
			ti += (int)tsa[ z ].length()+2;
		}
		inst.pkiprintf( "\n" );
	}
	//<<<<<<<<<<<<<<<  Features <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<


	//>>>>>>>>>>>>>>>  Libraries >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
	b = false;
	for (z=0;z<(int)g_oaLibraryCredits.size();z++)
		if (g_oaLibraryCredits[ z ]->m_sShort.length() != 0)
			b = true;
	if (b) {
		b = false;
		inst.pkiprintf( PK_COL_WHITE, "  * " );
		inst.pkiprintf( "Libraries:" );
		ti = 14;
		for (z=0;z<(int)g_oaLibraryCredits.size();z++) {
			if (g_oaLibraryCredits[ z ]->m_sShort.length() == 0)
				continue;
			if (g_oaLibraryCredits[ z ]->m_sShort.length()+ti+2 > 88) {
				if (b)
					inst.pkiprintf( "," );
				inst.pkiprintf( "\n" );
				inst.pkiprintf( "%14s", "" );
				ti = 14;
			} else if (b)
				inst.pkiprintf( "," );
			inst.pkiprintf( " %s", g_oaLibraryCredits[ z ]->m_sShort.c_str() );
			ti += (int)g_oaLibraryCredits[ z ]->m_sShort.length()+2;
			b = true;
		}
		inst.pkiprintf( "\n" );
	}
	//<<<<<<<<<<<<<<<  Libraries <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

	#ifdef _MSC_VER // Windows: Microsoft Visual Studio
		unsigned long tul = 256;
		if (!GetComputerNameA( host, &tul ))
			host[ 0 ] = 0;
		cwd = _getcwd( NULL, 1024 );
	#elif defined(__linux__) || defined(__APPLE__) // Linux
		if (gethostname( host, 256 ) != 0)
			host[ 0 ] = 0;
		cwd = getcwd( NULL, 1024 );
	#else // Unknown environment
		host[ 0 ] = 0;
		cwd = NULL;
	#endif

	if (strlen( g_sExeName ) != 0) {
		inst.pkiprintf( PK_COL_WHITE, "  * " );
		inst.pkiprintf( "Executable name: \"%s\"\n", g_sExeName );
	}


	PrintOwnModule( inst );


	inst.pkiprintf( PK_COL_WHITE, "  * " );

	if (g_fStreamOut == NULL)
		inst.pkiprintf( "Messages suppressed" );
	else if (!IsTTY(g_fStreamOut))
		inst.pkiprintf( "Messages are redirected" );
	else if (g_fStreamOut == stdout)
		inst.pkiprintf( "Messages to stdout" );
	else if (g_fStreamOut == stderr)
		inst.pkiprintf( "Messages to stderr" );
	else
		inst.pkiprintf( "Messages to unknown" );

	if (g_fStreamError == NULL)
		inst.pkiprintf( ", Errors suppressed" );
	else if (!IsTTY(g_fStreamError))
		inst.pkiprintf( ", Errors are redirected" );
	else if (g_fStreamError == stdout)
		inst.pkiprintf( ", Errors to stdout" );
	else if (g_fStreamError == stderr)
		inst.pkiprintf( ", Errors to stderr" );
	else
		inst.pkiprintf( ", Errors to unknown" );

	if (IsTTY( stdin ))
		inst.pkiprintf( ", Input from stdin" );
	else
		inst.pkiprintf( ", Input is redirected" );

	inst.pkiprintf( "\n" );


	time( &ltime );
	today = localtime( &ltime );
	strcpy( buf, asctime( today ) );
	buf[ strlen( buf )-1 ] = 0;
	inst.pkiprintf( PK_COL_WHITE, "  * " );

	if (host[ 0 ] != 0)
		inst.pkiprintf( "Running on %s at %s", host, buf );
	else
		inst.pkiprintf( "Running at %s", buf );

	#if defined(__linux__) || defined(__APPLE__)
		inst.pkiprintf( " (PID %d)\n", getpid() );
	#elif defined(_MSC_VER)
		inst.pkiprintf( " (PID %d)\n", GetCurrentProcessId() );
	#else
		inst.pkiprintf( "\n" );
	#endif


	if (cwd != NULL) {
		inst.pkiprintf( PK_COL_WHITE, "  * " );
		inst.pkiprintf( "Running in %s\n", cwd );
		free( cwd ); // Allocated by getcwd()
	}

	inst.pkiprintf( "\n  -----------------------------------------------\n\n" );

	inst.pkiprintf( "  Technical information:\n\n" );


	{ /*********   Compiler   **********************************************************************************/

		inst.pkiprintf( PK_COL_WHITE, "  * " );
		inst.pkiprintf( "Compiler:     " );
		#if defined(__VERSION) || defined(__GNUC__) || defined(_MSC_VER) || defined(__clang__) || defined(__llvm__) || defined(__INTEL_COMPILER)
			b = false;
			#ifdef __llvm__
				if (b)
					inst.pkiprintf( "," );
				inst.pkiprintf( " LLVM" );
				b = true;
			#endif
			#ifdef __INTEL_COMPILER
				inst.pkiprintf( " Intel Compiler \"%s\"", TOSTRING(__INTEL_COMPILER) );
			#elif defined(__clang__)
				if (b)
					inst.pkiprintf( "," );
				#if defined(__clang_major__) && defined(__clang_minor__) && defined(__clang_patchlevel__)
					inst.pkiprintf( " CLANG %d.%d.%d", __clang_major__, __clang_minor__, __clang_patchlevel__ );
				#elif defined(__clang_version__)
					inst.pkiprintf( " CLANG \"%s\"", __clang_version__ );
				#else
					inst.pkiprintf( " CLANG" );
				#endif
				b = true;
			#elif defined(__GNUC__)
				if (b)
					inst.pkiprintf( "," );
				#ifdef __MINGW32__
					inst.pkiprintf( " MinGW GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__ );
				#else
					inst.pkiprintf( " GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__ );
				#endif
				b = true;
			#endif
			#ifdef _MSC_VER
				if (b)
					inst.pkiprintf( "," );
				inst.pkiprintf( " MSVC++ " );
				// See  https://github.com/microsoft/STL/wiki/Macro-_MSVC_STL_UPDATE
				// or   https://docs.microsoft.com/de-de/cpp/preprocessor/predefined-macros?view=vs-2019
				// or   https://learn.microsoft.com/vi-vn/cpp/overview/compiler-versions?view=msvc-170
				switch( _MSC_VER ) {
					case 1952: inst.pkiprintf( "18.x, VS 2026" ); break;
					case 1951: inst.pkiprintf( "18.1-18.6, VS 2026" ); break;
					case 1950: inst.pkiprintf( "18.0, VS 2026" ); break;
					case 1944: inst.pkiprintf( "17.14, VS 2022" ); break;
					case 1943: inst.pkiprintf( "17.13, VS 2022" ); break;
					case 1942: inst.pkiprintf( "17.12, VS 2022" ); break;
					case 1941: inst.pkiprintf( "17.11, VS 2022" ); break;
					case 1940: inst.pkiprintf( "17.10, VS 2022" ); break;
					case 1939: inst.pkiprintf( "17.9, VS 2022" ); break;
					case 1938: inst.pkiprintf( "17.8, VS 2022" ); break;
					case 1937: inst.pkiprintf( "17.7, VS 2022" ); break;
					case 1936: inst.pkiprintf( "17.6, VS 2022" ); break;
					case 1935: inst.pkiprintf( "17.5, VS 2022" ); break;
					case 1934: inst.pkiprintf( "17.4, VS 2022" ); break;
					case 1933: inst.pkiprintf( "17.3, VS 2022" ); break;
					case 1932: inst.pkiprintf( "17.2, VS 2022" ); break;
					case 1931: inst.pkiprintf( "17.1, VS 2022" ); break;
					case 1930: inst.pkiprintf( "17.0, VS 2022" ); break;
					case 1929: inst.pkiprintf( "16.10, VS 2019" ); break;
					case 1928: inst.pkiprintf( "16.8/16.9, VS 2019" ); break;
					case 1927: inst.pkiprintf( "16.7, VS 2019" ); break;
					case 1926: inst.pkiprintf( "16.6, VS 2019" ); break;
					case 1925: inst.pkiprintf( "16.5, VS 2019" ); break;
					case 1924: inst.pkiprintf( "16.4, VS 2019" ); break;
					case 1923: inst.pkiprintf( "16.3, VS 2019" ); break;
					case 1922: inst.pkiprintf( "16.2, VS 2019" ); break;
					case 1921: inst.pkiprintf( "16.1, VS 2019" ); break;
					case 1920: inst.pkiprintf( "16.0, VS 2019" ); break;
					case 1916: inst.pkiprintf( "15.9, VS 2017" ); break;
					case 1915: inst.pkiprintf( "15.8, VS 2017" ); break;
					case 1914: inst.pkiprintf( "15.7, VS 2017" ); break;
					case 1913: inst.pkiprintf( "15.6, VS 2017" ); break;
					case 1912: inst.pkiprintf( "15.5, VS 2017" ); break;
					case 1911: inst.pkiprintf( "15.3, VS 2017" ); break;
					case 1910: inst.pkiprintf( "15.1, VS 2017" ); break;
					case 1900: inst.pkiprintf( "14.0, VS 2015" ); break;
					case 1800: inst.pkiprintf( "12.0, VS 2013" ); break;
					case 1700: inst.pkiprintf( "11.0, VS 2012" ); break;
					case 1600: inst.pkiprintf( "10.0, VS 2010" ); break;
					case 1500: inst.pkiprintf( "9.0, VS 2008" );  break;
					case 1400: inst.pkiprintf( "8.0, VS 2005" );  break;
					case 1310: inst.pkiprintf( "7.1, VS 2003" );  break;
					case 1300: inst.pkiprintf( "7.0" );           break;
					case 1200: inst.pkiprintf( "6.0" );           break;
					case 1100: inst.pkiprintf( "5.0" );           break;
					default:   inst.pkiprintf( "%d", _MSC_VER );  break;
				}
				#ifdef _MSC_FULL_VER
					inst.pkiprintf( " (%d)", _MSC_FULL_VER );
				#endif
				b = true;
			#endif
			#ifdef __VERSION__
				if (b)
					inst.pkiprintf( "," );
				inst.pkiprintf( " \"%s\"" ,__VERSION__ );
				b = true;
			#endif
		#else
			inst.pkiprintf( "Unknown" );
		#endif

		#ifdef __APPLE__
			inst.pkiprintf( ", Apple" );
		#endif

		#ifdef __ANDROID__
			inst.pkiprintf( ", Android" );
		#endif

		#ifdef _WIN64
			inst.pkiprintf( ", Win64" );
		#elif defined(_WIN32)
			inst.pkiprintf( ", Win32" );
		#endif

		#ifdef __linux__
			inst.pkiprintf( ", Linux" );
		#elif defined(__UNIX__) || defined(__unix__)
			inst.pkiprintf( ", Unix" );
		#elif defined(__POSIX__) || defined(__posix__)
			inst.pkiprintf( ", Posix compliant" );
		#endif

		#ifdef NDEBUG
			inst.pkiprintf( ", NDEBUG" );
		#endif

		#ifdef _MSVC_LANG // Visual studio does not set __cplusplus correctly...
			inst.pkiprintf( ", _MSVC_LANG=%s", TOSTRING(_MSVC_LANG) );
		#elif defined(__cplusplus)
			inst.pkiprintf( ", __cplusplus=%s", TOSTRING(__cplusplus) );
		#endif

		#ifdef _OPENMP
			inst.pkiprintf( ", _OPENMP=%s", TOSTRING(_OPENMP) );
			#if _OPENMP == 200505
				inst.pkiprintf( " (v 2.5)" );
			#elif _OPENMP == 200805
				inst.pkiprintf( " (v 3.0)" );
			#elif _OPENMP == 201107
				inst.pkiprintf( " (v 3.1)" );
			#elif _OPENMP == 201307
				inst.pkiprintf( " (v 4.0)" );
			#elif _OPENMP == 201511
				inst.pkiprintf( " (v 4.5)" );
			#elif _OPENMP == 201811
				inst.pkiprintf( " (v 5.0)" );
			#elif _OPENMP == 202011
				inst.pkiprintf( " (v 5.1)" );
			#elif _OPENMP == 202111
				inst.pkiprintf( " (v 5.2)" );
			#elif _OPENMP == 202411
				inst.pkiprintf( " (v 6.0)" );
			#elif _OPENMP == 202511
				inst.pkiprintf( " (v 6.1)" );
			#endif
		#endif


		inst.pkiprintf( "\n" );

		#ifndef NDEBUG
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( PK_COL_RED, "This is a debug build. For release, define \"NDEBUG\"." );
			inst.pkiprintf( "\n" );
		#endif


	} /****************************************************************************************************************/


	{ /*********   Compile Host   **********************************************************************************/

		inst.pkiprintf( PK_COL_WHITE, "  * " );
		inst.pkiprintf( "Compile host:  " );

		// Source: https://sourceforge.net/p/predef/wiki/Architectures/
		//         https://stackoverflow.com/questions/152016/detecting-cpu-architecture-compile-time
		#if defined(__x86_64__) || defined(_M_X64) || defined(__x86_64) || defined(_M_AMD64) || defined(__amd64__) || defined(__amd64)
			inst.pkiprintf( "x86_64" );
		#elif defined(i386) || defined(__i386__) || defined(__i386) || defined(_M_IX86) || defined(__X86__) || defined(_X86_) || defined(__I86__) || defined(_M_I86)
			inst.pkiprintf( "x86_32" );
		#elif defined(__ia64__) || defined(_IA64) || defined(__IA64__) || defined(__ia64) || defined(_M_IA64) || defined(__itanium__)
			inst.pkiprintf( "IA64" );
		#elif defined(__ARM_ARCH_2__)
			inst.pkiprintf( "ARM2" );
		#elif defined(__ARM_ARCH_3__) || defined(__ARM_ARCH_3M__)
			inst.pkiprintf( "ARM3" );
		#elif defined(__ARM_ARCH_4T__) || defined(__TARGET_ARM_4T)
			inst.pkiprintf( "ARM4T" );
		#elif defined(__ARM_ARCH_5_) || defined(__ARM_ARCH_5E_) || defined(__ARM_ARCH_5__) || defined(__ARM_ARCH_5E__)
			inst.pkiprintf( "ARM5" );
		#elif defined(__ARM_ARCH_5T__) || defined(__ARM_ARCH_5TE__) || defined(__ARM_ARCH_5TEJ__)
			inst.pkiprintf( "ARM5T" );
		#elif defined(__ARM_ARCH_6__) || defined(__ARM_ARCH_6J__) || defined(__ARM_ARCH_6K__) || defined(__ARM_ARCH_6Z__) || defined(__ARM_ARCH_6ZK__)
			inst.pkiprintf( "ARM6" );
		#elif defined(__ARM_ARCH_6T2_) || defined(__ARM_ARCH_6T2__)
			inst.pkiprintf( "ARM6T2" );
		#elif defined(__ARM_ARCH_7__)
			inst.pkiprintf( "ARM7" );
		#elif defined(__ARM_ARCH_7A__)
			inst.pkiprintf( "ARM7A" );
		#elif defined(__ARM_ARCH_7R__)
			inst.pkiprintf( "ARM7R" );
		#elif defined(__ARM_ARCH_7M__)
			inst.pkiprintf( "ARM7M" );
		#elif defined(__ARM_ARCH_7S__)
			inst.pkiprintf( "ARM7S" );
		#elif defined(__ARM_ARCH_8__)
			inst.pkiprintf( "ARM8" );
		#elif defined(__aarch64__) || defined(_M_ARM64)
			inst.pkiprintf( "ARM64" );
		#elif defined(mips) || defined(__mips__) || defined(__mips)
			inst.pkiprintf( "MIPS" );
		#elif defined(__sh__)
			inst.pkiprintf( "SuperH" );
		#elif defined(__PPC64__) || defined(__ppc64__) || defined(_ARCH_PPC64) || defined(__powerpc64__)
			inst.pkiprintf( "PowerPC64" );
		#elif defined(__powerpc) || defined(__powerpc__) || defined(__POWERPC__) || defined(__ppc__) || defined(__PPC__) || defined(_ARCH_PPC) || defined(_M_PPC)
			inst.pkiprintf( "PowerPC" );
		#elif defined(__sparc__) || defined(__sparc)
			inst.pkiprintf( "Sparc" );
		#elif defined(__m68k__)
			inst.pkiprintf( "M68K" );
		#else
			inst.pkiprintf( "Unknown" );
		#endif

		#if defined(__LITTLE_ENDIAN__) || defined (_LITTLE_ENDIAN)
			inst.pkiprintf( ", Little Endian" );
		#endif

		#if defined(__BIG_ENDIAN__) || defined (_BIG_ENDIAN)
			inst.pkiprintf( ", Big Endian" );
		#endif

		#if defined(__CHAR_UNSIGNED__) || defined(_CHAR_UNSIGNED)
			inst.pkiprintf( ", CHAR_UNSIGNED" );
		#endif

		#ifdef CHAR_BIT
			inst.pkiprintf( ", char=%dbits", CHAR_BIT );
		#endif

		inst.pkiprintf( ", int=" PK_PF_ST "b", sizeof(int) );

		inst.pkiprintf( ", long=" PK_PF_ST "b", sizeof(long) );

		#if !defined(_MSC_VER) || (_MSC_VER >= 1900)
			inst.pkiprintf( ", ll=" PK_PF_ST "b", sizeof(long long) );
		#endif

		inst.pkiprintf( ", addr=" PK_PF_ST "b", sizeof(void*) );

		{
			volatile unsigned int l, *lp;
			volatile unsigned char *ca, *cb, *cc, *cd;

			l = 0x01020304;
			lp = &l;
			ca = (unsigned char*)lp;
			cb = ca+1;
			cc = ca+2;
			cd = ca+3;
			inst.pkiprintf( ", 0x01020304=%X,%X,%X,%X", *ca, *cb, *cc, *cd );
		}

		inst.pkiprintf( ".\n" );

	} /****************************************************************************************************************/


	{ /*********   Compile Flags   **********************************************************************************/

		b = false;

		#if defined(__MMX__) || defined(__MMX_WITH_SSE__)
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "MMX" );
		#endif

		#if defined(__SSE__) || defined(__SSE_MATH__)
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "SSE" );
		#endif

		#if defined(__SSE2__) || defined(__SSE2_MATH__)
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "SSE2" );
		#endif

		#ifdef __SSE3__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "SSE3" );
		#endif

		#ifdef __SSSE3__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "SSSE3" );
		#endif

		#ifdef __SSE4_1__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "SSE4.1" );
		#endif

		#ifdef __SSE4_2__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "SSE4.2" );
		#endif

		#ifdef __SSE4A__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "SSE4A" );
		#endif

		#ifdef __POPCNT__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "POPCNT" );
		#endif

		#ifdef __AES__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "AES" );
		#endif

		#ifdef __FMA__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "FMA3" );
		#endif

		#ifdef __FMA4__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "FMA4" );
		#endif

		#ifdef __AVX__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "AVX" );
		#endif

		#ifdef __AVX2__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "AVX2" );
		#endif

		#if defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512CD__) || defined(__AVX512DQ__) || defined(__AVX512VL__)
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "AVX512" );
		#endif

		#ifdef __SHA__
			if (!b) { inst.pkiprintf( PK_COL_WHITE, "  * " ); inst.pkiprintf( "Compile flags: " ); b = true; } else inst.pkiprintf( ", " );
			inst.pkiprintf( "SHA" );
		#endif

		if (b)
			inst.pkiprintf( "\n" );

	} /****************************************************************************************************************/


	{ /*********   Local Machine   **********************************************************************************/

		tsa.clear();
		DumpCPUInfo( tsa, false );
		if (tsa.size() != 0) {
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			for (z=0;z<(int)tsa.size();z++) {
				if (z == 0)
					inst.pkiprintf( "Local machine: " );
				else
					inst.pkiprintf( "                   " );
				inst.pkiprintf( "%s\n", tsa[ z ].c_str() );
			}
		} else {
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "Local machine: Unknown\n" );
		}

	} /****************************************************************************************************************/


	{ /*********   Operating System   **********************************************************************************/

		DumpOSInfo( buf );
		if (strlen( buf ) != 0) {
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "Op. System:    %s\n", buf );
		}

	} /****************************************************************************************************************/


	{ /*********   Physical Memory   **********************************************************************************/

		DumpMemoryInfo( buf );
		if (strlen( buf ) != 0) {
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "Phys. Memory:  %s\n", buf );
		}

	} /****************************************************************************************************************/


	{ /*********   Stack   **********************************************************************************/

		DumpStackInfo( buf );
		if (strlen( buf ) != 0) {
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "Stack size:    %s\n", buf );
		}

	} /****************************************************************************************************************/


	inst.pkiprintf( "\n  -----------------------------------------------\n\n" );


	inst.pkiprintf( "\n" );

	if (g_oaLibraryCredits.size() != 0) {
		if (g_bShowLibraryCredits) {
			inst.pkiprintf( PK_COL_WHITE, "  The following libraries are included:\n" );
			inst.pkiprintf( "\n" );
			for (z=0;z<(int)g_oaLibraryCredits.size();z++) {
				inst.pkiprintf( PK_COL_WHITE, "  * " );
				if (g_oaLibraryCredits[ z ]->m_sName.length() != 0)
					ts = g_oaLibraryCredits[ z ]->m_sName;
				else
					ts = g_oaLibraryCredits[ z ]->m_sShort;
				inst.pkiprintf( PK_COL_YELLOW, "%s", ts.c_str() );

				if (g_oaLibraryCredits[ z ]->m_sVersion.length() != 0) {

					inst.pkiprintf( "," );
					if (ts.length() < 10)
						inst.pkiprintf( "%*s", 10-(int)ts.length(), "" );
					inst.pkiprintf( " %s", g_oaLibraryCredits[ z ]->m_sVersion.c_str() );

					if (g_oaLibraryCredits[ z ]->m_sLicense.length() != 0) {
						inst.pkiprintf( "," );
						if (g_oaLibraryCredits[ z ]->m_sVersion.length() < 25)
							inst.pkiprintf( "%*s", 25-(int)g_oaLibraryCredits[ z ]->m_sVersion.length(), "" );
						inst.pkiprintf( " License: %s", g_oaLibraryCredits[ z ]->m_sLicense.c_str() );
					}

				} else if (g_oaLibraryCredits[ z ]->m_sLicense.length() != 0) {

					inst.pkiprintf( "," );
					if (ts.length() < 37)
						inst.pkiprintf( "%*s", 37-(int)ts.length(), "" );

					inst.pkiprintf( " License: %s", g_oaLibraryCredits[ z ]->m_sLicense.c_str() );
				}

				inst.pkiprintf( "\n" );
				if (g_oaLibraryCredits[ z ]->m_sSource.length() != 0)
					inst.pkiprintf( "      %s\n", g_oaLibraryCredits[ z ]->m_sSource.c_str() );
				inst.pkiprintf( "\n" );
			}
			inst.pkiprintf( "\n" );
		} else
			inst.pkiprintf( "  To show a list of included libraries with their credits, add \"-credits\" to the command line.\n\n" );
	}


	#ifdef PK_USE_BLAS
		inst.pkiprintf( "\n" );
		inst.pkiprintf( PK_COL_WHITE, "  Prokyon was compiled with a BLAS/Lapack backend for Eigen.\n" );
		#ifdef PK_USE_BLAS_OPENBLAS
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "Detected OpenBLAS.\n" );
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "Configuration:    %s\n", openblas_get_config() );
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "Parallelization:  %d", openblas_get_parallel() );
			switch( openblas_get_parallel() ) {
				case 0:  inst.pkiprintf( " (no parallelization)" ); break;
				case 1:  inst.pkiprintf( " (platform-based parallelization)" ); break;
				case 2:  inst.pkiprintf( " (OpenMP parallelization)" ); break;
				default: inst.pkiprintf( " (unknown)" );
			}
			inst.pkiprintf( "\n" );
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "Num. of threads:  %d", openblas_get_num_threads() );
		#else
			inst.pkiprintf( PK_COL_WHITE, "  * " );
			inst.pkiprintf( "However, it is not OpenBLAS.\n" );
		#endif
		inst.pkiprintf( "\n\n\n" );
	#else
		inst.pkiprintf( "\n" );
		inst.pkiprintf( "  Prokyon is NOT using a BLAS/Lapack backend for Eigen.\n\n\n" );
	#endif
}










