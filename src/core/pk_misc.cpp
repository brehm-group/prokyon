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


#if defined(__linux__) || defined(__APPLE__)
	#include <unistd.h>
	#include <sys/resource.h>
	#include <sys/time.h>
#endif


#include <limits.h>
#include <time.h>




void WriteHeader() {

	bool b;
	struct tm *today;
	time_t ltime;
	char buf[256], host[256];
	const char *cwd;
	int z, ti;
	std::vector<std::string> tsa;
	std::string ts;



	pkprintf( "\n" );
	pkprintf( "-------------------------------------------------------------------------------------------\n" );
	pkprintf( "\n" );
	pkprintf( "\n" );


	pkprintf( PK_COL_WHITE, "  ##################################################################\n" );
	pkprintf( PK_COL_WHITE, "  ##       ______               _                                 ##\n" );
	pkprintf( PK_COL_WHITE, "  ##       | ___ \\             | |                                ##\n" );
	pkprintf( PK_COL_WHITE, "  ##       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ##\n" );
	pkprintf( PK_COL_WHITE, "  ##       |  __/ | '__| / _ \\ | |/ /| | | | / _ \\ | '_ \\         ##\n" );
	pkprintf( PK_COL_WHITE, "  ##       | |    | |   | (_) ||   < | |_| || (_) || | | |        ##\n" );
	pkprintf( PK_COL_WHITE, "  ##       |_|    |_|    \\___/ |_|\\_\\ \\__, | \\___/ |_| |_|        ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                   __/ |                      ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    On-the-fly Machine Learning   |___/                       ##\n" );
	pkprintf( PK_COL_WHITE, "  ##        Force Field Library                                   ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                              ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    https://prokyon-lib.org/                                  ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                              ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    (c) Hossam Elgabarty, Omid Shayestehpour,                 ##\n" );
	pkprintf( PK_COL_WHITE, "  ##        Robert Schade, Martin Brehm                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##        2024 - 2026                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##        Paderborn University, Germany                         ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                              ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    Free software under MIT license                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                              ##\n" );
	pkprintf( PK_COL_WHITE, "  ##################################################################\n" );


	pkprintf( "\n" );
	pkprintf( "\n" );

//>>>BETA
	pkprintf( PK_COL_WHITE, "  * " );
	if (g_bBetaMode)
		pkprintf( PK_COL_RED, "Beta features activated." );
	else
		pkprintf( PK_COL_YELLOW, "Beta features included." );
	pkprintf( "\n" );
//<<<BETA


	pkprintf( PK_COL_WHITE, "  * " );
	pkprintf( "Source code version: %s,", PK_SOURCE_VERSION );
	pkprintf( " compiled at " );
	pkprintf( "%s %s", __DATE__, __TIME__ );
	pkprintf( ".\n" );

	pkprintf( PK_COL_WHITE, "  * " );
	pkprintf( "Timelog: " );
	#ifdef PK_TIMING_LEVEL
		pkprintf( PK_COL_GREEN, "ON" );
	#else
		pkprintf( PK_COL_RED, "OFF" );
	#endif
	pkprintf( ",  Memlog: " );
	#ifdef PK_MEMLOG
		pkprintf( PK_COL_GREEN, "ON" );
	#else
		pkprintf( PK_COL_RED, "OFF" );
	#endif
	pkprintf( "\n" );

	//>>>>>>>>>>>>>>>  Features >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
	tsa.clear();
	#ifdef PK_MODEL_XFLARE
		tsa.push_back( "XFLARE" );
	#endif
	#ifdef PK_BUILD_PKTOOL
		tsa.push_back( "PKTOOL" );
	#endif

	if (tsa.size() != 0) {
		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "Enabled features:" );
		ti = 21;
		for (z=0;z<(int)tsa.size();z++) {
			if (tsa[z].length()+ti+2 > 88) {
				pkprintf( ",\n" );
				pkprintf( "%21s", "" );
				ti = 21;
			} else if (z != 0)
				pkprintf( "," );
			pkprintf( " %s", tsa[z].c_str() );
			ti += (int)tsa[z].length()+2;
		}
		pkprintf( "\n" );
	}
	//<<<<<<<<<<<<<<<  Features <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<


	//>>>>>>>>>>>>>>>  Libraries >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
	b = false;
	for (z=0;z<(int)g_oaLibraryCredits.size();z++)
		if (g_oaLibraryCredits[z]->m_sShort.length() != 0)
			b = true;
	if (b) {
		b = false;
		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "Libraries:" );
		ti = 14;
		for (z=0;z<(int)g_oaLibraryCredits.size();z++) {
			if (g_oaLibraryCredits[z]->m_sShort.length() == 0)
				continue;
			if (g_oaLibraryCredits[z]->m_sShort.length()+ti+2 > 88) {
				if (b)
					pkprintf( "," );
				pkprintf( "\n" );
				pkprintf( "%14s", "" );
				ti = 14;
			} else if (b)
				pkprintf( "," );
			pkprintf( " %s", g_oaLibraryCredits[z]->m_sShort.c_str() );
			ti += (int)g_oaLibraryCredits[z]->m_sShort.length()+2;
			b = true;
		}
		pkprintf( "\n" );
	}
	//<<<<<<<<<<<<<<<  Libraries <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

	#ifdef _MSC_VER // Windows: Microsoft Visual Studio
		unsigned long tul = 256;
		if (!GetComputerNameA( host, &tul ))
			host[0] = 0;
		cwd = _getcwd(NULL,1024);
	#elif defined(__linux__) || defined(__APPLE__) // Linux
		if (gethostname( host, 256 ) != 0)
			host[0] = 0;
		cwd = getcwd( NULL, 1024 );
	#else // Unknown environment
		host[0] = 0;
		cwd = NULL;
	#endif

	if (strlen( g_sExeName ) != 0) {
		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "Executable name: \"%s\"\n", g_sExeName );
	}

	pkprintf( PK_COL_WHITE, "  * " );

	if (g_fStreamOut == NULL)
		pkprintf( "Messages suppressed" );
	else if (!IsTTY(g_fStreamOut))
		pkprintf( "Messages are redirected" );
	else if (g_fStreamOut == stdout)
		pkprintf( "Messages to stdout" );
	else if (g_fStreamOut == stderr)
		pkprintf( "Messages to stderr" );
	else
		pkprintf( "Messages to unknown" );

	if (g_fStreamError == NULL)
		pkprintf( ", Errors suppressed" );
	else if (!IsTTY(g_fStreamError))
		pkprintf( ", Errors are redirected" );
	else if (g_fStreamError == stdout)
		pkprintf( ", Errors to stdout" );
	else if (g_fStreamError == stderr)
		pkprintf( ", Errors to stderr" );
	else
		pkprintf( ", Errors to unknown" );

	if (IsTTY( stdin ))
		pkprintf( ", Input from stdin" );
	else
		pkprintf( ", Input is redirected" );

	pkprintf( "\n" );


	time( &ltime );
	today = localtime( &ltime );
	strcpy( buf, asctime(today) );
	buf[strlen(buf)-1] = 0;
	pkprintf( PK_COL_WHITE, "  * " );

	if (host[0] != 0)
		pkprintf( "Running on %s at %s", host, buf );
	else
		pkprintf( "Running at %s", buf );

	#if defined(__linux__) || defined(__APPLE__)
		pkprintf( " (PID %d)\n", getpid() );
	#elif defined(_MSC_VER)
		pkprintf( " (PID %d)\n", GetCurrentProcessId() );
	#else
		pkprintf( "\n" );
	#endif


	if (cwd != NULL) {
		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "Running in %s\n", cwd );
	}

	pkprintf( "\n    -----------------------------------------------\n\n" );

	pkprintf( "    Technical information:\n\n" );


	{ /*********   Compiler   **********************************************************************************/

		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "Compiler:     " );
		#if defined(__VERSION) || defined(__GNUC__) || defined(_MSC_VER) || defined(__clang__) || defined(__llvm__) || defined(__INTEL_COMPILER)
			b = false;
			#ifdef __llvm__
				if (b)
					pkprintf( "," );
				pkprintf( " LLVM" );
				b = true;
			#endif
			#ifdef __INTEL_COMPILER
				pkprintf( " Intel Compiler \"%s\"", TOSTRING(__INTEL_COMPILER) );
			#elif defined( __clang__ )
				if (b)
					pkprintf( "," );
				#if defined(__clang_major__) && defined(__clang_minor__) && defined(__clang_patchlevel__)
					pkprintf( " CLANG %d.%d.%d", __clang_major__, __clang_minor__, __clang_patchlevel__ );
				#elif defined(__clang_version__)
					pkprintf( " CLANG \"%s\"", __clang_version__ );
				#else
					pkprintf( " CLANG" );
				#endif
				b = true;
			#elif defined( __GNUC__ )
				if (b)
					pkprintf( "," );
				#ifdef __MINGW32__
					pkprintf( " MinGW GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__ );
				#else
					pkprintf( " GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__ );
				#endif
				b = true;
			#endif
			#ifdef _MSC_VER
				if (b)
					pkprintf( "," );
				pkprintf( " MSVC++ " );
				// See  https://github.com/microsoft/STL/wiki/Macro-_MSVC_STL_UPDATE
				// or   https://docs.microsoft.com/de-de/cpp/preprocessor/predefined-macros?view=vs-2019
				// or   https://learn.microsoft.com/vi-vn/cpp/overview/compiler-versions?view=msvc-170
				switch( _MSC_VER ) {
					case 1952: pkprintf( "18.x, VS 2026" ); break;
					case 1951: pkprintf( "18.1-18.6, VS 2026" ); break;
					case 1950: pkprintf( "18.0, VS 2026" ); break;
					case 1944: pkprintf( "17.14, VS 2022" ); break;
					case 1943: pkprintf( "17.13, VS 2022" ); break;
					case 1942: pkprintf( "17.12, VS 2022" ); break;
					case 1941: pkprintf( "17.11, VS 2022" ); break;
					case 1940: pkprintf( "17.10, VS 2022" ); break;
					case 1939: pkprintf( "17.9, VS 2022" ); break;
					case 1938: pkprintf( "17.8, VS 2022" ); break;
					case 1937: pkprintf( "17.7, VS 2022" ); break;
					case 1936: pkprintf( "17.6, VS 2022" ); break;
					case 1935: pkprintf( "17.5, VS 2022" ); break;
					case 1934: pkprintf( "17.4, VS 2022" ); break;
					case 1933: pkprintf( "17.3, VS 2022" ); break;
					case 1932: pkprintf( "17.2, VS 2022" ); break;
					case 1931: pkprintf( "17.1, VS 2022" ); break;
					case 1930: pkprintf( "17.0, VS 2022" ); break;
					case 1929: pkprintf( "16.10, VS 2019" ); break;
					case 1928: pkprintf( "16.8/16.9, VS 2019" ); break;
					case 1927: pkprintf( "16.7, VS 2019" ); break;
					case 1926: pkprintf( "16.6, VS 2019" ); break;
					case 1925: pkprintf( "16.5, VS 2019" ); break;
					case 1924: pkprintf( "16.4, VS 2019" ); break;
					case 1923: pkprintf( "16.3, VS 2019" ); break;
					case 1922: pkprintf( "16.2, VS 2019" ); break;
					case 1921: pkprintf( "16.1, VS 2019" ); break;
					case 1920: pkprintf( "16.0, VS 2019" ); break;
					case 1916: pkprintf( "15.9, VS 2017" ); break;
					case 1915: pkprintf( "15.8, VS 2017" ); break;
					case 1914: pkprintf( "15.7, VS 2017" ); break;
					case 1913: pkprintf( "15.6, VS 2017" ); break;
					case 1912: pkprintf( "15.5, VS 2017" ); break;
					case 1911: pkprintf( "15.3, VS 2017" ); break;
					case 1910: pkprintf( "15.1, VS 2017" ); break;
					case 1900: pkprintf( "14.0, VS 2015" ); break;
					case 1800: pkprintf( "12.0, VS 2013" ); break;
					case 1700: pkprintf( "11.0, VS 2012" ); break;
					case 1600: pkprintf( "10.0, VS 2010" ); break;
					case 1500: pkprintf( "9.0, VS 2008" );  break;
					case 1400: pkprintf( "8.0, VS 2005" );  break;
					case 1310: pkprintf( "7.1, VS 2003" );  break;
					case 1300: pkprintf( "7.0" );           break;
					case 1200: pkprintf( "6.0" );           break;
					case 1100: pkprintf( "5.0" );           break;
					default:   pkprintf( "%d", _MSC_VER );  break;
				}
				#ifdef _MSC_FULL_VER
					pkprintf( " (%d)", _MSC_FULL_VER );
				#endif
				b = true;
			#endif
			#ifdef __VERSION__
				if (b)
					pkprintf( "," );
				pkprintf( " \"%s\"" ,__VERSION__ );
				b = true;
			#endif
		#else
			pkprintf( "Unknown" );
		#endif

		#ifdef __APPLE__
			pkprintf( ", Apple" );
		#endif

		#ifdef __ANDROID__
			pkprintf( ", Android" );
		#endif

		#ifdef _WIN64
			pkprintf( ", Win64" );
		#elif defined(_WIN32)
			pkprintf( ", Win32" );
		#endif

		#ifdef __linux__
			pkprintf( ", Linux" );
		#elif defined(__UNIX__) || defined(__unix__)
			pkprintf( ", Unix" );
		#elif defined(__POSIX__) || defined(__posix__)
			pkprintf( ", Posix compliant" );
		#endif

		#ifdef NDEBUG
			pkprintf( ", NDEBUG" );
		//#else
		//	pkprintf( ", DEBUG" );
		#endif

		#ifdef __cplusplus
			pkprintf( ", __cplusplus=%s", TOSTRING(__cplusplus) );
		#endif

		pkprintf( "\n" );

	} /****************************************************************************************************************/


	{ /*********   Compile Host   **********************************************************************************/

		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "Compile host:  " );

		// Source: https://sourceforge.net/p/predef/wiki/Architectures/
		//         https://stackoverflow.com/questions/152016/detecting-cpu-architecture-compile-time
		#if defined(__x86_64__) || defined(_M_X64) || defined(__x86_64) || defined(_M_AMD64) || defined(__amd64__) || defined(__amd64)
			pkprintf( "x86_64" );
		#elif defined(i386) || defined(__i386__) || defined(__i386) || defined(_M_IX86) || defined(__X86__) || defined(_X86_) || defined(__I86__) || defined(_M_I86)
			pkprintf( "x86_32" );
		#elif defined(__ia64__) || defined(_IA64) || defined(__IA64__) || defined(__ia64) || defined(_M_IA64) || defined(__itanium__)
			pkprintf( "IA64" );
		#elif defined(__ARM_ARCH_2__)
			pkprintf( "ARM2" );
		#elif defined(__ARM_ARCH_3__) || defined(__ARM_ARCH_3M__)
			pkprintf( "ARM3" );
		#elif defined(__ARM_ARCH_4T__) || defined(__TARGET_ARM_4T)
			pkprintf( "ARM4T" );
		#elif defined(__ARM_ARCH_5_) || defined(__ARM_ARCH_5E_) || defined(__ARM_ARCH_5__) || defined(__ARM_ARCH_5E__)
			pkprintf( "ARM5" );
		#elif defined(__ARM_ARCH_5T__) || defined(__ARM_ARCH_5TE__) || defined(__ARM_ARCH_5TEJ__)
			pkprintf( "ARM5T" );
		#elif defined(__ARM_ARCH_6__) || defined(__ARM_ARCH_6J__) || defined(__ARM_ARCH_6K__) || defined(__ARM_ARCH_6Z__) || defined(__ARM_ARCH_6ZK__)
			pkprintf( "ARM6" );
		#elif defined(__ARM_ARCH_6T2_) || defined(__ARM_ARCH_6T2__)
			pkprintf( "ARM6T2" );
		#elif defined(__ARM_ARCH_7__)
			pkprintf( "ARM7" );
		#elif defined(__ARM_ARCH_7A__)
			pkprintf( "ARM7A" );
		#elif defined(__ARM_ARCH_7R__)
			pkprintf( "ARM7R" );
		#elif defined(__ARM_ARCH_7M__)
			pkprintf( "ARM7M" );
		#elif defined(__ARM_ARCH_7S__)
			pkprintf( "ARM7S" );
		#elif defined(__ARM_ARCH_8__)
			pkprintf( "ARM8" );
		#elif defined(__aarch64__) || defined(_M_ARM64)
			pkprintf( "ARM64" );
		#elif defined(mips) || defined(__mips__) || defined(__mips)
			pkprintf( "MIPS" );
		#elif defined(__sh__)
			pkprintf( "SuperH" );
		#elif defined(__PPC64__) || defined(__ppc64__) || defined(_ARCH_PPC64) || defined(__powerpc64__)
			pkprintf( "PowerPC64" );
		#elif defined(__powerpc) || defined(__powerpc__) || defined(__POWERPC__) || defined(__ppc__) || defined(__PPC__) || defined(_ARCH_PPC) || defined(_M_PPC)
			pkprintf( "PowerPC" );
		#elif defined(__sparc__) || defined(__sparc)
			pkprintf( "Sparc" );
		#elif defined(__m68k__)
			pkprintf( "M68K" );
		#else
			pkprintf( "Unknown" );
		#endif

		#if defined(__LITTLE_ENDIAN__) || defined (_LITTLE_ENDIAN)
			pkprintf( ", Little Endian" );
		#endif

		#if defined(__BIG_ENDIAN__) || defined (_BIG_ENDIAN)
			pkprintf( ", Big Endian" );
		#endif

		#if defined(__CHAR_UNSIGNED__) || defined(_CHAR_UNSIGNED)
			pkprintf( ", CHAR_UNSIGNED" );
		#endif

		#ifdef CHAR_BIT
			pkprintf( ", char=%dbits", CHAR_BIT );
		#endif

		pkprintf( ", int=" PK_PF_ST "b", sizeof(int) );

		pkprintf( ", long=" PK_PF_ST "b", sizeof(long) );

		#if !defined(_MSC_VER) || (_MSC_VER >= 1900)
			pkprintf( ", ll=" PK_PF_ST "b", sizeof(long long) );
		#endif

		pkprintf( ", addr=" PK_PF_ST "b", sizeof(void*) );

		{
			volatile unsigned int l, *lp;
			volatile unsigned char *ca, *cb, *cc, *cd;

			l = 0x01020304;
			lp = &l;
			ca = (unsigned char*)lp;
			cb = ca+1;
			cc = ca+2;
			cd = ca+3;
			pkprintf( ", 0x01020304=%X,%X,%X,%X", *ca, *cb, *cc, *cd );
		}

		pkprintf( ".\n" );

	} /****************************************************************************************************************/

	
	{ /*********   Compile Flags   **********************************************************************************/

		b = false;

		#if defined(__MMX__) || defined(__MMX_WITH_SSE__)
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "MMX" );
		#endif

		#if defined(__SSE__) || defined(__SSE_MATH__)
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "SSE" );
		#endif

		#if defined(__SSE2__) || defined(__SSE2_MATH__)
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "SSE2" );
		#endif

		#ifdef __SSE3__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "SSE3" );
		#endif

		#ifdef __SSSE3__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "SSSE3" );
		#endif

		#ifdef __SSE4_1__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "SSE4.1" );
		#endif

		#ifdef __SSE4_2__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "SSE4.2" );
		#endif

		#ifdef __SSE4A__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "SSE4A" );
		#endif

		#ifdef __POPCNT__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "POPCNT" );
		#endif

		#ifdef __AES__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "AES" );
		#endif

		#ifdef __FMA__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "FMA3" );
		#endif

		#ifdef __FMA4__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "FMA4" );
		#endif

		#ifdef __AVX__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "AVX" );
		#endif

		#ifdef __AVX2__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "AVX2" );
		#endif

		#if defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512CD__) || defined(__AVX512DQ__) || defined(__AVX512VL__)
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "AVX512" );
		#endif

		#ifdef __SHA__
			if (!b) { pkprintf( PK_COL_WHITE, "  * " ); pkprintf( "Compile flags: " ); b = true; } else pkprintf( ", " );
			pkprintf( "SHA" );
		#endif

		if (b)
			pkprintf( "\n" );

	} /****************************************************************************************************************/


	{ /*********   Local Machine   **********************************************************************************/

		tsa.clear();
		DumpCPUInfo( tsa, false );
		if (tsa.size() != 0) {
			pkprintf( PK_COL_WHITE, "  * " );
			for (z=0;z<(int)tsa.size();z++) {
				if (z == 0)
					pkprintf( "Local machine: " );
				else
					pkprintf( "                   " );
				pkprintf( "%s\n", tsa[z].c_str() );
			}
		} else {
			pkprintf( PK_COL_WHITE, "  * " );
			pkprintf( "Local machine: Unknown\n" );
		}

	} /****************************************************************************************************************/


	{ /*********   Operating System   **********************************************************************************/

		DumpOSInfo( buf );
		if (strlen(buf) != 0) {
			pkprintf( PK_COL_WHITE, "  * " );
			pkprintf( "Op. System:    %s\n", buf );
		}

	} /****************************************************************************************************************/


	{ /*********   Physical Memory   **********************************************************************************/

		DumpMemoryInfo( buf );
		if (strlen(buf) != 0) {
			pkprintf( PK_COL_WHITE, "  * " );
			pkprintf( "Phys. Memory:  %s\n", buf );
		}

	} /****************************************************************************************************************/


	{ /*********   Stack   **********************************************************************************/

		DumpStackInfo( buf );
		if (strlen(buf) != 0) {
			pkprintf( PK_COL_WHITE, "  * " );
			pkprintf( "Stack size:    %s\n", buf );
		}

	} /****************************************************************************************************************/

	pkprintf( "\n    -----------------------------------------------\n\n" );

	pkprintf( "    Parallelization:\n\n" );

	#ifdef PK_USE_OMP
		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "OpenMP is " );
		pkprintf( PK_COL_GREEN, "enabled" );
		pkprintf( " in the source code.\n" );
	#else
		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "OpenMP is " );
		pkprintf( PK_COL_RED, "disabled" );
		pkprintf( " in the source code.\n" );
	#endif

    #ifdef _OPENMP
		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "OpenMP is " );
		pkprintf( PK_COL_GREEN, "enabled" );
		pkprintf( " in the compiler.\n" );
	#else
		pkprintf( PK_COL_WHITE, "  * " );
		pkprintf( "OpenMP is " );
		pkprintf( PK_COL_RED, "disabled" );
		pkprintf( " in the compiler.\n" );
	#endif

	pkprintf( "\n" );

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		pkprintf( PK_COL_WHITE, "    --> " );
		pkprintf( PK_COL_GREEN, "Will use OpenMP, max_threads=%d.\n", omp_get_max_threads() );
	#else
		pkprintf( PK_COL_WHITE, "    --> " );
		pkprintf( PK_COL_RED, "Will not use OpenMP.\n" );
	#endif

	/****************************************************************************************************************/

	pkprintf( "\n    -----------------------------------------------\n\n" );


	pkprintf( "\n" );

	if (g_oaLibraryCredits.size() != 0) {
		if (g_bShowLibraryCredits) {
			pkprintf( PK_COL_WHITE, "  The following libraries are included:\n" );
			pkprintf( "\n" );
			for (z=0;z<(int)g_oaLibraryCredits.size();z++) {
				pkprintf( PK_COL_WHITE, "  * " );
				if (g_oaLibraryCredits[z]->m_sName.length() != 0)
					ts = g_oaLibraryCredits[z]->m_sName;
				else 
					ts = g_oaLibraryCredits[z]->m_sShort;
				pkprintf( PK_COL_YELLOW, "%s", ts.c_str() );

				if (g_oaLibraryCredits[z]->m_sVersion.length() != 0) {

					pkprintf( "," );
					if (ts.length() < 10)
						pkprintf( "%*s", 10-(int)ts.length(), "" );
					pkprintf( " %s", g_oaLibraryCredits[z]->m_sVersion.c_str() );

					if (g_oaLibraryCredits[z]->m_sLicense.length() != 0) {
						pkprintf( "," );
						if (g_oaLibraryCredits[z]->m_sVersion.length() < 25)
							pkprintf( "%*s", 25-(int)g_oaLibraryCredits[z]->m_sVersion.length(), "" );
						pkprintf( " License: %s", g_oaLibraryCredits[z]->m_sLicense.c_str() );
					}

				} else if (g_oaLibraryCredits[z]->m_sLicense.length() != 0) {

					pkprintf( "," );
					if (ts.length() < 37)
						pkprintf( "%*s", 37-(int)ts.length(), "" );

					pkprintf( " License: %s", g_oaLibraryCredits[z]->m_sLicense.c_str() );
				}

				pkprintf( "\n" );
				if (g_oaLibraryCredits[z]->m_sSource.length() != 0)
					pkprintf( "      %s\n", g_oaLibraryCredits[z]->m_sSource.c_str() );
				pkprintf( "\n" );
			}
			pkprintf( "\n" );
		} else
			pkprintf( "  To show a list of included libraries with their credits, add \"-credits\" to the command line.\n\n" );
	}
}










