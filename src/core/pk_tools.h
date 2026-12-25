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
######    (c) Omid Shayestehpour, Hossam Elgabarty,                 ######
######        Robert Schade, Christian Dressler, Martin Brehm       ######
######        2024 - 2026                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software under MIT license                           ######
######                                                              ######
########################################################################*/


//>>>HEADER


#ifndef INC__PK_TOOLS_H
#define INC__PK_TOOLS_H


// This file must always be the first include
#include "../pk_config.h"

#include <cstdarg>
#include <float.h>
#include <math.h>
#include <new>
#include <queue>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <string.h>
#include <vector>


#ifdef __linux__
	#include <sys/mman.h>
#endif



class CPKVector3;
class CPKMemFile;
class CPKOutputLineBuffer;



#define ANGSTROM_TO_LENGTH_AU    (1.88972612545)
#define LENGTH_AU_TO_ANGSTROM    (0.52917721067)
#define LEN_AU2PM                (52.917721092)

#define FS_TO_TIME_AU            (41.341373336561)
#define TIME_AU_TO_FS            (0.02418884326505)

#define HARTREE_TO_JOULE         (4.3597482e-18)     // In J Hartree^-1

#define BOLTZMANN_CONST          (1.38064852e-23)    // In J K^-1

#define UNIVERSAL_GAS_CONST      (8.31446261815324)  // In J mol^-1 K^-1

#define ATOMIC_MASS_UNIT         (1.660539040e-27)   // CODATA 2010, Atomic mass unit in kg

#define CONST_AVOGADRO           (6.02214085774E23)  // Avogadro's number in mol^-1

#define ENER_HARTREE2KJMOL       (2625.4995)         // In kJ mol^-1 Hartree^-1
#define ENER_HARTREE2KCALMOL     (627.509)
#define ENER_HARTREE2EV          (27.2107)

#define ENER_EV2KJMOL            (96.48533212)       // In kJ mol^-1 eV^-1 (e * N_A)
#define ENER_KCAL2KJ             (4.184)             // In kJ kcal^-1


#define PK_PL_SILENT          0
#define PK_PL_LOW             1
#define PK_PL_MEDIUM          2
#define PK_PL_HIGH            3
#define PK_PL_DEBUG           4



#define PK_SUCCESS                     0
#define PK_ERR_UNKNOWN                -1
#define PK_ERR_GENERIC                -2
#define PK_ERR_INVALID_CALL           -3
#define PK_ERR_INVALID_PARAMETER      -4
#define PK_ERR_NOT_IMPLEMENTED        -5
#define PK_ERR_NOT_SUPPORTED          -6
#define PK_ERR_INTERNAL               -7
#define PK_ERR_OUT_OF_MEMORY          -8
#define PK_ERR_FILE_NOT_FOUND         -9
#define PK_ERR_ACCESS_DENIED         -10
#define PK_ERR_INVALID_FILE_FORMAT   -11
#define PK_ERR_BUFFER_TOO_SMALL      -12
#define PK_ERR_END_OF_FILE           -13




inline const char* PK_GetErrorIDString( int ret ) {
	switch( ret ) {
		case PK_SUCCESS:                  return "SUCCESS";
		case PK_ERR_GENERIC:              return "ERR_GENERIC";
		case PK_ERR_INVALID_CALL:         return "ERR_INVALID_CALL";
		case PK_ERR_INVALID_PARAMETER:    return "ERR_INVALID_PARAMETER";
		case PK_ERR_NOT_IMPLEMENTED:      return "ERR_NOT_IMPLEMENTED";
		case PK_ERR_NOT_SUPPORTED:        return "ERR_NOT_SUPPORTED";
		case PK_ERR_INTERNAL:             return "ERR_INTERNAL";
		case PK_ERR_OUT_OF_MEMORY:        return "ERR_OUT_OF_MEMORY";
		case PK_ERR_FILE_NOT_FOUND:       return "ERR_FILE_NOT_FOUND";
		case PK_ERR_ACCESS_DENIED:        return "ERR_ACCESS_DENIED";
		case PK_ERR_INVALID_FILE_FORMAT:  return "ERR_INVALID_FILE_FORMAT";
		case PK_ERR_END_OF_FILE:          return "ERR_END_OF_FILE";
		case PK_ERR_BUFFER_TOO_SMALL:     return "ERR_BUFFER_TOO_SMALL";
		case PK_ERR_UNKNOWN: default:     return "ERR_UNKNOWN";
	}
}




#ifndef UNUSED
	#define UNUSED(a) (void)a
#endif



#if defined(PK_USE_OMP) && defined(_OPENMP)

	#define PK_PRAGMA_OMP(X) _Pragma( X )

	#if (defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 12)) || (_OPENMP >= 202011)
		// New syntax
		#define PK_PRAGMA_OMP_PRIMARY _Pragma( "omp masked" )
	#else
		// Deprecated since OpenMP 5.1
		#define PK_PRAGMA_OMP_PRIMARY _Pragma( "omp master" )
	#endif

#else

	#define PK_PRAGMA_OMP(X)
	#define PK_PRAGMA_OMP_PRIMARY

#endif




#ifdef PK_STD_MATH // Recent compiler
	#include <cmath>
	#define mypow( X, Y ) (std::pow( (X), (Y) ))
	#define myabs( a )    (std::abs( (a) ))
#else // Old compiler
	#define mypow( X, Y ) (pow( (double)(X), (double)(Y) ))
	#define myabs( a )    (abs( (a) ))
#endif


#ifndef M_LOG2E
  #define M_LOG2E (1.44269504088896340736) // log2(e)
#endif



// PK_INT_TYPE is the signed Integer type used in Prokyon.
// PK_PF_I should be the printf format string for this type.
// PK_UINT_TYPE is the unsigned Integer type used in Prokyon.
// PK_PF_UI should be the printf format string for this type.
// PK_INT_LONGLONG should be defined if the compiler knows "long long".
//   Note: early versions of Microsoft Visual C++ don't have "long long"...
// PK_PF_ST should be the printf format string for what std::vector::size() returns (typically "size_t").
#ifdef _MSC_VER

	#if ((_MSC_VER >= 1900) && _WIN64)

		#define PK_INT_LONGLONG
		#define PK_INT_TYPE              long long
		#define PK_UINT_TYPE    unsigned long long
		#define PK_INT64_TYPE            long long
		#define PK_UINT64_TYPE  unsigned long long

		#define PK_PF_I        "%lld"
		#define PK_PF_UI       "%llu"
		#define PK_PF_I64      "%lld"
		#define PK_PF_UI64     "%llu"
		#define PK_PF_ST       "%llu"
		#define PK_PFN_I(X)    "%" TOSTRING(X) "lld"
		#define PK_PFN_UI(X)   "%" TOSTRING(X) "llu"
		#define PK_PFN_I64(X)  "%" TOSTRING(X) "lld"
		#define PK_PFN_UI64(X) "%" TOSTRING(X) "llu"
		#define PK_PFN_ST(X)   "%" TOSTRING(X) "llu"

		#define PK_CN_I64(X)  X ## i64
		#define PK_CN_UI64(X) X ## ui64

	#else

		#define PK_INT_TYPE              int
		#define PK_UINT_TYPE    unsigned int
		#define PK_INT64_TYPE            __int64
		#define PK_UINT64_TYPE  unsigned __int64

		#define PK_PF_I        "%d"
		#define PK_PF_UI       "%u"
		#define PK_PF_I64      "%I64d"
		#define PK_PF_UI64     "%I64u"
		#define PK_PF_ST       "%lu"
		#define PK_PFN_I(X)    "%" TOSTRING(X) "d"
		#define PK_PFN_UI(X)   "%" TOSTRING(X) "u"
		#define PK_PFN_I64(X)  "%" TOSTRING(X) "I64d"
		#define PK_PFN_UI64(X) "%" TOSTRING(X) "I64u"
		#define PK_PFN_ST(X)   "%" TOSTRING(X) "lu"

		#define PK_CN_I64(X)  X ## ll
		#define PK_CN_UI64(X) X ## ull

		#define atoll(X) _atoi64(X) // 64 bit atoi()

	#endif

#else

	#define PK_INT_LONGLONG
	#define PK_INT_TYPE              long long
	#define PK_UINT_TYPE    unsigned long long
	#define PK_INT64_TYPE            long long
	#define PK_UINT64_TYPE  unsigned long long

	#define PK_PF_I        "%lld"
	#define PK_PF_UI       "%llu"
	#define PK_PF_I64      "%lld"
	#define PK_PF_UI64     "%llu"
	#define PK_PF_ST       "%lu"
	#define PK_PFN_I(X)    "%" TOSTRING(X) "lld"
	#define PK_PFN_UI(X)   "%" TOSTRING(X) "llu"
	#define PK_PFN_I64(X)  "%" TOSTRING(X) "lld"
	#define PK_PFN_UI64(X) "%" TOSTRING(X) "llu"
	#define PK_PFN_ST(X)   "%" TOSTRING(X) "lu"

	#define PK_CN_I64(X)  X ## ll
	#define PK_CN_UI64(X) X ## ull

#endif



#ifdef __GNUC__
	#define MY_PRETTY_FUNCTION " in ", __PRETTY_FUNCTION__
#elif defined(_MSC_VER) && (_MSC_VER < 1900)
	#define MY_PRETTY_FUNCTION "", ""
#else
	#define MY_PRETTY_FUNCTION " in ", __func__
#endif


#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)



extern int g_iPKPrintLevel;
extern FILE *g_fPKLog;
extern bool g_bNoConsoleColor;
extern bool g_bNoConsoleErrColor;
extern bool g_bNoConsoleWarnColor;
extern int g_iColorIntensity; // 1 = bright, 2 = dim

extern bool g_bShowLibraryCredits;

extern FILE *g_fStreamOut;
extern void (*g_pFuncOut)( const char *s, va_list args );
extern bool g_bTTYOut;

extern FILE *g_fStreamError;
extern void (*g_pFuncError)( const char *s, va_list args );
extern bool g_bTTYError;

extern FILE *g_fStreamWarning;
extern void (*g_pFuncWarning)( const char *s, va_list args );
extern bool g_bTTYWarning;

extern char g_sExeName[ 512 ];
extern char g_sExeNameShort[ 512 ];

extern bool g_bUseOutLineBuf;
extern CPKOutputLineBuffer *g_pOutLineBuf_Info;
extern CPKOutputLineBuffer *g_pOutLineBuf_Warning;
extern CPKOutputLineBuffer *g_pOutLineBuf_Error;


//>>>BETA
extern bool g_bBetaMode;
//<<<BETA



#ifdef PK_USE_CONSOLECOLOR
	#ifdef _MSC_VER
		extern void *g_hConsole;
		extern void *g_hConsoleErr;
		extern void *g_hConsoleWarn;
	#endif
#endif



std::string FormatReal_Crop( double val, int prec );

std::string FormatReal_Crop( double val, int width, int prec );

std::string FormatReal_Crop_TrailingSpace( double val, int width, int prec );

bool FileExists( const char *s );

void FreeFileName( const char *s );

FILE* OpenFileWrite( const char *buf, bool text = false, std::string *out = NULL );

int RenameFileReplace( const char *src, const char *dest );

int StringReplaceAll( std::string & str, const std::string & from, const std::string & to );

void PK_InstallSignalHandler();

void WriteRevisionInfo();

void CheckSourceVersion();

bool IsValidFloat( const char *s );

bool IsValidUnsigned( const char *s );

bool IsValidInteger( const char *s );

std::string FormatBytes( double i );

std::string FormatBytesShort( double i );

bool IsTTY( FILE *f );

bool ArrayCheckFinite( const std::vector<double> & fa );

bool ArrayCheckFinite( const std::vector<CPKVector3> & va );

double ArrayAbsMax( const std::vector<double> & fa );

double ArrayAbsMax( const std::vector<CPKVector3> & va );



enum PK_CONSOLE_COLOR {
	PK_COL_BLACK = 0,
	PK_COL_DIM_RED,
	PK_COL_DIM_GREEN,
	PK_COL_DIM_YELLOW,
	PK_COL_DIM_BLUE,
	PK_COL_DIM_PINK,
	PK_COL_DIM_CYAN,
	PK_COL_NORMAL,
	PK_COL_GREY,
	PK_COL_RED,
	PK_COL_GREEN,
	PK_COL_YELLOW,
	PK_COL_BLUE,
	PK_COL_PINK,
	PK_COL_CYAN,
	PK_COL_WHITE
};


void InitColor();

void TestColor();

void TextColor( PK_CONSOLE_COLOR col );

void TextNormal();

void TextColorErr( PK_CONSOLE_COLOR col=PK_COL_RED );

void TextNormalErr();

void TextColorWarn( PK_CONSOLE_COLOR col=PK_COL_PINK );

void TextNormalWarn();



#define PKABORT { pkprintf_err( "Abort at %s:%d%s%s.\n\n",  __FILE__, __LINE__, MY_PRETTY_FUNCTION ); abort(); }



// Instead of    var = new double[ 17 ];
// write         PK_NEW_ARRAY( var, double, 17 );
#define PK_NEW_ARRAY( __TARGET, __TYPE, __COUNT ) {                                     \
	if ((__COUNT) > 0)                                                                  \
		try { __TARGET = new __TYPE[ __COUNT ](); } catch(...) { __TARGET = NULL; }     \
	else                                                                                \
		__TARGET = NULL;                                                                \
	if (__TARGET == NULL) {                                                             \
		pkprintf_err( "\nError: Could not allocate %s of memory (" PK_PF_ST " x " PK_PF_ST " bytes).\n\
       ( %s = new %s[ %s ](); )\n\n",                                                   \
			FormatBytes( (double)sizeof(__TYPE)*(__COUNT) ).c_str(),                    \
			(size_t)(__COUNT),                                                          \
			sizeof(__TYPE),                                                             \
			TOSTRING(__TARGET),                                                         \
			TOSTRING(__TYPE),                                                           \
			TOSTRING(__COUNT)                                                           \
		);                                                                              \
		PKABORT;                                                                        \
	}                                                                                   \
}



// Instead of    var = (void*)new double[ 17 ];
// write         PK_NEW_ARRAY_CASR( var, double, void*, 17 );
#define PK_NEW_ARRAY_CAST( __TARGET, __TYPE, __CAST, __COUNT ) {                        \
	if ((__COUNT) > 0)                                                                  \
		try { __TARGET = (__CAST)new __TYPE[ __COUNT ](); } catch(...) { __TARGET = NULL; } \
	else                                                                                \
		__TARGET = NULL;                                                                \
	if (__TARGET == NULL) {                                                             \
		pkprintf_err( "\nError: Could not allocate %s of memory (" PK_PF_ST " x " PK_PF_ST " bytes).\n\
       ( %s = (%s)new %s[ %s ](); )\n\n",                                               \
			FormatBytes( (double)sizeof(__TYPE)*(__COUNT) ).c_str(),                    \
			(size_t)(__COUNT),                                                          \
			sizeof(__TYPE),                                                             \
			TOSTRING(__TARGET),                                                         \
			TOSTRING(__CAST),                                                           \
			TOSTRING(__TYPE),                                                           \
			TOSTRING(__COUNT)                                                           \
		);                                                                              \
		PKABORT;                                                                        \
	}                                                                                   \
}



#ifdef __GNUG__ // Variadic Argument Type Checking of GCC

	int pkprintf(         int level,                        const char *s, ... )      __attribute__ (( format( printf, 2, 3 ) ));
	int pkprintf(                                           const char *s, ... )      __attribute__ (( format( printf, 1, 2 ) ));
	int pkprintf_onlylog(                                   const char *s, ... )      __attribute__ (( format( printf, 1, 2 ) ));

//	int pkprintf(         int level, PK_CONSOLE_COLOR col,  const char *s, ... )      __attribute__ (( format( printf, 3, 4 ) ));
	int pkprintf(                    PK_CONSOLE_COLOR col,  const char *s, ... )      __attribute__ (( format( printf, 2, 3 ) ));

	int pkprintf_err(                                       const char *s, ... )      __attribute__ (( format( printf, 1, 2 ) ));
	int pkprintf_err(                PK_CONSOLE_COLOR col,  const char *s, ... )      __attribute__ (( format( printf, 2, 3 ) ));

	int pkprintf_warn(                                      const char *s, ... )      __attribute__ (( format( printf, 1, 2 ) ));
	int pkprintf_warn(               PK_CONSOLE_COLOR col,  const char *s, ... )      __attribute__ (( format( printf, 2, 3 ) ));

	int pkprintf_or_file( int level,             FILE *a,   const char *s, ... )      __attribute__ (( format( printf, 3, 4 ) ));
	int pkprintf_or_file(                        FILE *a,   const char *s, ... )      __attribute__ (( format( printf, 2, 3 ) ));

	int pkprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,   const char *s, ... )      __attribute__ (( format( printf, 3, 4 ) ));

	int fprintf_tab( FILE *a, int t, const char *s, ... )                             __attribute__ (( format( printf, 3, 4 ) ));

	int pk_sprintf_to( std::string & str, const char *s, ... )                        __attribute__ (( format( printf, 2, 3 ) ));

	std::string pk_sprintf( const char *s, ... )                                      __attribute__ (( format( printf, 1, 2 ) ));

	bool AskYesNo( const char *s, int def, ... )                                      __attribute__ (( format( printf, 1, 3 ) ));

	bool AskYesNo_ND( const char *s, ... )                                            __attribute__ (( format( printf, 1, 2 ) ));

	int AskUnsignedInteger( const char *s, int def, ... )                             __attribute__ (( format( printf, 1, 3 ) ));

	int AskInteger( const char *s, int def, ... )                                     __attribute__ (( format( printf, 1, 3 ) ));

	int AskUnsignedInteger_ND( const char *s, ... )                                   __attribute__ (( format( printf, 1, 2 ) ));

	int AskRangeInteger( const char *s, int mini, int maxi, int def, ... )            __attribute__ (( format( printf, 1, 5 ) ));

	double AskRangeFloat( const char *s, double mini, double maxi, double def, ... )  __attribute__ (( format( printf, 1, 5 ) ));

	int AskRangeInteger_ND( const char *s, int mini, int maxi, ... )                  __attribute__ (( format( printf, 1, 4 ) ));

	void AskString_ND( const char *s, std::string *buf, ... )                         __attribute__ (( format( printf, 1, 3 ) ));

	void AskString( const char *s, std::string *buf, const char *def, ... )           __attribute__ (( format( printf, 1, 4 ) ));

	double AskFloat_ND( const char *s, ... )                                          __attribute__ (( format( printf, 1, 2 ) ));

	double AskFloat( const char *s, double def, ... )                                 __attribute__ (( format( printf, 1, 3 ) ));

	std::string pk_vstring_format( const char* fmt, std::va_list args )               __attribute__ (( format( printf, 1, 0 ) ));

	std::string pk_string_format( const char* fmt, ... )                              __attribute__ (( format( printf, 1, 2 ) ));

#else

	int pkprintf(         int level,                        const char *s, ... );
	int pkprintf(                                           const char *s, ... );
	int pkprintf_onlylog(                                   const char *s, ... );

//	int pkprintf(         int level, PK_CONSOLE_COLOR col,  const char *s, ... );
	int pkprintf(                    PK_CONSOLE_COLOR col,  const char *s, ... );

	int pkprintf_err(                                       const char *s, ... );
	int pkprintf_err(                PK_CONSOLE_COLOR col,  const char *s, ... );

	int pkprintf_warn(                                      const char *s, ... );
	int pkprintf_warn(               PK_CONSOLE_COLOR col,  const char *s, ... );

	int pkprintf_or_file( int level,             FILE *a,   const char *s, ... );
	int pkprintf_or_file(                        FILE *a,   const char *s, ... );

	int pkprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,   const char *s, ... );

	int fprintf_tab( FILE *a, int t, const char *s, ... );

	int pk_sprintf_to( std::string & str, const char *s, ... );

	std::string pk_sprintf( const char *s, ... );

	bool AskYesNo( const char *s, int def, ... );

	bool AskYesNo_ND( const char *s, ... );

	int AskUnsignedInteger( const char *s, int def, ... );

	int AskInteger( const char *s, int def, ... );

	int AskUnsignedInteger_ND( const char *s, ... );

	int AskRangeInteger( const char *s, int mini, int maxi, int def, ... );

	double AskRangeFloat( const char *s, double mini, double maxi, double def, ... );

	int AskRangeInteger_ND( const char *s, int mini, int maxi, ... );

	void AskString_ND( const char *s, std::string *buf, ... );

	void AskString( const char *s, std::string *buf, const char *def, ... );

	double AskFloat_ND( const char *s, ... );

	double AskFloat( const char *s, double def, ... );

	std::string pk_vstring_format( const char* fmt, std::va_list args );

	std::string pk_string_format( const char* fmt, ... );

#endif


#ifdef _MSC_VER // Visual Studio

	#define CheckFinite(X) _finite(X)

#else

	#define CheckFinite(X) std::isfinite(X)

#endif


#define MIN(a,b) (((a)<=(b)) ? (a) : (b))
#define MAX(a,b) (((a)>=(b)) ? (a) : (b))

#define MIN3(a,b,c) MIN(MIN(a,b),c)
#define MAX3(a,b,c) MAX(MAX(a,b),c)

#define MIN4(a,b,c,d) MIN(MIN(a,b),MIN(c,d))
#define MAX4(a,b,c,d) MAX(MAX(a,b),MAX(c,d))


#define SQR(x)   ((x)*(x))


inline double pow2( double x ) { return x*x; }
inline double pow3( double x ) { return x*x*x; }
inline double pow4( double x ) { return (x*x)*(x*x); }
inline double pow5( double x ) { return (x*x*x)*(x*x); }

inline int    pow2n( int   n ) { return 1<<n; }


inline int PeriodicImage1D( double val, double mi, double ma ) {

	return (int)floor( (val-mi) / (ma-mi) );
}



// See  https://stackoverflow.com/a/47990

inline void bit_set_inplace( unsigned int & number, int n ) {
	number |= ((unsigned int)1 << n);
}


inline bool bit_check( const unsigned int number, int n ) {
	return (number >> n) & (unsigned int)1;
}


// inline bool bit_clear( unsigned int number, int n ) {
//    return number & ~((unsigned int)1 << n);
// }


inline unsigned int bit_toggle( const unsigned int number, unsigned int n ) {
	return number ^ ((unsigned int)1 << n);
}


inline unsigned int bit_set_to( const unsigned int number, unsigned int n, bool x ) {
	return (number & ~((unsigned int)1 << n)) | ((unsigned int)x << n);
}


inline unsigned int bit_clear( const unsigned int number, unsigned int n ) {
	return number & ~((unsigned int)1 << n);
}


inline void bit_clear_inplace( unsigned int & number, unsigned int n ) {
	number &= ~((unsigned int)1 << n);
}


int strcmp_nocase( const char *s1, const char *s2 );
int strcmp_nocase( const char *s1, const char *s2, unsigned long n );
int strcmp_nocase_len2( const char *s1, const char *s2 );
int strcmp_nocase_sepafter( const char *s1, const char *s2 );



bool Match( const std::string & s1, const std::string & s2 );
bool Match( const std::string & s1, const char *s2 );
bool Match( const char *s1, const std::string & s2 );
bool Match( const char *s1, const char *s2 );


const char* strstr_nocase( const char *String, const char *Pattern );
char* strstr_nocase( char *String, const char *Pattern );

void strtoupper( char *s );

bool pk_str_to_int( const char *str, long & i, bool silent=false );
bool pk_str_to_int( const char *str, int & i, bool silent=false );
bool pk_str_to_long( const char *str, PK_INT_TYPE & i, bool silent=false );
bool pk_str_to_double( const char *str, double & f, bool silent=false );

void StringExplode( const std::string & sin, const std::vector<std::string> & sdelim, std::vector<std::string> & arrout, bool nocase );


double PKGetTime();

std::string FormatTime( double seconds );

std::string FormatTime_NoMS( double seconds );

char* pk_strrstr( char *haystack, const char *needle );

std::string FormatList( const std::vector<int> & list, bool sort );

bool ParseIntList( const char *s, std::vector<int> & ia );

long CheckLargestNumber( const char *s );

std::string PK_LTrim( const std::string & s, const char* t = " \t\r\n\f\v" );

std::string PK_RTrim( const std::string & s, const char* t = " \t\r\n\f\v" );

std::string PK_Trim( const std::string & s, const char* t = " \t\r\n\f\v" );

PK_INT_TYPE pk_modulo( PK_INT_TYPE k, PK_INT_TYPE n );

void PK_HSV_to_RGB( double h, double s, double v, double & r, double & g, double & b );

unsigned long PK_HSV_to_RGB_Integer( double h, double s, double v );

void PK_RGB_to_HSV( double r, double g, double b, double & h, double & s, double & v );

std::string ProtectHTMLCharacters( std::string s );



void DumpCPUInfo( std::vector<std::string> &sa, bool verbose );

int GetL2CacheSize();  // Size of one L2 cache in bytes, 0 if unknown

size_t GetEffectiveL2CacheSize();  // GetL2CacheSize() clamped to [256 KB, 2 MB], 1 MB if unknown

void DumpOSInfo( char *buf );

void DumpMemoryInfo( char *buf );

void DumpStackInfo( char *buf );

double get_total_physical_memory_bytes();



void pk_gets( std::string & buf );

int pk_vsprintf_to( std::string & str, const char *s, va_list args );




inline void SetFlag( unsigned int & b, int i ) {
	b |= 1UL << i;
}


inline void ResetFlag( unsigned int & b, int i ) {
	b &= ~(1UL << i);
}


inline bool GetFlag( unsigned int b, int i ) {
	return ((b >> i) & 1UL) != 0;
}


inline bool IsRegExPatternDelim( char c ) {
	if ((c != 0) && (strchr( "/!'`-=_:;,%&@~", c ) != NULL))
		return true;
	else
		return false;
}




inline unsigned int pow2i(int i) {

	static unsigned int table[ 32 ] = {
		1,
		2,
		4,
		8,
		16,
		32,
		64,
		128,
		256,
		512,
		1024,
		2048,
		4096,
		8192,
		16384,
		32768,
		65536,
		131072,
		262144,
		524288,
		1048576,
		2097152,
		4194304,
		8388608,
		16777216,
		33554432,
		67108864,
		134217728,
		268435456,
		536870912,
		1073741824,
		2147483648
	};
	return table[ i ];
}



inline int log10i(long i) {

	if (i == 0)
		return 0;
	else if (myabs(i) <= 10)
		return 1;
	else if (myabs(i) <= 100)
		return 2;
	else if (myabs(i) <= 1000)
		return 3;
	else if (myabs(i) <= 10000)
		return 4;
	else if (myabs(i) <= 100000)
		return 5;
	else if (myabs(i) <= 1000000)
		return 6;
	else if (myabs(i) <= 10000000)
		return 7;
	else if (myabs(i) <= 100000000)
		return 8;
	else if (myabs(i) <= 1000000000)
		return 9;
	else
		return 10;
}



inline int log2i(long i) {

	if (i == 0)
		return 0;
	else if (myabs(i) <= 2)
		return 1;
	else if (myabs(i) <= 4)
		return 2;
	else if (myabs(i) <= 8)
		return 3;
	else if (myabs(i) <= 16)
		return 4;
	else if (myabs(i) <= 32)
		return 5;
	else if (myabs(i) <= 64)
		return 6;
	else if (myabs(i) <= 128)
		return 7;
	else if (myabs(i) <= 256)
		return 8;
	else if (myabs(i) <= 512)
		return 9;
	else if (myabs(i) <= 1024)
		return 10;
	else if (myabs(i) <= 2048)
		return 11;
	else if (myabs(i) <= 4096)
		return 12;
	else if (myabs(i) <= 8192)
		return 13;
	else if (myabs(i) <= 16384)
		return 14;
	else if (myabs(i) <= 32768)
		return 15;
	else if (myabs(i) <= 65536)
		return 16;
	else if (myabs(i) <= 131072)
		return 17;
	else if (myabs(i) <= 262144)
		return 18;
	else if (myabs(i) <= 524288)
		return 19;
	else if (myabs(i) <= 1048576)
		return 20;
	else if (myabs(i) <= 2097152)
		return 21;
	else if (myabs(i) <= 4194304)
		return 22;
	else if (myabs(i) <= 8388608)
		return 23;
	else if (myabs(i) <= 16777216)
		return 24;
	else if (myabs(i) <= 33554432)
		return 25;
	else if (myabs(i) <= 67108864)
		return 26;
	else if (myabs(i) <= 134217728)
		return 27;
	else if (myabs(i) <= 268435456)
		return 28;
	else if (myabs(i) <= 536870912)
		return 29;
	else if (myabs(i) <= 1073741824)
		return 30;
	else
		return 31;
}



inline double mylog2(const double x) {
	return log(x) * M_LOG2E;
}



class CPKLibraryCredits {
public:

	CPKLibraryCredits() {
	}


	~CPKLibraryCredits() {
	}


	std::string m_sShort;
	std::string m_sName;
	std::string m_sVersion;
	std::string m_sLicense;
	std::string m_sSource;
};


extern std::vector<CPKLibraryCredits*> g_oaLibraryCredits;


void AddLibraryCredits( const char *shname, const char *name, const char *version, const char *license, const char *source );

void AddLibraryCredits();

void ClearLibraryCredits();




template<class T> class CPKRingBuffer {
public:

	CPKRingBuffer() : m_iPos(-1), m_iDepth(-1) {
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKRingBuffer( const CPKRingBuffer & ) = delete;
	CPKRingBuffer & operator = ( const CPKRingBuffer & ) = delete;


	void Clear() {
		m_iPos = -1;
		m_oaEntries.clear();
		m_oaEntries.reserve( m_iDepth );
	}

	void SetDepth(int i) {
		m_iDepth = i;
		m_oaEntries.reserve( i );
	}

	void Push( const T & p ) {
		m_iPos++;
		if (m_iPos >= m_iDepth)
			m_iPos = 0;
		if ((int)m_oaEntries.size() < m_iDepth)
			m_oaEntries.push_back( p );
		else
			m_oaEntries[m_iPos] = p;
	}

	void Replace( const T & p ) {
		m_oaEntries[m_iPos] = p;
	}

	int GetEntries() const {
		if ((int)m_oaEntries.size() < m_iDepth)
			return (int)m_oaEntries.size();
		else
			return m_iDepth;
	}

	const T & Get(int i) const {
		if ((i < 0) || (i >= GetEntries())) {
			pkprintf_err( "\nCPKRingBuffer::Get(): Error: Index %d out of range (0 .. %d).\n\n",
				i, GetEntries()-1 );
			PKABORT;
		}
		int t;
		t = m_iPos - i;
		if (t < 0)
			t += m_iDepth;
		return m_oaEntries[ t ];
	}

	int m_iPos;
	int m_iDepth;
	std::vector<T> m_oaEntries;
};




template<class T> class CPKRingBufferPtr {
public:

	CPKRingBufferPtr() : m_iPos(-1), m_iDepth(-1) {
	}

	~CPKRingBufferPtr() {
		for (int z=0;z<(int)m_oaEntries.size();z++)
			delete m_oaEntries[ z ];
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKRingBufferPtr( const CPKRingBufferPtr & ) = delete;
	CPKRingBufferPtr & operator = ( const CPKRingBufferPtr & ) = delete;


	void Clear() {
		m_iPos = -1;
		for (int z=0;z<(int)m_oaEntries.size();z++)
			delete m_oaEntries[ z ];
		m_oaEntries.clear();
		m_oaEntries.reserve( m_iDepth );
	}

	void SetDepth( int i ) {
		m_iDepth = i;
		m_oaEntries.reserve( i );
	}

	void Push( T *p ) {
		m_iPos++;
		if (m_iPos >= m_iDepth)
			m_iPos = 0;
		if ((int)m_oaEntries.size() < m_iDepth)
			m_oaEntries.push_back( p );
		else {
			delete m_oaEntries[m_iPos];
			m_oaEntries[m_iPos] = p;
		}
	}

	void Replace( T *p ) {
		delete m_oaEntries[m_iPos];
		m_oaEntries[m_iPos] = p;
	}

	int GetEntries() const {
		if ((int)m_oaEntries.size() < m_iDepth)
			return (int)m_oaEntries.size();
		else
			return m_iDepth;
	}

	T* Get( int i ) const {
		if ((i < 0) || (i >= GetEntries())) {
			pkprintf_err( "\nCPKRingBufferPtr::Get(): Error: Index %d out of range (0 .. %d).\n\n",
				i, GetEntries()-1 );
			PKABORT;
		}
		int t;
		t = m_iPos - i;
		if (t < 0)
			t += m_iDepth;
		return m_oaEntries[ t ];
	}

	int m_iPos;
	int m_iDepth;
	std::vector<T*> m_oaEntries;
};





class CPKUninitializedAlignedBuffer {
public:

	CPKUninitializedAlignedBuffer() = default;

	~CPKUninitializedAlignedBuffer() {
		release();
	}

	CPKUninitializedAlignedBuffer( const CPKUninitializedAlignedBuffer & ) = delete;

	CPKUninitializedAlignedBuffer & operator = ( const CPKUninitializedAlignedBuffer & ) = delete;


	CPKUninitializedAlignedBuffer(CPKUninitializedAlignedBuffer && other) noexcept
		: m_ptr( other.m_ptr ), m_cap( other.m_cap ) {
		other.m_ptr = nullptr;
		other.m_cap = 0;
	}


	CPKUninitializedAlignedBuffer & operator=(CPKUninitializedAlignedBuffer && other) noexcept {
		if (this != &other) {
			release();
			m_ptr = other.m_ptr;
			m_cap = other.m_cap;
			other.m_ptr = nullptr;
			other.m_cap = 0;
		}
		return *this;
	}


	void release() {
		if (m_ptr) {
			::operator delete( m_ptr, std::align_val_t{64} );
			m_ptr = nullptr;
			m_cap = 0;
		}
	}


	double* ensure( size_t needed ) {
		if (needed > m_cap) {
			release();
			m_cap = needed + needed / 4;
			const size_t bytes = m_cap * sizeof(double);
			m_ptr = static_cast<double*>( ::operator new( bytes, std::align_val_t{64} ) );
#ifdef __linux__
			if (bytes >= 2 * 1024 * 1024)
				madvise( m_ptr, bytes, MADV_HUGEPAGE );
#endif
		}
		return m_ptr;
	}


	double *m_ptr = nullptr;
	size_t m_cap = 0;
};





class CPKOutputLineBuffer {
public:


	int GetLineCount() const {
		return (int)m_saLines.size();
	}


	int GetFirstLineLength() const {
		if (m_saLines.empty())
			return -1;
		return (int)m_saLines.front().length();
	}


	bool ExtractFirstLine( std::string & line ) {
		if (m_saLines.empty())
			return false;
		// Avoid copying the string
		line = std::move( m_saLines.front() );
		m_saLines.pop();
		return true;
	}


	void AddSingleLine( const std::string & line ) {
		m_saLines.push( line );
	}


	void AddStringToLine( const std::string & line ) {
		m_sCurrentLine += line;
	}


	void FinishLine() {
		AddSingleLine( m_sCurrentLine );
		m_sCurrentLine.clear();
	}


	void DigestMultiLineString( const std::string & line ) {

		const char *p, *q;

		p = line.c_str();

		while (true) {

			q = p;

			while ((*q != '\n') && (*q != 0))
				q++;

			AddStringToLine( std::string( p, q-p ) );

			if (*q == 0)
				break;

			FinishLine();

			p = q+1;

			if (*p == 0)
				break;
		}
	}


	/**********************************************************************************/


private:

	std::queue<std::string> m_saLines;
	std::string m_sCurrentLine;
};






class CPKCPUID {

	// Sources:
	// https://en.wikipedia.org/wiki/CPUID
	// https://learn.microsoft.com/de-de/cpp/intrinsics/cpuid-cpuidex?view=msvc-170


	class CPKCPUIDPage {
	public:

		explicit CPKCPUIDPage( const unsigned int i[4] ) {
			m_iaaVal.push_back( std::vector<int>() );
			m_iaaVal.back().push_back( i[0] );
			m_iaaVal.back().push_back( i[1] );
			m_iaaVal.back().push_back( i[2] );
			m_iaaVal.back().push_back( i[3] );
		}

		void PushSubPage( const unsigned int i[4] ) {
			m_iaaVal.push_back( std::vector<int>() );
			m_iaaVal.back().push_back( i[0] );
			m_iaaVal.back().push_back( i[1] );
			m_iaaVal.back().push_back( i[2] );
			m_iaaVal.back().push_back( i[3] );
		}

		std::vector<std::vector<int> > m_iaaVal;
	};


	class CPKCPUIDFeature {
	public:

		CPKCPUIDFeature( const char *name, unsigned int page, int subpage, int reg, int bit ) :
			m_sName(name), m_iPage(page), m_iSubPage(subpage), m_iRegister(reg), m_iBit(bit) {
		}

		std::string m_sName;
		unsigned int m_iPage;
		int m_iSubPage;
		int m_iRegister;
		int m_iBit;
	};


public:

	CPKCPUID();

	bool IsAvailable() const;

	void GatherInfo();

	void PrintInfo() const;

	void PrintRawInfo() const;

	bool HasBrandString() const;

	const char* GetBrandString() const;

	const char* GetVendorString() const;

	std::string FeatureList() const;


	int m_iStepping;
	int m_iModel;
	int m_iFamily;


private:

	void pk_cpuid( unsigned int CPUInfo[4], unsigned int InfoType ) const;

	void pk_cpuidex( unsigned int CPUInfo[4], unsigned int InfoType, unsigned int ECXValue ) const;

	bool cpuid_available() const;

	bool feature_avail( int i ) const;


	std::string m_sVendor;
	std::string m_sBrand;

	int m_iNPages;
	int m_iNExtPages;

	std::vector<CPKCPUIDPage> m_oaPages;
	std::vector<CPKCPUIDPage> m_oaExtPages;

	std::vector<CPKCPUIDFeature> m_oaFeatures;

	bool m_bGathered;
};




#endif


