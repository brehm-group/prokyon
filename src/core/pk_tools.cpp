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


// This file must always be the first include
#include "../pk_config.h"


const char *GetRevisionInfo_pk_tools( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_tools() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_tools.h"
#include "pk_math.h"


#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <stdlib.h>
#include <string>
#include <time.h>
#include <vector>


#ifdef _MSC_VER
	#ifndef NOMINMAX
		#define NOMINMAX // The min() / max() macros shadow std::min / std::max ...
	#endif
	#include <windows.h>
	#include <io.h>
#else
	#include <unistd.h>
#endif


#if defined(PK_USE_CONSOLECOLOR) && defined(_MSC_VER)
	#include <wincon.h>
#endif


#if defined(__linux__) || defined(__APPLE__)
	#include <sys/time.h>
#endif




int g_iPKPrintLevel;
FILE *g_fPKLog = NULL;
bool g_bNoConsoleColor = false;
bool g_bNoConsoleErrColor = false;
bool g_bNoConsoleWarnColor = false;
int g_iColorIntensity = 1; // 1 = bright, 2 = dim

bool g_bShowLibraryCredits;


FILE *g_fStreamOut = stdout;
void (*g_pFuncOut)( const char *s, va_list args ) = NULL;
bool g_bTTYOut = true;

FILE *g_fStreamError = stderr;
void (*g_pFuncError)( const char *s, va_list args ) = NULL;
bool g_bTTYError = true;

FILE *g_fStreamWarning = stderr;
void (*g_pFuncWarning)( const char *s, va_list args ) = NULL;
bool g_bTTYWarning = true;

char g_sExeName[ 512 ];
char g_sExeNameShort[ 512 ];

bool g_bUseOutLineBuf = false;
CPKOutputLineBuffer *g_pOutLineBuf_Info = NULL;
CPKOutputLineBuffer *g_pOutLineBuf_Warning = NULL;
CPKOutputLineBuffer *g_pOutLineBuf_Error = NULL;

std::vector<CPKLibraryCredits*> g_oaLibraryCredits;

//>>>BETA
	bool g_bBetaMode = false;
//<<<BETA



#ifdef PK_USE_CONSOLECOLOR
	#ifdef _MSC_VER
		HANDLE g_hConsole = NULL;
		HANDLE g_hConsoleErr = NULL;
		HANDLE g_hConsoleWarn = NULL;
	#endif
#endif




std::string FormatReal_Crop( double val, int prec ) {
	char buf[ 64 ], *p;
	sprintf( buf, "%.*f", prec, val );
	p = &buf[ strlen( buf ) -1 ];
	while ((*p == '0') && (*(p-1) != '.') && (p-1 >= buf))
		*(p--) = 0;
	return buf;
}




std::string FormatReal_Crop( double val, int width, int prec ) {
	char buf[ 64 ], *p;
	sprintf( buf, "%*.*f", width, prec, val );
	p = &buf[ strlen( buf ) -1 ];
	while ((*p == '0') && (*(p-1) != '.') && (p-1 >= buf))
		*(p--) = 0;
	return buf;
}




std::string FormatReal_Crop_TrailingSpace( double val, int width, int prec ) {
	char buf[ 64 ], *p;
	sprintf( buf, "%*.*f", width, prec, val );
	p = &buf[ strlen( buf ) -1 ];
	while ((*p == '0') && (*(p-1) != '.') && (p-1 >= buf))
		*(p--) = ' ';
	return buf;
}




bool FileExists( const char *s ) {

	FILE *a;

	a = fopen( s, "rb" );
	if (a == NULL)
		return false;
	fclose( a );
	return true;
}




void FreeFileName( const char *s ) {

	char tbuf[ 256 ], buf[ 384 ];
	const char *p, *q;
	int z;

	if (FileExists( s )) {

		p = strrchr( s, '\\' );

		if (p == NULL)
			p = strrchr( s, '/' );

		if (p != NULL) {
			p++;
			memcpy( tbuf, s, p-s );
			tbuf[ p-s ] = 0;
		}

		q = strrchr( s, '.' );
		z = 1;

		while (true) {

			if (p != NULL)
				sprintf( buf, "%s#%d#%s", tbuf, z, p );
			else
				sprintf( buf, "#%d#%s", z, s );

			if (!FileExists( buf )) {

				if (strlen( buf ) > 20) {
					if (q != NULL)
						pkprintf( PK_COL_GREY, "[Renaming existing File %s to #%d#[...]%s ...", s, z, q );
					else
						pkprintf( PK_COL_GREY, "[Renaming existing File %s to #%d#[...] ...", s, z );
				} else
					pkprintf( PK_COL_GREY, "[Renaming existing File %s to %s ...", s, buf );

				if (rename( s, buf ) != 0) {
					pkprintf_err( "Error.]\n" );
					pkprintf_err( "Could not rename file \"%s\".\n", s );
					pkprintf_err( "Make sure you have writing permission and the file is not opened by any external program.\n\n" );
					pkprintf_err( "Aborting Program Execution.\n" );
					PKABORT;
				}

				if (FileExists( s )) {
					pkprintf_err( "Error.]\n" );
					pkprintf_err( "File \"%s\" still existed after attempt to rename.\n", s );
					pkprintf_err( "Make sure you have writing permission and the file is not opened by any external program.\n\n" );
					pkprintf_err( "Aborting Program Execution.\n" );
					PKABORT;
				}

				pkprintf( PK_COL_GREY, "OK.]\n" );
				return;
			}
			z++;
			if (z > 10000) {
				pkprintf_err( "Error.]\n" );
				pkprintf_err( "File %s has more than 10000 backups.\nHint: rm \\#*  ;-)\n\nAborting Program Execution.\n",s);
				PKABORT;
			}
		}
	}
}




FILE* OpenFileWrite( const char *buf, bool text, std::string *out ) {

	FILE *a;
	char tmpbuf[ 256 ];

	if (strlen( buf ) > 220) {
		memcpy( tmpbuf, buf, 100 );
		tmpbuf[ 100 ] = 0;
		strcat( tmpbuf, "..." );
		memcpy( &tmpbuf[ 103 ], &buf[ strlen( buf )-100 ], 100 );
		tmpbuf[ 203 ] = 0;
		pkprintf( "[" );
		pkprintf( PK_COL_RED, "Warning:" );
		pkprintf( " File name too long (%lu), shortening to \"%s\"]\n",
			(unsigned long)strlen( buf ), tmpbuf );
	} else
		strcpy( tmpbuf, buf );

	FreeFileName( tmpbuf );

	if (text)
		a = fopen( tmpbuf, "wt" );
	else
		a = fopen( tmpbuf, "wb" );

	if (a == NULL) {
		pkprintf_err( "\nCould not open file \"%s\" for writing.\nBe sure to have writing permission for this directory.\n\nAborting execution.\n",
			tmpbuf );
		PKABORT;
	}

	if (out != NULL)
		*out = (const char*)tmpbuf;

	return a;
}




// Renames src to dest, replacing an existing dest (atomically on POSIX)
int RenameFileReplace( const char *src, const char *dest ) {

	#ifdef _MSC_VER
		// rename() on Windows fails if dest exists
		remove( dest );
	#endif

	if (rename( src, dest ) != 0) {
		pkprintf_err( "\nRenameFileReplace(): Error: Could not rename \"%s\" to \"%s\".\n\n", src, dest );
		return PK_ERR_ACCESS_DENIED;
	}

	return PK_SUCCESS;
}







/*************************************************************************************
******    Infrastructure Output (Standard)    ****************************************
*************************************************************************************/




int pkprintf( int level, const char *s, ... ) {

	va_list args;
	int i=0;

	if (level < g_iPKPrintLevel)
		return 0;

	if (g_fStreamOut != NULL) {
		va_start( args, s );
		i = vfprintf( g_fStreamOut, s, args );
		va_end( args );
		fflush( g_fStreamOut );
	}

	if (g_pFuncOut != NULL) {
		va_start( args, s );
		(*g_pFuncOut)( s, args );
		va_end( args );
	}

	if (g_fPKLog != NULL) {
		va_start( args, s );
		vfprintf( g_fPKLog, s, args );
		va_end( args );
		fflush( g_fPKLog );
	}

	if (g_bUseOutLineBuf && (g_pOutLineBuf_Info != NULL)) {
		va_start( args, s );
		g_pOutLineBuf_Info->DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int pkprintf_or_file( int level, FILE *a, const char *s, ... ) {

	va_list args;
	int i=0;

	if (a != NULL) {

		va_start( args, s );
		i = vfprintf( a, s, args );
		va_end( args );
		fflush( a );

	} else {

		if (level < g_iPKPrintLevel)
			return 0;

		if (g_fStreamOut != NULL) {
			va_start( args, s );
			i = vfprintf( g_fStreamOut, s, args );
			va_end( args );
			fflush( g_fStreamOut );
		}

		if (g_pFuncOut != NULL) {
			va_start( args, s );
			(*g_pFuncOut)( s, args );
			va_end( args );
		}

		if (g_fPKLog != NULL) {
			va_start( args, s );
			vfprintf( g_fPKLog, s, args );
			va_end( args );
			fflush( g_fPKLog );
		}

		if (g_bUseOutLineBuf && (g_pOutLineBuf_Info != NULL)) {
			va_start( args, s );
			g_pOutLineBuf_Info->DigestMultiLineString( pk_vstring_format( s, args ) );
			va_end( args );
		}
	}

	return i;
}




int pkprintf_or_file( FILE *a, const char *s, ... ) {

	va_list args;
	int i=0;

	if (a != NULL) {

		va_start( args, s );
		i = vfprintf( a, s, args );
		va_end( args );
		fflush( a );

	} else {

		if (g_iPKPrintLevel == PK_PL_SILENT)
			return 0;

		if (g_fStreamOut != NULL) {
			va_start( args, s );
			i = vfprintf( g_fStreamOut, s, args );
			va_end( args );
			fflush( g_fStreamOut );
		}

		if (g_pFuncOut != NULL) {
			va_start( args, s );
			(*g_pFuncOut)( s, args );
			va_end( args );
		}

		if (g_fPKLog != NULL) {
			va_start( args, s );
			vfprintf( g_fPKLog, s, args );
			va_end( args );
			fflush( g_fPKLog );
		}

		if (g_bUseOutLineBuf && (g_pOutLineBuf_Info != NULL)) {
			va_start( args, s );
			g_pOutLineBuf_Info->DigestMultiLineString( pk_vstring_format( s, args ) );
			va_end( args );
		}
	}

	return i;
}



int pkprintf_or_file( PK_CONSOLE_COLOR col, FILE *a, const char *s, ... ) {

	va_list args;
	int i=0;

	if (a != NULL) {

		va_start( args, s );
		i = vfprintf( a, s, args );
		va_end( args );
		fflush( a );

	} else {

		if (g_iPKPrintLevel == PK_PL_SILENT)
			return 0;

		if (g_fStreamOut != NULL) {

			TextColor( col );

			va_start( args, s );
			i = vfprintf( g_fStreamOut, s, args );
			va_end( args );

			TextNormal();

			fflush( g_fStreamOut );
		}

		if (g_pFuncOut != NULL) {
			va_start( args, s );
			(*g_pFuncOut)( s, args );
			va_end( args );
		}

		if (g_fPKLog != NULL) {
			va_start( args, s );
			vfprintf( g_fPKLog, s, args );
			va_end( args );
			fflush( g_fPKLog );
		}

		if (g_bUseOutLineBuf && (g_pOutLineBuf_Info != NULL)) {
			va_start( args, s );
			g_pOutLineBuf_Info->DigestMultiLineString( pk_vstring_format( s, args ) );
			va_end( args );
		}
	}

	return i;
}




int pkprintf( const char *s, ... ) {

	va_list args;
	int i=0;

	if (g_iPKPrintLevel == PK_PL_SILENT)
		return 0;

	if (g_fStreamOut != NULL) {
		va_start( args, s );
		i = vfprintf( g_fStreamOut, s, args );
		va_end( args );
		fflush( g_fStreamOut );
	}

	if (g_pFuncOut != NULL) {
		va_start( args, s );
		(*g_pFuncOut)( s, args );
		va_end( args );
	}

	if (g_fPKLog != NULL) {
		va_start( args, s );
		vfprintf( g_fPKLog, s, args );
		va_end( args );
		fflush( g_fPKLog );
	}

	if (g_bUseOutLineBuf && (g_pOutLineBuf_Info != NULL)) {
		va_start( args, s );
		g_pOutLineBuf_Info->DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int pkprintf_onlylog( const char *s, ... ) {

	va_list args;
	int i=0;

	if (g_iPKPrintLevel == PK_PL_SILENT)
		return 0;

	if (g_fPKLog != NULL) {
		va_start( args, s );
		i = vfprintf( g_fPKLog, s, args );
		va_end( args );
		fflush( g_fPKLog );
	}

	return i;
}




int pkprintf( PK_CONSOLE_COLOR col, const char *s, ... ) {

	va_list args;
	int i=0;

	if (g_iPKPrintLevel == PK_PL_SILENT)
		return 0;

	if (g_fStreamOut != NULL) {

		TextColor( col );

		va_start( args, s );
		i = vfprintf( g_fStreamOut, s, args );
		va_end( args );

		TextNormal();

		fflush( g_fStreamOut );
	}

	if (g_pFuncOut != NULL) {
		va_start( args, s );
		(*g_pFuncOut)( s, args );
		va_end( args );
	}

	if (g_fPKLog != NULL) {
		va_start( args, s );
		vfprintf( g_fPKLog, s, args );
		va_end( args );
		fflush( g_fPKLog );
	}

	if (g_bUseOutLineBuf && (g_pOutLineBuf_Info != NULL)) {
		va_start( args, s );
		g_pOutLineBuf_Info->DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}







/*************************************************************************************
******    Infrastructure Output (Error)    *******************************************
*************************************************************************************/




int pkprintf_err( const char *s, ... ) {

	va_list args;
	int i=0;

	if (g_fStreamError != NULL) {

		TextColorErr();

		va_start( args, s );
		i = vfprintf( g_fStreamError, s, args );
		va_end( args );

		TextNormalErr();

		fflush( g_fStreamError );
	}

	if (g_pFuncError != NULL) {
		va_start( args, s );
		(*g_pFuncError)( s, args );
		va_end( args );
	}

	if (g_fPKLog != NULL) {
		va_start( args, s );
		vfprintf( g_fPKLog, s, args );
		va_end( args );
		fflush( g_fPKLog );
	}

	if (g_bUseOutLineBuf && (g_pOutLineBuf_Error != NULL)) {
		va_start( args, s );
		g_pOutLineBuf_Error->DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int pkprintf_err( PK_CONSOLE_COLOR col, const char *s, ... ) {

	va_list args;
	int i=0;

	if (g_fStreamError != NULL) {

		TextColorErr( col );

		va_start( args, s );
		i = vfprintf( g_fStreamError, s, args );
		va_end( args );

		TextNormalErr();

		fflush( g_fStreamError );
	}

	if (g_pFuncError != NULL) {
		va_start( args, s );
		(*g_pFuncError)( s, args );
		va_end( args );
	}

	if (g_fPKLog != NULL) {
		va_start( args, s );
		vfprintf( g_fPKLog, s, args );
		va_end( args );
		fflush( g_fPKLog );
	}

	if (g_bUseOutLineBuf && (g_pOutLineBuf_Error != NULL)) {
		va_start( args, s );
		g_pOutLineBuf_Error->DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}







/*************************************************************************************
******    Infrastructure Output (Warning)    *****************************************
*************************************************************************************/




int pkprintf_warn( const char *s, ... ) {

	va_list args;
	int i=0;

	if (g_fStreamWarning != NULL) {

		TextColorWarn();

		va_start( args, s );
		i = vfprintf( g_fStreamWarning, s, args );
		va_end( args );

		TextNormalWarn();

		fflush( g_fStreamWarning );
	}

	if (g_pFuncWarning != NULL) {
		va_start( args, s );
		(*g_pFuncWarning)( s, args );
		va_end( args );
	}

	if (g_fPKLog != NULL) {
		va_start( args, s );
		vfprintf( g_fPKLog, s, args );
		va_end( args );
		fflush( g_fPKLog );
	}

	if (g_bUseOutLineBuf && (g_pOutLineBuf_Warning != NULL)) {
		va_start( args, s );
		g_pOutLineBuf_Warning->DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int pkprintf_warn( PK_CONSOLE_COLOR col, const char *s, ... ) {

	va_list args;
	int i=0;

	if (g_fStreamWarning != NULL) {

		TextColorWarn( col );

		va_start( args, s );
		i = vfprintf( g_fStreamWarning, s, args );
		va_end( args );

		TextNormalWarn();

		fflush( g_fStreamWarning );
	}

	if (g_pFuncWarning != NULL) {
		va_start( args, s );
		(*g_pFuncWarning)( s, args );
		va_end( args );
	}

	if (g_fPKLog != NULL) {
		va_start( args, s );
		vfprintf( g_fPKLog, s, args );
		va_end( args );
		fflush( g_fPKLog );
	}

	if (g_bUseOutLineBuf && (g_pOutLineBuf_Warning != NULL)) {
		va_start( args, s );
		g_pOutLineBuf_Warning->DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




/*************************************************************************************
******    End of Infrastructure Output    ********************************************
*************************************************************************************/





int fprintf_tab( FILE *a, int t, const char *s, ... ) {

	va_list args;
	int z, i;

	i = 0;
	for (z=0;z<t;z++)
		i += fprintf( a, "\t" );
	va_start( args, s );
	i += vfprintf( a, s, args );
	va_end( args );
	fflush( a );
	return i;
}



bool IsTTY( FILE *f ) {

	if (f == NULL)
		return false;

	#ifdef _MSC_VER
		return (_isatty( _fileno( f ) ) != 0);
	#else
		return (isatty( fileno( f ) ) != 0);
	#endif
}



#ifdef PK_USE_CONSOLECOLOR


	#ifdef _MSC_VER


		void InitColor() {
		/*	if (g_bCmdLineFlagE) {
				g_hConsole = GetStdHandle( STD_ERROR_HANDLE );
				g_hConsoleErr = GetStdHandle( STD_ERROR_HANDLE );
			} else {*/
				g_hConsole = GetStdHandle( STD_OUTPUT_HANDLE );
				g_hConsoleErr = GetStdHandle( STD_ERROR_HANDLE );
				g_hConsoleWarn = GetStdHandle( STD_ERROR_HANDLE );
			//}
		}


		void TestColor() {
			pkprintf( "\n### Color test ###\n" );
			pkprintf( PK_COL_BLACK,      "  ### PK_COL_BLACK      ###\n" );
			pkprintf( PK_COL_DIM_RED,    "  ### PK_COL_DIM_RED    ###\n" );
			pkprintf( PK_COL_DIM_GREEN,  "  ### PK_COL_DIM_GREEN  ###\n" );
			pkprintf( PK_COL_DIM_YELLOW, "  ### PK_COL_DIM_YELLOW ###\n" );
			pkprintf( PK_COL_DIM_BLUE,   "  ### PK_COL_DIM_BLUE   ###\n" );
			pkprintf( PK_COL_DIM_PINK,   "  ### PK_COL_DIM_PINK   ###\n" );
			pkprintf( PK_COL_DIM_CYAN,   "  ### PK_COL_DIM_CYAN   ###\n" );
			pkprintf( PK_COL_NORMAL,     "  ### PK_COL_NORMAL     ###\n" );
			pkprintf( PK_COL_GREY,       "  ### PK_COL_GREY       ###\n" );
			pkprintf( PK_COL_RED,        "  ### PK_COL_RED        ###\n" );
			pkprintf( PK_COL_GREEN,      "  ### PK_COL_GREEN      ###\n" );
			pkprintf( PK_COL_YELLOW,     "  ### PK_COL_YELLOW     ###\n" );
			pkprintf( PK_COL_BLUE,       "  ### PK_COL_BLUE       ###\n" );
			pkprintf( PK_COL_PINK,       "  ### PK_COL_PINK       ###\n" );
			pkprintf( PK_COL_CYAN,       "  ### PK_COL_CYAN       ###\n" );
			pkprintf( PK_COL_WHITE,      "  ### PK_COL_WHITE      ###\n" );
			pkprintf( "### End of color test ###\n\n" );
		}


		void TextColor( PK_CONSOLE_COLOR col ) {

			int c=0, flag;

			if (g_bNoConsoleColor)
				return;

			if (g_hConsole == NULL)
				return;

			if (col == PK_COL_NORMAL) {
				TextNormal();
				return;
			}

			switch( col ) {
				case PK_COL_BLACK:      c =  0; break;
				case PK_COL_DIM_RED:    c =  1; break;
				case PK_COL_DIM_GREEN:  c =  2; break;
				case PK_COL_DIM_YELLOW: c =  3; break;
				case PK_COL_DIM_BLUE:   c =  4; break;
				case PK_COL_DIM_PINK:   c =  5; break;
				case PK_COL_DIM_CYAN:   c =  6; break;
				case PK_COL_NORMAL:     c =  7; break; // Dummy - handled above
				case PK_COL_GREY:       c =  8; break;
				case PK_COL_RED:        c =  9; break;
				case PK_COL_GREEN:      c = 10; break;
				case PK_COL_YELLOW:     c = 11; break;
				case PK_COL_BLUE:       c = 12; break;
				case PK_COL_PINK:       c = 13; break;
				case PK_COL_CYAN:       c = 14; break;
				case PK_COL_WHITE:      c = 15; break;
			}

			flag = 0;
			if ((c & 4) != 0)
				flag |= FOREGROUND_BLUE;
			if ((c & 2) != 0)
				flag |= FOREGROUND_GREEN;
			if ((c & 1) != 0)
				flag |= FOREGROUND_RED;
			if ((c & 8) != 0)
				flag |= FOREGROUND_INTENSITY;

			SetConsoleTextAttribute( g_hConsole, (WORD)flag );
		}


		void TextNormal() {

			if (g_bNoConsoleColor)
				return;

			if (g_hConsole == NULL)
				return;

			SetConsoleTextAttribute( g_hConsole, FOREGROUND_RED|FOREGROUND_GREEN|FOREGROUND_BLUE );
		}


		void TextColorErr( PK_CONSOLE_COLOR col ) {

			int c=0, flag;

			if (g_bNoConsoleErrColor)
				return;

			if (g_hConsoleErr == NULL)
				return;

			if (col == PK_COL_NORMAL) {
				TextNormalErr();
				return;
			}

			switch( col ) {
				case PK_COL_BLACK:      c =  0; break;
				case PK_COL_DIM_RED:    c =  1; break;
				case PK_COL_DIM_GREEN:  c =  2; break;
				case PK_COL_DIM_YELLOW: c =  3; break;
				case PK_COL_DIM_BLUE:   c =  4; break;
				case PK_COL_DIM_PINK:   c =  5; break;
				case PK_COL_DIM_CYAN:   c =  6; break;
				case PK_COL_NORMAL:     c =  7; break; // Dummy - handled above
				case PK_COL_GREY:       c =  8; break;
				case PK_COL_RED:        c =  9; break;
				case PK_COL_GREEN:      c = 10; break;
				case PK_COL_YELLOW:     c = 11; break;
				case PK_COL_BLUE:       c = 12; break;
				case PK_COL_PINK:       c = 13; break;
				case PK_COL_CYAN:       c = 14; break;
				case PK_COL_WHITE:      c = 15; break;
			}

			flag = 0;
			if ((c & 4) != 0)
				flag |= FOREGROUND_BLUE;
			if ((c & 2) != 0)
				flag |= FOREGROUND_GREEN;
			if ((c & 1) != 0)
				flag |= FOREGROUND_RED;
			if ((c & 8) != 0)
				flag |= FOREGROUND_INTENSITY;

			SetConsoleTextAttribute( g_hConsoleErr, (WORD)flag );
		}


		void TextNormalErr() {

			if (g_bNoConsoleErrColor)
				return;

			if (g_hConsoleErr == NULL)
				return;

			SetConsoleTextAttribute( g_hConsoleErr, FOREGROUND_RED|FOREGROUND_GREEN|FOREGROUND_BLUE );
		}


		void TextColorWarn( PK_CONSOLE_COLOR col ) {

			int c=0, flag;

			if (g_bNoConsoleWarnColor)
				return;

			if (g_hConsoleWarn == NULL)
				return;

			if (col == PK_COL_NORMAL) {
				TextNormalWarn();
				return;
			}

			switch( col ) {
				case PK_COL_BLACK:      c =  0; break;
				case PK_COL_DIM_RED:    c =  1; break;
				case PK_COL_DIM_GREEN:  c =  2; break;
				case PK_COL_DIM_YELLOW: c =  3; break;
				case PK_COL_DIM_BLUE:   c =  4; break;
				case PK_COL_DIM_PINK:   c =  5; break;
				case PK_COL_DIM_CYAN:   c =  6; break;
				case PK_COL_NORMAL:     c =  7; break; // Dummy - handled above
				case PK_COL_GREY:       c =  8; break;
				case PK_COL_RED:        c =  9; break;
				case PK_COL_GREEN:      c = 10; break;
				case PK_COL_YELLOW:     c = 11; break;
				case PK_COL_BLUE:       c = 12; break;
				case PK_COL_PINK:       c = 13; break;
				case PK_COL_CYAN:       c = 14; break;
				case PK_COL_WHITE:      c = 15; break;
			}

			flag = 0;
			if ((c & 4) != 0)
				flag |= FOREGROUND_BLUE;
			if ((c & 2) != 0)
				flag |= FOREGROUND_GREEN;
			if ((c & 1) != 0)
				flag |= FOREGROUND_RED;
			if ((c & 8) != 0)
				flag |= FOREGROUND_INTENSITY;

			SetConsoleTextAttribute( g_hConsoleWarn, (WORD)flag );
		}


		void TextNormalWarn() {

			if (g_bNoConsoleWarnColor)
				return;

			if (g_hConsoleWarn == NULL)
				return;

			SetConsoleTextAttribute( g_hConsoleWarn, FOREGROUND_RED|FOREGROUND_GREEN|FOREGROUND_BLUE );
		}


	#elif defined(__linux__) || defined(__APPLE__)


		void InitColor() {
		}


		void TestColor() {
			pkprintf( "\n### Color test ###\n" );
			pkprintf( PK_COL_BLACK,      "  ### PK_COL_BLACK      ###\n" );
			pkprintf( PK_COL_DIM_RED,    "  ### PK_COL_DIM_RED    ###\n" );
			pkprintf( PK_COL_DIM_GREEN,  "  ### PK_COL_DIM_GREEN  ###\n" );
			pkprintf( PK_COL_DIM_YELLOW, "  ### PK_COL_DIM_YELLOW ###\n" );
			pkprintf( PK_COL_DIM_BLUE,   "  ### PK_COL_DIM_BLUE   ###\n" );
			pkprintf( PK_COL_DIM_PINK,   "  ### PK_COL_DIM_PINK   ###\n" );
			pkprintf( PK_COL_DIM_CYAN,   "  ### PK_COL_DIM_CYAN   ###\n" );
			pkprintf( PK_COL_NORMAL,     "  ### PK_COL_NORMAL     ###\n" );
			pkprintf( PK_COL_GREY,       "  ### PK_COL_GREY       ###\n" );
			pkprintf( PK_COL_RED,        "  ### PK_COL_RED        ###\n" );
			pkprintf( PK_COL_GREEN,      "  ### PK_COL_GREEN      ###\n" );
			pkprintf( PK_COL_YELLOW,     "  ### PK_COL_YELLOW     ###\n" );
			pkprintf( PK_COL_BLUE,       "  ### PK_COL_BLUE       ###\n" );
			pkprintf( PK_COL_PINK,       "  ### PK_COL_PINK       ###\n" );
			pkprintf( PK_COL_CYAN,       "  ### PK_COL_CYAN       ###\n" );
			pkprintf( PK_COL_WHITE,      "  ### PK_COL_WHITE      ###\n" );
			pkprintf( "### End of color test ###\n\n" );
		}


		void TextColor( PK_CONSOLE_COLOR col ) {

			int c=0;

			if (g_bNoConsoleColor)
				return;

			if (col == PK_COL_NORMAL) {
				TextNormal();
				return;
			}

			switch( col ) {
				case PK_COL_BLACK:      c = 30; break;
				case PK_COL_DIM_RED:    c = 31; break;
				case PK_COL_DIM_GREEN:  c = 32; break;
				case PK_COL_DIM_YELLOW: c = 33; break;
				case PK_COL_DIM_BLUE:   c = 34; break;
				case PK_COL_DIM_PINK:   c = 35; break;
				case PK_COL_DIM_CYAN:   c = 36; break;
				case PK_COL_NORMAL:     c = 37; break; // Dummy - handled above
				case PK_COL_GREY:       c = 90; break;
				case PK_COL_RED:        c = 91; break;
				case PK_COL_GREEN:      c = 92; break;
				case PK_COL_YELLOW:     c = 93; break;
				case PK_COL_BLUE:       c = 94; break;
				case PK_COL_PINK:       c = 95; break;
				case PK_COL_CYAN:       c = 96; break;
				case PK_COL_WHITE:      c = 97; break;
			}

			fprintf( g_fStreamOut, "%c[%dm", 0x1B, c );
		}


		void TextNormal() {

			if (g_bNoConsoleColor)
				return;

			fprintf( g_fStreamOut, "%c[0m", 0x1B );
		}


		void TextColorErr( PK_CONSOLE_COLOR col ) {

			int c=0;

			if (g_bNoConsoleErrColor)
				return;

			if (col == PK_COL_NORMAL) {
				TextNormalErr();
				return;
			}

			switch( col ) {
				case PK_COL_BLACK:      c = 30; break;
				case PK_COL_DIM_RED:    c = 31; break;
				case PK_COL_DIM_GREEN:  c = 32; break;
				case PK_COL_DIM_YELLOW: c = 33; break;
				case PK_COL_DIM_BLUE:   c = 34; break;
				case PK_COL_DIM_PINK:   c = 35; break;
				case PK_COL_DIM_CYAN:   c = 36; break;
				case PK_COL_NORMAL:     c = 37; break; // Dummy - handled above
				case PK_COL_GREY:       c = 90; break;
				case PK_COL_RED:        c = 91; break;
				case PK_COL_GREEN:      c = 92; break;
				case PK_COL_YELLOW:     c = 93; break;
				case PK_COL_BLUE:       c = 94; break;
				case PK_COL_PINK:       c = 95; break;
				case PK_COL_CYAN:       c = 96; break;
				case PK_COL_WHITE:      c = 97; break;
			}

			fprintf( g_fStreamError, "%c[%dm", 0x1B, c );
		}


		void TextNormalErr() {

			if (g_bNoConsoleErrColor)
				return;

			fprintf( g_fStreamError, "%c[0m", 0x1B );
		}


		void TextColorWarn( PK_CONSOLE_COLOR col ) {

			int c=0;

			if (g_bNoConsoleWarnColor)
				return;

			if (col == PK_COL_NORMAL) {
				TextNormalWarn();
				return;
			}

			switch( col ) {
				case PK_COL_BLACK:      c = 30; break;
				case PK_COL_DIM_RED:    c = 31; break;
				case PK_COL_DIM_GREEN:  c = 32; break;
				case PK_COL_DIM_YELLOW: c = 33; break;
				case PK_COL_DIM_BLUE:   c = 34; break;
				case PK_COL_DIM_PINK:   c = 35; break;
				case PK_COL_DIM_CYAN:   c = 36; break;
				case PK_COL_NORMAL:     c = 37; break; // Dummy - handled above
				case PK_COL_GREY:       c = 90; break;
				case PK_COL_RED:        c = 91; break;
				case PK_COL_GREEN:      c = 92; break;
				case PK_COL_YELLOW:     c = 93; break;
				case PK_COL_BLUE:       c = 94; break;
				case PK_COL_PINK:       c = 95; break;
				case PK_COL_CYAN:       c = 96; break;
				case PK_COL_WHITE:      c = 97; break;
			}

			fprintf( g_fStreamWarning, "%c[%dm", 0x1B, c );
		}


		void TextNormalWarn() {

			if (g_bNoConsoleWarnColor)
				return;

			fprintf( g_fStreamWarning, "%c[0m", 0x1B );
		}


	#else


		void InitColor() {
		}


		void TestColor() {
		}


		void TextColor( PK_CONSOLE_COLOR c ) {
			UNUSED(c);
		}


		void TextNormal() {
		}


		void TextColorErr( PK_CONSOLE_COLOR c ) {
			UNUSED(c);
		}


		void TextNormalErr() {
		}


	#endif // _MSC_VER


#else // Not PK_USE_CONSOLECOLOR


	void InitColor() {
	}


	void TestColor() {
	}


	void TextColor( PK_CONSOLE_COLOR c ) {
		UNUSED(c);
	}


	void TextNormal() {
	}


	void TextColorErr( PK_CONSOLE_COLOR c ) {
		UNUSED(c);
	}


	void TextNormalErr() {
	}


#endif



int strcmp_nocase( const char *s1, const char *s2 ) {

	while (true) {
		if (tolower( *s1 ) < tolower( *s2 ))
			return -1;
		else if (tolower( *s1 ) > tolower( *s2 ))
			return 1;
		else if ((*s1 == 0) || (*s2 == 0))
			break;
		s1++;
		s2++;
	}

	return 0;
}



int strcmp_nocase( const char *s1, const char *s2, unsigned long n ) {

	int i;

	i = 0;
	while (true) {
		if (tolower( *s1 ) < tolower( *s2 ))
			return -1;
		else if (tolower( *s1 ) > tolower( *s2 ))
			return 1;
		else if ((*s1 == 0) || (*s2 == 0))
			break;
		i++;
		if (i >= (int)n)
			return 0;
		s1++;
		s2++;
	}

	return 0;
}



int strcmp_nocase_len2( const char *s1, const char *s2 ) {

	while (true) {
		if (*s2 == 0)
			return 0;
		if (tolower( *s1 ) < tolower( *s2 ))
			return -1;
		else if (tolower( *s1 ) > tolower( *s2 ))
			return 1;
		s1++;
		s2++;
	}

	return 0;
}



int strcmp_nocase_sepafter( const char *s1, const char *s2 ) {

	while (true) {
		if (*s2 == 0) {
			//if ((*s1 == ' ') || (*s1 == '\t') || (*s1 == '\r') || (*s1 == '\n'))
			if (strchr( " \t\r\n", *s1 ) != NULL)
				return 0;
			else
				return 1;
		}
		if (tolower( *s1 ) < tolower( *s2 ))
			return -1;
		else if (tolower( *s1 ) > tolower( *s2 ))
			return 1;
		s1++;
		s2++;
	}

	return 0;
}




bool Match( const std::string & s1, const std::string & s2 ) {

	return (strcmp_nocase( s1.c_str(), s2.c_str() ) == 0);
}




bool Match( const std::string & s1, const char *s2 ) {

	return (strcmp_nocase( s1.c_str(), s2 ) == 0);
}




bool Match( const char *s1, const std::string & s2 ) {

	return (strcmp_nocase( s1, s2.c_str() ) == 0);
}




bool Match( const char *s1, const char *s2 ) {

	return (strcmp_nocase( s1, s2 ) == 0);
}




const char* strstr_nocase( const char *String, const char *Pattern ) {

	const char *pptr, *sptr, *start;
	unsigned int slen, plen;


	for (start = (char*)String,
			pptr  = (char*)Pattern,
			slen  = (unsigned int)strlen( String ),
			plen  = (unsigned int)strlen( Pattern );

			/* while string length not shorter than pattern length */

			slen >= plen;

			start++, slen--) {

		/* find start of pattern in string */
		while (toupper( *start ) != toupper( *Pattern )) {

			start++;
			slen--;

			/* if pattern longer than string */

			if (slen < plen)
				return NULL ;
		}

		sptr = start;
		pptr = (char*)Pattern;

		while (toupper( *sptr ) == toupper( *pptr )) {

			sptr++;
			pptr++;

			/* if end of pattern then pattern was found */

			if (*pptr == '\0')
				return start;
		}
	}
	return NULL;
}



void strtoupper( char *s ) {

	while (*s != 0) {
		*s = (char)toupper( *s );
		s++;
	}
}



void StringExplode( const std::string & sin, const std::vector<std::string> & sdelim, std::vector<std::string> & arrout, bool nocase ) {

	std::vector<char> stencil;
	int zi, zd, zid;
	bool b;


	stencil.resize( sin.length() );
	for (zi=0;zi<(int)stencil.size();zi++)
		stencil[ zi ] = 0;

	for (zi=0;zi<(int)sin.length();zi++) {
		for (zd=0;zd<(int)sdelim.size();zd++) {
			if (sdelim[ zd ].length() > sin.length()-zi)
				continue;
			if (nocase) {
				for (zid=0;zid<(int)sdelim[ zd ].length();zid++)
					if (tolower( sin[ zi+zid ] ) != tolower( sdelim[ zd ][ zid ] ))
						goto _miss;
			} else {
				for (zid=0;zid<(int)sdelim[ zd ].length();zid++)
					if (sin[ zi+zid ] != sdelim[ zd ][ zid ])
						goto _miss;
			}
			for (zid=0;zid<(int)sdelim[ zd ].length();zid++)
				stencil[ zi+zid ] = 1;
_miss:;
		}
	}

/*	pkprintf( "%s\n", sin.c_str() );
	for (zi=0;zi<(int)stencil.size();zi++)
		if (stencil[ zi ] == 0)
			pkprintf( "." );
		else
			pkprintf( "#" );
	pkprintf( "\n" );*/

	zid = 0;
	b = false;
	for (zi=0;zi<(int)stencil.size();zi++) {
		if (stencil[ zi ] == 0) {
			if (b) {
				zid = zi;
				b = false;
			}
		} else {
			if (!b) {
				if (zi > zid)
					arrout.push_back( sin.substr( zid, zi-zid ) );
				b = true;
			}
		}
	}
	if (!b)
		arrout.push_back( sin.substr( zid ) );
}



bool pk_str_to_int( const char *str, long & i, bool silent ) {

	char *endptr = NULL;
	long number = 0;

	errno = 0;

	if ((strlen( str ) > 1) && (str[ 0 ] == '0') && (toupper( str[ 1 ] ) == 'X'))
		number = strtol( &str[ 2 ], &endptr, 16 );
	else if ((strlen( str ) > 1) && (str[ 0 ] == '0') && (toupper( str[ 1 ] ) == 'B'))
		number = strtol( &str[ 2 ], &endptr, 2 );
	else
		number = strtol( str, &endptr, 10 );

	if (str == endptr) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - no digits found in \"%s\".\n", str );
		return false;
	} else if (errno == ERANGE) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - overflow: \"%s\".\n", str );
		return false;
	} else if ((errno != 0) && (number == 0)) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - unspecified error: \"%s\".\n", str );
		return false;
	} else if (endptr < str+strlen( str )) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - trailing data after %ld characters: \"%s\".\n",
				endptr-str, str );
		return false;
	}

	i = number;

	return true;
}



bool pk_str_to_int( const char *str, int & i, bool silent ) {

	char *endptr = NULL;
	long number = 0;

	errno = 0;

	if ((strlen( str ) > 1) && (str[ 0 ] == '0') && (toupper( str[ 1 ] ) == 'X'))
		number = strtol( &str[ 2 ], &endptr, 16 );
	else if ((strlen( str ) > 1) && (str[ 0 ] == '0') && (toupper( str[ 1 ] ) == 'B'))
		number = strtol( &str[ 2 ], &endptr, 2 );
	else
		number = strtol( str, &endptr, 10 );

	if (str == endptr) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - no digits found in \"%s\".\n", str );
		return false;
	} else if (errno == ERANGE) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - overflow: \"%s\".\n", str );
		return false;
	} else if ((errno != 0) && (number == 0)) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - unspecified error: \"%s\".\n", str );
		return false;
	} else if (endptr < str+strlen( str )) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - trailing data after %ld characters: \"%s\".\n",
				endptr-str, str );
		return false;
	}

	i = (int)number;

	return true;
}



bool pk_str_to_long( const char *str, PK_INT_TYPE & i, bool silent ) {

	char *endptr = NULL;
	PK_INT_TYPE number = 0;

	errno = 0;

	#ifdef PK_INT_LONGLONG
		if ((strlen( str ) > 1) && (str[ 0 ] == '0') && (toupper( str[ 1 ] ) == 'X'))
			number = strtoll( &str[ 2 ], &endptr, 16 );
		else if ((strlen( str ) > 1) && (str[ 0 ] == '0') && (toupper( str[ 1 ] ) == 'B'))
			number = strtoll( &str[ 2 ], &endptr, 2 );
		else
			number = strtoll( str, &endptr, 10 );
	#else
		if ((strlen( str ) > 1) && (str[ 0 ] == '0') && (toupper( str[ 1 ] ) == 'X'))
			number = strtol( &str[ 2 ], &endptr, 16 );
		else if ((strlen( str ) > 1) && (str[ 0 ] == '0') && (toupper( str[ 1 ] ) == 'B'))
			number = strtol( &str[ 2 ], &endptr, 2 );
		else
			number = strtol( str, &endptr, 10 );
	#endif

	if (str == endptr) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - no digits found in \"%s\".\n", str );
		return false;
	} else if (errno == ERANGE) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - overflow: \"%s\".\n", str );
		return false;
	} else if ((errno != 0) && (number == 0)) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - unspecified error: \"%s\".\n", str );
		return false;
	} else if (endptr < str+strlen( str )) {
		if (!silent)
			pkprintf_err( "\npk_str_to_long(): Error: Invalid integer - trailing data after %ld characters: \"%s\".\n",
				endptr-str, str );
		return false;
	}

	i = number;

	return true;
}



bool pk_str_to_double( const char *str, double & f, bool silent ) {

	char *endptr = NULL;
	double number = 0;

	errno = 0;

	number = strtod( str, &endptr );

	if (str == endptr) {
		if (!silent)
			pkprintf_err( "\npk_str_to_double(): Error: Invalid real - no digits found in \"%s\".\n", str );
		return false;
	} else if (errno == ERANGE) {
		if (!silent)
			pkprintf_err( "\npk_str_to_double(): Error: Invalid real - overflow: \"%s\".\n", str );
		return false;
	} else if ((errno != 0) && (number == 0)) {
		if (!silent)
			pkprintf_err( "\npk_str_to_double(): Error: Invalid real - unspecified error: \"%s\".\n", str );
		return false;
	} else if (endptr < str+strlen( str )) {
		if (!silent)
			pkprintf_err( "\npk_str_to_double(): Error: Invalid real - trailing data after %ld characters: \"%s\".\n",
				endptr-str, str );
		return false;
	}

	f = number;

	return true;
}



int StringReplaceAll( std::string & str, const std::string & from, const std::string & to ) {

	int r;

	if (from.empty())
		return 0;

	r = 0;
	size_t start_pos = 0;
	while ((start_pos = str.find( from, start_pos )) != std::string::npos) {
		str.replace( start_pos, from.length(), to );
		start_pos += to.length(); // In case 'to' contains 'from', like replacing 'x' with 'yx'
		r++;
	}

	return r;
}



bool IsValidFloat( const char *s ) {

	const char *p;
	const char *separators = " \t\r\n";
	const char *allowed = "1234567890+-.eE";
	bool dot, e, digit, sign;

	p = s;

	if (p == NULL)
		return false;

	// Skip leading separators
	while ((*p != 0) && (strchr( separators, *p ) != 0))
		p++;

	// Only separators: Not allowed
	if (*p == 0)
		return false;

	dot = false;
	e = false;
	digit = false;
	sign = false;
	while ((strchr( separators, *p ) == 0) && (*p != 0)) {
		if (strchr( allowed, *p ) == NULL)
			return false; // Character not allowed at all
		if (strchr( "1234567890", *p ) != 0)
			digit = true;
		if (strchr( "eE", *p ) != 0) {
			if (e) // Can't have multiple "E"s
				return false;
			if (!digit) // Can't have "E" without mantissa before it
				return false;
			digit = false;
			sign = false;
			dot = false;
			e = true;
		}
		if (*p == '.') {
			if (e) // Can't have dot in exponent
				return false;
			dot = true;
		}
		if (strchr( "+-", *p ) != 0) {
			if (sign) // Can't have multiple signs
				return false;
			if (dot) // Can't have sign after dot
				return false;
			if (digit) // Can't have sign after digits (except for exponent of course)
				return false;
			sign = true;
		}
		p++;
	}

	// Skip trailing separators
	while ((*p != 0) && (strchr( separators, *p ) != 0))
		p++;

	// Two separated parts: Not allowed
	if (*p != 0)
		return false;

	return true;
}



bool IsValidUnsigned( const char *s ) {

	const char *p;
	const char *separators = " \t\r\n";
	const char *allowed = "1234567890+";
	bool digit, sign;

	p = s;

	if (p == NULL)
		return false;

	// Skip leading separators
	while ((*p != 0) && (strchr( separators, *p ) != 0))
		p++;

	// Only separators: Not allowed
	if (*p == 0)
		return false;

	digit = false;
	sign = false;
	while ((strchr( separators, *p ) == 0) && (*p != 0)) {
		if (strchr( allowed, *p ) == NULL)
			return false; // Character not allowed at all
		if (strchr( "1234567890", *p ) != 0)
			digit = true;
		if (*p == '+') {
			if (sign) // Can't have multiple signs
				return false;
			if (digit) // Can't have sign after digits
				return false;
			sign = true;
		}
		p++;
	}

	// Skip trailing separators
	while ((*p != 0) && (strchr( separators, *p ) != 0))
		p++;

	// Two separated parts: Not allowed
	if (*p != 0)
		return false;

	return true;
}



bool IsValidInteger( const char *s ) {

	const char *p;
	const char *separators = " \t\r\n";
	const char *allowed = "1234567890+-";
	bool digit, sign;

	p = s;

	if (p == NULL)
		return false;

	// Skip leading separators
	while ((*p != 0) && (strchr( separators, *p ) != 0))
		p++;

	// Only separators: Not allowed
	if (*p == 0)
		return false;

	digit = false;
	sign = false;
	while ((strchr( separators, *p ) == 0) && (*p != 0)) {
		if (strchr( allowed, *p ) == NULL)
			return false; // Character not allowed at all
		if (strchr( "1234567890", *p ) != 0)
			digit = true;
		if (strchr( "+-", *p ) != 0) {
			if (sign) // Can't have multiple signs
				return false;
			if (digit) // Can't have sign after digits
				return false;
			sign = true;
		}
		p++;
	}

	// Skip trailing separators
	while ((*p != 0) && (strchr( separators, *p ) != 0))
		p++;

	// Two separated parts: Not allowed
	if (*p != 0)
		return false;

	return true;
}



std::string FormatBytes( double i ) {

	char buf[ 64 ], buf2[ 64 ];

	if (i < 0) {
		buf2[ 0 ] = '-';
		buf2[ 1 ] = 0;
		i = fabs( i );
	} else
		buf2[ 0 ] = 0;

	if (i > 1024.0*1024.0*1024.0*2.0)
		sprintf( buf, "%.2f GiB", i/1024.0/1024.0/1024.0 );
	else if (i > 1024.0*1024.0*2.0)
		sprintf( buf, "%.2f MiB", i/1024.0/1024.0 );
	else if (i > 1024.0*2.0)
		sprintf( buf, "%.2f KiB", i/1024.0 );
	else
		sprintf( buf, "%.0f Bytes", i );

	strcat( buf2, buf );

	return std::string( (const char*)buf2 );
}



std::string FormatBytesShort( double i ) {

	char buf[ 64 ], buf2[ 64 ];

	if (i < 0) {
		buf2[ 0 ] = '-';
		buf2[ 1 ] = 0;
		i = fabs( i );
	} else
		buf2[ 0 ] = 0;

	if (i > 1024.0*1024.0*1024.0*7.0)
		sprintf( buf, "%.0f GiB", i/1024.0/1024.0/1024.0 );
	else if (i > 1024.0*1024.0*7.0)
		sprintf( buf, "%.0f MiB", i/1024.0/1024.0 );
	else if (i > 1024.0*7.0)
		sprintf( buf, "%.0f KiB", i/1024.0 );
	else
		sprintf( buf, "%.0f Bytes", i );

	strcat( buf2,buf );

	return std::string( (const char*)buf2 );
}



char* pk_strrstr( char *haystack, const char *needle ) {

	char *r = NULL;

	if (needle[ 0 ] == 0)
		return haystack + strlen( haystack );

	while (true) {
		char *p = strstr( haystack, needle );
		if (p == NULL)
			return r;
		r = p;
		haystack = p + 1;
	}
}



std::string FormatList( const std::vector<int> & list, bool sort ) {

	std::string ts;
	std::vector<int> tlist;
	char buf[ 128 ];
	int z, b;


	tlist = list;
	if (sort)
		std::sort( tlist.begin(), tlist.end() );

	b = -1;
	for (z=0;z<(int)list.size();z++) {

		if (z+1 < (int)list.size()) {
			if (list[ z+1 ] == list[ z ]+1) {
				if (b == -1)
					b = z;
				continue;
			}
		}

		if (b != -1) {
			if (z-b > 1)
				sprintf( buf, "%d..%d", list[ b ], list[ z ] );
			else
				sprintf( buf, "%d, %d", list[ b ], list[ z ] );
			if (ts.length() != 0)
				ts += ", ";
			ts += buf;
			b = -1;
		} else {
			sprintf( buf, "%d", list[ z ] );
			if (ts.length() != 0)
				ts += ", ";
			ts += buf;
		}
	}

	return ts;
}



long CheckLargestNumber( const char *s ) {

	const char *p, *q;
	char buf[ 32 ];
	long ti, ti2;


	ti = 0;
	p = s;
	q = NULL;

	while (true) {

		if ((*p >= '0') && (*p <= '9')) {
			if (q == NULL)
				q = p;
		} else {
			if (q != NULL) {
				if (p-q > 31) // Overflow
					return 2147483647;
				memcpy( buf, q, p-q );
				buf[ p-q ] = 0;
				ti2 = atoi( buf );
				if (abs( ti2 ) > ti)
					ti = abs( ti2 );
				q = NULL;
			}
		}

		if (*p == 0)
			break;

		p++;
	}

	return ti;
}



std::string PK_LTrim( const std::string & s, const char* t ) {

	std::string ts = s;
	ts.erase( 0, ts.find_first_not_of( t ) );
	return ts;
}



std::string PK_RTrim( const std::string & s, const char* t ) {

	std::string ts = s;
	ts.erase( ts.find_last_not_of( t ) + 1 );
	return ts;
}



std::string PK_Trim( const std::string & s, const char* t ) {

	std::string ts = s;
	ts.erase( 0, ts.find_first_not_of( t ) );
	ts.erase( ts.find_last_not_of( t ) + 1 );
	return ts;
}




#ifdef __linux__



#include <signal.h>
#include <execinfo.h>


void PK_UninstallSignalHandler();



// Extract the relative address from the string obtained by "backtrace_symbols()",
// skipping entries which are outside of the main executable.
unsigned long FindRelAddress( const char *msg ) {

	const char *p, *q;
	char buf[ 32 ], *endptr;
	unsigned long addr;


	if (msg == NULL)
		return 0;

	p = strchr( msg, '(' );
	if (p == NULL)
		return 0;

	if (strstr( msg, "lib" ) != NULL)
		return 0;

	q = strstr( msg, g_sExeNameShort );
	if (q == NULL)
		return 0;
	if (q > p)
		return 0;

	p++;
	if (*p == '+')
		p++;
	q = strchr( p, ')' );
	if (q == NULL)
		return 0;

	if (q-p > 31)
		return 0;

	memcpy( buf, p, q-p );
	buf[q-p] = 0;
	endptr = NULL;

	addr = strtol( buf, &endptr, 16 );

	return addr;
}



void DumpLinuxBacktrace() {

	void *buffer[4096];
	char **strings, buf[1024], *p;
	unsigned long addr;
	int n, z, i, ml1, ml2;
	FILE *a;

	n = backtrace( buffer, 4096 );
	if (n <= 0) {
		pkprintf_err( "DumpLinuxBacktrace(): Could not retrieve stack trace.\n" );
		return;
	}
	strings = backtrace_symbols( buffer, n );
	if (strings == NULL)
		pkprintf_err( "DumpLinuxBacktrace(): Could not retrieve debug symbol strings.\n" );
	pkprintf_err( PK_COL_NORMAL, "Decoding line numbers... " );
	pkprintf_err( PK_COL_NORMAL, "(\"addr2line <addr> -f -i -C -e %s\")\n", g_sExeName );
	a = fopen( g_sExeName, "rb" );
	if (a != NULL) {
		fclose( a );
		ml1 = 1;
		ml2 = 1;
		for (z=0;z<n;z++) { // Detect address string lengths first
			addr = FindRelAddress( strings[z] );
			if (addr == 0)
				continue;
			addr--;
			sprintf( buf, "0x%lX", addr );
			if ((int)strlen( buf ) > ml1)
				ml1 = (int)strlen( buf );
			sprintf( buf, "%p", buffer[z] );
			if ((int)strlen( buf ) > ml2)
				ml2 = (int)strlen( buf );
		}
		for (z=0;z<n;z++) {
			addr = FindRelAddress( strings[ z ] );
			if (addr == 0)
				continue;
			addr--;
			pkprintf_err( PK_COL_WHITE, " # %2d ", n-z );
			sprintf( buf, "addr2line 0x%lX -f -i -C -e %s > pktmp.txt", addr, g_sExeName );
			system( buf );
			a = fopen( "pktmp.txt", "rb" );
			if (a == NULL) {
				pkprintf_err( "Error. Make sure you have the addr2line tool installed (part of \"binutils\")\n" );
				pkprintf_err( "and writing permission to the working directory.\n" );
				break;
			}
			pkprintf_err( PK_COL_BLUE, "- [ " );
			sprintf( buf, "0x%lX", addr );
			pkprintf_err( PK_COL_BLUE, "%*s |", ml1, buf );
			sprintf( buf, "%p", buffer[z] );
			pkprintf_err( PK_COL_BLUE, " %*s ] ", ml2, buf );
			i = 0;
			while (true) {
				fgets( buf, 1023, a );
				if (feof( a ))
					break;
				if (strlen( buf ) > 2) {
					if (i == 2) {
						i = 0;
						pkprintf_err( "\n%*s", ml1+ml2+16, "" );
					}
					buf[strlen( buf )-1] = 0;
					p = strrchr( buf, '/' );
					if (p == NULL)
						p = buf;
					else
						p++;
					if (i == 0) {
						pkprintf_err( PK_COL_YELLOW, "- " );
						pkprintf_err( PK_COL_YELLOW, "%-35s ", p );
					} else
						pkprintf_err( PK_COL_GREEN, "- %s ", p );
					i++;
				}
			}
			fclose( a );
			pkprintf_err( "\n" );
		}
		remove( "pktmp.txt" );
	} else
		pkprintf_err( "Could not locate \"%s\" :-(\n", g_sExeName );
}



void Crash() {
/*	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif*/
	PK_UninstallSignalHandler();
	pkprintf_err( "Prokyon apparently has crashed :-( Sorry.\n" );
	pkprintf_err( "Please send the log file to the developers, enabling them to fix this error.\n" );
	DumpLinuxBacktrace();
	pkprintf_err( "Delivering control to calling process.\n" );
	abort();
}



void CrashAbort() {
/*	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif*/
	PK_UninstallSignalHandler();
	pkprintf_err( "Prokyon had to abort execution.\n" );
	pkprintf_err( "Hopefully, the reason was printed above this message.\n" );
	DumpLinuxBacktrace();
	pkprintf_err( "Delivering control to calling process.\n" );
	abort();
}



void CrashTerm() {
/*	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif*/
	PK_UninstallSignalHandler();
	pkprintf_err( "Prokyon received a termination request (SIGTERM) from the operating system\n" );
	pkprintf_err( "and therefore has to stop execution.\n" );
	DumpLinuxBacktrace();
	pkprintf_err( "Delivering control to calling process.\n" );
	abort();
}



void CrashInt() {
/*	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif*/
	PK_UninstallSignalHandler();
	pkprintf_err( "Prokyon received an interrupt request (SIGINT) from the user.\n" );
	DumpLinuxBacktrace();
	pkprintf_err( "Delivering control to calling process.\n" );
	abort();
}



void SIGNAL_SEGV( int param ) {
/*	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif*/
	UNUSED(param);  // Suppress "unused parameter" warning
	pkprintf_err( "\n\n*** SIGSEGV caught: Segmentation Fault ***\n" );
	Crash();
}



void SIGNAL_FPE( int param ) {
/*	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif*/
	UNUSED(param);  // Suppress "unused parameter" warning
	pkprintf_err( "\n\n*** SIGFPE caught: Floating Point Exception ***\n" );
	Crash();
}



void SIGNAL_ILL( int param ) {
/*	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif*/
	UNUSED(param);  // Suppress "unused parameter" warning
	pkprintf_err( "\n\n*** SIGILL caught: Illegal Instruction ***\n" );
	Crash();
}



void SIGNAL_INT( int param ) {
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif
	UNUSED(param);  // Suppress "unused parameter" warning
	pkprintf_err( "\n\n*** SIGINT caught: Interrupt by User ***\n" );
	CrashInt();
}



void SIGNAL_ABRT( int param ) {
/*	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif*/
	UNUSED(param);  // Suppress "unused parameter" warning
	pkprintf_err( "\n\n*** SIGABRT caught: Abnormal Program Termination ***\n" );
	CrashAbort();
}



void SIGNAL_TERM( int param ) {
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif
	UNUSED(param);  // Suppress "unused parameter" warning
	pkprintf_err( "\n\n*** SIGTERM caught: Termination Request ***\n" );
	CrashTerm();
}



void SIGNAL_HANGUP( int param ) {
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (omp_get_thread_num() != 0)
			return;
	#endif
	UNUSED(param);  // Suppress "unused parameter" warning
	pkprintf_err( PK_COL_CYAN, "\n\n*** SIGHUP caught: Trying to Ignore Hangup ^^ ***\n" );
	signal( SIGHUP, SIGNAL_HANGUP );
}



void PK_InstallSignalHandler() {
	signal( SIGSEGV, SIGNAL_SEGV   );
	signal( SIGFPE,  SIGNAL_FPE    );
	signal( SIGILL,  SIGNAL_ILL    );
	signal( SIGINT,  SIGNAL_INT    );
	signal( SIGABRT, SIGNAL_ABRT   );
	signal( SIGTERM, SIGNAL_TERM   );
	signal( SIGHUP,  SIGNAL_HANGUP );
}



void PK_UninstallSignalHandler() {
	signal( SIGSEGV, SIG_DFL );
	signal( SIGFPE,  SIG_DFL );
	signal( SIGILL,  SIG_DFL );
	signal( SIGINT,  SIG_DFL );
	signal( SIGABRT, SIG_DFL );
	signal( SIGTERM, SIG_DFL );
	signal( SIGHUP,  SIG_DFL );
}



#else



void PK_InstallSignalHandler() {

}



#endif




const char* GetRevisionInfo_pk_database( unsigned int len );
const char* GetSourceVersion_pk_database();
const char* GetRevisionInfo_pk_file( unsigned int len );
const char* GetSourceVersion_pk_file();
const char* GetRevisionInfo_pk_instance( unsigned int len );
const char* GetSourceVersion_pk_instance();
const char* GetRevisionInfo_pk_interface( unsigned int len );
const char* GetSourceVersion_pk_interface();
const char* GetRevisionInfo_pk_linalg_eigen( unsigned int len );
const char* GetSourceVersion_pk_linalg_eigen();
const char* GetRevisionInfo_pk_math( unsigned int len );
const char* GetSourceVersion_pk_math();
const char* GetRevisionInfo_pk_memlog( unsigned int len );
const char* GetSourceVersion_pk_memlog();
const char* GetRevisionInfo_pk_misc( unsigned int len );
const char* GetSourceVersion_pk_misc();
const char* GetRevisionInfo_pk_model( unsigned int len );
const char* GetSourceVersion_pk_model();
const char* GetRevisionInfo_pk_random( unsigned int len );
const char* GetSourceVersion_pk_random();
const char* GetRevisionInfo_pk_system( unsigned int len );
const char* GetSourceVersion_pk_system();
const char* GetRevisionInfo_pk_timing( unsigned int len );
const char* GetSourceVersion_pk_timing();
const char* GetRevisionInfo_pk_tools( unsigned int len );
const char* GetSourceVersion_pk_tools();


#ifdef PK_MODEL_XFLARE
	const char* GetRevisionInfo_pk_model_xflare( unsigned int len );
	const char* GetSourceVersion_pk_model_xflare();
	const char* GetRevisionInfo_pk_model_xflare_input( unsigned int len );
	const char* GetSourceVersion_pk_model_xflare_input();
	const char* GetRevisionInfo_pk_model_xflare_optimize( unsigned int len );
	const char* GetSourceVersion_pk_model_xflare_optimize();
	const char* GetRevisionInfo_pk_model_xflare_selector( unsigned int len );
	const char* GetSourceVersion_pk_model_xflare_selector();
#endif


// The tools are not listed here: they hold main(), and the core has to link without them (e.g. in the tests).
/*#ifdef PK_BUILD_PKTOOL
	const char* GetRevisionInfo_pktool( unsigned int len );
	const char* GetSourceVersion_pktool();
#endif*/



void WriteRevisionInfo() {

	std::vector<const char*> sa;
	unsigned int z, len;


	pkprintf( "Revision information of the source code files:\n\n" );

	len = 0;

_begin:

	sa.push_back( GetRevisionInfo_pk_database( len ) );
	sa.push_back( GetRevisionInfo_pk_file( len ) );
	sa.push_back( GetRevisionInfo_pk_instance( len ) );
	sa.push_back( GetRevisionInfo_pk_interface( len ) );
	sa.push_back( GetRevisionInfo_pk_linalg_eigen( len ) );
	sa.push_back( GetRevisionInfo_pk_math( len ) );
	sa.push_back( GetRevisionInfo_pk_memlog( len ) );
	sa.push_back( GetRevisionInfo_pk_misc( len ) );
	sa.push_back( GetRevisionInfo_pk_model( len ) );
	sa.push_back( GetRevisionInfo_pk_random( len ) );
	sa.push_back( GetRevisionInfo_pk_system( len ) );
	sa.push_back( GetRevisionInfo_pk_timing( len ) );
	sa.push_back( GetRevisionInfo_pk_tools( len ) );

	#ifdef PK_MODEL_XFLARE
		sa.push_back( GetRevisionInfo_pk_model_xflare( len ) );
		sa.push_back( GetRevisionInfo_pk_model_xflare_input( len ) );
		sa.push_back( GetRevisionInfo_pk_model_xflare_optimize( len ) );
		sa.push_back( GetRevisionInfo_pk_model_xflare_selector( len ) );
	#endif

	// Tools not listed, see the declarations above
/*	#ifdef PK_BUILD_PKTOOL
		sa.push_back( GetRevisionInfo_pktool( len ) );
	#endif*/

	if (len == 0) {
		for (z=0;z<sa.size();z++)
			if (strlen( sa[ z ] ) > len)
				len = (unsigned int)strlen( sa[ z ] );
		sa.clear();
		goto _begin;
	}

	for (z=0;z<sa.size();z++)
		pkprintf( "  %s\n", sa[z] );

	pkprintf( "\n" );
}



void CheckSourceVersion() {

	const char *p;
	bool b;


	b = false;

	p = GetSourceVersion_pk_tools();

	if (strcmp( p, GetSourceVersion_pk_database() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_file() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_instance() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_interface() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_linalg_eigen() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_math() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_memlog() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_misc() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_model() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_random() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_system() ) != 0) b = true;
	if (strcmp( p, GetSourceVersion_pk_timing() ) != 0) b = true;

	#ifdef PK_MODEL_XFLARE
		if (strcmp( p, GetSourceVersion_pk_model_xflare() ) != 0) b = true;
		if (strcmp( p, GetSourceVersion_pk_model_xflare_input() ) != 0) b = true;
		if (strcmp( p, GetSourceVersion_pk_model_xflare_optimize() ) != 0) b = true;
		if (strcmp( p, GetSourceVersion_pk_model_xflare_selector() ) != 0) b = true;
	#endif

	// Tools not checked, see the declarations above
/*	#ifdef PK_BUILD_PKTOOL
		if (strcmp( p, GetSourceVersion_pktool() ) != 0) b = true;
	#endif*/


	if (b) {

		pkprintf_warn( "\n" );
		pkprintf_warn( "!!!!    Warning    !!!!\n" );
		pkprintf_warn( "The object files do not belong to the same source code version.\n" );
		pkprintf_warn( "Something went wrong with compiling. Expect problems and crashes.\n" );
		pkprintf_warn( "\n" );

		WriteRevisionInfo();
	}
}




double PKGetTime() {

	#ifdef _MSC_VER
		return timeGetTime() / 1000.0;
	#else
		struct timeval tv;
		gettimeofday( &tv, NULL );
		return ((double)tv.tv_sec + tv.tv_usec / 1.0e6);
	#endif
}




std::string FormatTime( double seconds ) {

	char buf[64];

	if (seconds > 3600.0*24.0)
		sprintf( buf, "%.0fd %02.0fh %02.0fm %06.3fs",
			floor(seconds/3600.0/24.0),
			floor(fmod(seconds/3600.0,24.0)),
			floor(fmod(seconds/60.0,60.0)),
			fmod(seconds,60.0)
		);
	else if (seconds > 3600.0)
		sprintf( buf, "%.0fh %02.0fm %06.3fs",
			floor(seconds/3600.0),
			floor(fmod(seconds/60.0,60.0)),
			fmod(seconds,60.0)
		);
	else if (seconds > 60.0)
		sprintf( buf, "%.0fm %06.3fs",
			floor(seconds/60.0),
			fmod(seconds,60.0)
		);
	else
		sprintf( buf, "%.3fs",
			seconds
		);

	return std::string( (const char*)buf );
}



std::string FormatTime_NoMS( double seconds ) {

	char buf[64];

	if (seconds > 3600.0*24.0)
		sprintf( buf, "%.0fd %02.0fh %02.0fm %02.0fs",
			floor(seconds/3600.0/24.0),
			floor(fmod(seconds/3600.0,24.0)),
			floor(fmod(seconds/60.0,60.0)),
			floor(fmod(seconds,60.0))
		);
	else if (seconds > 3600.0)
		sprintf( buf, "%.0fh %02.0fm %02.0fs",
			floor(seconds/3600.0),
			floor(fmod(seconds/60.0,60.0)),
			floor(fmod(seconds,60.0))
		);
	else if (seconds > 60.0)
		sprintf( buf, "%.0fm %02.0fs",
			floor(seconds/60.0),
			floor(fmod(seconds,60.0))
		);
	else
		sprintf( buf, "%.0fs",
			floor(seconds)
		);

	return std::string( (const char*)buf );
}



bool ParseIntList( const char *s, std::vector<int> &ia ) {

	const char *p, *q;
	char buf[32];
	int i, i2, z;
	bool m;

	i2 = -1;
	p = s;
	i = -1;
	m = false;

	while (*p != 0) {

		while (*p == ' ')
			p++;
		q = p;

		if (isdigit( *q )) {

			while (isdigit( *q ))
				q++;
			if (q-p >= 31) {
				pkprintf_err( "ParseIntList(): Error: Entry too long (%ld >= 31).\n", (long)(q-p) );
				return false;
			}
			memcpy( buf, p, q-p );
			buf[q-p] = 0;
			if (m)
				i2 = atoi( buf );
			else
				i = atoi( buf );

		} else if (*q == '-') {

			if (i == -1) {
				pkprintf_err( "ParseIntList(): Error: \"-\" without preceding number.\n" );
				return false;
			}
			m = true;
			q++;

		} else if (*q == ',') {

			if (m) {
				if (i2 == -1) {
					pkprintf_err( "ParseIntList(): Internal error.\n" );
					PKABORT;
				}
				for (z=i;z<=i2;z++)
					ia.push_back( z );
			} else
				ia.push_back( i );
			m = false;
			i = -1;
			i2 = -1;
			q++;

		} else {

			pkprintf_err( "ParseIntList(): Error: Invalid character \"%c\" (%d) while parsing integer list.\n", *q, *q );
			return false;
		}

		p = q;
	}

	if (m) {
		for (z=i;z<=i2;z++)
			ia.push_back( z );
	} else if (i != -1)
		ia.push_back( i );

	return true;
}



PK_INT_TYPE pk_modulo( PK_INT_TYPE k, PK_INT_TYPE n ) {
	return ((k %= n) < 0) ? k+n : k;
}




bool ArrayCheckFinite( const std::vector<double> & fa ) {

	int z;


	for (z=0;z<(int)fa.size();z++)
		if (!CheckFinite( fa[ z ] ))
			return false;

	return true;
}




bool ArrayCheckFinite( const std::vector<CPKVector3> & va ) {

	int z;


	for (z=0;z<(int)va.size();z++)
		if (!CheckFinite( va[ z ][ 0 ] ) || !CheckFinite( va[ z ][ 1 ] ) || !CheckFinite( va[ z ][ 2 ] ))
			return false;

	return true;
}




double ArrayAbsMax( const std::vector<double> & fa ) {

	int z;
	double tf;


	tf = 0;

	for (z=0;z<(int)fa.size();z++)
		if (fa[ z ] > tf)
			tf = fa[ z ];

	return tf;
}




double ArrayAbsMax( const std::vector<CPKVector3> & va ) {

	int z;
	double tf;


	tf = 0;

	for (z=0;z<(int)va.size();z++)
		if (va[ z ].GetLengthSqr() > tf)
			tf = va[ z ].GetLengthSqr();

	return sqrt( tf );
}




void PK_HSV_to_RGB( double h, double s, double v, double &r, double &g, double &b ) {

	double f, p, q, t;
	int hi;

	hi = (int)floor(h * 6.0);
	f = h * 6.0 - hi;
	p = v * (1.0 - s);
	q = v * (1.0 - s * f);
	t = v * (1.0 - s * (1.0 - f) );

	switch(hi) {
		case 0:
		case 6: r = v; g = t; b = p; break;
		case 1: r = q; g = v; b = p; break;
		case 2: r = p; g = v; b = t; break;
		case 3: r = p; g = q; b = v; break;
		case 4: r = t; g = p; b = v; break;
		case 5: r = v; g = p; b = q; break;
		default:
			pkprintf_err( "\nPK_HSV_to_RGB(): Internal error: %f\n", h * 6.0 );
			PKABORT;
	}
}



unsigned long PK_HSV_to_RGB_Integer( double h, double s, double v ) {

	double f, p, q, t, r=0, g=0, b=0;
	int ir, ig, ib;
	int hi;

	hi = (int)floor(h * 6.0);
	f = h * 6.0 - hi;
	p = v * (1.0 - s);
	q = v * (1.0 - s * f);
	t = v * (1.0 - s * (1.0 - f) );

	switch( hi ) {
		case 0:
		case 6: r = v; g = t; b = p; break;
		case 1: r = q; g = v; b = p; break;
		case 2: r = p; g = v; b = t; break;
		case 3: r = p; g = q; b = v; break;
		case 4: r = t; g = p; b = v; break;
		case 5: r = v; g = p; b = q; break;
		default:
			pkprintf_err( "\nPK_HSV_to_RGB_Integer(): Internal error: %f\n", h * 6.0 );
			PKABORT;
	}

	ir = (int)floor( r*256.0 );
	ig = (int)floor( g*256.0 );
	ib = (int)floor( b*256.0 );

	if (ir < 0)
		ir = 0;
	if (ir > 255)
		ir = 255;

	if (ig < 0)
		ig = 0;
	if (ig > 255)
		ig = 255;

	if (ib < 0)
		ib = 0;
	if (ib > 255)
		ib = 255;

	return (ir<<16) + (ig<<8) + ib;
}



void PK_RGB_to_HSV( double r, double g, double b, double &h, double &s, double &v ) {

	double mi, ma;

	mi = MIN3( r, g, b );
	ma = MAX3( r, g, b );

	if (mi == ma)
		h = 0;
	else if (ma == r)
		h = 60.0 * (      (g - b) / (ma - mi));
	else if (ma == g)
		h = 60.0 * (2.0 + (b - r) / (ma - mi));
	else // if (ma == b)
		h = 60.0 * (4.0 + (r - g) / (ma - mi));

	h /= 360.0;
	if (h < 0)
		h += 1.0;
	if (h >= 1.0)
		h -= 1.0;

	if (mi == ma)
		s = 0;
	else
		s = (ma - mi) / ma;

	v = ma;
}



std::string ProtectHTMLCharacters( std::string s ) {

	StringReplaceAll( s, "&", "&amp;" );
	StringReplaceAll( s, "'", "&#39;" );
	StringReplaceAll( s, "\"", "&quot;" );
	StringReplaceAll( s, "<", "&lt;" );
	StringReplaceAll( s, ">", "&gt;" );

	return s;
}



void pk_gets( std::string & buf ) {

	char tbuf[256];

	buf = "";

	while (true) {
		tbuf[0] = 0;
		fgets( tbuf, 256, stdin );
		buf += (const char*)tbuf;
		if (strlen( tbuf ) < 255)
			break;
	}

	if (buf.length() != 0)
		buf.erase( buf.end()-1 );
}



int pk_vsprintf_to( std::string & str, const char *s, va_list args ) {

	char buf[256], *tbuf=NULL;
	int i, k;

	#if defined(_MSC_VER) && (_MSC_VER < 1800)
		i = _vsnprintf( buf, 256, s, args );
	#else
		i = vsnprintf( buf, 256, s, args );
	#endif

	if ((i >= 0) && (i < 256)) {

		str = (const char*)buf;
		return i;

	} else if (i >= 256) {

		//tbuf = new char[i+1];
		PK_NEW_ARRAY( tbuf, char, i+1 );
		#if defined(_MSC_VER) && (_MSC_VER < 1800)
			k = _vsnprintf( tbuf, i+1, s, args );
		#else
			k = vsnprintf( tbuf, i+1, s, args );
		#endif
		str = (const char*)tbuf;
		delete[] tbuf;
		return k;

	} else { // i < 0

		i = 512;
		while (true) {

			//tbuf = new char[i+1];
			PK_NEW_ARRAY( tbuf, char, i+1 );
			#if defined(_MSC_VER) && (_MSC_VER < 1800)
				k = _vsnprintf( tbuf, i+1, s, args );
			#else
				k = vsnprintf( tbuf, i+1, s, args );
			#endif
			if ((k >= 0) && (k < i+1)) {
				str = (const char*)tbuf;
				delete[] tbuf;
				return k;
			}
			delete[] tbuf;
			i *= 2;
		}
	}

	return -1; // Never reached
}



int pk_sprintf_to( std::string & str, const char *s, ... ) {

	va_list args;
	int i;

	va_start( args, s );
	i = pk_vsprintf_to( str, s, args );
	va_end( args );

	return i;
}



std::string pk_sprintf( const char *s, ... ) {

	va_list args;
	std::string ts;

	va_start( args, s );
	pk_vsprintf_to( ts, s, args );
	va_end( args );

	return ts;
}



bool AskYesNo( const char *s, int def, ... ) {

	std::string buf, obuf;
	va_list args;

	va_start( args, def );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0)
		return (def != 0);
	if ((strcmp_nocase( buf.c_str(), "y" ) == 0) || (strcmp_nocase( buf.c_str(), "yes" ) == 0))
		return true;
	if ((strcmp_nocase( buf.c_str(), "n" ) == 0) || (strcmp_nocase( buf.c_str(), "no" ) == 0))
		return false;
	pkprintf_err( "Invalid input. Enter \"y\" or \"n\".\n" );
	goto _again;
	return false; // Never happens ^^
}



bool AskYesNo_ND( const char *s, ... ) {

	std::string buf, obuf;
	va_list args;

	va_start( args, s );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0) {
		pkprintf_err( "There is no default value. Enter \"y\" or \"n\".\n" );
		goto _again;
	}
	if ((strcmp_nocase( buf.c_str(), "y" ) == 0) || (strcmp_nocase( buf.c_str(), "yes" ) == 0))
		return true;
	if ((strcmp_nocase( buf.c_str(), "n" ) == 0) || (strcmp_nocase( buf.c_str(), "no" ) == 0))
		return false;
	pkprintf_err( "Invalid input. Enter \"y\" or \"n\".\n" );
	goto _again;
	return false; // Never happens ^^
}



int AskUnsignedInteger( const char *s, int def, ... ) {

	int i;
	std::string buf, obuf;
	va_list args;

	va_start( args, def );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0)
		return def;
	if (buf.length() > 9)
		goto _invalid;
	if (!IsValidUnsigned( buf.c_str() ))
		goto _invalid;
	i = atoi( buf.c_str() );
	return i;
_invalid:
	pkprintf_err( "Invalid input. Enter a non-negative integer number.\n" );
	goto _again;
	return 0; // Never happens ^^
}



int AskInteger( const char *s, int def, ... ) {

	int i;
	std::string buf, obuf;
	va_list args;

	va_start( args, def );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0)
		return def;
	if (buf.length() > 9)
		goto _invalid;
	if (!IsValidInteger( buf.c_str() ))
		goto _invalid;
	i = atoi( buf.c_str() );
	return i;
_invalid:
	pkprintf_err( "Invalid input. Enter an integer number.\n" );
	goto _again;
	return 0; // Never happens ^^
}



int AskUnsignedInteger_ND( const char *s, ... ) {

	int i;
	std::string buf, obuf;
	va_list args;

	va_start( args, s );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0) {
		pkprintf_err( "There is no default value. Enter a positive integer number.\n" );
		goto _again;
	}
	if (buf.length() > 9)
		goto _invalid;
	if (!IsValidUnsigned( buf.c_str() ))
		goto _invalid;
	i = atoi( buf.c_str() );
	return i;
_invalid:
	pkprintf_err( "Invalid input. Enter a positive integer number.\n" );
	goto _again;
	return 0; // Never happens ^^
}



int AskRangeInteger( const char *s, int mini, int maxi, int def, ... ) {

	int i;
	std::string buf, obuf;
	va_list args;

	va_start( args, def );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0)
		return def;
	if (buf.length() > 9)
		goto _invalid;
	if (!IsValidInteger( buf.c_str() ))
		goto _invalid;
	i = atoi( buf.c_str() );
	if ((i >= mini) && (i <= maxi))
		return i;
_invalid:
	pkprintf_err( "Invalid input. Enter an integer number between %d and %d.\n", mini, maxi );
	goto _again;
	return 0; // Never happens ^^
}



double AskRangeFloat( const char *s, double mini, double maxi, double def, ... ) {

	double f;
	std::string buf, obuf;
	va_list args;

	va_start( args, def );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0)
		return def;
	if (!IsValidFloat( buf.c_str() ))
		goto _invalid;
	f = atof( buf.c_str() );
	if ((f >= mini) && (f <= maxi))
		return f;
_invalid:
	pkprintf_err( "Invalid input. Enter a real number between %f and %f.\n", mini, maxi );
	goto _again;
	return 0; // Never happens ^^
}



int AskRangeInteger_ND( const char *s, int mini, int maxi, ... ) {

	int i;
	std::string buf, obuf;
	va_list args;

	va_start( args, maxi );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0) {
		pkprintf_err( "There is no default value. Enter an integer number between %d and %d.\n", mini, maxi );
		goto _again;
	}
	if (buf.length() > 9)
		goto _invalid;
	if (!IsValidInteger( buf.c_str() ))
		goto _invalid;
	i = atoi( buf.c_str() );
	if ((i >= mini) && (i <= maxi))
		return i;
_invalid:
	pkprintf_err( "Invalid input. Enter an integer number between %d and %d.\n", mini, maxi );
	goto _again;
	return 0; // Never happens ^^
}



void AskString_ND( const char *s, std::string *buf, ... ) {

	std::string obuf;
	va_list args;

	va_start( args, buf );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( *buf );
	if (buf->length() == 0) {
		pkprintf_err( "There is no default value. Enter a character string.\n" );
		goto _again;
	}
}



void AskString( const char *s, std::string *buf, const char *def, ... ) {

	std::string obuf;
	va_list args;

	va_start( args, def );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

	pkprintf( "%s", obuf.c_str() );
	pk_gets( *buf );
	if (buf->length() == 0)
		(*buf) = def;
}



double AskFloat_ND( const char *s, ... ) {

	double d;
	std::string buf, obuf;
	va_list args;

	va_start( args, s );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0)
		goto _invalid;
	if (!IsValidFloat( buf.c_str() ))
		goto _invalid;
	d = atof( buf.c_str() );
	return d;
_invalid:
	pkprintf_err( "Invalid input. Enter a real number.\n" );
	goto _again;
	return 0; // Never happens ^^
}



double AskFloat( const char *s, double def, ... ) {

	double d;
	std::string buf, obuf;
	va_list args;

	va_start( args, def );
	pk_vsprintf_to( obuf, s, args );
	va_end( args );

_again:
	pkprintf( "%s", obuf.c_str() );
	pk_gets( buf );
	if (buf.length() == 0)
		return def;
	if (!IsValidFloat( buf.c_str() ))
		goto _invalid;
	d = atof( buf.c_str() );
	return d;
_invalid:
	pkprintf_err( "Invalid input. Enter a real number.\n" );
	goto _again;
	return 0; // Never happens ^^
}





/*********************************************************************************
****                                                                          ****
****    Portable and safe ports of sprintf() and vsprintf() to std::string    ****
****                                                                          ****
*********************************************************************************/


// Pre-C++11 va_copy portability: va_copy was standardized in C++11 and Visual Studio 2013.
// STRFMT_VA_COPY falls back to __va_copy on older GCC/Clang toolchains and plain assignment
// on older MSVC (where va_list is a char*).
#if defined(va_copy)
	#define STRFMT_VA_COPY(dst, src) va_copy(dst, src)
#elif defined(__va_copy)
	#define STRFMT_VA_COPY(dst, src) __va_copy(dst, src)
#else
	#define STRFMT_VA_COPY(dst, src) ((dst) = (src))
#endif




std::string pk_vstring_format( const char* fmt, std::va_list args ) {

	if (!fmt) {
		return std::string();
	}

	// Fast path: format into a stack buffer using a copy of args so the
	// caller's va_list stays valid if we fall through to the slow path.
	char stack_buf[256];
	std::va_list args_copy;

	STRFMT_VA_COPY(args_copy, args);
	int needed = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, args_copy);
	va_end(args_copy);

	if (needed < 0) {
		throw std::runtime_error("vstring_format: formatting error");
	}

	if (static_cast<std::size_t>(needed) < sizeof(stack_buf)) {
		return std::string(stack_buf, static_cast<std::size_t>(needed));
	}

	// Slow path: allocate the exact size needed (+1 for the null terminator).
	std::vector<char> heap_buf(static_cast<std::size_t>(needed) + 1);

	STRFMT_VA_COPY(args_copy, args);
	int written = std::vsnprintf(&heap_buf[0], heap_buf.size(), fmt, args_copy);
	va_end(args_copy);

	if (written < 0 || static_cast<std::size_t>(written) >= heap_buf.size()) {
		throw std::runtime_error("vstring_format: formatting error");
	}

	return std::string(&heap_buf[0], static_cast<std::size_t>(written));
}




std::string pk_string_format( const char* fmt, ... ) {

	std::va_list args;
	va_start(args, fmt);
	try {
		std::string result = pk_vstring_format(fmt, args);
		va_end(args);
		return result;
	} catch (...) {
		va_end(args);
		throw;
	}
}




void AddLibraryCredits( const char *shname, const char *name, const char *version, const char *license, const char *source ) {

	CPKLibraryCredits *plc;

	plc = new CPKLibraryCredits();
	g_oaLibraryCredits.push_back( plc );
	plc->m_sShort = shname;
	plc->m_sName = name;
	plc->m_sVersion = version;
	plc->m_sLicense = license;
	plc->m_sSource = source;
}



void AddLibraryCredits() {

	#ifdef PK_BUILD_LZMA
		AddLibraryCredits( "LZMA", "LZMA SDK", "Version 04/2023", "Public domain",
			"(c) Igor Pavlov, see https://7-zip.org/sdk.html" );
	#endif

	#ifdef PK_BUILD_BASE64
		AddLibraryCredits( "BASE64", "Base64", "Version 1.3 (03/2006)", "BSD",
			"(c) 2005, 2006 Nick Galbreath, see http://modp.com/release/base64" );
	#endif

	#ifdef PK_BUILD_SHA2
		AddLibraryCredits( "SHA2", "SHA-2", "Version 05/2023", "BSD zero clause",
			"(c) Alain Mosnier, see https://github.com/amosnier/sha-2" );
	#endif

	#ifdef PK_BUILD_L_BFGS_B_C
		AddLibraryCredits( "LBFGSBC", "L-BFGS-B-C", "Version 3.0 (04/2011)", "BSD 3-clause",
			"(c) Stephen Becker, see https://github.com/stephenbeckr/L-BFGS-B-C" );
	#endif

	#ifdef PK_BUILD_EIGEN
		AddLibraryCredits( "EIGEN", "", "Version 3.4.0 (08/2021)", "",
			"" );
	#endif

	AddLibraryCredits( "", "MT19937 Pseudo Random Number Gen.", "", "Custom (permissive)",
		"(c) 1997-2005 Makoto Matsumoto, Takuji Nishimura, Mutsuo Saito, see https://github.com/clibs/mt19937ar" );
}




void ClearLibraryCredits() {

	for (int z=0;z<(int)g_oaLibraryCredits.size();z++)
		delete g_oaLibraryCredits[ z ];

	g_oaLibraryCredits.clear();
}





// Keep this part at the end (includes may perturb the code above)


#ifdef _MSC_VER
	#include <direct.h>
#endif


#ifdef _WIN64
	#include <intrin.h> // for __cpuid
#endif


#if defined(__linux__) || defined(__APPLE__)
	#include <unistd.h>
	#include <sys/resource.h>
#endif



#if defined(__APPLE__) && defined(__MACH__)
    #include <cstdint>
    #include <sys/sysctl.h>
    #include <sys/types.h>
#elif defined(__linux__)
    #include <sys/sysinfo.h>
    #include <unistd.h>
#elif defined(__unix__) || defined(__unix) || defined(_POSIX_VERSION)
    #include <unistd.h>
#endif


#include <limits.h>



/**
 * Returns the total physical memory (RAM) on the machine in bytes.
 * Returns 0 if the query fails or the platform is unsupported.
 */
double get_total_physical_memory_bytes() {

	#if defined(_MSC_VER) // windows.h is only included for MSVC
		MEMORYSTATUSEX status;
		status.dwLength = sizeof( status );
		if (GlobalMemoryStatusEx( &status ) != 0)
			return (double)status.ullTotalPhys;
		return 0.0;

	#elif defined(__APPLE__) && defined(__MACH__)
		int mib[2] = { CTL_HW, HW_MEMSIZE };
		std::uint64_t memsize = 0;
		std::size_t length = sizeof(memsize);
		if ((sysctl( mib, 2u, &memsize, &length, nullptr, 0u ) == 0) && (length == sizeof(memsize)))
			return (double)memsize;
		return 0.0;

	#elif defined(__linux__)
		// Primary: POSIX sysconf
		#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
		{
			const long pages = sysconf(_SC_PHYS_PAGES);
			const long page_size = sysconf(_SC_PAGESIZE);
			if ((pages > 0) && (page_size > 0))
				return (double)pages * page_size;
		}
		#endif

		// Fallback: Linux-specific sysinfo
		struct sysinfo info;
		if (sysinfo(&info) == 0)
			return (double)info.totalram * info.mem_unit;
		return 0.0;

	#elif (defined(__unix__) || defined(__unix) || defined(_POSIX_VERSION)) &&  defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
		const long pages = sysconf(_SC_PHYS_PAGES);
		const long page_size = sysconf(_SC_PAGESIZE);
		if ((pages > 0) && (page_size > 0))
			return (double)pages * page_size;
		return 0.0;

	#else
		return 0.0;
	#endif
}




//>>>BETA

/*
// Fills the stack until crash to estimate stack size...
void DummyStack( int depth ) {

	volatile char buf[16*1024];
	buf[0] = 0;
	(void)buf[0];
	pkprintf( "@@ d=%4d, s=%.2f MiB\n", depth, depth*16.0/1024.0 );
	DummyStack( depth+1 );
}
*/

//<<<BETA



// Only 86 machines have CPUID instruction...
#if defined(__x86_64__) || defined(_M_X64) || defined(__x86_64) || defined(_M_AMD64) || defined(__amd64__) || \
    defined(__amd64)    || defined(i386)   || defined(__i386__) || defined(__i386)   || defined(_M_IX86)   || \
    defined(__X86__)    || defined(_X86_)  || defined(__I86__)  || defined(_M_I86)

	#ifdef _WIN32

		#ifdef _WIN64

			void CPKCPUID::pk_cpuid( unsigned int CPUInfo[4], unsigned int InfoType ) const {
				__cpuid( (int*)CPUInfo, InfoType );
			}

			void CPKCPUID::pk_cpuidex( unsigned int CPUInfo[4], unsigned int InfoType, unsigned int ECXValue ) const {
				__cpuidex( (int*)CPUInfo, InfoType, ECXValue );
			}

			bool CPKCPUID::cpuid_available() const { return true; }

		#else

			// https://stackoverflow.com/a/8941889

			void CPKCPUID::pk_cpuid( unsigned int CPUInfo[4], unsigned int InfoType ) const {
				__asm {
					mov    esi, CPUInfo
					mov    eax, InfoType
					xor    ecx, ecx
					cpuid
					mov    dword ptr [esi +  0], eax
					mov    dword ptr [esi +  4], ebx
					mov    dword ptr [esi +  8], ecx
					mov    dword ptr [esi + 12], edx
				}
			}

			void CPKCPUID::pk_cpuidex( unsigned int CPUInfo[4], unsigned int InfoType, unsigned int ECXValue ) const {
				__asm {
					mov    esi, CPUInfo
					mov    eax, InfoType
					mov    ecx, ECXValue
					cpuid
					mov    dword ptr [esi +  0], eax
					mov    dword ptr [esi +  4], ebx
					mov    dword ptr [esi +  8], ecx
					mov    dword ptr [esi + 12], edx
				}
			}

			bool CPKCPUID::cpuid_available() const { return true; }

		#endif

	#elif defined(__GNUC__)

		// https://stackoverflow.com/a/4823889

		void CPKCPUID::pk_cpuid( unsigned int CPUInfo[4], unsigned int InfoType ) const {
			asm volatile (
				"cpuid" : "=a" (CPUInfo[0]), "=b" (CPUInfo[1]), "=c" (CPUInfo[2]), "=d" (CPUInfo[3])
						: "a" (InfoType), "c" (0)
			);
		}

		void CPKCPUID::pk_cpuidex( unsigned int CPUInfo[4], unsigned int InfoType, unsigned int ECXValue ) const {
			asm volatile (
				"cpuid" : "=a" (CPUInfo[0]), "=b" (CPUInfo[1]), "=c" (CPUInfo[2]), "=d" (CPUInfo[3])
						: "a" (InfoType), "c" (ECXValue)
			);
		}

		bool CPKCPUID::cpuid_available() const { return true; }

	#else

		void CPKCPUID::pk_cpuid( unsigned int CPUInfo[4], unsigned int InfoType ) const {
			UNUSED(CPUInfo); UNUSED(InfoType);
		}

		void CPKCPUID::pk_cpuidex( unsigned int CPUInfo[4], unsigned int InfoType, unsigned int ECXValue ) const {
			UNUSED(CPUInfo); UNUSED(InfoType); UNUSED(ECXValue);
		}

		bool CPKCPUID::cpuid_available() const { return false; }

	#endif

#else // Not x86

	void CPKCPUID::pk_cpuid( unsigned int CPUInfo[4], unsigned int InfoType ) const {
		UNUSED(CPUInfo); UNUSED(InfoType);
	}

	void CPKCPUID::pk_cpuidex( unsigned int CPUInfo[4], unsigned int InfoType, unsigned int ECXValue ) const {
		UNUSED(CPUInfo); UNUSED(InfoType); UNUSED(ECXValue);
	}

	bool CPKCPUID::cpuid_available() const { return false; }

#endif



CPKCPUID::CPKCPUID() : m_iStepping( -1 ), m_iModel( -1 ), m_iFamily( -1 ), m_iNPages( -1 ), m_iNExtPages( -1 ),
                         m_bGathered( false ) {

	// see  https://en.wikipedia.org/wiki/CPUID
	// [Name], [Page], [Subpage], [Register e{a,b,c,d}x], [Bit]

	m_oaFeatures.push_back( CPKCPUIDFeature( "MMX",              1, 0, 3, 23 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "SSE",              1, 0, 3, 25 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "SSE2",             1, 0, 3, 26 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "SSE3",             1, 0, 2,  0 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "SSSE3",            1, 0, 2,  9 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "SSE4.1",           1, 0, 2, 19 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "SSE4.2",           1, 0, 2, 20 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "SSE4A",   0x80000001, 0, 2,  6 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "POPCNT",           1, 0, 2, 23 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "AES",              1, 0, 2, 25 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "FMA3",             1, 0, 2, 12 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "FMA4",    0x80000001, 0, 2, 16 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "AVX",              1, 0, 2, 28 ) );

	m_oaFeatures.push_back( CPKCPUIDFeature( "AVX2",             7, 0, 1,  5 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "AVX512F",          7, 0, 1, 16 ) );
	m_oaFeatures.push_back( CPKCPUIDFeature( "SHA",              7, 0, 1, 29 ) );

	m_oaFeatures.push_back( CPKCPUIDFeature( "SHA512",           7, 1, 0,  0 ) );
}



bool CPKCPUID::IsAvailable() const {

	return cpuid_available();
}



void CPKCPUID::GatherInfo() {

	unsigned int res[4], zs, ti;
	int z;
	char buf[13], brand[49], *p;


	if (!cpuid_available())
		return;

	pk_cpuid( res, 0 );

	m_oaPages.push_back( CPKCPUIDPage( res ) );

	m_iNPages = res[0];

	memcpy( &buf[0], &res[1], 4 );
	memcpy( &buf[4], &res[3], 4 );
	memcpy( &buf[8], &res[2], 4 );
	buf[12] = 0;
	p = &buf[ strlen( buf )-1 ];
	while ((*p == ' ') || (*p == '\t') || (*p == '\r') || (*p == '\n')) {
		*p = 0;
		p--;
	}
	m_sVendor = (const char*)buf;

	for (z=1;z<=m_iNPages;z++) {
		pk_cpuid( res, z );
		m_oaPages.push_back( CPKCPUIDPage( res ) );
		if (z == 4) {
			for (zs=1;zs<=5;zs++) {
				pk_cpuidex( res, z, zs );
				m_oaPages.back().PushSubPage( res );
			}
		}
		if (z == 7) {
			for (zs=1;zs<=2;zs++) {
				pk_cpuidex( res, z, zs );
				m_oaPages.back().PushSubPage( res );
			}
		}
	}


	if (m_iNPages >= 1) {

		int efam, emod, /*typ,*/ fam, mod, step;

		ti = m_oaPages[1].m_iaaVal[0][0];

		step =  ti        &  15;
		mod  = (ti >>  4) &  15;
		fam  = (ti >>  8) &  15;
		//typ  = (ti >> 12) &  15;
		emod = (ti >> 16) &  15;
		efam = (ti >> 20) & 255;

		//pkprintf( "step %d, mod %d, fam %d, typ %d, emod %d, efam %d\n",step,mod,fam,typ,emod,efam);

		m_iStepping = step;

		if ((fam == 6) || (fam == 15))
			m_iModel = emod*16 + mod;
		else
			m_iModel = mod;

		if (fam == 15)
			m_iFamily = fam + efam;
		else
			m_iFamily = fam;
	}


	pk_cpuid( res, 0x80000000 );

	m_oaExtPages.push_back( CPKCPUIDPage( res ) );

	m_iNExtPages = res[0] - 0x80000000;

	for (z=1;z<=m_iNExtPages;z++) {
		pk_cpuid( res, z+0x80000000 );
		m_oaExtPages.push_back( CPKCPUIDPage( res ) );
	}

	if (m_iNExtPages >= 4) {
		memcpy( &brand[0],  &m_oaExtPages[2].m_iaaVal[0][0], 16 );
		memcpy( &brand[16], &m_oaExtPages[3].m_iaaVal[0][0], 16 );
		memcpy( &brand[32], &m_oaExtPages[4].m_iaaVal[0][0], 16 );
		brand[48] = 0;
		p = &brand[ strlen( brand )-1 ];
		while ((*p == ' ') || (*p == '\t') || (*p == '\r') || (*p == '\n')) {
			*p = 0;
			p--;
		}
		m_sBrand = (const char*)brand;
	}

	m_bGathered = true;
}



void CPKCPUID::PrintInfo() const {

	int z, cs;


	if (!cpuid_available()) {
		pkprintf_warn( "\nCPKCPUID::PrintInfo: CPUID not available.\n\n" );
		return;
	}

	if (!m_bGathered) {
		pkprintf_warn( "\nCPKCPUID::PrintInfo: Not yet gathered.\n\n" );
		return;
	}

	pkprintf( "\n>>> CPUID PrintInfo >>>\n" );

	pkprintf( "  Vendor:   \"%s\"\n", m_sVendor.c_str() );
	pkprintf( "  Brand:    \"%s\"\n", m_sBrand.c_str() );

	pkprintf( "  Features:" );
	for (z=0;z<(int)m_oaFeatures.size();z++)
		if (feature_avail(z))
			pkprintf( " %s", m_oaFeatures[z].m_sName.c_str() );
	pkprintf( "\n" );

	if (m_iNPages >= 4) {

		// https://stackoverflow.com/a/64607673

		for (z=0;z<(int)m_oaPages[4].m_iaaVal.size();z++) {
			if ((m_oaPages[4].m_iaaVal[z][0] & 31) == 0)
				break;
			pkprintf( "### %2d:\n", z );
			switch( m_oaPages[4].m_iaaVal[z][0] & 31 ) {
				case 0: pkprintf( "  Empty\n" ); break;
				case 1: pkprintf( "  Data\n" ); break;
				case 2: pkprintf( "  Instruction\n" ); break;
				case 3: pkprintf( "  Unified\n" ); break;
				default: pkprintf( "  Unknown\n" );
			}
			cs = 1;
			pkprintf( "  Level %d\n", (m_oaPages[4].m_iaaVal[z][0] >> 5) & 7 );
			pkprintf( "  FA? %d\n", (m_oaPages[4].m_iaaVal[z][0] >> 9) & 1 );
			pkprintf( "  Threads sharing this cache %d\n", ((m_oaPages[4].m_iaaVal[z][0] >> 14) & 4095) + 1);
			pkprintf( "  Cores on die %d\n", ((m_oaPages[4].m_iaaVal[z][0] >> 26) & 127) + 1 );
			pkprintf( "  Line Size %d\n", (m_oaPages[4].m_iaaVal[z][1] & 4095) + 1 );
			cs *= ((m_oaPages[4].m_iaaVal[z][1] & 4095) + 1);
			pkprintf( "  Partitions %d\n", ((m_oaPages[4].m_iaaVal[z][1] >> 12) & 1023) + 1 );
			cs *= (((m_oaPages[4].m_iaaVal[z][1] >> 12) & 1023) + 1);
			pkprintf( "  Associaticity %d\n", ((m_oaPages[4].m_iaaVal[z][1] >> 22) & 1023) + 1 );
			cs *= (((m_oaPages[4].m_iaaVal[z][1] >> 22) & 1023) + 1);
			pkprintf( "  Sets %d\n", m_oaPages[4].m_iaaVal[z][2] + 1 );
			cs *= (m_oaPages[4].m_iaaVal[z][2] + 1);
			pkprintf( "  Cache size: %d kiB\n", cs/1024 );
		}

	}

//>>>BETA

	// https://stackoverflow.com/a/64607673

/*	if (m_iNExtPages >= 6) {
		unsigned int
			dataCache_size = (m_oaExtPages[6].m_iaVal[2] >> 24) & 0xFF,
			dataCache_associativity = (m_oaExtPages[6].m_iaVal[2] >> 16) & 0xFF,
			dataCache_linesPerTag = (m_oaExtPages[6].m_iaVal[2] >> 8) & 0xFF,
			dataCache_lineSize = m_oaExtPages[6].m_iaVal[2] & 0xFF;

		unsigned int
			instrCache_size = (m_oaExtPages[6].m_iaVal[3] >> 24) & 0xFF,
			instrCache_associativity = (m_oaExtPages[6].m_iaVal[3] >> 16) & 0xFF,
			instrCache_linesPerTag = (m_oaExtPages[6].m_iaVal[3] >> 8) & 0xFF,
			instrCache_lineSize = m_oaExtPages[6].m_iaVal[3] & 0xFF;
		pkprintf(
			"L1 Data Cache:\n"
			"\tSize: %d KB\n"
			"\tAssociativity: %d\n"
			"\tLines per Tag: %d\n"
			"\tLine Size: %d B\n"
			"\n"
			"L1 Instruction Cache:\n"
			"\tSize: %d KB\n"
			"\tAssociativity: %d\n"
			"\tLines per Tag: %d\n"
			"\tLine Size: %d B\n"
			,
			dataCache_size,
			dataCache_associativity,
			dataCache_linesPerTag,
			dataCache_lineSize,
			instrCache_size,
			instrCache_associativity,
			instrCache_linesPerTag,
			instrCache_lineSize
		);
	}*/

/*	unsigned char ubuf[16];

	if (m_iNExtPages >= 2) {
		if ((m_oaPages[2].m_iaVal[0] & 0xFF) != 0x01)
			pkprintf( "Not supported.\n" );
		memset( ubuf, 0, 16 );
		if ((m_oaPages[2].m_iaVal[0] & 0x80000000) == 0)
			memcpy( &ubuf[ 0], &m_oaPages[2].m_iaVal[0], 4 );
		if ((m_oaPages[2].m_iaVal[1] & 0x80000000) == 0)
			memcpy( &ubuf[ 4], &m_oaPages[2].m_iaVal[1], 4 );
		if ((m_oaPages[2].m_iaVal[2] & 0x80000000) == 0)
			memcpy( &ubuf[ 8], &m_oaPages[2].m_iaVal[2], 4 );
		if ((m_oaPages[2].m_iaVal[3] & 0x80000000) == 0)
			memcpy( &ubuf[12], &m_oaPages[2].m_iaVal[3], 4 );
		pkprintf( "Cache:\n" );
		pkprintf( "TLB:\n" );
		for (z=1;z<16;z++) {
			pkprintf( "    %2d: 0x%02X ", z, ubuf[z] );
			switch( ubuf[z] ) {
				case 0x01: pkprintf( "Instruction TLB:  32 entries, 4k pages,       4-way set-associative" );  break;
				case 0x02: pkprintf( "Instruction TLB:   2 entries, 4M pages,       fully associative" );      break;
				case 0x03: pkprintf( "       Data TLB:  64 entries, 4k pages,       4-way set-associative" );  break;
				case 0x04: pkprintf( "       Data TLB:   8 entries, 4M pages,       4-way set-associative" );  break;
				case 0x05: pkprintf( "       Data TLB:  32 entries, 4M pages,       4-way set-associative" );  break;
				case 0x0B: pkprintf( "Instruction TLB:   4 entries, 4M pages,       fully associative" );      break;
				case 0x4F: pkprintf( "Instruction TLB:  32 entries, 4k pages,       fully associative" );      break;
				case 0x50: pkprintf( "Instruction TLB:  64 entries, 4k/2M/4M pages, fully associative" );      break;
				case 0x51: pkprintf( "Instruction TLB: 128 entries, 4k/2M/4M pages, fully associative" );      break;
				case 0x52: pkprintf( "Instruction TLB: 256 entries, 4k/2M/4M pages, fully associative" );      break;
				case 0x55: pkprintf( "Instruction TLB:   7 entries, 2M/4M pages,    fully associative" );      break;
				case 0x56: pkprintf( "       Data TLB:  16 entries, 4M pages,       4-way set-associative" );  break;
				case 0x57: pkprintf( "       Data TLB:  16 entries, 4k pages,       4-way set-associative" );  break;
				case 0xFF: pkprintf( "No valid cache info!" ); break;
				case 0xFE: pkprintf( "No valid TLB info!" ); break;
				default:;
			}
			pkprintf( "\n" );
		}
	}*/

//<<<BETA

	pkprintf( "<<< CPUID PrintInfo <<<\n\n" );
}



void CPKCPUID::PrintRawInfo() const {

	int z, z2, zs;
	char buf[5];


	if (!cpuid_available()) {
		pkprintf_warn( "\nCPKCPUID::PrintInfo: CPUID not available.\n\n" );
		return;
	}

	if (!m_bGathered) {
		pkprintf_warn( "\nCPKCPUID::PrintInfo: Not yet gathered.\n\n" );
		return;
	}

	pkprintf( "\n\n>>> CPUID PrintRawInfo >>>\n" );

	buf[4] = 0;

	pkprintf( "  %d pages:\n", m_iNPages+1 );

	for (z=0;z<=(int)m_iNPages;z++) {
		for (zs=0;zs<(int)m_oaPages[z].m_iaaVal.size();zs++) {
			pkprintf( "    %4d.%2d:", z, zs );
			for (z2=0;z2<4;z2++)
				pkprintf( "  0x%08X", m_oaPages[z].m_iaaVal[zs][z2] );
			pkprintf( "  (" );
			for (z2=0;z2<4;z2++) {
				memcpy( buf, &m_oaPages[z].m_iaaVal[zs][z2], 4 );
				pkprintf( "  \"%4s\"", buf );
			}
			pkprintf( " )\n" );
		}
	}

	pkprintf( "  %d extended pages:\n", m_iNExtPages+1 );

	for (z=0;z<=(int)m_iNExtPages;z++) {
		for (zs=0;zs<(int)m_oaExtPages[z].m_iaaVal.size();zs++) {
			pkprintf( "    %4d.%2d:", z, zs );
			for (z2=0;z2<4;z2++)
				pkprintf( "  0x%08X", m_oaExtPages[z].m_iaaVal[zs][z2] );
			pkprintf( "  (" );
			for (z2=0;z2<4;z2++) {
				memcpy( buf, &m_oaExtPages[z].m_iaaVal[zs][z2], 4 );
				pkprintf( "  \"%4s\"", buf );
			}
			pkprintf( " )\n" );
		}
	}
	pkprintf( "<<< CPUID PrintRawInfo <<<\n\n" );
}



bool CPKCPUID::HasBrandString() const {
	if (m_sBrand.length() != 0)
		return true;
	else
		return false;
}



const char* CPKCPUID::GetBrandString() const {
	return m_sBrand.c_str();
}



const char* CPKCPUID::GetVendorString() const {
	return m_sVendor.c_str();
}



bool CPKCPUID::feature_avail( int i ) const {

	if (!cpuid_available())
		return false;

	if (m_iNPages == -1)
		return false;

	if ((i < 0) || (i >= (int)m_oaFeatures.size()))
		return false;

	const CPKCPUIDFeature & ft = m_oaFeatures[i];

	if (ft.m_iPage >= 0x80000000) {

		if ((ft.m_iPage-0x80000000) > (unsigned int)m_iNExtPages)
			return false;

		if (ft.m_iSubPage >= (int)m_oaExtPages[ft.m_iPage-0x80000000].m_iaaVal.size())
			return false;

		unsigned long bmask = ((unsigned long)1 << ft.m_iBit);

		return (m_oaExtPages[ft.m_iPage-0x80000000].m_iaaVal[ft.m_iSubPage][ft.m_iRegister] & bmask) != 0;

	} else {

		if (ft.m_iPage > (unsigned int)m_iNPages)
			return false;

		if (ft.m_iSubPage >= (int)m_oaPages[ft.m_iPage].m_iaaVal.size())
			return false;

		unsigned long bmask = ((unsigned long)1 << ft.m_iBit);

		return (m_oaPages[ft.m_iPage].m_iaaVal[ft.m_iSubPage][ft.m_iRegister] & bmask) != 0;
	}
}



std::string CPKCPUID::FeatureList() const {

	std::string s;
	int z;
	bool b;


	if (!cpuid_available())
		return s;

	b = false;

	for (z=0;z<(int)m_oaFeatures.size();z++) {
		if (feature_avail( z )) {
			if (b)
				s += ", ";
			else
				b = true;
			s += m_oaFeatures[z].m_sName;
		}
	}

	return s;
}



#ifdef _MSC_VER

	#ifdef _WIN64
		typedef unsigned __int64 PK_ULONG_PTR;
	#else
		typedef unsigned long PK_ULONG_PTR;
	#endif

	// Helper function to count set bits in the processor mask.
	DWORD CountSetBits( PK_ULONG_PTR bitMask ) {

		DWORD LSHIFT = sizeof(PK_ULONG_PTR)*8 - 1;
		DWORD bitSetCount = 0;
		PK_ULONG_PTR bitTest = (PK_ULONG_PTR)1 << LSHIFT;
		DWORD i;

		for (i=0;i<=LSHIFT;i++) {
			bitSetCount += ((bitMask & bitTest)?1:0);
			bitTest/=2;
		}

		return bitSetCount;
	}

#endif



void DumpCPUInfo( std::vector<std::string> & sa, bool verbose ) {

	UNUSED(verbose);

	char buf[256], buf2[256];
	CPKCPUID cpuid;
	std::string s_brand, s_cores, s_uptime, s_features, s_caches;


	buf[0] = 0;

	sa.clear();

	cpuid.GatherInfo();


	if (cpuid.HasBrandString()) {

		buf[0] = 0;
		strcpy( buf2, cpuid.GetBrandString() );
		strcat( buf, buf2 );
		sprintf( buf2, " (%s)", cpuid.GetVendorString() );
		strcat( buf, buf2 );
		if (cpuid.m_iFamily != -1) {
			sprintf( buf2, ", Family %d, Model %d, Stepping %d", cpuid.m_iFamily, cpuid.m_iModel, cpuid.m_iStepping );
			strcat( buf, buf2 );
		}
		s_brand = (const char*)buf;

	}
	#if defined(__linux__) || defined(__APPLE__)
		else {

			if (FileExists( "/proc/cpuinfo" )) {

				FILE *a;
				char buf3[256], *p, *q;
				std::string sven, smod;

				a = fopen( "/proc/cpuinfo", "rb" );

				while (!feof(a)) {

					if (fgets( buf3, 256, a ) == NULL)
						break;
					if (feof( a ))
						break;

					if ((sven.length() != 0) && (smod.length() != 0))
						break;

					if ((strstr( buf3, "vendor_id " ) == buf3) || (strstr( buf3, "vendor_id\t" ) == buf3)) {
						if (sven.length() == 0) {
							p = strchr( buf3, ':' );
							if (p != NULL)
								p++;
							while (((*p == ' ') || (*p == '\t')) && (*p != 0))
								p++;
							q = &p[strlen(p)-1];
							while ((*q == ' ') || (*q == '\t') || (*q == '\r') || (*q == '\n')) {
								*q = 0;
								q--;
							}
							sven = (const char*)p;
						}
						continue;
					}

					if ((strstr( buf3, "model name " ) == buf3) || (strstr( buf3, "model name\t" ) == buf3)) {
						if (smod.length() == 0) {
							p = strchr( buf3, ':' );
							if (p != NULL)
								p++;
							while (((*p == ' ') || (*p == '\t')) && (*p != 0))
								p++;
							q = &p[strlen(p)-1];
							while ((*q == ' ') || (*q == '\t') || (*q == '\r') || (*q == '\n')) {
								*q = 0;
								q--;
							}
							smod = (const char*)p;
						}
						continue;
					}
				}

				fclose( a );

				buf[0] = 0;
				sprintf( buf2, "%s", smod.c_str() );
				strcat( buf, buf2 );
				sprintf( buf2, " (%s)", sven.c_str() );
				strcat( buf, buf2 );
				s_brand = (const char*)buf;
			}
		}
	#endif


	#ifdef _MSC_VER

//>>>BETA

	/*	{
			SYSTEM_INFO sysinfo;
			GetSystemInfo( &sysinfo );
			int numCPU = sysinfo.dwNumberOfProcessors;
			pkprintf( "CPU core count: %d\n", numCPU );
		}



		{

			typedef enum PK_PROCESSOR_CACHE_TYPE {
				CacheUnified,
				CacheInstruction,
				CacheData,
				CacheTrace,
				CacheUnknown
			} PK_PROCESSOR_CACHE_TYPE, *PK_PPROCESSOR_CACHE_TYPE;


			typedef enum PK_LOGICAL_PROCESSOR_RELATIONSHIP {
				RelationProcessorCore,
				RelationNumaNode,
				RelationCache,
				RelationProcessorPackage,
				RelationGroup,
				RelationProcessorDie,
				RelationNumaNodeEx,
				RelationProcessorModule,
				RelationAll = 0xffff
			} PK_LOGICAL_PROCESSOR_RELATIONSHIP;


			typedef struct PK_CACHE_DESCRIPTOR {
				BYTE                 Level;
				BYTE                 Associativity;
				WORD                 LineSize;
				DWORD                Size;
				PK_PROCESSOR_CACHE_TYPE Type;
			} PK_CACHE_DESCRIPTOR, *PK_PCACHE_DESCRIPTOR;


			typedef struct PK_SYSTEM_LOGICAL_PROCESSOR_INFORMATION {
				PK_ULONG_PTR                      ProcessorMask;
				PK_LOGICAL_PROCESSOR_RELATIONSHIP Relationship;
				union {
					struct {
						BYTE Flags;
					} ProcessorCore;
					struct {
						DWORD NodeNumber;
					} NumaNode;
					PK_CACHE_DESCRIPTOR Cache;
					ULONGLONG        Reserved[2];
				} PK_DUMMYUNIONNAME;
			} PK_SYSTEM_LOGICAL_PROCESSOR_INFORMATION, *PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION;


			typedef BOOL WINAPI T( PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION, PDWORD );

			T *p = (T *) GetProcAddress( GetModuleHandle( "kernel32.dll" ), "GetLogicalProcessorInformation" );

			if (p) {

				bool done = false;
				PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION buffer = NULL;
				PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION ptr = NULL;
				DWORD returnLength = 0;

				DWORD logicalProcessorCount = 0;
				DWORD numaNodeCount = 0;
				DWORD processorCoreCount = 0;
				DWORD processorL1CacheCount = 0;
				DWORD processorL2CacheCount = 0;
				DWORD processorL3CacheCount = 0;
				DWORD processorPackageCount = 0;
				DWORD byteOffset = 0;
				PK_PCACHE_DESCRIPTOR Cache;
				int i = 0;

				while (!done) {

					DWORD rc = p( buffer, &returnLength );

					if (rc == 0) {

						if (GetLastError() == ERROR_INSUFFICIENT_BUFFER) {

							if (buffer)
								free( buffer );

							buffer = (PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION)malloc( returnLength );

							if (buffer == NULL) {
								pkprintf_err( "\nError: Allocation failure\n" );
								SANABORT_RUNTIME;
							}
						} else {
							pkprintf_err( "\nError %d\n", GetLastError() );
							SANABORT_RUNTIME;
						}

					} else
						done = true;
				}

				ptr = buffer;
				i = 0;

				while (byteOffset + sizeof(PK_SYSTEM_LOGICAL_PROCESSOR_INFORMATION) <= returnLength) {

					pkprintf( "@  %2d: ", i );

					switch( ptr->Relationship ) {

						case RelationNumaNode:
							pkprintf( "RelationNumaNode\n" );
							// Non-NUMA systems report a single record of this type.
							numaNodeCount++;
							break;

						case RelationProcessorCore:
							pkprintf( "RelationProcessorCore\n" );
							processorCoreCount++;

							// A hyperthreaded core supplies more than one logical processor.
							logicalProcessorCount += CountSetBits(ptr->ProcessorMask);
							break;

						case RelationCache:
							pkprintf( "RelationCache" );
							// Cache data is in ptr->Cache, one CACHE_DESCRIPTOR structure for each cache.
							Cache = &ptr->PK_DUMMYUNIONNAME.Cache;
							if (Cache->Level == 1)  {
								pkprintf( " L1" );
								processorL1CacheCount++;
							} else if (Cache->Level == 2) {
								pkprintf( " L2" );
								processorL2CacheCount++;
							} else if (Cache->Level == 3) {
								pkprintf( " L3" );
								processorL3CacheCount++;
							}
							switch( Cache->Type ) {
								case CacheUnified: pkprintf( " Unified" ); break;
								case CacheInstruction: pkprintf( " Instruction" ); break;
								case CacheData: pkprintf( " Data" ); break;
								case CacheTrace: pkprintf( " Trace" ); break;
								case CacheUnknown: pkprintf( " Unknown" ); break;
								default: pkprintf( " ???" ); break;
							}
							pkprintf( ", LineSize %d", Cache->LineSize );
							pkprintf( ", Assoc %d", Cache->Associativity );
							pkprintf( ", Size %d", Cache->Size );
							pkprintf( "\n" );
							break;

						case RelationProcessorPackage:
							pkprintf( "RelationProcessorPackage\n" );
							// Logical processors share a physical package.
							processorPackageCount++;
							break;

						default:
							pkprintf_err( "\nError: Unsupported LOGICAL_PROCESSOR_RELATIONSHIP value.\n" );
							break;
					}

					long unsigned int ti;
					PK_ULONG_PTR ti2 = ptr->ProcessorMask;
					for (ti=0u;ti<sizeof(ti2)*CHAR_BIT;ti++) {
						if (ti2 & 1)
							pkprintf( "1" );
						else
							pkprintf( "0" );
						ti2 >>= 1;
					}
					pkprintf( "\n" );

					byteOffset += sizeof(PK_SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
					ptr++;
					i++;
				}

				pkprintf( "\nGetLogicalProcessorInformation results:\n" );
				pkprintf( "Number of NUMA nodes: %d\n", numaNodeCount );
				pkprintf( "Number of physical processor packages: %d\n", processorPackageCount );
				pkprintf( "Number of processor cores: %d\n", processorCoreCount );
				pkprintf( "Number of logical processors: %d\n", logicalProcessorCount );
				pkprintf( "Number of processor L1/L2/L3 caches: %d/%d/%d\n", processorL1CacheCount, processorL2CacheCount, processorL3CacheCount );

				free(buffer);
			}
		}*/

//<<<BETA


		{
			if (verbose)
				pkprintf( ">>> GetLogicalProcessorInformationEx >>>\n" );

			typedef PK_ULONG_PTR  PK_KAFFINITY;


			typedef enum PK_LOGICAL_PROCESSOR_RELATIONSHIP {
				RelationProcessorCore,
				RelationNumaNode,
				RelationCache,
				RelationProcessorPackage,
				RelationGroup,
				RelationProcessorDie,
				RelationNumaNodeEx,
				RelationProcessorModule,
				RelationAll = 0xffff
			} PK_LOGICAL_PROCESSOR_RELATIONSHIP;


			typedef enum PK_PROCESSOR_CACHE_TYPE {
				CacheUnified,
				CacheInstruction,
				CacheData,
				CacheTrace,
				CacheUnknown
			} PK_PROCESSOR_CACHE_TYPE, *PK_PPROCESSOR_CACHE_TYPE;


			typedef struct PK_GROUP_AFFINITY {
				PK_KAFFINITY Mask;
				WORD      Group;
				WORD      Reserved[3];
			} PK_GROUP_AFFINITY, *PK_PGROUP_AFFINITY;


			typedef struct PK_PROCESSOR_GROUP_INFO {
				BYTE      MaximumProcessorCount;
				BYTE      ActiveProcessorCount;
				BYTE      Reserved[38];
				PK_KAFFINITY ActiveProcessorMask;
			} PK_PROCESSOR_GROUP_INFO, *PK_PPROCESSOR_GROUP_INFO;


			typedef struct PK_PROCESSOR_RELATIONSHIP {
				BYTE           Flags;
				BYTE           EfficiencyClass;
				BYTE           Reserved[20];
				WORD           GroupCount;
				PK_GROUP_AFFINITY GroupMask[ANYSIZE_ARRAY];
			} PK_PROCESSOR_RELATIONSHIP, *PK_PPROCESSOR_RELATIONSHIP;


			typedef struct PK_NUMA_NODE_RELATIONSHIP {
				DWORD NodeNumber;
				BYTE  Reserved[18];
				WORD  GroupCount;
				union {
					PK_GROUP_AFFINITY GroupMask;
					PK_GROUP_AFFINITY GroupMasks[ANYSIZE_ARRAY];
				} PK_DUMMYUNIONNAME;
			} PK_NUMA_NODE_RELATIONSHIP, *PK_PNUMA_NODE_RELATIONSHIP;


			typedef struct PK_CACHE_RELATIONSHIP {
				BYTE                 Level;
				BYTE                 Associativity;
				WORD                 LineSize;
				DWORD                CacheSize;
				PK_PROCESSOR_CACHE_TYPE Type;
				BYTE                 Reserved[18];
				WORD                 GroupCount;
				union {
					PK_GROUP_AFFINITY GroupMask;
					PK_GROUP_AFFINITY GroupMasks[ANYSIZE_ARRAY];
				} PK_DUMMYUNIONNAME;
			} PK_CACHE_RELATIONSHIP, *PK_PCACHE_RELATIONSHIP;


			typedef struct PK_GROUP_RELATIONSHIP {
				WORD                 MaximumGroupCount;
				WORD                 ActiveGroupCount;
				BYTE                 Reserved[20];
				PK_PROCESSOR_GROUP_INFO GroupInfo[ANYSIZE_ARRAY];
			} PK_GROUP_RELATIONSHIP, *PK_PGROUP_RELATIONSHIP;


			typedef struct PK_SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX {
				PK_LOGICAL_PROCESSOR_RELATIONSHIP Relationship;
				DWORD                          Size;
				union {
					PK_PROCESSOR_RELATIONSHIP Processor;
					PK_NUMA_NODE_RELATIONSHIP NumaNode;
					PK_CACHE_RELATIONSHIP     Cache;
					PK_GROUP_RELATIONSHIP     Group;
				} PK_DUMMYUNIONNAME;
			} PK_SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, *PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;


			typedef BOOL WINAPI T( PK_LOGICAL_PROCESSOR_RELATIONSHIP, PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, PDWORD );

			T *p = (T *) GetProcAddress( GetModuleHandle( "kernel32.dll" ), "GetLogicalProcessorInformationEx" );

			if (p) {

				bool done = false;
				PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX buffer = NULL;
				PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX ptr = NULL;
				unsigned char *ucptr;
				DWORD returnLength = 0;
				DWORD byteOffset = 0;
				int i = 0, z;
				PK_PPROCESSOR_RELATIONSHIP Processor;
				PK_PCACHE_RELATIONSHIP Cache;
				PK_PGROUP_RELATIONSHIP Group;
				PK_PNUMA_NODE_RELATIONSHIP Numa;
				int l1count, l1size, l1dcount, l1dsize, l1icount, l1isize, l2count, l2size, l3count, l3size;
				int lcores, pcores, packages, nodes, dies;


				while (!done) {

					DWORD rc = p( RelationAll, buffer, &returnLength );

					if (rc == 0) {

						if (GetLastError() == ERROR_INSUFFICIENT_BUFFER) {

							if (buffer)
								free( buffer );

							buffer = (PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)malloc( returnLength );

							if (buffer == NULL) {
								if (verbose) {
									pkprintf_err( "\nError: Allocation failure\n" );
									PKABORT;
								}
								return;
							}
						} else {
							if (verbose) {
								pkprintf_err( "\nError %d\n", GetLastError() );
								PKABORT;
							}
							return;
						}

					} else
						done = true;
				}

				l1count = 0;
				l1size = 0;
				l1dcount = 0;
				l1dsize = 0;
				l1icount = 0;
				l1isize = 0;
				l2count = 0;
				l2size = 0;
				l3count = 0;
				l3size = 0;
				lcores = 0;
				pcores = 0;
				packages = 0;
				nodes = 0;
				dies = 0;

				ucptr = (unsigned char*)buffer;
				i = 0;

				while (byteOffset + sizeof(PK_SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) <= returnLength) {

					ptr = (PK_PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)ucptr;

					if (verbose)
						pkprintf( "@  %2d: ", i );

					switch( ptr->Relationship ) {

						case RelationNumaNode:
							// Analyze NumaNode
							if (verbose)
								pkprintf( "RelationNumaNode\n" );
							Numa = &ptr->PK_DUMMYUNIONNAME.NumaNode;
							nodes++;
							break;

						case RelationProcessorCore:
							// Analyze Processor
							if (verbose)
								pkprintf( "RelationProcessorCore\n" );
							Processor = &ptr->PK_DUMMYUNIONNAME.Processor;
							for (z=0;z<Processor->GroupCount;z++) {
								if (verbose)
									pkprintf( "       %d: ", z );
								long unsigned int ti;
								PK_ULONG_PTR ti2 = Processor->GroupMask[z].Mask;
								for (ti=0u;ti<sizeof(ti2)*CHAR_BIT;ti++) {
									if (ti2 & 1) {
										lcores++;
										if (verbose)
											pkprintf( "1" );
									} else if (verbose)
										pkprintf( "0" );
									ti2 >>= 1;
								}
								if (verbose)
									pkprintf( "\n" );
							}
							pcores++;
							break;

						case RelationCache:
							// Analyze Cache
							if (verbose)
								pkprintf( "RelationCache" );
							Cache = &ptr->PK_DUMMYUNIONNAME.Cache;
							if (Cache->Level == 1)  {
								if (verbose)
									pkprintf( " L1" );
								switch( Cache->Type ) {
									case CacheUnified:
										l1count++;
										l1size += Cache->CacheSize;
										break;
									case CacheInstruction:
										l1icount++;
										l1isize += Cache->CacheSize;
										break;
									case CacheData:
										l1dcount++;
										l1dsize += Cache->CacheSize;
										break;
									default:;
								}
							} else if (Cache->Level == 2) {
								if (verbose)
									pkprintf( " L2" );
								l2count++;
								l2size += Cache->CacheSize;
							} else if (Cache->Level == 3) {
								if (verbose)
									pkprintf( " L3" );
								l3count++;
								l3size += Cache->CacheSize;
							}
							if (verbose) {
								switch( Cache->Type ) {
									case CacheUnified: pkprintf( " Unified" ); break;
									case CacheInstruction: pkprintf( " Instruction" ); break;
									case CacheData: pkprintf( " Data" ); break;
									case CacheTrace: pkprintf( " Trace" ); break;
									case CacheUnknown: pkprintf( " Unknown" ); break;
									default: pkprintf( " ???" ); break;
								}
								pkprintf( ", LineSize %d", Cache->LineSize );
								pkprintf( ", Assoc %d", Cache->Associativity );
								pkprintf( ", Size %d", Cache->CacheSize );
								pkprintf( "\n" );
							}
							break;

						case RelationProcessorPackage:
							// Analyze Processor
							if (verbose)
								pkprintf( "RelationProcessorPackage\n" );
							Processor = &ptr->PK_DUMMYUNIONNAME.Processor;
							for (z=0;z<Processor->GroupCount;z++) {
								if (verbose)
									pkprintf( "       %d: ", z );
								long unsigned int ti;
								PK_ULONG_PTR ti2 = Processor->GroupMask[z].Mask;
								for (ti=0u;ti<sizeof(ti2)*CHAR_BIT;ti++) {
									if (ti2 & 1) {
										if (verbose)
											pkprintf( "1" );
									} else if (verbose)
										pkprintf( "0" );
									ti2 >>= 1;
								}
								if (verbose)
									pkprintf( "\n" );
							}
							packages++;
							break;

						case RelationGroup:
							// Analyze Group
							if (verbose)
								pkprintf( "RelationGroup\n" );
							Group = &ptr->PK_DUMMYUNIONNAME.Group;
							break;

						case RelationProcessorDie:
							// Analyze Processor
							if (verbose)
								pkprintf( "RelationProcessorDie\n" );
							Processor = &ptr->PK_DUMMYUNIONNAME.Processor;
							for (z=0;z<Processor->GroupCount;z++) {
								if (verbose)
									pkprintf( "       %d: ", z );
								long unsigned int ti;
								PK_ULONG_PTR ti2 = Processor->GroupMask[z].Mask;
								for (ti=0u;ti<sizeof(ti2)*CHAR_BIT;ti++) {
									if (ti2 & 1) {
										if (verbose)
											pkprintf( "1" );
									} else if (verbose)
										pkprintf( "0" );
									ti2 >>= 1;
								}
								if (verbose)
									pkprintf( "\n" );
							}
							dies++;
							break;

						case RelationNumaNodeEx:
							// Analyze NumaNode
							if (verbose)
								pkprintf( "RelationNumaNodeEx\n" );
							Numa = &ptr->PK_DUMMYUNIONNAME.NumaNode;
							nodes++;
							break;

						case RelationProcessorModule:
							// Analyze Processor
							if (verbose)
								pkprintf( "RelationProcessorModule\n" );
							Processor = &ptr->PK_DUMMYUNIONNAME.Processor;
							for (z=0;z<Processor->GroupCount;z++) {
								if (verbose)
									pkprintf( "       %d: ", z );
								long unsigned int ti;
								PK_ULONG_PTR ti2 = Processor->GroupMask[z].Mask;
								for (ti=0u;ti<sizeof(ti2)*CHAR_BIT;ti++) {
									if (ti2 & 1) {
										if (verbose)
											pkprintf( "1" );
									} else if (verbose)
										pkprintf( "0" );
									ti2 >>= 1;
								}
								if (verbose)
									pkprintf( "\n" );
							}
							break;

						default:
							if (verbose)
								pkprintf_err( "\nError: Unsupported LOGICAL_PROCESSOR_RELATIONSHIP value %lu.\n", ptr->Relationship );
							break;
					}

					byteOffset += ptr->Size;
					ucptr += ptr->Size;
					i++;
				}

				free(buffer);

				bool b;

				b = false;

				buf[0] = 0;

				if (nodes > 1) {
					if (b)
						strcat( buf, ", " );
					b = true;
					sprintf( buf2, "%d nodes", nodes );
					strcat( buf, buf2 );
				}

				if (packages >= 1) {
					if (b)
						strcat( buf, ", " );
					b = true;
					if (packages > 1)
						sprintf( buf2, "%d CPUs", packages );
					else
						sprintf( buf2, "%d CPU", packages );
					strcat( buf, buf2 );
				}

				if (dies > 1) {
					if (b)
						strcat( buf, ", " );
					b = true;
					sprintf( buf2, "%d dies", dies );
					strcat( buf, buf2 );
				}

				if (pcores != 0) {
					if (b)
						strcat( buf, ", " );
					b = true;
					sprintf( buf2, "%d cores", pcores );
					strcat( buf, buf2 );
				}

				if (lcores != 0) {
					if (b)
						strcat( buf, ", " );
					b = true;
					sprintf( buf2, "%d threads", lcores );
					strcat( buf, buf2 );
				}

				s_cores = (const char*)buf;


				s_features = cpuid.FeatureList();


				if ((l1count != 0) || (l1dcount != 0) || (l1icount != 0) || (l2count != 0) || (l3count != 0)) {

					strcpy( buf, "Caches:" );

					b = false;

					if (l1count != 0) {
						if (b)
							strcat( buf, "," );
						b = true;
						sprintf( buf2, " %dx L1 (%s)", l1count, FormatBytesShort( (double)l1size ).c_str() );
						strcat( buf, buf2 );
					}

					if (l1dcount != 0) {
						if (b)
							strcat( buf, "," );
						b = true;
						sprintf( buf2, " %dx L1d (%s)", l1dcount, FormatBytesShort( (double)l1dsize ).c_str() );
						strcat( buf, buf2 );
					}

					if (l1icount != 0) {
						if (b)
							strcat( buf, "," );
						b = true;
						sprintf( buf2, " %dx L1i (%s)", l1icount, FormatBytesShort( (double)l1isize ).c_str() );
						strcat( buf, buf2 );
					}

					if (l2count != 0) {
						if (b)
							strcat( buf, "," );
						b = true;
						sprintf( buf2, " %dx L2 (%s)", l2count, FormatBytesShort( (double)l2size ).c_str() );
						strcat( buf, buf2 );
					}

					if (l3count != 0) {
						if (b)
							strcat( buf, "," );
						b = true;
						sprintf( buf2, " %dx L3 (%s)", l3count, FormatBytesShort( (double)l3size ).c_str() );
						strcat( buf, buf2 );
					}

					s_caches = (const char*)buf;
				}

			} // End if p


			typedef ULONGLONG WINAPI T2( );

			T2 *p2 = (T2*)GetProcAddress( GetModuleHandle( "kernel32.dll" ), "GetTickCount64" );

			if (p2) {

				ULONGLONG tc = p2( );

				s_uptime = FormatTime_NoMS( ((LONGLONG)tc) / 1000.0 );
			}

		}

	#elif defined(__linux__) || defined(__APPLE__)

		FILE *a;
		char buf3[256], *p, *q;
		int nlcore=0;
		bool b;

		if (FileExists( "/proc/cpuinfo" )) {

			int tp=-1, ti, z;
			std::vector<int> iacores;

			a = fopen( "/proc/cpuinfo", "rb" );

			while (!feof(a)) {

				if (fgets( buf3, 256, a ) == NULL)
					break;
				if (feof( a ))
					break;

				if ((strstr( buf3, "processor " ) == buf3) || (strstr( buf3, "processor\t" ) == buf3)) {
					nlcore++;
					tp = -1;
					continue;
				}

				if ((strstr( buf3, "physical id " ) == buf3) || (strstr( buf3, "physical id\t" ) == buf3)) {
					p = strchr( buf3, ':' );
					if (p != NULL)
						p++;
					while (((*p == ' ') || (*p == '\t')) && (*p != 0))
						p++;
					q = p;
					while ((*q >= '0') && (*q <= '9'))
						q++;
					*q = 0;
					tp = atoi( p );
					if ((int)iacores.size() <= tp)
						iacores.push_back( 0 );
					continue;
				}

				if ((strstr( buf3, "cpu cores " ) == buf3) || (strstr( buf3, "cpu cores\t" ) == buf3)) {
					if (tp != -1) {
						p = strchr( buf3, ':' );
						if (p != NULL)
							p++;
						while (((*p == ' ') || (*p == '\t')) && (*p != 0))
							p++;
						q = p;
						while ((*q >= '0') && (*q <= '9'))
							q++;
						*q = 0;
						ti = atoi( p );
						if (iacores[tp] < ti)
							iacores[tp] = ti;
					}
					continue;
				}
			}

			fclose( a );


			b = false;

			buf[0] = 0;

			if (iacores.size() >= 1) {
				if (b)
					strcat( buf, ", " );
				b = true;
				if (iacores.size() > 1)
					sprintf( buf2, PK_PF_ST " CPUs", iacores.size() );
				else
					strcpy( buf2, "1 CPU" );
				strcat( buf, buf2 );
			}

			ti = 0;
			for (z=0;z<(int)iacores.size();z++)
				ti += iacores[z];

			if (ti != 0) {
				if (b)
					strcat( buf, ", " );
				b = true;
				sprintf( buf2, "%d cores", ti );
				strcat( buf, buf2 );
			}

			if (nlcore != 0) {
				if (b)
					strcat( buf, ", " );
				b = true;
				sprintf( buf2, "%d threads", nlcore );
				strcat( buf, buf2 );
			}

			s_cores = (const char*)buf;
		}


		s_features = cpuid.FeatureList();


		if (FileExists( "/proc/uptime" )) {

			double tf;

			a = fopen( "/proc/uptime", "rb" );
			fgets( buf3, 256, a );
			fclose( a );

			p = buf3;
			while (((*p == ' ') || (*p == '\t')) && (*p != 0))
				p++;
			q = p;
			while (((*q >= '0') && (*q <= '9')) || (*q == '.'))
				q++;
			*q = 0;

			tf = atof( p );

			s_uptime = FormatTime_NoMS( tf );
		}


		if (FileExists( "/sys/devices/system/cpu/cpu0/cache/index0/level" )) {

			int l1count, l1size, l1dcount, l1dsize, l1icount, l1isize, l2count, l2size, l3count, l3size;
			int z, tlevel, ttype, tsize;
			std::vector<int> tia;


			l1count = 0;
			l1size = 0;
			l1dcount = 0;
			l1dsize = 0;
			l1icount = 0;
			l1isize = 0;
			l2count = 0;
			l2size = 0;
			l3count = 0;
			l3size = 0;

			z = 0;

			while (true) {

				tlevel = 0;
				tsize = 0;
				ttype = 0;
				tia.clear();

				sprintf( buf3, "/sys/devices/system/cpu/cpu0/cache/index%d/level", z );
				if (!FileExists( buf3 ))
					break;
				a = fopen( buf3, "rb" );
				fgets( buf3, 256, a );
				tlevel = atoi( buf3 );
				fclose( a );

				sprintf( buf3, "/sys/devices/system/cpu/cpu0/cache/index%d/size", z );
				if (!FileExists( buf3 ))
					break;
				a = fopen( buf3, "rb" );
				fgets( buf3, 256, a );
				p = buf3;
				while ((*p >= '0') && (*p <= '9'))
					p++;
				if (toupper(*p) == 'K') {
					*p = 0;
					tsize = atoi( buf3 ) * 1024;
				} else if (toupper(*p) == 'M') {
					*p = 0;
					tsize = atoi( buf3 ) * 1024 * 1024;
				} else {
					*p = 0;
					tsize = atoi( buf3 );
				}
				fclose( a );

				sprintf( buf3, "/sys/devices/system/cpu/cpu0/cache/index%d/type", z );
				if (!FileExists( buf3 ))
					break;
				a = fopen( buf3, "rb" );
				fgets( buf3, 256, a );
				ttype = buf3[0];
				fclose( a );

				sprintf( buf3, "/sys/devices/system/cpu/cpu0/cache/index%d/shared_cpu_list", z );
				if (!FileExists( buf3 ))
					break;
				a = fopen( buf3, "rb" );
				fgets( buf3, 256, a );
				p = buf3;
				while ((*p != '\r') && (*p != '\n') && (*p != 0))
					p++;
				*p = 0;
				if (!ParseIntList( buf3, tia ))
					break;
				fclose( a );

				switch( tlevel ) {

					case 1:
						switch( toupper(ttype) ) {
							case 'D':
								l1dcount += nlcore / (int)tia.size();
								l1dsize += nlcore / (int)tia.size() * tsize;
								break;
							case 'I':
								l1icount += nlcore / (int)tia.size();
								l1isize += nlcore / (int)tia.size() * tsize;
								break;
							case 'U':
								l1count += nlcore / (int)tia.size();
								l1size += nlcore / (int)tia.size() * tsize;
								break;
						}
						break;

					case 2:
						l2count += nlcore / (int)tia.size();
						l2size += nlcore / (int)tia.size() * tsize;
						break;

					case 3:
						l3count += nlcore / (int)tia.size();
						l3size += nlcore / (int)tia.size() * tsize;
						break;
				}

				z++;
			}


			if ((l1count != 0) || (l1dcount != 0) || (l1icount != 0) || (l2count != 0) || (l3count != 0)) {

				strcpy( buf, "Caches:" );

				b = false;

				if (l1count != 0) {
					if (b)
						strcat( buf, "," );
					b = true;
					sprintf( buf2, " %dx L1 (%s)", l1count, FormatBytesShort( (double)l1size ).c_str() );
					strcat( buf, buf2 );
				}

				if (l1dcount != 0) {
					if (b)
						strcat( buf, "," );
					b = true;
					sprintf( buf2, " %dx L1d (%s)", l1dcount, FormatBytesShort( (double)l1dsize ).c_str() );
					strcat( buf, buf2 );
				}

				if (l1icount != 0) {
					if (b)
						strcat( buf, "," );
					b = true;
					sprintf( buf2, " %dx L1i (%s)", l1icount, FormatBytesShort( (double)l1isize ).c_str() );
					strcat( buf, buf2 );
				}

				if (l2count != 0) {
					if (b)
						strcat( buf, "," );
					b = true;
					sprintf( buf2, " %dx L2 (%s)", l2count, FormatBytesShort( (double)l2size ).c_str() );
					strcat( buf, buf2 );
				}

				if (l3count != 0) {
					if (b)
						strcat( buf, "," );
					b = true;
					sprintf( buf2, " %dx L3 (%s)", l3count, FormatBytesShort( (double)l3size ).c_str() );
					strcat( buf, buf2 );
				}

				s_caches = (const char*)buf;
			}
		}

	#endif

	// Enter data into string array for display

	if (s_brand.length() != 0)
		sa.push_back( s_brand );
	else
		sa.push_back( "Unknown" );

	if ((s_cores.length() != 0) && (s_uptime.length() != 0))
		sa.push_back( s_cores + ",  Uptime " + s_uptime );
	else if ((s_cores.length() != 0) && (s_uptime.length() == 0))
		sa.push_back( s_cores );
	else if ((s_cores.length() == 0) && (s_uptime.length() != 0))
		sa.push_back( "Uptime " + s_uptime );

	if (s_features.length() != 0)
		sa.push_back( s_features );

	if (s_caches.length() != 0)
		sa.push_back( s_caches );
}



int GetL2CacheSize() {

	int result = 0;

	#if defined(__linux__) || defined(__APPLE__)

		FILE *a;
		char buf[256], *p;
		int z;

		// Same files as in DumpCPUInfo()
		for (z = 0; ; z++) {

			sprintf( buf, "/sys/devices/system/cpu/cpu0/cache/index%d/level", z );
			if (!FileExists( buf ))
				break;
			a = fopen( buf, "rb" );
			if (a == NULL)
				break;
			if (fgets( buf, 256, a ) == NULL)
				buf[0] = 0;
			fclose( a );

			if (atoi( buf ) != 2)
				continue;

			sprintf( buf, "/sys/devices/system/cpu/cpu0/cache/index%d/size", z );
			a = fopen( buf, "rb" );
			if (a == NULL)
				break;
			if (fgets( buf, 256, a ) == NULL)
				buf[0] = 0;
			fclose( a );

			p = buf;
			while ((*p >= '0') && (*p <= '9'))
				p++;
			if (toupper(*p) == 'K')
				result = atoi( buf ) * 1024;
			else if (toupper(*p) == 'M')
				result = atoi( buf ) * 1024 * 1024;
			else
				result = atoi( buf );
			break;
		}

	#endif

	return result;
}



size_t GetEffectiveL2CacheSize() {

	static const int raw_l2 = GetL2CacheSize();
	return (size_t)((raw_l2 > 0)
		? std::max( 256 * 1024, std::min( 2 * 1024 * 1024, raw_l2 ) )
		: (1024 * 1024));
}



void DumpOSInfo( char *buf ) {

	buf[0] = 0;

	#ifdef _MSC_VER

		typedef struct PK_OSVERSIONINFOEXA {
			DWORD dwOSVersionInfoSize;
			DWORD dwMajorVersion;
			DWORD dwMinorVersion;
			DWORD dwBuildNumber;
			DWORD dwPlatformId;
			CHAR  szCSDVersion[128];
			WORD  wServicePackMajor;
			WORD  wServicePackMinor;
			WORD  wSuiteMask;
			BYTE  wProductType;
			BYTE  wReserved;
		} PK_OSVERSIONINFOEXA;

		typedef void WINAPI T3( PK_OSVERSIONINFOEXA* );

		PK_OSVERSIONINFOEXA osInfo;

		std::string s_os, s_ed, s_sp;

		T3 *p3 = (T3*)GetProcAddress( GetModuleHandle( "ntdll.dll" ), "RtlGetVersion" );

		if (p3) {

			osInfo.dwOSVersionInfoSize = sizeof( osInfo );

			p3( &osInfo );

/*			pkprintf( "@ dwMajorVersion %d\n", osInfo.dwMajorVersion );
			pkprintf( "@ dwMinorVersion %d\n", osInfo.dwMinorVersion );
			pkprintf( "@ dwBuildNumber %d\n", osInfo.dwBuildNumber );
			pkprintf( "@ dwPlatformId %d\n", osInfo.dwPlatformId );
			pkprintf( "@ wServicePackMajor %d\n", osInfo.wServicePackMajor );
			pkprintf( "@ wServicePackMinor %d\n", osInfo.wServicePackMinor );
			pkprintf( "@ wSuiteMask %d\n", osInfo.wSuiteMask );
			pkprintf( "@ wProductType %d\n", osInfo.wProductType );
			pkprintf( "@ szCSDVersion \"%s\"\n", osInfo.szCSDVersion );*/

			int mav, miv, bui;
			char buf3[256];

			mav = osInfo.dwMajorVersion;
			miv = osInfo.dwMinorVersion;
			bui = osInfo.dwBuildNumber;

			buf3[0] = 0;


			// see https://www.gaijin.at/en/infos/windows-version-numbers

			if ((osInfo.wProductType == 0x0000002) || // VER_NT_DOMAIN_CONTROLLER
				(osInfo.wProductType == 0x0000003)) { // VER_NT_SERVER

				if ((mav == 5) && (miv == 2)) {
					switch( bui ) {
						case  3790: s_os = "Windows Server 2003"; break;
						case  4500: s_os = "Windows Home Server"; break;
						default:    sprintf( buf3, "Windows Server V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 6) && (miv == 0)) {
					switch( bui ) {
						case  6001: s_os = "Windows Server 2008"; break;
						case  6002: s_os = "Windows Server 2008 SP2"; break;
						case  6003: s_os = "Windows Server 2008 SP2 Rollup KB4489887"; break;
						default:    sprintf( buf3, "Windows Server V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 6) && (miv == 1)) {
					switch( bui ) {
						case  7600: s_os = "Windows Server 2008 R2"; break;
						case  7601: s_os = "Windows Server 2008 R2 SP1"; break;
						case  8400: s_os = "Windows Home Server 2011"; break;
						default:    sprintf( buf3, "Windows Server V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 6) && (miv == 2)) {
					switch( bui ) {
						case  9200: s_os = "Windows Server 2012"; break;
						default:    sprintf( buf3, "Windows Server V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 6) && (miv == 3)) {
					switch( bui ) {
						case  9600: s_os = "Windows Server 2012 R2"; break;
						default:    sprintf( buf3, "Windows Server V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 10) && (miv == 0)) {
					switch( bui ) {
						case 14393: s_os = "Windows Server 2016"; s_sp = "1607"; break;
						case 17763: s_os = "Windows Server 2019"; s_sp = "1809"; break;
						case 18363: s_os = "Windows Server 2019"; s_sp = "1909"; break;
						case 19041: s_os = "Windows Server 2019"; s_sp = "2004"; break;
						case 19042: s_os = "Windows Server 2019"; s_sp = "20H2"; break;
						case 20348: s_os = "Windows Server 2022"; s_sp = "21H2"; break;
						case 25398: s_os = "Windows Server 2022"; s_sp = "23H2"; break;
						default:    sprintf( buf3, "Windows Server V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else {
					sprintf( buf3, "Windows Server V%d.%d", mav, miv );
					s_os = (const char*)buf3;
				}

			} else { // 0x0000001  VER_NT_WORKSTATION

				if ((mav == 4) && (miv == 0)) {
					switch( bui ) {
						case   950: s_os = "Windows 95"; break;
						case  1381: s_os = "Windows NT 4.0"; break;
						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 4) && (miv == 10)) {
					switch( bui ) {
						case  1998: s_os = "Windows 98"; break;
						case  2222: s_os = "Windows 98 SE"; break;
						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 5) && (miv == 0)) {
					switch( bui ) {
						case  2195: s_os = "Windows 2000"; break;
						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 5) && (miv == 1)) {
					switch( bui ) {
						case  2600: s_os = "Windows XP"; break;
						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 6) && (miv == 0)) {
					switch( bui ) {
						case  6000: s_os = "Windows Vista"; break;
						case  6001: s_os = "Windows Vista SP1"; break;
						case  6002: s_os = "Windows Vista SP2"; break;
						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 6) && (miv == 1)) {
					switch( bui ) {
						case  7600: s_os = "Windows 7"; break;
						case  7601: s_os = "Windows 7 SP1"; break;
						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 6) && (miv == 2)) {
					switch( bui ) {
						case  9200: s_os = "Windows 8"; break;
						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 6) && (miv == 3)) {
					switch( bui ) {
						case  9600: s_os = "Windows 8.1"; break;
						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else if ((mav == 10) && (miv == 0)) {
					switch( bui ) {
						case 10240: s_os = "Windows 10"; s_sp = "1507"; break;
						case 10586: s_os = "Windows 10"; s_sp = "1511"; break;
						case 14393: s_os = "Windows 10"; s_sp = "1607"; break;
						case 15063: s_os = "Windows 10"; s_sp = "1703"; break;
						case 16299: s_os = "Windows 10"; s_sp = "1709"; break;
						case 17134: s_os = "Windows 10"; s_sp = "1803"; break;
						case 17763: s_os = "Windows 10"; s_sp = "1809"; break;
						case 18362: s_os = "Windows 10"; s_sp = "1903"; break;
						case 18363: s_os = "Windows 10"; s_sp = "1909"; break;
						case 19041: s_os = "Windows 10"; s_sp = "2004"; break;
						case 19042: s_os = "Windows 10"; s_sp = "20H2"; break;
						case 19043: s_os = "Windows 10"; s_sp = "21H1"; break;
						case 19044: s_os = "Windows 10"; s_sp = "21H2"; break;
						case 19045: s_os = "Windows 10"; s_sp = "22H2"; break;

						case 22000: s_os = "Windows 11"; s_sp = "21H2"; break;
						case 22621: s_os = "Windows 11"; s_sp = "22H2"; break;
						case 22631: s_os = "Windows 11"; s_sp = "23H2"; break;
						case 26100: s_os = "Windows 11"; s_sp = "24H2"; break;
						case 26200: s_os = "Windows 11"; s_sp = "25H2"; break;
						case 28000: s_os = "Windows 11"; s_sp = "26H1"; break;
						case 26300: s_os = "Windows 11"; s_sp = "26H2"; break;

						default:    sprintf( buf3, "Windows V%d.%d", mav, miv ); s_os = (const char*)buf3;
					}
				} else {
					sprintf( buf3, "Windows V%d.%d", mav, miv );
					s_os = (const char*)buf3;
				}
			}


			typedef BOOL WINAPI T4( DWORD, DWORD, DWORD, DWORD, PDWORD );

			T4 *p4 = (T4*)GetProcAddress( GetModuleHandle( "kernel32.dll" ), "GetProductInfo" );

			if (p4) {

				DWORD dpi;

				if (p4( osInfo.dwMajorVersion, osInfo.dwMinorVersion, osInfo.wServicePackMajor, osInfo.wServicePackMinor, &dpi ) != 0) {

					// see https://learn.microsoft.com/de-de/windows/win32/api/sysinfoapi/nf-sysinfoapi-getproductinfo

					switch( dpi ) {
						case 0x00000000: s_ed = "Unknown"; break;
						case 0x00000001: s_ed = "Ultimate"; break;
						case 0x00000002: s_ed = "Home Basic"; break;
						case 0x00000003: s_ed = "Home Premium"; break;
						case 0x00000004: s_ed = "Enterprise"; break;
						case 0x00000005: s_ed = "Home Basic N"; break;
						case 0x00000006: s_ed = "Business"; break;
						case 0x00000007: s_ed = "Server Standard"; break;
						case 0x00000008: s_ed = "Server Datacenter"; break;
						case 0x00000009: s_ed = "Small Business Server"; break;
						case 0x0000000A: s_ed = "Server Enterprise"; break;
						case 0x0000000B: s_ed = "Starter"; break;
						case 0x0000000C: s_ed = "Server Datacenter"; break;
						case 0x0000000D: s_ed = "Server Standard"; break;
						case 0x0000000E: s_ed = "Server Enterprise"; break;
						case 0x0000000F: s_ed = "Server Enterprise for Itanium"; break;
						case 0x00000010: s_ed = "Business N"; break;
						case 0x00000011: s_ed = "Web Server"; break;
						case 0x00000012: s_ed = "HPC Edition"; break;
						case 0x00000013: s_ed = "Storage Server Essentials"; break;
						case 0x00000014: s_ed = "Storage Server Express"; break;
						case 0x00000015: s_ed = "Storage Server Standard"; break;
						case 0x00000016: s_ed = "Storage Server Workgroup"; break;
						case 0x00000017: s_ed = "Storage Server Enterprise"; break;
						case 0x00000018: s_ed = "for Essential Server Solutions"; break;
						case 0x00000019: s_ed = "Small Business Server Premium"; break;
						case 0x0000001A: s_ed = "Home Premium N"; break;
						case 0x0000001B: s_ed = "Enterprise N"; break;
						case 0x0000001C: s_ed = "Ultimate N"; break;
						case 0x0000001D: s_ed = "Web Server"; break;
						case 0x0000001E: s_ed = "Management Server"; break;
						case 0x0000001F: s_ed = "Security Server"; break;
						case 0x00000020: s_ed = "Messaging Server"; break;
						case 0x00000021: s_ed = "Server Foundation"; break;
						case 0x00000022: s_ed = "Home Server"; break;
						case 0x00000023: s_ed = "w/o Hyper-V"; break;
						case 0x00000024: s_ed = "Server Standard w/o Hyper-V"; break;
						case 0x00000025: s_ed = "Server Datacenter w/o Hyper-V"; break;
						case 0x00000026: s_ed = "Server Enterprise w/o Hyper-V"; break;
						case 0x00000027: s_ed = "Server Datacenter w/o Hyper-V"; break;
						case 0x00000028: s_ed = "Server Standard w/o Hyper-V"; break;
						case 0x00000029: s_ed = "Server Enterprise w/o Hyper-V"; break;
						case 0x0000002A: s_ed = "Hyper-V Server"; break;
						case 0x0000002B: s_ed = "Storage Server Express"; break;
						case 0x0000002C: s_ed = "Storage Server Standard"; break;
						case 0x0000002D: s_ed = "Storage Server Workgroup"; break;
						case 0x0000002E: s_ed = "Storage Server Enterprise"; break;
						case 0x0000002F: s_ed = "Starter N"; break;
						case 0x00000030: s_ed = "Pro"; break;
						case 0x00000031: s_ed = "Pro N"; break;
						case 0x00000032: s_ed = "Essentials"; break;
						case 0x00000033: s_ed = "Server For SB Solutions"; break;
						case 0x00000034: s_ed = "Server Solutions Premium"; break;
						case 0x00000035: s_ed = "Server Solutions Premium"; break;
						case 0x00000036: s_ed = "Server For SB Solutions EM"; break;
						case 0x00000037: s_ed = "Server For SB Solutions EM"; break;
						case 0x00000038: s_ed = "MultiPoint Server"; break;
						case 0x0000003B: s_ed = "Management"; break;
						case 0x0000003C: s_ed = "Additional"; break;
						case 0x0000003D: s_ed = "Management SVC"; break;
						case 0x0000003E: s_ed = "Additional SVC"; break;
						case 0x0000003F: s_ed = "Small Business Server Premium"; break;
						case 0x00000040: s_ed = "Server Hyper Core V"; break;
						case 0x00000046: s_ed = "Enterprise E"; break;
						case 0x00000048: s_ed = "Enterprise Evaluation"; break;
						case 0x0000004C: s_ed = "MultiPoint Server Standard"; break;
						case 0x0000004D: s_ed = "MultiPoint Server Premium"; break;
						case 0x0000004F: s_ed = "Server Standard"; break;
						case 0x00000050: s_ed = "Server Datacenter"; break;
						case 0x00000054: s_ed = "Enterprise N Evaluation"; break;
						case 0x0000005F: s_ed = "Storage Server Workgroup"; break;
						case 0x00000060: s_ed = "Storage Server Standard"; break;
						case 0x00000062: s_ed = "Home N"; break;
						case 0x00000063: s_ed = "Home China"; break;
						case 0x00000064: s_ed = "Home Single Language"; break;
						case 0x00000065: s_ed = "Home"; break;
						case 0x00000067: s_ed = "Professional with Media Center"; break;
						case 0x00000068: s_ed = "Mobile"; break;
						case 0x00000077: s_ed = "Team"; break;
						case 0x00000079: s_ed = "Education"; break;
						case 0x0000007A: s_ed = "Education N"; break;
						case 0x0000007B: s_ed = "IoT Core"; break;
						case 0x0000007D: s_ed = "Enterprise LTSB"; break;
						case 0x0000007E: s_ed = "Enterprise LTSB N"; break;
						case 0x00000081: s_ed = "Enterprise LTSB Evaluation"; break;
						case 0x00000082: s_ed = "Enterprise LTSB N Evaluation"; break;
						case 0x00000083: s_ed = "IoT Core Commercial"; break;
						case 0x00000085: s_ed = "Mobile Enterprise"; break;
						case 0x00000091: s_ed = "Server Datacenter"; break;
						case 0x00000092: s_ed = "Server Standard"; break;
						case 0x000000A1: s_ed = "Pro for Workstations"; break;
						case 0x000000A2: s_ed = "Pro for Workstations N"; break;
						case 0x000000A4: s_ed = "Pro Education"; break;
						case 0x000000AF: s_ed = "Enterprise for Virtual Desktops"; break;
						case 0x000000BC: s_ed = "IoT Enterprise"; break;
						case 0x000000BF: s_ed = "IoT Enterprise LTSC"; break;
						default: sprintf( buf3, "Ed. 0x%X", dpi ); s_ed = (const char*)buf3;
					}
				}
			}

			strcat( buf, s_os.c_str() );

			if (s_ed.length() != 0) {
				strcat( buf, ", " );
				strcat( buf, s_ed.c_str() );
			}

			if (s_sp.length() != 0) {
				strcat( buf, ", v" );
				strcat( buf, s_sp.c_str() );
			}

			sprintf( buf3, ", Build %d", osInfo.dwBuildNumber );
			strcat( buf, buf3 );
		}

	#elif defined(__linux__) || defined(__APPLE__)

		FILE *a;
		char buf3[256], *p, *q;
		std::string s_os;

		if (FileExists( "/etc/os-release" )) {

			std::string name, pname, vers, versid;

			a = fopen( "/etc/os-release", "rb" );

			while (!feof(a)) {

				if (fgets( buf3, 256, a ) == NULL)
					break;
				if (feof( a ))
					break;

				if (strcmp_nocase_len2( buf3, "PRETTY_NAME=" ) == 0) {
					p = strchr( buf3, '\"' );
					if (p != NULL) {
						p++;
						q = p;
						while ((*q != '\"') && (*q != '\r') && (*q != '\n') && (*q != 0))
							q++;
						*q = 0;
						pname = (const char*)p;
					}
					continue;
				}

				if (strcmp_nocase_len2( buf3, "NAME=" ) == 0) {
					p = strchr( buf3, '\"' );
					if (p != NULL) {
						p++;
						q = p;
						while ((*q != '\"') && (*q != '\r') && (*q != '\n') && (*q != 0))
							q++;
						*q = 0;
						name = (const char*)p;
					}
					continue;
				}

				if (strcmp_nocase_len2( buf3, "VERSION_ID" ) == 0) {
					p = strchr( buf3, '\"' );
					if (p != NULL) {
						p++;
						q = p;
						while ((*q != '\"') && (*q != '\r') && (*q != '\n') && (*q != 0))
							q++;
						*q = 0;
						versid = (const char*)p;
					}
					continue;
				}

				if (strcmp_nocase_len2( buf3, "VERSION" ) == 0) {
					p = strchr( buf3, '\"' );
					if (p != NULL) {
						p++;
						q = p;
						while ((*q != '\"') && (*q != '\r') && (*q != '\n') && (*q != 0))
							q++;
						*q = 0;
						vers = (const char*)p;
					}
					continue;
				}
			}

			fclose( a );

			if (pname.length() != 0)
				s_os = pname;
			else if (name.length() != 0) {
				s_os = name;
				if (vers.length() != 0) {
					s_os += " ";
					s_os +=vers;
				} else if (versid.length() != 0) {
					s_os += " ";
					s_os +=versid;
				}
			} else
				s_os = "Unknown";
		}


		if (FileExists( "/proc/version" )) {

			a = fopen( "/proc/version", "rb" );

			fgets( buf3, 256, a );

			fclose( a );

			p = strchr( buf3, '(' );
			if (p != NULL) {
				do {
					p--;
				} while ((p >= buf3) && (*(p-1) == ' '));
				p++;
				*p = 0;
			}

			if (s_os.length() == 0)
				s_os = "Unknown";

			s_os += ", ";
			s_os += (const char*)buf3;
		}

		if (s_os.length() != 0)
			strcat( buf, s_os.c_str() );

	#endif
}



void DumpMemoryInfo( char *buf ) {

	char buf2[256];


	buf[0] = 0;

	#ifdef _MSC_VER

		typedef struct PK_MEMORYSTATUSEX {
			DWORD     dwLength;
			DWORD     dwMemoryLoad;
			DWORDLONG ullTotalPhys;
			DWORDLONG ullAvailPhys;
			DWORDLONG ullTotalPageFile;
			DWORDLONG ullAvailPageFile;
			DWORDLONG ullTotalVirtual;
			DWORDLONG ullAvailVirtual;
			DWORDLONG ullAvailExtendedVirtual;
		} PK_MEMORYSTATUSEX, *PK_LPMEMORYSTATUSEX;

		typedef BOOL WINAPI T(PK_LPMEMORYSTATUSEX);

		T *p = (T *) GetProcAddress( GetModuleHandle( "kernel32.dll" ), "GlobalMemoryStatusEx" );

		if (p) {
			PK_MEMORYSTATUSEX status;
			status.dwLength = sizeof( status );
			p( &status );
			sprintf( buf2, "%s total", FormatBytes( (double)((__int64)status.ullTotalPhys) ).c_str() );
			strcat( buf, buf2 );
			sprintf( buf2, ",  %s free", FormatBytes( (double)((__int64)status.ullAvailPhys) ).c_str() );
			strcat( buf, buf2 );
		}

	#elif defined(__linux__) || defined(__APPLE__)

		if (FileExists( "/proc/meminfo" )) {

			FILE *a;
			char buf3[256], *p, *q;
			unsigned long mtot, mfree;

			a = fopen( "/proc/meminfo", "rb" );

			if (fgets( buf3, 256, a ) == NULL)
				goto _memend;
			if (feof( a ))
				goto _memend;

			p = buf3;

			while ((*p != ' ') && (*p != 0))
				p++;
			if (*p == 0)
				goto _memend;
			while (*p == ' ')
				p++;
			q = p;
			while ((*q >= '0') && (*q <= '9'))
				q++;
			*q = 0;
			mtot = atoi( p );

			if (fgets( buf3, 256, a ) == NULL)
				goto _memend;
			if (feof( a ))
				goto _memend;

			p = buf3;

			while ((*p != ' ') && (*p != 0))
				p++;
			if (*p == 0)
				goto _memend;
			while (*p == ' ')
				p++;
			q = p;
			while ((*q >= '0') && (*q <= '9'))
				q++;
			*q = 0;
			mfree = atoi( p );

			sprintf( buf2, "%s total", FormatBytes( (double)mtot * 1024.0 ).c_str() );
			strcat( buf, buf2 );
			sprintf( buf2, ",  %s free", FormatBytes( (double)mfree * 1024.0 ).c_str() );
			strcat( buf, buf2 );

_memend:
			fclose( a );
		}

	#endif
}



void DumpStackInfo( char *buf ) {

	UNUSED(buf);

	#ifdef _MSC_VER

		// https://stackoverflow.com/questions/1740888/determining-stack-space-with-visual-studio/1747499#1747499

		MEMORY_BASIC_INFORMATION mbi;
		unsigned long st_free, st_guard, st_used;
		char buf2[256];


		buf[0] = 0;

		if (VirtualQuery( &mbi, &mbi, sizeof(mbi) ) == 0)
			goto _stackend;
		// now mbi.AllocationBase = reserved stack memory base address

		if (VirtualQuery( mbi.AllocationBase, &mbi, sizeof(mbi) ) == 0)
			goto _stackend;
		// now (mbi.BaseAddress, mbi.RegionSize) describe reserved (uncommitted) portion of the stack
		// skip it

		st_free = (unsigned long)mbi.RegionSize;

		if (st_free == 0)
			goto _stackend;

		VirtualQuery( (char*)mbi.BaseAddress + mbi.RegionSize, &mbi, sizeof(mbi) );
		// now (mbi.BaseAddress, mbi.RegionSize) describe the guard page
		// skip it

		st_guard = (unsigned long)mbi.RegionSize;

		VirtualQuery( (char*)mbi.BaseAddress + mbi.RegionSize, &mbi, sizeof(mbi) );
		// now (mbi.BaseAddress, mbi.RegionSize) describe the committed (i.e. accessed) portion of the stack

		st_used = (unsigned long)mbi.RegionSize;

		sprintf( buf2, "%s", FormatBytes( (double)(st_free+st_guard+st_used) ).c_str() );
		strcat( buf, buf2 );

		sprintf( buf2, "  (used: %s)", FormatBytes( (double)(st_guard+st_used) ).c_str() );
		strcat( buf, buf2 );

		_stackend:;

	#elif defined(__linux__) || defined(__APPLE__)

		// https://stackoverflow.com/questions/53827/checking-available-stack-size-in-c?rq=3

		struct rlimit limit;

		if (getrlimit( RLIMIT_STACK, &limit ) == 0)
			if (limit.rlim_cur > 0)
				sprintf( buf, "%s", FormatBytes( (double)limit.rlim_cur ).c_str() );

	#endif
}





