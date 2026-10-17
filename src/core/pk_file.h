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


#ifndef INC__PK_FILE_H
#define INC__PK_FILE_H

// This file must always be the first include
#include "../pk_config.h"


#include "pk_tools.h"

#include <string>
#include <stdio.h>





class CPKMemFile {
public:

	CPKMemFile() : m_pBuffer( NULL ), m_bBufferExternal( false ), m_iPointerRead( 0 ),
		m_iPointerWrite( 0 ), m_iContent( 0 ), m_iReserved( 0 ), m_iBitPos( 0 ) {
	}


	CPKMemFile( const CPKMemFile & mf ) {
		if (&mf != this)
			CopyFrom( mf );
	}


	~CPKMemFile() {
		if (m_pBuffer != NULL) {
			if (!m_bBufferExternal)
				delete[] m_pBuffer;
			m_pBuffer = NULL;
		}
	}


	bool CopyFrom( const CPKMemFile & src );


	unsigned char & operator [] ( PK_INT_TYPE i ) {
		return m_pBuffer[ i ];
	}


	const unsigned char & operator [] ( PK_INT_TYPE i ) const {
		return m_pBuffer[ i ];
	}


	void Clear();

	bool Reserve( PK_INT_TYPE i );

	bool Create( PK_INT_TYPE i );

	bool IsEOF() const;

	PK_INT_TYPE fread( void *buf, PK_INT_TYPE len );

	bool fwrite( const void *buf, PK_INT_TYPE len );

	unsigned int ReadBits( int nbits );


	#ifdef __GNUG__ // Variadic Argument Type Checking of GCC

		int printf( const char *s, ... ) __attribute__ (( format( printf, 2, 3 ) ));

	#else

		int printf( const char *s, ... );

	#endif


	int vprintf( const char *s, va_list vl );

	void fgets( char *buf, PK_INT_TYPE len );

	char fgetc();

	unsigned char fgetuc();

	void fputuc( unsigned char c );

	void ReadWord( char *buf, PK_INT_TYPE len );

	void ReverseReadWord( char *buf, PK_INT_TYPE len );

	void ReadWord( char *buf, PK_INT_TYPE len, const char *sep );

	void SkipEmpty();

	void ReverseSkipEmpty();

	void SkipEmpty( const char *sep );

	int SkipEmpty_CountNewlines( const char *sep );

	void SkipWord();

	int memcmp( const char *s, PK_INT_TYPE len ) const;

	bool Peek( const char *s ) const;

	char PeekNextChar() const;

	bool Match( const char *s );

	PK_INT_TYPE ftell();

	void fseek( PK_INT_TYPE i );

	bool ReadFile( const char *s );

	bool WriteFile( const char *s );

	int scanf( const char *s, void *data );

	bool SkipUntilChar( char c );


	const char* ConstReadPointer() const {
		return (const char*)&m_pBuffer[ m_iPointerRead ];
	}


	char* ReadPointer() {
		return (char*)&m_pBuffer[ m_iPointerRead ];
	}


	unsigned char* ReadPointerU() {
		return (unsigned char*)&m_pBuffer[ m_iPointerRead ];
	}


	PK_INT_TYPE RemainingRead() {
		return m_iContent - m_iPointerRead;
	}


	PK_INT_TYPE RemainingWriteSpace() {
		return m_iReserved - m_iPointerWrite;
	}


	unsigned char *m_pBuffer;
	PK_INT_TYPE m_bBufferExternal;
	PK_INT_TYPE m_iPointerRead;
	PK_INT_TYPE m_iPointerWrite;
	PK_INT_TYPE m_iContent;
	PK_INT_TYPE m_iReserved;
	int m_iBitPos;


private:
	// Dummy to block use of assignment operator
	CPKMemFile & operator = ( const CPKMemFile & v ) = delete;
};






#endif


