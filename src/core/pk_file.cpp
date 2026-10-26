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


const char *GetRevisionInfo_pk_file( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_file() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_file.h"

#include <algorithm>



void CPKMemFile::Clear() {

	m_iPointerRead = 0;
	m_iPointerWrite = 0;
	m_iContent = 0;
}




bool CPKMemFile::Reserve( PK_INT_TYPE i ) {

	unsigned char *p;

	if (i < 1024)
		i = 1024;

	if (m_pBuffer == NULL) {
		//m_pBuffer = new unsigned char[i+1];
		PK_NEW_ARRAY( m_pBuffer, unsigned char, i+1 );
		m_bBufferExternal = false;
		memset( m_pBuffer, 0, i+1 );
		m_iPointerRead = 0;
		m_iPointerWrite = 0;
		m_iReserved = i;
	} else if (i+1 > m_iReserved) {
		if (i < 2*m_iReserved)
			i = 2*m_iReserved;
		//p = new unsigned char[i+1];
		PK_NEW_ARRAY( p, unsigned char, i+1 );
		memset( p, 0, i+1 );
		memcpy( p, m_pBuffer, m_iReserved );
		if (!m_bBufferExternal)
			delete[] m_pBuffer;
		m_bBufferExternal = false;
		m_pBuffer = p;
		m_iReserved = i;
	}

	return true;
}




bool CPKMemFile::Create( PK_INT_TYPE i ) {

	if ((m_pBuffer != NULL) && !m_bBufferExternal)
		delete[] m_pBuffer;

	//m_pBuffer = new unsigned char[i+1];
	PK_NEW_ARRAY( m_pBuffer, unsigned char, i+1 );
	m_bBufferExternal = false;
	memset( m_pBuffer, 0, i+1 );
	m_iPointerRead = 0;
	m_iPointerWrite = 0;
	m_iReserved = i;
	m_iContent = i;

	return true;
}




bool CPKMemFile::CopyFrom( const CPKMemFile & src ) {

	if ((m_pBuffer != NULL) && !m_bBufferExternal)
		delete[] m_pBuffer;

	//m_pBuffer = new unsigned char[src.m_iContent+1];
	PK_NEW_ARRAY( m_pBuffer, unsigned char, src.m_iContent+1 );
	m_bBufferExternal = false;
	memcpy( m_pBuffer, src.m_pBuffer, src.m_iContent );
	m_pBuffer[ src.m_iContent ] = 0;
	m_iPointerRead = 0;
	m_iPointerWrite = 0;
	m_iReserved = src.m_iContent;
	m_iContent = src.m_iContent;

	return true;
}




bool CPKMemFile::fwrite( const void *buf, PK_INT_TYPE len ) {

	Reserve( m_iPointerWrite + len );

	memcpy( &m_pBuffer[ m_iPointerWrite ], buf, len );

	m_iPointerWrite += len;

	if (m_iContent < m_iPointerWrite)
		m_iContent = m_iPointerWrite;

	return true;
}




PK_INT_TYPE CPKMemFile::fread( void *buf, PK_INT_TYPE len ) {

	if (RemainingRead() < len)
		len = RemainingRead();

	memcpy( buf, &m_pBuffer[ m_iPointerRead ], len );

	m_iPointerRead += len;

	return len;
}




unsigned int CPKMemFile::ReadBits( int nbits ) {

	switch( nbits ) {

		case 8:
			if (m_iBitPos != 0) {
				pkprintf_err( "\nCPKMemFile::ReadBits(): Error: nbits == 8, but BitPos != 0.\n\n" );
				PKABORT;
			}
			return m_pBuffer[ m_iPointerRead++ ];

		default:
			pkprintf_err( "\nCPKMemFile::ReadBits(): Error: nbits == %d not yet implemented.\n\n",
				nbits );
			PKABORT;
	}
}




int CPKMemFile::printf( const char *s, ... ) {

	va_list args;
	int i=0;

	va_start( args, s );
	i = vprintf( s, args );
	va_end( args );

	return i;
}




int CPKMemFile::vprintf( const char *s, va_list vl ) {

	static char buf[ 4096 ];
	int i;

	if (strlen( s ) > 4095) {
		pkprintf_err( "\nCPKMemFile::vprintf(): Error: Format string too long (" PK_PF_ST " > 4095).\n\n",
			strlen( s ) );
		PKABORT;
	}

	#if defined(_MSC_VER) && (_MSC_VER < 1910)
		i = _vsnprintf( buf, 4095, s, vl );
	#else
		i = vsnprintf( buf, 4095, s, vl );
	#endif

	if ((i < 0) || (i >= 4094)) {
		pkprintf_err( "\nCPKMemFile::vprintf(): Error: Output string too long (%d >= 4094).\n\n",
			i );
		PKABORT;
	}

	fwrite( (unsigned char*)buf, i );

	return i;
}




bool CPKMemFile::IsEOF() const {

	return m_iPointerRead == m_iContent;
}




void CPKMemFile::fgets( char *buf, PK_INT_TYPE len ) {

	char *p;
	PK_INT_TYPE i;

	if (m_pBuffer == NULL) {
		pkprintf_err( "\nCPKMemFile::fgets(): Error: m_pBuffer == NULL.\n\n" );
		PKABORT;
	}

	p = (char*)&m_pBuffer[ m_iPointerRead ];

	while ((*p != '\r') && (*p != '\n') && (*p != 0) && (p <= (char*)&m_pBuffer[ m_iContent ]))
		p++;

	// Make sure to handle all four line break flavors "\n", "\r", "\r\n", and "\n\r" correctly...
	if ((*p == '\r') && (*(p+1) == '\n'))
		p += 2;
	else if ((*p == '\n') && (*(p+1) == '\r'))
		p += 2;
	else if ((*p == '\n') || (*p == '\r'))
		p++;

	// p should now point to the first char that is *not* returned and therefore read next time

	i = (int)(p - (char*)&m_pBuffer[ m_iPointerRead ]);

	if (i > len-1)
		i = len-1;

	memcpy( buf, &m_pBuffer[ m_iPointerRead ], i );
	buf[ i ] = 0;

	m_iPointerRead += i;
}




char CPKMemFile::fgetc() {

	return m_pBuffer[ m_iPointerRead++ ];
}




unsigned char CPKMemFile::fgetuc() {

	return m_pBuffer[ m_iPointerRead++ ];
}




void CPKMemFile::fputuc( unsigned char c ) {

	Reserve( m_iPointerWrite + 1 );

	m_pBuffer[ m_iPointerWrite++ ] = c;

	if (m_iContent < m_iPointerWrite)
		m_iContent = m_iPointerWrite;
}




PK_INT_TYPE CPKMemFile::ftell() {

	return m_iPointerRead;
}




void CPKMemFile::fseek( PK_INT_TYPE i ) {

	m_iPointerRead = i;
}




bool CPKMemFile::ReadFile( const char *s ) {

	size_t len;
	PK_INT_TYPE z, i;
	FILE *a;


	a = fopen( s, "rb" );

	if (a == NULL) {
		pkprintf_err( "\nCPKMemFile::ReadFile(): Error: Could not open \"%s\" for reading.\n\n",
			s );
		return false;
	}

	// Determine file size
	::fseek( a, 0, SEEK_END );
	len = ::ftell( a );
	::fseek( a, 0, SEEK_SET );

	if (len > 100*1024*1024) {
		pkprintf_err( "\nCPKMemFile::ReadFile(): Error: File size of \"%s\" is " PK_PF_ST " MiB, which is above the limit of 100 MiB.\n\n",
			s, len/1024/1024 );
		fclose( a );
		return false;
	}

	if ((m_pBuffer != NULL) && !m_bBufferExternal)
		delete[] m_pBuffer;

	//m_pBuffer = new unsigned char[len+1];
	PK_NEW_ARRAY( m_pBuffer, unsigned char, len+1 );
	m_iReserved = (PK_INT_TYPE)len+1;
	m_bBufferExternal = false;

	for (z=0;z<(int)len/1024;z++) {
		i = (int)::fread( &m_pBuffer[ z*1024 ], 1, 1024, a );
		if (i != 1024) {
			pkprintf_err( "\nCPKMemFile::ReadFile(): Error: Unexpected end of file in \"%s\" at " PK_PF_I " / " PK_PF_ST " bytes.\n\n",
				s, z*1024+i, len );
			fclose( a );
			return false;
		}
	}
	i = (int)::fread( &m_pBuffer[ (len/1024)*1024 ], 1, len%1024, a );
	if (i != (int)len%1024) {
		pkprintf_err( "\nCPKMemFile::ReadFile(): Error: Unexpected end of file in \"%s\" at " PK_PF_I " / " PK_PF_ST " bytes.\n\n",
			s, (len/1024)*1024+i, len );
		fclose( a );
		return false;
	}

	fclose( a );

	m_pBuffer[ len ] = 0;

	m_iContent = (PK_INT_TYPE)len;
	m_iPointerRead = 0;
	m_iPointerWrite = (PK_INT_TYPE)len;

	return true;
}




bool CPKMemFile::WriteFile( const char *s ) {

	FILE *a;
	int z;


	a = fopen( s, "wb" );

	if (a == NULL) {
		pkprintf_err( "\nCPKMemFile::WriteFile(): Error: Could not open \"%s\" for writing.\n\n",
			s );
		return false;
	}

	z = 0;

	while (z < m_iContent)
		z += (int)::fwrite( &m_pBuffer[ z ], 1, (m_iContent-z)<1024?(m_iContent-z):1024, a );

	fclose( a );

	return true;
}




int CPKMemFile::scanf( const char *s, void *data ) {

	int i;
	char buf[ 4096 ];
	unsigned char *p, *q;

	p = &m_pBuffer[ m_iPointerRead ];

	while ((*p == ' ') || (*p == '\r') || (*p == '\n')) {
		p++;
		m_iPointerRead++;
		if ((*p == 0) || (m_iPointerRead > m_iContent)) {
			pkprintf_err( "\nCPKMemFile::scanf(): Unexpected end of file (1).\n\n" );
			PKABORT;
		}
	}

	q = p;

	while ((*q != ' ') && (*q != '\r') && (*q != '\n')) {
		q++;
		m_iPointerRead++;
		if ((*q == 0) || (m_iPointerRead > m_iContent)) {
			pkprintf_err( "\nCPKMemFile::scanf(): Unexpected end of file (2).\n\n" );
			PKABORT;
		}
	}

	memcpy( buf, p, q-p );
	buf[ q-p ] = 0;

	i = sscanf( buf, s, data );

	return i;
}




void CPKMemFile::ReadWord( char *buf, PK_INT_TYPE len ) {

	char *p;

	SkipEmpty();

	p = buf;
	while ((m_iPointerRead < m_iContent) && (m_pBuffer[ m_iPointerRead ] != ' ') && (m_pBuffer[ m_iPointerRead ] != '\r') &&
		(m_pBuffer[ m_iPointerRead ] != '\n') && (m_pBuffer[ m_iPointerRead ] != '\t') && (m_pBuffer[ m_iPointerRead ] != '<') &&
		(m_pBuffer[ m_iPointerRead ] != '>')) {
		*p = (char)m_pBuffer[ m_iPointerRead ];
		m_iPointerRead++;
		p++;
		if (p-buf+1 >= len) {
			pkprintf_err( PK_COL_PINK, "CPKMemFile::ReadWord(): Warning: Buffer overflow prevented (" PK_PF_I ").\n",
				len );
			*p = 0;
			return;
		}
	}
	*p = 0;
}




void CPKMemFile::ReverseReadWord( char *buf, PK_INT_TYPE len ) {

	char *p;

	ReverseSkipEmpty();

	p = buf;
	while ((m_iPointerRead > 0) && (m_pBuffer[ m_iPointerRead ] != ' ') && (m_pBuffer[ m_iPointerRead ] != '\r') &&
		(m_pBuffer[ m_iPointerRead ] != '\n') && (m_pBuffer[ m_iPointerRead ] != '\t')) {

		*p = (char)m_pBuffer[ m_iPointerRead ];
		m_iPointerRead--;
		p++;
		if (p-buf+1 >= len) {
			pkprintf_err( PK_COL_PINK, "CPKMemFile::ReverseReadWord(): Warning: Buffer overflow prevented (" PK_PF_I ").\n",
				len );
			*p = 0;
			return;
		}
	}
	*p = 0;

	#ifdef _MSC_VER
		strrev( buf );
	#else
		std::reverse( buf, buf+strlen( buf ) );
	#endif
}




void CPKMemFile::ReadWord( char *buf, PK_INT_TYPE len, const char *sep ) {

	char *p;

	SkipEmpty( sep );

	p = buf;
	while ((m_iPointerRead < m_iContent) &&  (strchr( sep, m_pBuffer[ m_iPointerRead ] ) == 0)) {
		*p = m_pBuffer[ m_iPointerRead ];
		m_iPointerRead++;
		p++;
		if (p-buf+1 >= len) {
			pkprintf_err( PK_COL_PINK, "CPKMemFile::ReadWord(): Warning: Buffer overflow prevented (" PK_PF_I ").\n",
				len );
			*p = 0;
			return;
		}
	}
	*p = 0;
}




void CPKMemFile::SkipEmpty() {

	while ((m_iPointerRead < m_iContent) && ((m_pBuffer[ m_iPointerRead ] == ' ') || (m_pBuffer[ m_iPointerRead ] == '\r') ||
		(m_pBuffer[ m_iPointerRead ] == '\n') || (m_pBuffer[ m_iPointerRead ] == '\t')))
		m_iPointerRead++;
}




void CPKMemFile::ReverseSkipEmpty() {

	while ((m_iPointerRead > 0) && ((m_pBuffer[ m_iPointerRead ] == ' ') || (m_pBuffer[ m_iPointerRead ] == '\r') ||
		(m_pBuffer[ m_iPointerRead ] == '\n') || (m_pBuffer[ m_iPointerRead ] == '\t')))
		m_iPointerRead--;
}




void CPKMemFile::SkipEmpty( const char *sep ) {

	while ((m_iPointerRead < m_iContent) && (strchr( sep, m_pBuffer[ m_iPointerRead ] ) != 0))
		m_iPointerRead++;
}




int CPKMemFile::SkipEmpty_CountNewlines( const char *sep ) {

	int i=0;

	while ((m_iPointerRead < m_iContent) && (strchr( sep, m_pBuffer[ m_iPointerRead ] ) != 0)) {
		if (m_pBuffer[ m_iPointerRead ] == '\n')
			i++;
		m_iPointerRead++;
	}

	return i;
}




void CPKMemFile::SkipWord() {

	while ((m_iPointerRead < m_iContent) && (m_pBuffer[ m_iPointerRead ] != ' ') && (m_pBuffer[ m_iPointerRead ] != '\r') &&
		(m_pBuffer[ m_iPointerRead ] != '\n') && (m_pBuffer[ m_iPointerRead ] != '\t'))
		m_iPointerRead++;
}




int CPKMemFile::memcmp( const char *s, PK_INT_TYPE len ) const {

	if (m_iPointerRead+len > m_iContent)
		return 1;

	return ::memcmp( &m_pBuffer[ m_iPointerRead ], s, len );
}




bool CPKMemFile::Peek( const char *s ) const {

	if (memcmp( s, (int)strlen( s ) ) == 0)
		return true;
	else
		return false;
}




bool CPKMemFile::Match( const char*s ) {

	int len = (int)strlen( s );

	SkipEmpty();

	if (m_iPointerRead+len >= m_iContent)
		return false;

	if (::memcmp( &m_pBuffer[ m_iPointerRead ], s, len ) == 0) {
		m_iPointerRead += len;
		return true;
	} else
		return false;
}




char CPKMemFile::PeekNextChar() const {

	return m_pBuffer[ m_iPointerRead ];
}




bool CPKMemFile::SkipUntilChar( char c ) {

	while (true) {

		if (m_pBuffer[ m_iPointerRead ] == c)
			return true;

		m_iPointerRead++;

		if (m_iPointerRead >= m_iContent)
			break;
	}

	return false;
}




