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


const char *GetRevisionInfo_pk_database( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_database() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_database.h"





bool CPKDatabaseValue::ReadFile_internal( CPKMemFile & mf ) {

	char buf[256];
	const char *p, *q, *r;
	int i;


_begin:
	mf.SkipEmpty( " \t\r\n" );

	if (mf.IsEOF()) {
		m_iType = PK_DATABASE_TYPE_VOID;
		return true;
	}

	p = mf.ConstReadPointer();

	if (*p == '{') {

		m_iType = PK_DATABASE_TYPE_ARRAY;

		mf.fgetc();

		std::vector<CPKDatabaseValue*> *tpa = new std::vector<CPKDatabaseValue*>();

		m_pData = (void*)tpa;

		while (true) {

			mf.SkipEmpty( " \t\r\n," );

			if (mf.PeekNextChar() == '}')
				break;

			if (mf.IsEOF()) {
				pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Unclosed array.\n\n" );
				return false;
			}

			CPKDatabaseValue *tpv = new CPKDatabaseValue();

			if (!tpv->ReadFile_internal( mf )) {
				pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error while reading array values.\n\n" );
				delete tpv;
				return false;
			}

			tpa->push_back( tpv );
		}

		mf.fgetc();

	} else if (((*p >= '0') && (*p <= '9')) || (*p == '-')) {

		i = (int)strspn( p, "0123456789.+-eE" );

		memcpy( buf, p, i );
		buf[i] = 0;

		if (IsValidInteger( buf )) {
			m_iType = PK_DATABASE_TYPE_INTEGER;
			m_iInteger = atoi( buf );
		} else if (IsValidFloat( buf )) {
			m_iType = PK_DATABASE_TYPE_REAL;
			m_fReal = atof( buf );
		} else {
			pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Invalid numeric value: \"%s\".\n\n", buf );
			return false;
		}

		mf.m_iPointerRead += i;

	} else if (*p == '"') {

		m_iType = PK_DATABASE_TYPE_STRING;

		p++;
		q = strchr( p, '"' );
_quotnext:
		if ((q != NULL) && (*(q-1) == '\\')) {
			q = strchr( q+1, '"' );
			goto _quotnext;
		}

		if (q == NULL) {
			pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Unclosed string literal.\n\n" );
			return false;
		}

		r = strchr( p, '\n' );
		if ((r != NULL) && (r < q)) {
			pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Line break in string literal.\n\n" );
			return false;
		}

		r = strchr( p, '\r' );
		if ((r != NULL) && (r < q)) {
			pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Line break in string literal.\n\n" );
			return false;
		}

		m_pData = new std::string( p, q-p );

		mf.m_iPointerRead += q-p+2;

	} else if (strcmp_nocase_len2( p, "true" ) == 0) {

		m_iType = PK_DATABASE_TYPE_BOOLEAN;
		m_iInteger = 1;

		mf.m_iPointerRead += 4;

	} else if (strcmp_nocase_len2( p, "false" ) == 0) {

		m_iType = PK_DATABASE_TYPE_BOOLEAN;
		m_iInteger = 0;

		mf.m_iPointerRead += 5;

	} else if (*p == '<') {

		// Next subsection --> no value
		m_iType = PK_DATABASE_TYPE_VOID;
		return true;

	} else if (strchr( PK_DATABASE_IDENTIFIER_START_CHARSET, *p ) != NULL) {

		// Next keyword --> no value
		m_iType = PK_DATABASE_TYPE_VOID;
		return true;

	} else if (*p == '#') {

		mf.SkipUntilChar( '\n' );
		goto _begin;

	} else {

		pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Unexpected character \"%c\" at beginning of value.\n\n", *p );
		return false;
	}

	return true;
}




bool CPKDatabaseSection::ReadFile_internal( CPKMemFile & mf, int source ) {

	const char *p, *q;
	char buf[256];
	int i;


	//pkprintf( ">>> ReadNode >>>\n" );

	mf.SkipEmpty( " \t\r\n" );

	if (mf.IsEOF()) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Unexpected end of file while reading section definition.\n\n" );
		return false;
	}

	p = mf.ConstReadPointer();

	if (*p != '<') {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Expected \"<\" while reading section definition, found \"%c\".\n\n", *p );
		return false;
	}

	q = strchr( p, '>' );

	if (q == NULL) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Did not find closing \">\" while reading section definition.\n\n" );
		return false;
	}

	if (q-p > 255) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Section name too long (%ld > 255).\n\n", q-p );
		return false;
	}

	if (q-p-2 < 0) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Section name is empty.\n\n" );
		return false;
	}

	memcpy( buf, p+1, q-p-1 );
	buf[q-p-1] = 0;

	if (strchr( PK_DATABASE_IDENTIFIER_START_CHARSET, buf[0] ) == NULL) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Section name starts with non-identifier character \"%c\".\n\n", buf[0] );
		return false;
	}

	if ((i = (int)strspn( buf, PK_DATABASE_IDENTIFIER_CHARSET )) != (int)strlen(buf)) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Section name contains non-identifier character \"%c\".\n\n", buf[i] );
		return false;
	}

	m_sName = (const char*)buf;

	//pkprintf( "  Name: \"%s\"\n",m_sName.c_str());

	mf.m_iPointerRead += q-p+1;

	if (!ReadFile_internal_inner( mf, source ))
		return false;

_cnext:
	mf.SkipEmpty( " \t\r\n" );

	if (mf.IsEOF()) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Unexpected end of file while reading section definition.\n\n" );
		return false;
	}

	if (mf.PeekNextChar() == '#') {
		mf.SkipUntilChar( '\n' );
		goto _cnext;
	}

	p = mf.ConstReadPointer();

	if ((*p != '<') || (*(p+1) != '/')) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Expected \"</\" while reading closing section name, found \"%c%c\".\n\n", *p, *(p+1) );
		return false;
	}

	q = strchr( p, '>' );

	if (q == NULL) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Did not find closing \">\" while reading closing section name.\n\n" );
		return false;
	}

	if (q-p > 255) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Closing section name too long (%ld > 255).\n\n", q-p );
		return false;
	}

	if (q-p-2 < 0) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Closing section name is empty.\n\n" );
		return false;
	}

	memcpy( buf, p+2, q-p-2 );
	buf[q-p-2] = 0;

	if (strcmp_nocase( buf, m_sName.c_str() ) != 0) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Opening and closing section names do not match (\"<%s> ... </%s>\").\n\n",
			m_sName.c_str(), buf );
		return false;
	}

	mf.m_iPointerRead += q-p+1;

	//pkprintf( "<<< ReadNode \"%s\" <<<\n", m_sName.c_str() );

	return true;
}




bool CPKDatabaseSection::ReadFile_internal_inner( CPKMemFile & mf, int source ) {

	const char *p;
	CPKDatabaseSection *pn;
	CPKDatabaseEntry *pe;
	char buf[256];
	int i;


	pe = NULL;

	while (true) {

		mf.SkipEmpty( " \t\r\n" );

		if (mf.IsEOF())
			break;

		p = mf.ConstReadPointer();

		if (*p == '<') {

			if (*(p+1) == '/')
				break;

			pn = new CPKDatabaseSection();
			m_oaChildSections.push_back( pn );
			pn->m_iSource = source;
			pn->m_pParent = this;

			if (!pn->ReadFile_internal( mf, source )) {
				return false;
			}

			continue;
		}

		if (strchr( PK_DATABASE_IDENTIFIER_START_CHARSET, *p ) != NULL) {

			pe = new CPKDatabaseEntry();
			m_oaEntries.push_back( pe );
			pe->m_iSource = source;

			i = (int)strspn( p, PK_DATABASE_IDENTIFIER_CHARSET );

			mf.fread( buf, i );
			buf[i] = 0;
			pe->m_sKey = (const char*)buf;

			if (!pe->m_oValue.ReadFile_internal( mf )) {
				return false;
			}

			continue;
		}

		if (*p == '#') {

			mf.SkipUntilChar( '\n' );
			continue;
		}

		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal_inner(): Error: Unexpected character \"%c\" (%d).\n\n", *p, *p );
		return false;
	}

	return true;
}




bool CPKDatabase::ReadFile( const char *s, int source ) {

	CPKMemFile mf;

	if (!mf.ReadFile( s )) {
		pkprintf_err( "\nCPKDatabase::ReadFile(): Error: Could not read file \"%s\".\n\n", s );
		return false;
	}

	if (!ReadFile_internal( mf, source )) {
		pkprintf_err( "\nCPKDatabase::ReadFile(): Error: Failed to parse input file \"%s\".\n\n", s );
		return false;
	}

	return true;
}




bool CPKDatabase::ReadFile_internal( CPKMemFile & mf, int source ) {

	if (m_pRootNode != NULL)
		delete m_pRootNode;

	m_pRootNode = new CPKDatabaseSection();

	return m_pRootNode->ReadFile_internal_inner( mf, source );
}




void CPKDatabase::PrintTree() const {

	if (m_pRootNode == NULL)
		return;

	pkprintf( PK_COL_WHITE, "------------------------------------------------------------------------------------------\n" );

	REC_PrintOrFileTree( NULL, m_pRootNode, 0, 0xFFFFFFFF, true );

	pkprintf( PK_COL_WHITE, "------------------------------------------------------------------------------------------\n" );
}




void CPKDatabase::REC_PrintOrFileTree( FILE *a, CPKDatabaseSection *elem, int depth, unsigned int bitmask, bool w ) const {

	int z, z2;
	bool last;


	pkprintf_or_file( a, "  " );
	for (z=1;z<depth;z++) if ((bitmask & pow2n(z)) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
	if (depth != 0) { if (w) pkprintf_or_file( a, "|--" ); else pkprintf_or_file( a, "`--" );	}

	if (elem->m_pParent != NULL)
		pkprintf_or_file( PK_COL_WHITE, a, " <%s>", elem->m_sName.c_str() );
	else
		pkprintf_or_file( PK_COL_WHITE, a, "ROOT" );
	pkprintf_or_file( a, "\n" );

	if ((elem->m_oaChildSections.size() != 0) || !w) {
		pkprintf_or_file( a, "  " );
		for (z=1;z<depth;z++) if ((bitmask & pow2n(z)) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
		if (depth != 0) { if (w) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " ); }
		if (elem->m_oaChildSections.size() != 0) pkprintf_or_file( a, "|" );
		pkprintf_or_file( a, "\n" );
	}

	last = false;

	for (z=0;z<(int)elem->m_oaChildSections.size();z++) {
		if ((z+1 == (int)elem->m_oaChildSections.size()) && (elem->m_oaEntries.size() == 0)) {
			last = true;
			bitmask -= pow2n(depth+1);
		}
		REC_PrintOrFileTree( a, elem->m_oaChildSections[ z ], depth+1, bitmask, !last );
		if (z+1 != (int)elem->m_oaChildSections.size()) {
			pkprintf_or_file( a, "  " );
			for (z2=1;z2<depth;z2++) if ((bitmask & pow2n(z2)) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
			if (depth != 0) { if (w) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " ); }
			if (elem->m_oaChildSections.size() != 0) pkprintf_or_file( a, "|" );
			pkprintf_or_file( a, "\n" );
		}
	}

	if (elem->m_oaEntries.size() != 0) {
		pkprintf_or_file( a, "  " );
		for (z=1;z<depth;z++) if ((bitmask & pow2n(z)) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
		if (depth != 0) { if (w) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " ); }
		pkprintf_or_file( a, "|\n" );
	}

	for (z=0;z<(int)elem->m_oaEntries.size();z++) {
		pkprintf_or_file( a, "  " );
		for (z2=1;z2<depth;z2++) if ((bitmask & pow2n(z2)) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
		if (depth != 0) { if (w) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " ); }
		if (z+1 == (int)elem->m_oaEntries.size())
			pkprintf_or_file( a, "`--" );
		else
			pkprintf_or_file( a, "|--" );
		pkprintf_or_file( a, " %s", elem->m_oaEntries[z]->m_sKey.c_str() );
		if (elem->m_oaEntries[z]->m_oValue.GetType() != PK_DATABASE_TYPE_VOID) {
			pkprintf_or_file( a, " --> " );
			REC_PrintValue( a, &elem->m_oaEntries[z]->m_oValue );
		}
		pkprintf_or_file( a, "\n" );
	}
}




void CPKDatabase::REC_PrintValue( FILE *a, CPKDatabaseValue *val ) const {

	switch( val->GetType() ) {

		case PK_DATABASE_TYPE_VOID:
			break;

		case PK_DATABASE_TYPE_STRING:
			pkprintf_or_file( a, "\"%s\"", val->GetString().c_str() );
			break;

		case PK_DATABASE_TYPE_INTEGER:
			pkprintf_or_file( a, PK_PF_I, val->GetInteger() );
			break;

		case PK_DATABASE_TYPE_REAL:
			pkprintf_or_file( a, "%f", val->GetReal() );
			break;

		case PK_DATABASE_TYPE_BOOLEAN:
			if (val->GetBoolean())
				pkprintf_or_file( a, "TRUE" );
			else
				pkprintf_or_file( a, "FALSE" );
			break;

		case PK_DATABASE_TYPE_ARRAY:
			pkprintf_or_file( a, "{ " );
			for (int z=0;z<val->GetArraySize();z++) {
				REC_PrintValue( a, val->GetArrayEntry( z ) );
				if (z+1 < val->GetArraySize())
					pkprintf_or_file( a, ", " );
			}
			pkprintf_or_file( a, " }" );
			break;
	}
}





