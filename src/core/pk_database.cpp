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

#include <algorithm>




bool CPKDatabaseValue::ReadFile_internal( CPKDatabase *pdb, CPKMemFile & mf, bool force ) {

	char buf[ 256 ];
	const char *p, *q, *r;
	int i;


_begin:
	pdb->m_iCurrentLine += mf.SkipEmpty_CountNewlines( " \t\r\n" );

	if (mf.IsEOF()) {
		m_iType = PK_DATABASE_TYPE_VOID;
		return true;
	}

	p = mf.ConstReadPointer();

	if (*p == '{') {

		m_iType = PK_DATABASE_TYPE_LIST;

		mf.fgetc();

		std::vector<CPKDatabaseValue*> *tpa = new std::vector<CPKDatabaseValue*>();

		m_pData = (void*)tpa;

		while (true) {

			//mf.SkipEmpty( " \t\r\n," );
			pdb->m_iCurrentLine += mf.SkipEmpty_CountNewlines( " \t\r\n," );

			if (mf.PeekNextChar() == '}')
				break;

			if (mf.IsEOF()) {
				pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Unclosed list.\n\n" );
				return false;
			}

			CPKDatabaseValue *tpv = new CPKDatabaseValue();

			if (!tpv->ReadFile_internal( pdb, mf, true )) {
				pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error while reading list values.\n\n" );
				delete tpv;
				return false;
			}

			tpa->push_back( tpv );
		}

		mf.fgetc();

	} else if (((*p >= '0') && (*p <= '9')) || (*p == '-')) {

		i = (int)strspn( p, "0123456789.+-eE" );

		memcpy( buf, p, i );
		buf[ i ] = 0;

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

		if (force) {
			pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Section tag not allowed after \"=\" or \":\".\n\n" );
			return false;
		}

		// Next subsection --> no value
		m_iType = PK_DATABASE_TYPE_VOID;
		return true;

	} else if (strchr( PK_DATABASE_IDENTIFIER_START_CHARSET, *p ) != NULL) {

		if (force) {

			m_iType = PK_DATABASE_TYPE_FLAG;

			i = (int)strspn( p, PK_DATABASE_IDENTIFIER_CHARSET );

			memcpy( buf, p, i );
			buf[ i ] = 0;

			m_pData = new std::string( buf );

			mf.m_iPointerRead += i;

		} else {

			// Next keyword --> no value
			m_iType = PK_DATABASE_TYPE_VOID;
			return true;
		}

	} else if (*p == '#') {

		mf.SkipUntilChar( '\n' );
		//pdb->m_iCurrentLine++;
		goto _begin;

	} else {

		pkprintf_err( "\nCPKDatabaseValue::ReadFile_internal(): Error: Unexpected character \"%c\" at beginning of value.\n\n", *p );
		return false;
	}

	return true;
}




bool CPKDatabaseSection::ReadFile_internal( CPKDatabase *pdb, CPKMemFile & mf, int source ) {

	const char *p, *q;
	char buf[ 256 ];
	int i;


	//pkprintf( ">>> ReadNode >>>\n" );

	//mf.SkipEmpty( " \t\r\n" );
	pdb->m_iCurrentLine += mf.SkipEmpty_CountNewlines( " \t\r\n" );

	if (mf.IsEOF()) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Unexpected end of file while reading section definition.\n\n" );
		return false;
	}

	p = mf.ConstReadPointer();

	if (*p != '<') {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Expected \"<\" while reading section definition, found \"%c\".\n\n",
			*p );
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
	buf[ q-p-1 ] = 0;

	if (strchr( PK_DATABASE_IDENTIFIER_START_CHARSET, buf[ 0 ] ) == NULL) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Section name starts with non-identifier character \"%c\".\n\n",
			buf[ 0 ] );
		return false;
	}

	if ((i = (int)strspn( buf, PK_DATABASE_IDENTIFIER_CHARSET )) != (int)strlen( buf )) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Section name contains non-identifier character \"%c\".\n\n",
			buf[ i ] );
		return false;
	}

	m_sName = (const char*)buf;

	if (m_pParent != NULL)
		m_sAbsPath = m_pParent->m_sAbsPath + m_sName + "/";

	//pkprintf( "  Name: \"%s\"\n",m_sName.c_str());

	mf.m_iPointerRead += q-p+1;

	if (!ReadFile_internal_inner( pdb, mf, source ))
		return false;

_cnext:
	//mf.SkipEmpty( " \t\r\n" );
	pdb->m_iCurrentLine += mf.SkipEmpty_CountNewlines( " \t\r\n" );

	if (mf.IsEOF()) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Unexpected end of file while reading section definition.\n\n" );
		return false;
	}

	if (mf.PeekNextChar() == '#') {
		mf.SkipUntilChar( '\n' );
		pdb->m_iCurrentLine++;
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
	buf[ q-p-2 ] = 0;

	if (strcmp_nocase( buf, m_sName.c_str() ) != 0) {
		pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal(): Error: Opening and closing section names do not match (\"<%s> ... </%s>\").\n\n",
			m_sName.c_str(), buf );
		return false;
	}

	mf.m_iPointerRead += q-p+1;

	//pkprintf( "<<< ReadNode \"%s\" <<<\n", m_sName.c_str() );

	return true;
}




bool CPKDatabaseSection::ReadFile_internal_inner( CPKDatabase *pdb, CPKMemFile & mf, int source ) {

	const char *p;
	CPKDatabaseSection *pn;
	CPKDatabaseEntry *pe;
	char buf[ 256 ];
	int i;


	pe = NULL;

	while (true) {

		//mf.SkipEmpty( " \t\r\n" );
		pdb->m_iCurrentLine += mf.SkipEmpty_CountNewlines( " \t\r\n" );

		if (mf.IsEOF())
			break;

		p = mf.ConstReadPointer();

		if (*p == '<') {

			if (*(p+1) == '/')
				break;

			pn = new CPKDatabaseSection();
			m_oaChildSections.push_back( pn );
			pn->m_iSource = source;
			pn->m_iLine = pdb->m_iCurrentLine;
			pn->m_pParent = this;

			if (!pn->ReadFile_internal( pdb, mf, source )) {
				pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal_inner(): Error while reading subsection.\n\n" );
				return false;
			}

			continue;
		}

		if (strchr( PK_DATABASE_IDENTIFIER_START_CHARSET, *p ) != NULL) {

			pe = new CPKDatabaseEntry( this );
			m_oaEntries.push_back( pe );
			pe->m_iSource = source;
			pe->m_iLine = pdb->m_iCurrentLine;

			i = (int)strspn( p, PK_DATABASE_IDENTIFIER_CHARSET );

			mf.fread( buf, i );
			buf[ i ] = 0;
			pe->m_sKey = (const char*)buf;

			//mf.SkipEmpty( " \t\r\n" );
			pdb->m_iCurrentLine += mf.SkipEmpty_CountNewlines( " \t\r\n" );

			bool force = false;

			if ((mf.PeekNextChar() == ':') || (mf.PeekNextChar() == '=')) {
				mf.fgetc();
				force = true;
			}

			if (!pe->m_oValue.ReadFile_internal( pdb, mf, force )) {
				pkprintf_err( "\nCPKDatabaseSection::ReadFile_internal_inner(): Error while reading value.\n\n" );
				return false;
			}

			continue;
		}

		if (*p == '#') {

			mf.SkipUntilChar( '\n' );
			//pdb->m_iCurrentLine++;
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

	StableSort();

	m_bInputFileLoaded = true;

	return true;
}




bool CPKDatabase::ReadFile_internal( CPKMemFile & mf, int source ) {

	CreateRootSection( source );

	return m_pRootNode->ReadFile_internal_inner( this, mf, source );
}




CPKDatabaseSection* CPKDatabase::CreateRootSection( int source ) {

	if (m_pRootNode != NULL)
		delete m_pRootNode;

	m_pRootNode = new CPKDatabaseSection();
	m_pRootNode->m_iSource = source;
	m_pRootNode->m_iLine = 0;
	m_pRootNode->m_sAbsPath = "/";

	return m_pRootNode;
}




void CPKDatabaseSection::FindSourceTypes( std::vector<int> & sources ) const {

	int z;

	if (std::find( sources.begin(), sources.end(), m_iSource ) == sources.end())
		sources.push_back( m_iSource );

	for (z=0;z<(int)m_oaEntries.size();z++)
		if (std::find( sources.begin(), sources.end(), m_oaEntries[ z ]->m_iSource ) == sources.end())
			sources.push_back( m_oaEntries[ z ]->m_iSource );

	for (z=0;z<(int)m_oaChildSections.size();z++)
		m_oaChildSections[ z ]->FindSourceTypes( sources );
}




static PK_CONSOLE_COLOR PKDBSourceColFunc( int source ) {

	switch( source ) {
		case PK_DATABASE_SOURCE_DEFAULT:
			return PK_COL_NORMAL;
		case PK_DATABASE_SOURCE_INPUTFILE:
			return PK_COL_YELLOW;
		case PK_DATABASE_SOURCE_HOST:
			return PK_COL_GREEN;
		case PK_DATABASE_SOURCE_UNKNOWN:
		default:
			return PK_COL_RED;
	}
}




void CPKDatabase::WriteRealList( FILE *a, const char *key, const std::vector<double> & v ) {

	// "%.16e" round-trips a double and is always read back as Real, never as Integer
	fprintf( a, "%s = {", key );
	for (int z=0;z<(int)v.size();z++)
		fprintf( a, "%s %.16e", (z == 0) ? "" : ",", v[ z ] );
	fprintf( a, " }\n" );
}




void CPKDatabase::WriteIntegerList( FILE *a, const char *key, const std::vector<int> & v ) {

	fprintf( a, "%s = {", key );
	for (int z=0;z<(int)v.size();z++)
		fprintf( a, "%s %d", (z == 0) ? "" : ",", v[ z ] );
	fprintf( a, " }\n" );
}




void CPKDatabase::PrintTree( FILE *a, bool color, bool line ) const {

	if (m_pRootNode == NULL)
		return;

	std::vector<int> ia;

	m_pRootNode->FindSourceTypes( ia );

	if (ia.size() < 2)
		color = false; // Color not needed if all from same source

	if (a != NULL)
		color = false; // No color for file output

	if (color) {
		pkprintf_or_file( PK_COL_WHITE, a, "--------------------------------------------------------------------\n" );
		pkprintf_or_file( PK_COL_WHITE, a, "  Entry Source:" );
		if (std::find( ia.begin(), ia.end(), PK_DATABASE_SOURCE_DEFAULT ) != ia.end())
			pkprintf_or_file( PKDBSourceColFunc( PK_DATABASE_SOURCE_DEFAULT ), a, "  Default [D]" );
		if (std::find( ia.begin(), ia.end(), PK_DATABASE_SOURCE_INPUTFILE ) != ia.end())
			pkprintf_or_file( PKDBSourceColFunc( PK_DATABASE_SOURCE_INPUTFILE ), a, "    Input File [I]" );
		if (std::find( ia.begin(), ia.end(), PK_DATABASE_SOURCE_HOST ) != ia.end())
			pkprintf_or_file( PKDBSourceColFunc( PK_DATABASE_SOURCE_HOST ),  a, "    Host Override [H]" );
		if (std::find( ia.begin(), ia.end(), PK_DATABASE_SOURCE_UNKNOWN ) != ia.end())
			pkprintf_or_file( PKDBSourceColFunc( PK_DATABASE_SOURCE_UNKNOWN ),  a, "    Unknown [?]" );
		pkprintf_or_file( a, "\n" );
	}

	if (line)
		pkprintf_or_file( PK_COL_WHITE, a, "--------------------------------------------------------------------\n\n" );
	else
		pkprintf_or_file( PK_COL_WHITE, a, "  -----------------------------------------------\n\n" );

	REC_PrintOrFileTree( a, m_pRootNode, 0, 0xFFFFFFFF, true, color );

	if (line)
		pkprintf_or_file( PK_COL_WHITE, a, "\n--------------------------------------------------------------------\n\n" );
	else
		pkprintf_or_file( PK_COL_WHITE, a, "\n  -----------------------------------------------\n\n" );
}




void CPKDatabase::REC_PrintOrFileTree( FILE *a, const CPKDatabaseSection *elem, int depth, unsigned int bitmask, bool w, bool color ) const {

	int z, z2;
	bool last;


	pkprintf_or_file( a, "  " );
	for (z=1;z<depth;z++) if ((bitmask & pow2n( z )) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
	if (depth != 0) { if (w) pkprintf_or_file( a, "|--" ); else pkprintf_or_file( a, "`--" );	}

	if (elem->m_pParent != NULL) {
		std::string tstr = std::string( "<" ) + elem->m_sName + ">";
		switch( elem->m_iSource ) {
			case PK_DATABASE_SOURCE_DEFAULT:
				tstr += " [D]";
				break;
			case PK_DATABASE_SOURCE_INPUTFILE:
				tstr += " [I]";
				break;
			case PK_DATABASE_SOURCE_HOST:
				tstr += " [H]";
				break;
			case PK_DATABASE_SOURCE_UNKNOWN:
			default:
				tstr += " [?]";
		}
		pkprintf_or_file( color ? PKDBSourceColFunc( elem->m_iSource ) : PK_COL_WHITE, a, " %s", tstr.c_str() );
	} else
		pkprintf_or_file( PK_COL_WHITE, a, "ROOT" );
	pkprintf_or_file( a, "\n" );

	if ((elem->m_oaChildSections.size() != 0) || !w) {
		pkprintf_or_file( a, "  " );
		for (z=1;z<depth;z++) if ((bitmask & pow2n( z )) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
		if (depth != 0) { if (w) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " ); }
		if (elem->m_oaChildSections.size() != 0) pkprintf_or_file( a, "|" );
		pkprintf_or_file( a, "\n" );
	}

	last = false;

	for (z=0;z<(int)elem->m_oaChildSections.size();z++) {
		if ((z+1 == (int)elem->m_oaChildSections.size()) && (elem->m_oaEntries.size() == 0)) {
			last = true;
			bitmask -= pow2n( depth+1 );
		}
		REC_PrintOrFileTree( a, elem->m_oaChildSections[ z ], depth+1, bitmask, !last, color );
		if (z+1 != (int)elem->m_oaChildSections.size()) {
			pkprintf_or_file( a, "  " );
			for (z2=1;z2<depth;z2++) if ((bitmask & pow2n( z2 )) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
			if (depth != 0) { if (w) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " ); }
			if (elem->m_oaChildSections.size() != 0) pkprintf_or_file( a, "|" );
			pkprintf_or_file( a, "\n" );
		}
	}

	if (elem->m_oaEntries.size() != 0) {
		pkprintf_or_file( a, "  " );
		for (z=1;z<depth;z++) if ((bitmask & pow2n( z )) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
		if (depth != 0) { if (w) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " ); }
		pkprintf_or_file( a, "|\n" );
	}

	int maxl=0;

	for (z=0;z<(int)elem->m_oaEntries.size();z++)
		if ((int)strlen( elem->m_oaEntries[ z ]->GetKey() ) > maxl)
			maxl = (int)strlen( elem->m_oaEntries[ z ]->GetKey() );

	for (z=0;z<(int)elem->m_oaEntries.size();z++) {
		pkprintf_or_file( a, "  " );
		for (z2=1;z2<depth;z2++) if ((bitmask & pow2n( z2 )) != 0) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " );
		if (depth != 0) { if (w) pkprintf_or_file( a, "|   " ); else pkprintf_or_file( a, "    " ); }
		if (z+1 == (int)elem->m_oaEntries.size())
			pkprintf_or_file( a, "`--" );
		else
			pkprintf_or_file( a, "|--" );
		std::string tstr = elem->m_oaEntries[ z ]->GetKey();
		switch( elem->m_oaEntries[ z ]->m_iSource ) {
			case PK_DATABASE_SOURCE_DEFAULT:
				tstr = "[D] " + tstr;
				break;
			case PK_DATABASE_SOURCE_INPUTFILE:
				tstr = "[I] " + tstr;
				break;
			case PK_DATABASE_SOURCE_HOST:
				tstr = "[H] " + tstr;
				break;
			case PK_DATABASE_SOURCE_UNKNOWN:
			default:
				tstr = "[?] " + tstr;
		}
		pkprintf_or_file( color ? PKDBSourceColFunc( elem->m_oaEntries[ z ]->m_iSource ) : PK_COL_NORMAL, a, " %-*s", maxl+4, tstr.c_str() );
		if (elem->m_oaEntries[ z ]->GetValue()->GetType() != PK_DATABASE_TYPE_VOID) {
			pkprintf_or_file( color ? PKDBSourceColFunc( elem->m_oaEntries[ z ]->m_iSource ) : PK_COL_NORMAL, a, " --> " );
			REC_PrintValue( a, elem->m_oaEntries[ z ]->GetValue(), color ? PKDBSourceColFunc( elem->m_oaEntries[ z ]->m_iSource ) : PK_COL_NORMAL );
			if (elem->m_oaEntries[ z ]->m_sUnit.length() != 0)
				pkprintf_or_file( color ? PKDBSourceColFunc( elem->m_oaEntries[ z ]->m_iSource ) : PK_COL_NORMAL, a, " %s", elem->m_oaEntries[ z ]->m_sUnit.c_str() );
		}
		pkprintf_or_file( a, "\n" );
	}
}




void CPKDatabase::REC_PrintValue( FILE *a, const CPKDatabaseValue *val, PK_CONSOLE_COLOR col ) const {

	switch( val->GetType() ) {

		case PK_DATABASE_TYPE_VOID:
			break;

		case PK_DATABASE_TYPE_STRING:
			pkprintf_or_file( col, a, "\"%s\"", val->GetString() );
			break;

		case PK_DATABASE_TYPE_FLAG:
			pkprintf_or_file( col, a, "%s", val->GetFlag() );
			break;

		case PK_DATABASE_TYPE_INTEGER:
			pkprintf_or_file( col, a, PK_PF_I, val->GetInteger() );
			break;

		case PK_DATABASE_TYPE_REAL:
			//pkprintf_or_file( a, "%f", val->GetReal() );
			pkprintf_or_file( col, a, "%s", FormatReal_Crop( val->GetReal(), 6 ).c_str() );
			break;

		case PK_DATABASE_TYPE_BOOLEAN:
			if (val->GetBoolean())
				pkprintf_or_file( col, a, "TRUE" );
			else
				pkprintf_or_file( col, a, "FALSE" );
			break;

		case PK_DATABASE_TYPE_LIST:
			pkprintf_or_file( col, a, "{ " );
			for (int z=0;z<val->GetListSize();z++) {
				REC_PrintValue( a, val->GetListEntry( z ), col );
				if (z+1 < val->GetListSize())
					pkprintf_or_file( col, a, ", " );
			}
			pkprintf_or_file( col, a, " }" );
			break;
	}
}




void CPKDatabase::StableSort() {

	m_pRootNode->StableSort();
}




CPKDatabaseValue::~CPKDatabaseValue() {

	switch( m_iType ) {
		case PK_DATABASE_TYPE_UNKNOWN:
		case PK_DATABASE_TYPE_VOID:
		case PK_DATABASE_TYPE_INTEGER:
		case PK_DATABASE_TYPE_REAL:
		case PK_DATABASE_TYPE_BOOLEAN:
			// Do nothing
			break;
		case PK_DATABASE_TYPE_STRING:
		case PK_DATABASE_TYPE_FLAG:
			delete (std::string*)m_pData;
			break;
		case PK_DATABASE_TYPE_LIST:
			std::vector<CPKDatabaseValue*> *tpa = (std::vector<CPKDatabaseValue*>*)m_pData;
			for (int z=0;z<(int)tpa->size();z++)
				delete (*tpa)[ z ];
			tpa->clear();
			delete tpa;
			break;
	}

	m_pData = NULL;
}




int CPKDatabaseValue::GetType() const {

	return m_iType;
}




PK_INT_TYPE CPKDatabaseValue::GetInteger() const {

	if (m_iType != PK_DATABASE_TYPE_INTEGER) {
		pkprintf_err( "\nCPKDatabaseValue::GetInteger(): Error: Entry is of type \"%s\" instead of Integer.\n\n",
			PKDatabaseTypeString( m_iType ) );
		PKABORT;
	}

	return m_iInteger;
}




double CPKDatabaseValue::GetReal() const {

	if (m_iType == PK_DATABASE_TYPE_REAL)
		return m_fReal;

	if (m_iType == PK_DATABASE_TYPE_INTEGER)
		return (double)m_iInteger;

	pkprintf_err( "\nCPKDatabaseValue::GetReal(): Error: Entry is of type \"%s\" instead of Real.\n\n",
		PKDatabaseTypeString( m_iType ) );
	PKABORT;
}




bool CPKDatabaseValue::GetBoolean() const {

	if (m_iType == PK_DATABASE_TYPE_VOID)
		return true; // Lone keyword behaves as a switch to "true"...

	if (m_iType != PK_DATABASE_TYPE_BOOLEAN) {
		pkprintf_err( "\nCPKDatabaseValue::GetBoolean(): Error: Entry is of type \"%s\" instead of Boolean.\n\n",
			PKDatabaseTypeString( m_iType ) );
		PKABORT;
	}

	return (m_iInteger != 0);
}




const char* CPKDatabaseValue::GetString() const {

	if (m_iType != PK_DATABASE_TYPE_STRING) {
		pkprintf_err( "\nCPKDatabaseValue::GetString(): Error: Entry is of type \"%s\" instead of String.\n\n",
			PKDatabaseTypeString( m_iType ) );
		PKABORT;
	}

	return ((std::string*)m_pData)->c_str();
}




const char* CPKDatabaseValue::GetFlag() const {

	if (m_iType != PK_DATABASE_TYPE_FLAG) {
		pkprintf_err( "\nCPKDatabaseValue::GetFlag(): Error: Entry is of type \"%s\" instead of Flag.\n\n",
			PKDatabaseTypeString( m_iType ) );
		PKABORT;
	}

	return ((std::string*)m_pData)->c_str();
}




PK_INT_TYPE CPKDatabaseValue::GetListSize() const {

	if (m_iType != PK_DATABASE_TYPE_LIST) {
		pkprintf_err( "\nCPKDatabaseValue::GetListSize(): Error: Entry is of type \"%s\" instead of List.\n\n",
			PKDatabaseTypeString( m_iType ) );
		PKABORT;
	}

	return (PK_INT_TYPE)((std::vector<CPKDatabaseValue*>*)m_pData)->size();
}




CPKDatabaseValue* CPKDatabaseValue::GetListEntry( int idx ) const {

	if (m_iType != PK_DATABASE_TYPE_LIST) {
		pkprintf_err( "\nCPKDatabaseValue::GetListEntry(): Error: Entry is of type \"%s\" instead of List.\n\n",
			PKDatabaseTypeString( m_iType ) );
		PKABORT;
	}

	std::vector<CPKDatabaseValue*> *tpa = (std::vector<CPKDatabaseValue*>*)m_pData;

	if ((idx < 0) || (idx >= (int)tpa->size())) {
		pkprintf_err( "\nCPKDatabaseValue::GetListEntry(): Error: List index %d out of range (0 .. " PK_PF_ST ").\n\n",
			idx, tpa->size()-1 );
		PKABORT;
	}

	return (*tpa)[ idx ];
}




const char* CPKDatabaseEntry::GetKey() const {

	return m_sKey.c_str();
}




bool CPKDatabaseEntry::KeyMatch( const char *s ) const {

	return (strcmp_nocase( m_sKey.c_str(), s ) == 0);
}




void CPKDatabaseEntry::Touch() {

	m_bTouched = true;
}




const CPKDatabaseValue* CPKDatabaseEntry::GetValue() const {

	return &m_oValue;
}




int CPKDatabaseEntry::GetLineNumber() const {

	if (m_iSource == PK_DATABASE_SOURCE_HOST)
		return PK_DATABASE_LINE_HOST;

	return m_iLine+1;
}




int CPKDatabaseEntry::GetSource() const {

	return m_iSource;
}




bool CPKDatabaseEntry::IsKeyUnique() const {

	return (m_pSection->GetEntryCountByKey( m_sKey.c_str() ) == 1);
}




int CPKDatabaseEntry::GetType() const {

	return m_oValue.GetType();
}




PK_INT_TYPE CPKDatabaseEntry::GetInteger() const {

	return m_oValue.GetInteger();
}




double CPKDatabaseEntry::GetReal() const {

	return m_oValue.GetReal();
}




bool CPKDatabaseEntry::GetBoolean() const {

	return m_oValue.GetBoolean();
}




const char* CPKDatabaseEntry::GetString() const {

	return m_oValue.GetString();
}




const char* CPKDatabaseEntry::GetFlag() const {

	return m_oValue.GetFlag();
}




PK_INT_TYPE CPKDatabaseEntry::GetListSize() const {

	return m_oValue.GetListSize();
}




CPKDatabaseValue* CPKDatabaseEntry::GetListEntry( int idx ) const {

	return m_oValue.GetListEntry( idx );
}














CPKDatabaseSection::~CPKDatabaseSection() {

	int z;

	for (z=0;z<(int)m_oaChildSections.size();z++)
		delete m_oaChildSections[ z ];

	m_oaChildSections.clear();

	for (z=0;z<(int)m_oaEntries.size();z++)
		delete m_oaEntries[ z ];

	m_oaEntries.clear();
}




const char* CPKDatabaseSection::GetName() const {

	return m_sName.c_str();
}




int CPKDatabaseSection::GetLineNumber() const {

	if (m_iSource == PK_DATABASE_SOURCE_HOST)
		return PK_DATABASE_LINE_HOST;

	return m_iLine+1;
}




bool CPKDatabaseSection::NameMatch( const char *s ) const {

	return (strcmp_nocase( m_sName.c_str(), s ) == 0);
}




bool CPKDatabaseSection::IsNameUnique() const {

	if (m_pParent == NULL)
		return true;

	return (m_pParent->GetSubsectionCountByName( m_sName.c_str() ) == 1);
}








void CPKDatabaseSection::AllowDuplicateSubsection( const char *s ) {

	int z;

	for (z=0;z<(int)m_oaChildSections.size();z++)
		if (m_oaChildSections[ z ]->NameMatch( s ))
			m_oaChildSections[ z ]->m_bDuplicateAllowed = true;
}




void CPKDatabaseSection::CheckDuplicates( std::vector<std::string> & sa ) const {

	const CPKDatabaseEntry *entry;
	int z;
	char buf[ 256 ];

	if (!m_bDuplicateAllowed && !IsNameUnique()) {
		sprintf( buf, "  (%s)", PKDatabaseLineString( GetLineNumber() ).c_str() );
		sa.push_back( m_sAbsPath + buf );
	}

	for (z=0;z<(int)m_oaEntries.size();z++) {
		entry = m_oaEntries[ z ];
		if (!entry->m_bDuplicateAllowed && !entry->IsKeyUnique()) {
			sprintf( buf, "  (%s)", PKDatabaseLineString( entry->GetLineNumber() ).c_str() );
			sa.push_back( m_sAbsPath + entry->m_sKey + buf );
		}
	}

	for (z=0;z<(int)m_oaChildSections.size();z++)
		m_oaChildSections[ z ]->CheckDuplicates( sa );
}




void CPKDatabaseSection::Touch() {

	m_bTouched = true;
}




void CPKDatabaseSection::ResetTouched() {

	int z;

	m_bTouched = false;

	for (z=0;z<(int)m_oaEntries.size();z++)
		m_oaEntries[ z ]->m_bTouched = false;

	for (z=0;z<(int)m_oaChildSections.size();z++)
		m_oaChildSections[ z ]->ResetTouched();
}




void CPKDatabaseSection::CheckUntouched( std::vector<std::string> & sa ) const {

	const CPKDatabaseEntry *entry;
	int z;
	char buf[ 256 ];

	if (!m_bTouched) {
		sprintf( buf, "  (%s)", PKDatabaseLineString( GetLineNumber() ).c_str() );
		sa.push_back( m_sAbsPath + buf );
	}

	for (z=0;z<(int)m_oaEntries.size();z++) {
		entry = m_oaEntries[ z ];
		if (!entry->m_bTouched) {
			sprintf( buf, "  (%s)", PKDatabaseLineString( entry->GetLineNumber() ).c_str() );
			sa.push_back( m_sAbsPath + entry->m_sKey + buf );
		}
	}

	for (z=0;z<(int)m_oaChildSections.size();z++)
		m_oaChildSections[ z ]->CheckUntouched( sa );
}




void CPKDatabaseSection::StableSort() {

	// Sort both entries and subsections alphabetically (case insensitive),
	// but make sure the order of equivalent entries / subsections is not changed.

	std::stable_sort( m_oaEntries.begin(), m_oaEntries.end(), []( CPKDatabaseEntry * const & a, CPKDatabaseEntry * const & b ) {
		return (strcmp_nocase( a->GetKey(), b->GetKey() ) < 0);
	});

	std::stable_sort( m_oaChildSections.begin(), m_oaChildSections.end(), []( CPKDatabaseSection * const & a, CPKDatabaseSection * const & b ) {
		return (strcmp_nocase( a->GetName(), b->GetName() ) < 0);
	});

	for (int z=0;z<(int)m_oaChildSections.size();z++)
		m_oaChildSections[ z ]->StableSort();
}



















int CPKDatabaseSection::GetSubsectionCount() const {

	return (int)m_oaChildSections.size();
}




int CPKDatabaseSection::GetSubsectionCountByName( const char *name ) const {

	int ti=0;

	for (int z=0;z<(int)m_oaChildSections.size();z++)
		if (strcmp_nocase( name, m_oaChildSections[ z ]->m_sName.c_str() ) == 0)
			ti++;

	return ti;
}




int CPKDatabaseSection::DeleteAllSubsectionsByName( const char *name ) {

	int ti=0;

	for (int z=0;z<(int)m_oaChildSections.size();z++) {
		if (strcmp_nocase( name, m_oaChildSections[ z ]->m_sName.c_str() ) == 0) {
			delete m_oaChildSections[ z ];
			m_oaChildSections.erase( m_oaChildSections.begin() + z );
			z--;
			ti++;
		}
	}

	return ti;
}




int CPKDatabaseSection::GetEntryCount() const {

	return (int)m_oaEntries.size();
}




int CPKDatabaseSection::GetEntryCountByKey( const char *key ) const {

	int ti=0;

	for (int z=0;z<(int)m_oaEntries.size();z++)
		if (strcmp_nocase( key, m_oaEntries[ z ]->m_sKey.c_str() ) == 0)
			ti++;

	return ti;
}




bool CPKDatabaseSection::KeyExists( const char *key ) const {

	for (int z=0;z<(int)m_oaEntries.size();z++)
		if (strcmp_nocase( key, m_oaEntries[ z ]->m_sKey.c_str() ) == 0)
			return true;

	return false;
}




bool CPKDatabaseSection::SubsectionExists( const char *name ) const {

	for (int z=0;z<(int)m_oaChildSections.size();z++)
		if (strcmp_nocase( name, m_oaChildSections[ z ]->m_sName.c_str() ) == 0)
			return true;

	return false;
}




const CPKDatabaseSection* CPKDatabaseSection::GetNextSubsection( const CPKDatabaseSection *previous ) const {

	if (m_oaChildSections.size() == 0)
		return NULL;

	if (previous == NULL)
		return m_oaChildSections[ 0 ];

	int idx;

	for (idx=0;idx<(int)m_oaChildSections.size();idx++)
		if (m_oaChildSections[ idx ] == previous)
			goto _found;

	pkprintf_err( "\nCPKDatabaseSection::GetNextSubsection(): Error: previous value %p not found.\n\n",
		(void*)previous );
	PKABORT;

_found:

	if (idx+1 < (int)m_oaChildSections.size())
		return m_oaChildSections[ idx+1 ];
	else
		return NULL;
}




const CPKDatabaseSection* CPKDatabaseSection::GetNextSubsectionByName( const char *name, const CPKDatabaseSection *previous ) const {

	if (m_oaChildSections.size() == 0)
		return NULL;

	if (previous == NULL) {
		for (int z=0;z<(int)m_oaChildSections.size();z++)
			if (strcmp_nocase( name, m_oaChildSections[ z ]->m_sName.c_str() ) == 0)
				return m_oaChildSections[ z ];
		return NULL;
	}

	int idx;

	for (idx=0;idx<(int)m_oaChildSections.size();idx++)
		if (m_oaChildSections[ idx ] == previous)
			goto _found;

	pkprintf_err( "\nCPKDatabaseSection::GetNextSubsectionByName(): Error: previous value %p not found.\n\n",
		(void*)previous );
	PKABORT;

_found:
	idx++;

	for (;idx<(int)m_oaChildSections.size();idx++)
		if (strcmp_nocase( name, m_oaChildSections[ idx ]->m_sName.c_str() ) == 0)
			return m_oaChildSections[ idx ];

	return NULL;
}




CPKDatabaseSection* CPKDatabaseSection::GetLastSubsectionByName( const char *name ) {

	if (m_oaChildSections.size() == 0)
		return NULL;

	for (int z=(int)m_oaChildSections.size()-1;z>=0;z--)
		if (strcmp_nocase( name, m_oaChildSections[ z ]->m_sName.c_str() ) == 0)
			return m_oaChildSections[ z ];

	return NULL;
}




const CPKDatabaseEntry* CPKDatabaseSection::GetNextEntry( const CPKDatabaseEntry *previous ) const {

	if (m_oaEntries.size() == 0)
		return NULL;

	if (previous == NULL)
		return m_oaEntries[ 0 ];

	int idx;

	for (idx=0;idx<(int)m_oaEntries.size();idx++)
		if (m_oaEntries[ idx ] == previous)
			goto _found;

	pkprintf_err( "\nCPKDatabaseSection::GetNextEntry(): Error: previous value %p not found.\n\n",
		(void*)previous );
	PKABORT;

_found:

	if (idx+1 < (int)m_oaEntries.size())
		return m_oaEntries[ idx+1 ];
	else
		return NULL;
}




const CPKDatabaseEntry* CPKDatabaseSection::GetNextEntryByKey( const char *key, const CPKDatabaseEntry *previous ) const {

	if (m_oaEntries.size() == 0)
		return NULL;

	if (previous == NULL) {
		for (int z=0;z<(int)m_oaEntries.size();z++)
			if (strcmp_nocase( key, m_oaEntries[ z ]->m_sKey.c_str() ) == 0)
				return m_oaEntries[ z ];
		return NULL;
	}

	int idx;

	for (idx=0;idx<(int)m_oaEntries.size();idx++)
		if (m_oaEntries[ idx ] == previous)
			goto _found;

	pkprintf_err( "\nCPKDatabaseSection::GetNextEntryByKey(): Error: previous value %p not found.\n\n",
		(void*)previous );
	PKABORT;

_found:
	idx++;

	for (;idx<(int)m_oaEntries.size();idx++)
		if (strcmp_nocase( key, m_oaEntries[ idx ]->m_sKey.c_str() ) == 0)
			return m_oaEntries[ idx ];

	return NULL;
}




std::vector<CPKDatabaseEntry*> CPKDatabaseSection::GetEntriesStartingWith( const char *key_start ) const {

	std::vector<CPKDatabaseEntry*> ta;

	for (int z=0;z<(int)m_oaEntries.size();z++) {

		if (m_oaEntries[ z ]->m_sKey.length() < strlen( key_start ))
			continue;

		if (strcmp_nocase( key_start, m_oaEntries[ z ]->m_sKey.c_str(), (int)strlen( key_start ) ) == 0)
			ta.push_back( m_oaEntries[ z ] );
	}

	return ta;
}




CPKDatabaseSection* CPKDatabaseSection::GetNextSubsection( const CPKDatabaseSection *previous ) {

	if (m_oaChildSections.size() == 0)
		return NULL;

	if (previous == NULL)
		return m_oaChildSections[ 0 ];

	int idx;

	for (idx=0;idx<(int)m_oaChildSections.size();idx++)
		if (m_oaChildSections[ idx ] == previous)
			goto _found;

	pkprintf_err( "\nCPKDatabaseSection::GetNextSubsection(): Error: previous value %p not found.\n\n",
		(void*)previous );
	PKABORT;

_found:

	if (idx+1 < (int)m_oaChildSections.size())
		return m_oaChildSections[ idx+1 ];
	else
		return NULL;
}




CPKDatabaseSection* CPKDatabaseSection::GetNextSubsectionByName( const char *name, const CPKDatabaseSection *previous ) {

	if (m_oaChildSections.size() == 0)
		return NULL;

	if (previous == NULL) {
		for (int z=0;z<(int)m_oaChildSections.size();z++)
			if (strcmp_nocase( name, m_oaChildSections[ z ]->m_sName.c_str() ) == 0)
				return m_oaChildSections[ z ];
		return NULL;
	}

	int idx;

	for (idx=0;idx<(int)m_oaChildSections.size();idx++)
		if (m_oaChildSections[ idx ] == previous)
			goto _found;

	pkprintf_err( "\nCPKDatabaseSection::GetNextSubsectionByName(): Error: previous value %p not found.\n\n",
		(void*)previous );
	PKABORT;

_found:
	idx++;

	for (;idx<(int)m_oaChildSections.size();idx++)
		if (strcmp_nocase( name, m_oaChildSections[ idx ]->m_sName.c_str() ) == 0)
			return m_oaChildSections[ idx ];

	return NULL;
}




CPKDatabaseEntry* CPKDatabaseSection::GetNextEntry( const CPKDatabaseEntry *previous ) {

	if (m_oaEntries.size() == 0)
		return NULL;

	if (previous == NULL)
		return m_oaEntries[ 0 ];

	int idx;

	for (idx=0;idx<(int)m_oaEntries.size();idx++)
		if (m_oaEntries[ idx ] == previous)
			goto _found;

	pkprintf_err( "\nCPKDatabaseSection::GetNextEntry(): Error: previous value %p not found.\n\n",
		(void*)previous );
	PKABORT;

_found:

	if (idx+1 < (int)m_oaEntries.size())
		return m_oaEntries[ idx+1 ];
	else
		return NULL;
}




CPKDatabaseEntry* CPKDatabaseSection::GetNextEntryByKey( const char *key, const CPKDatabaseEntry *previous ) {

	if (m_oaEntries.size() == 0)
		return NULL;

	if (previous == NULL) {
		for (int z=0;z<(int)m_oaEntries.size();z++)
			if (strcmp_nocase( key, m_oaEntries[ z ]->m_sKey.c_str() ) == 0)
				return m_oaEntries[ z ];
		return NULL;
	}

	int idx;

	for (idx=0;idx<(int)m_oaEntries.size();idx++)
		if (m_oaEntries[ idx ] == previous)
			goto _found;

	pkprintf_err( "\nCPKDatabaseSection::GetNextEntryByKey(): Error: previous value %p not found.\n\n",
		(void*)previous );
	PKABORT;

_found:
	idx++;

	for (;idx<(int)m_oaEntries.size();idx++)
		if (strcmp_nocase( key, m_oaEntries[ idx ]->m_sKey.c_str() ) == 0)
			return m_oaEntries[ idx ];

	return NULL;
}







bool CPKDatabaseSection::GetString( std::string & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if (temp_entry->GetType() != PK_DATABASE_TYPE_STRING) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a String, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetString();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetFlag( std::string & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if (temp_entry->GetType() != PK_DATABASE_TYPE_FLAG) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a Flag, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetFlag();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetInteger( PK_INT_TYPE & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if (temp_entry->GetType() != PK_DATABASE_TYPE_INTEGER) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be an Integer, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetInteger();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetInteger( int & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if (temp_entry->GetType() != PK_DATABASE_TYPE_INTEGER) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be an Integer, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = (int)temp_entry->GetInteger();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetBoolean( bool & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if ((temp_entry->GetType() != PK_DATABASE_TYPE_BOOLEAN) && (temp_entry->GetType() != PK_DATABASE_TYPE_VOID)) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a Boolean, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetBoolean();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetReal( double & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if ((temp_entry->GetType() != PK_DATABASE_TYPE_REAL) && (temp_entry->GetType() != PK_DATABASE_TYPE_INTEGER)) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a Real, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetReal();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetRealList( std::vector<double> & dest, const char *key, const char *fname, int *pline ) {

	int z;

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	dest.clear();
	// A single value is accepted as a list with one entry
	if ((temp_entry->GetType() == PK_DATABASE_TYPE_REAL) || (temp_entry->GetType() == PK_DATABASE_TYPE_INTEGER)) {
		dest.push_back( temp_entry->GetReal() );
	} else if (temp_entry->GetType() == PK_DATABASE_TYPE_LIST) {
		if (temp_entry->GetListSize() == 0) {
			pkprintf_err( "\n" );
			if (fname != NULL)
				pkprintf_err( "%s: ", fname );
			pkprintf_err( "Error: List \"%s\" in input file section \"%s\" is empty.\n\n",
				key, GetName() );
			return false;
		}
		for (z=0;z<(int)temp_entry->GetListSize();z++) {
			const CPKDatabaseValue *val = temp_entry->GetListEntry( z );
			if ((val->GetType() != PK_DATABASE_TYPE_REAL) && (val->GetType() != PK_DATABASE_TYPE_INTEGER)) {
				pkprintf_err( "\n" );
				if (fname != NULL)
					pkprintf_err( "%s: ", fname );
				pkprintf_err( "Error: Entry %d of list \"%s\" in input file section \"%s\" is \"%s\", expected a Real.\n\n",
					z+1, key, GetName(), PKDatabaseTypeString( val->GetType() ) );
				return false;
			}
			dest.push_back( val->GetReal() );
		}
	} else {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a Real or a list of Reals, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetRealMatrix( std::vector<std::vector<double>> & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}

	CPKDatabaseEntry *temp_mat = GetNextEntryByKey( key );

	if (temp_mat->GetType() != PK_DATABASE_TYPE_LIST) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a List, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_mat->GetType() ) );
		return false;
	}

	const int rows = (int)temp_mat->GetListSize();

	if (rows == 0) {
		// Empty matrix might be allowed - caller decides
		dest = std::vector<std::vector<double>>();
		return true;
	}

	CPKDatabaseValue *temp_row = temp_mat->GetListEntry( 0 );

	if (temp_row->GetType() != PK_DATABASE_TYPE_LIST) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a List of Lists, but found List of \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_row->GetType() ) );
		return false;
	}

	const int cols = (int)temp_row->GetListSize();

	std::vector<std::vector<double>> temp_faa( rows );

	for (int zr=0;zr<rows;zr++) {

		temp_row = temp_mat->GetListEntry( zr );

		if (temp_row->GetType() != PK_DATABASE_TYPE_LIST) {
			pkprintf_err( "\n" );
			if (fname != NULL)
				pkprintf_err( "%s: ", fname );
			pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a List of Lists, but row %d is a \"%s\".\n\n",
				key, GetName(), zr+1, PKDatabaseTypeString( temp_row->GetType() ) );
			return false;
		}

		if ((int)temp_row->GetListSize() != cols) {
			pkprintf_err( "\n" );
			if (fname != NULL)
				pkprintf_err( "%s: ", fname );
			pkprintf_err( "Error: Entry \"%s\" in input file section \"%s\" has non-uniform row lengths (%d vs. %d).\n\n",
				key, GetName(), (int)temp_row->GetListSize(), cols );
			return false;
		}

		temp_faa[ zr ].resize( cols );

		for (int zc=0;zc<cols;zc++) {

			CPKDatabaseValue *temp_col = temp_row->GetListEntry( zc );

			if ((temp_col->GetType() != PK_DATABASE_TYPE_REAL) && (temp_col->GetType() != PK_DATABASE_TYPE_INTEGER)) {
				pkprintf_err( "\n" );
				if (fname != NULL)
					pkprintf_err( "%s: ", fname );
				pkprintf_err( "Error: Entry \"%s\" in input file section \"%s\" should have Real matrix elements, but found \"%s\".\n\n",
					key, GetName(), PKDatabaseTypeString( temp_col->GetType() ) );
				return false;
			}

			temp_faa[ zr ][ zc ] = temp_col->GetReal();
		}
	}

	dest = std::move( temp_faa );

	temp_mat->Touch();

	if (pline != NULL)
		*pline = temp_mat->GetLineNumber();

	return true;
}




bool CPKDatabaseSection::GetIntegerList( std::vector<int> & dest, const char *key, const char *fname, int *pline ) {

	int z;

	if (!KeyExists( key )) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Missing entry \"%s\" in input file section \"%s\".\n\n",
			key, GetName() );
		return false;
	}
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	dest.clear();
	// A single value is accepted as a list with one entry
	if (temp_entry->GetType() == PK_DATABASE_TYPE_INTEGER) {
		dest.push_back( (int)temp_entry->GetInteger() );
	} else if (temp_entry->GetType() == PK_DATABASE_TYPE_LIST) {
		if (temp_entry->GetListSize() == 0) {
			pkprintf_err( "\n" );
			if (fname != NULL)
				pkprintf_err( "%s: ", fname );
			pkprintf_err( "Error: List \"%s\" in input file section \"%s\" is empty.\n\n",
				key, GetName() );
			return false;
		}
		for (z=0;z<(int)temp_entry->GetListSize();z++) {
			const CPKDatabaseValue *val = temp_entry->GetListEntry( z );
			if (val->GetType() != PK_DATABASE_TYPE_INTEGER) {
				pkprintf_err( "\n" );
				if (fname != NULL)
					pkprintf_err( "%s: ", fname );
				pkprintf_err( "Error: Entry %d of list \"%s\" in input file section \"%s\" is \"%s\", expected an Integer.\n\n",
					z+1, key, GetName(), PKDatabaseTypeString( val->GetType() ) );
				return false;
			}
			dest.push_back( (int)val->GetInteger() );
		}
	} else {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be an Integer or a list of Integers, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}







bool CPKDatabaseSection::GetString_Silent( std::string & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key ))
		return false;
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if (temp_entry->GetType() != PK_DATABASE_TYPE_STRING) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a String, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetString();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetFlag_Silent( std::string & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key ))
		return false;
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if (temp_entry->GetType() != PK_DATABASE_TYPE_FLAG) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a Flag, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetFlag();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetInteger_Silent( PK_INT_TYPE & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key ))
		return false;
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if (temp_entry->GetType() != PK_DATABASE_TYPE_INTEGER) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be an Integer, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetInteger();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetInteger_Silent( int & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key ))
		return false;
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if (temp_entry->GetType() != PK_DATABASE_TYPE_INTEGER) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be an Integer, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = (int)temp_entry->GetInteger();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetBoolean_Silent( bool & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key ))
		return false;
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if ((temp_entry->GetType() != PK_DATABASE_TYPE_BOOLEAN) && (temp_entry->GetType() != PK_DATABASE_TYPE_VOID)) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a Boolean, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetBoolean();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetReal_Silent( double & dest, const char *key, const char *fname, int *pline ) {

	if (!KeyExists( key ))
		return false;
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	if ((temp_entry->GetType() != PK_DATABASE_TYPE_REAL) && (temp_entry->GetType() != PK_DATABASE_TYPE_INTEGER)) {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a Real, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	dest = temp_entry->GetReal();
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetRealList_Silent( std::vector<double> & dest, const char *key, const char *fname, int *pline ) {

	int z;

	if (!KeyExists( key ))
		return false;
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	dest.clear();
	// A single value is accepted as a list with one entry
	if ((temp_entry->GetType() == PK_DATABASE_TYPE_REAL) || (temp_entry->GetType() == PK_DATABASE_TYPE_INTEGER)) {
		dest.push_back( temp_entry->GetReal() );
	} else if (temp_entry->GetType() == PK_DATABASE_TYPE_LIST) {
		if (temp_entry->GetListSize() == 0) {
			pkprintf_err( "\n" );
			if (fname != NULL)
				pkprintf_err( "%s: ", fname );
			pkprintf_err( "Error: List \"%s\" in input file section \"%s\" is empty.\n\n",
				key, GetName() );
			return false;
		}
		for (z=0;z<(int)temp_entry->GetListSize();z++) {
			const CPKDatabaseValue *val = temp_entry->GetListEntry( z );
			if ((val->GetType() != PK_DATABASE_TYPE_REAL) && (val->GetType() != PK_DATABASE_TYPE_INTEGER)) {
				pkprintf_err( "\n" );
				if (fname != NULL)
					pkprintf_err( "%s: ", fname );
				pkprintf_err( "Error: Entry %d of list \"%s\" in input file section \"%s\" is \"%s\", expected a Real.\n\n",
					z+1, key, GetName(), PKDatabaseTypeString( val->GetType() ) );
				return false;
			}
			dest.push_back( val->GetReal() );
		}
	} else {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be a Real or a list of Reals, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




bool CPKDatabaseSection::GetIntegerList_Silent( std::vector<int> & dest, const char *key, const char *fname, int *pline ) {

	int z;

	if (!KeyExists( key ))
		return false;
	CPKDatabaseEntry *temp_entry = GetNextEntryByKey( key );
	dest.clear();
	// A single value is accepted as a list with one entry
	if (temp_entry->GetType() == PK_DATABASE_TYPE_INTEGER) {
		dest.push_back( (int)temp_entry->GetInteger() );
	} else if (temp_entry->GetType() == PK_DATABASE_TYPE_LIST) {
		if (temp_entry->GetListSize() == 0) {
			pkprintf_err( "\n" );
			if (fname != NULL)
				pkprintf_err( "%s: ", fname );
			pkprintf_err( "Error: List \"%s\" in input file section \"%s\" is empty.\n\n",
				key, GetName() );
			return false;
		}
		for (z=0;z<(int)temp_entry->GetListSize();z++) {
			const CPKDatabaseValue *val = temp_entry->GetListEntry( z );
			if (val->GetType() != PK_DATABASE_TYPE_INTEGER) {
				pkprintf_err( "\n" );
				if (fname != NULL)
					pkprintf_err( "%s: ", fname );
				pkprintf_err( "Error: Entry %d of list \"%s\" in input file section \"%s\" is \"%s\", expected an Integer.\n\n",
					z+1, key, GetName(), PKDatabaseTypeString( val->GetType() ) );
				return false;
			}
			dest.push_back( (int)val->GetInteger() );
		}
	} else {
		pkprintf_err( "\n" );
		if (fname != NULL)
			pkprintf_err( "%s: ", fname );
		pkprintf_err( "Error: Expected entry \"%s\" in input file section \"%s\" to be an Integer or a list of Integers, but found \"%s\".\n\n",
			key, GetName(), PKDatabaseTypeString( temp_entry->GetType() ) );
		return false;
	}
	temp_entry->Touch();
	if (pline != NULL)
		*pline = temp_entry->GetLineNumber();
	return true;
}




CPKDatabaseSection* CPKDatabaseSection::CreateSubsection( const char *name, int source ) {

	CPKDatabaseSection *psec = new CPKDatabaseSection();

	psec->m_sName = name;
	psec->m_sAbsPath = m_sAbsPath + psec->m_sName + "/";
	psec->m_iSource = source;
	psec->m_iLine = -1;
	psec->m_bDuplicateAllowed = false;
	psec->m_bTouched = false;
	psec->m_pParent = this;

	m_oaChildSections.push_back( psec );

	return psec;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateEntry_String( const char *key, const char *value, int source ) {

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_STRING;

	std::string *ts = new std::string();
	(*ts) = value;
	pent->m_oValue.m_pData = (void*)ts;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateEntry_Flag( const char *key, const char *value, int source ) {

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_FLAG;

	std::string *ts = new std::string();
	(*ts) = value;
	pent->m_oValue.m_pData = (void*)ts;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateEntry_Integer( const char *key, PK_INT_TYPE value, int source ) {

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_INTEGER;
	pent->m_oValue.m_iInteger = value;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateEntry_Boolean( const char *key, bool value, int source ) {

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_BOOLEAN;
	pent->m_oValue.m_iInteger = value ? 1 : 0;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateEntry_Real( const char *key, double value, int source ) {

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_REAL;
	pent->m_oValue.m_fReal = value;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateMissingEntry_String( const char *key, const char *value, int source ) {

	if (KeyExists( key ))
		return NULL;

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_STRING;

	std::string *ts = new std::string();
	(*ts) = value;
	pent->m_oValue.m_pData = (void*)ts;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateMissingEntry_Flag( const char *key, const char *value, int source ) {

	if (KeyExists( key ))
		return NULL;

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_FLAG;

	std::string *ts = new std::string();
	(*ts) = value;
	pent->m_oValue.m_pData = (void*)ts;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateMissingEntry_Integer( const char *key, PK_INT_TYPE value, int source ) {

	if (KeyExists( key ))
		return NULL;

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_INTEGER;
	pent->m_oValue.m_iInteger = value;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateMissingEntry_Boolean( const char *key, bool value, int source ) {

	if (KeyExists( key ))
		return NULL;

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_BOOLEAN;
	pent->m_oValue.m_iInteger = value ? 1 : 0;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateMissingEntry_Real( const char *key, double value, int source ) {

	if (KeyExists( key ))
		return NULL;

	CPKDatabaseEntry *pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_REAL;
	pent->m_oValue.m_fReal = value;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateMissingEntry_Real_Unit( const char *key, double value, const char *unit, int source ) {

	CPKDatabaseEntry *pent = NULL;
	bool found = false;

	// If some entries with this key already exist, still assign the unit...
	while ((pent = GetNextEntryByKey( key, pent )) != NULL) {
		pent->m_sUnit = unit;
		found = true;
	}

	if (found)
		return NULL;

	pent = new CPKDatabaseEntry( this );

	pent->m_sKey = key;
	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_bDuplicateAllowed = false;
	pent->m_bTouched = false;
	pent->m_oValue.m_iType = PK_DATABASE_TYPE_REAL;
	pent->m_oValue.m_fReal = value;
	pent->m_sUnit = unit;

	m_oaEntries.push_back( pent );

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateOrReplaceEntry_Integer( const char *key, PK_INT_TYPE value, int source ) {

	CPKDatabaseEntry *pent;

	pent = GetNextEntryByKey( key );

	if (pent == NULL) {

		pent = new CPKDatabaseEntry( this );
		pent->m_sKey = key;
		pent->m_bDuplicateAllowed = false;
		pent->m_bTouched = false;
		pent->m_oValue.m_iType = PK_DATABASE_TYPE_INTEGER;

		m_oaEntries.push_back( pent );

	} else {

		if (pent->m_oValue.m_iType != PK_DATABASE_TYPE_INTEGER) {
			pkprintf_err( "\nCPKDatabaseSection::CreateOrReplaceEntry_Integer(): Error: Expected entry \"%s\" of section \"%s\" to be an Integer, but found %s.\n\n",
				key, m_sName.c_str(), PKDatabaseTypeString( pent->m_oValue.m_iType ) );
			return NULL;
		}
	}

	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_oValue.m_iInteger = value;

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateOrReplaceEntry_Real( const char *key, double value, int source ) {

	CPKDatabaseEntry *pent;

	pent = GetNextEntryByKey( key );

	if (pent == NULL) {

		pent = new CPKDatabaseEntry( this );
		pent->m_sKey = key;
		pent->m_bDuplicateAllowed = false;
		pent->m_bTouched = false;
		pent->m_oValue.m_iType = PK_DATABASE_TYPE_REAL;

		m_oaEntries.push_back( pent );

	} else {

		if (pent->m_oValue.m_iType == PK_DATABASE_TYPE_INTEGER) {

			// The input file had an integer (e.g. "cutoff = 4"), which GetReal() accepts as well
			pent->m_oValue.m_iType = PK_DATABASE_TYPE_REAL;

		} else if (pent->m_oValue.m_iType != PK_DATABASE_TYPE_REAL) {
			pkprintf_err( "\nCPKDatabaseSection::CreateOrReplaceEntry_Real(): Error: Expected entry \"%s\" of section \"%s\" to be a Real, but found %s.\n\n",
				key, m_sName.c_str(), PKDatabaseTypeString( pent->m_oValue.m_iType ) );
			return NULL;
		}
	}

	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_oValue.m_fReal = value;

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateOrReplaceEntry_Boolean( const char *key, bool value, int source ) {

	CPKDatabaseEntry *pent;

	pent = GetNextEntryByKey( key );

	if (pent == NULL) {

		pent = new CPKDatabaseEntry( this );
		pent->m_sKey = key;
		pent->m_bDuplicateAllowed = false;
		pent->m_bTouched = false;
		pent->m_oValue.m_iType = PK_DATABASE_TYPE_BOOLEAN;

		m_oaEntries.push_back( pent );

	} else {

		if (pent->m_oValue.m_iType != PK_DATABASE_TYPE_BOOLEAN) {
			pkprintf_err( "\nCPKDatabaseSection::CreateOrReplaceEntry_Boolean(): Error: Expected entry \"%s\" of section \"%s\" to be a Boolean, but found %s.\n\n",
				key, m_sName.c_str(), PKDatabaseTypeString( pent->m_oValue.m_iType ) );
			return NULL;
		}
	}

	pent->m_iSource = source;
	pent->m_iLine = -1;
	pent->m_oValue.m_iInteger = value ? 1 : 0;

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateOrReplaceEntry_Flag( const char *key, const char *value, int source ) {

	CPKDatabaseEntry *pent;

	pent = GetNextEntryByKey( key );

	if (pent == NULL) {

		pent = new CPKDatabaseEntry( this );
		pent->m_sKey = key;
		pent->m_bDuplicateAllowed = false;
		pent->m_bTouched = false;
		pent->m_oValue.m_iType = PK_DATABASE_TYPE_FLAG;
		pent->m_oValue.m_pData = (void*)new std::string();

		m_oaEntries.push_back( pent );

	} else {

		if (pent->m_oValue.m_iType != PK_DATABASE_TYPE_FLAG) {
			pkprintf_err( "\nCPKDatabaseSection::CreateOrReplaceEntry_Flag(): Error: Expected entry \"%s\" of section \"%s\" to be a Flag, but found %s.\n\n",
				key, m_sName.c_str(), PKDatabaseTypeString( pent->m_oValue.m_iType ) );
			return NULL;
		}
	}

	pent->m_iSource = source;
	pent->m_iLine = -1;
	*((std::string*)pent->m_oValue.m_pData) = value;

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateOrReplaceEntry_IntList( const char *key, const std::vector<int> & value, int source ) {

	CPKDatabaseEntry *pent;

	pent = GetNextEntryByKey( key );

	if (pent == NULL) {

		pent = new CPKDatabaseEntry( this );
		pent->m_sKey = key;
		pent->m_bDuplicateAllowed = false;
		pent->m_bTouched = false;
		pent->m_oValue.m_iType = PK_DATABASE_TYPE_LIST;
		pent->m_oValue.m_pData = (void*)new std::vector<CPKDatabaseValue*>();

		m_oaEntries.push_back( pent );

	} else {

		// GetIntegerList() reads a single Integer as a list with one entry
		if (pent->m_oValue.m_iType == PK_DATABASE_TYPE_INTEGER) {
			pent->m_oValue.m_iType = PK_DATABASE_TYPE_LIST;
			pent->m_oValue.m_pData = (void*)new std::vector<CPKDatabaseValue*>();
		} else if (pent->m_oValue.m_iType != PK_DATABASE_TYPE_LIST) {
			pkprintf_err( "\nCPKDatabaseSection::CreateOrReplaceEntry_IntList(): Error: Expected entry \"%s\" of section \"%s\" to be an Integer or a list, but found %s.\n\n",
				key, m_sName.c_str(), PKDatabaseTypeString( pent->m_oValue.m_iType ) );
			return NULL;
		}
	}

	pent->m_iSource = source;
	pent->m_iLine = -1;

	std::vector<CPKDatabaseValue*> & tmparray = * (std::vector<CPKDatabaseValue*>*)pent->m_oValue.m_pData;

	for (int z=0;z<(int)tmparray.size();z++)
		delete tmparray[ z ];

	tmparray.clear();

	for (int z=0;z<(int)value.size();z++) {
		tmparray.push_back( new CPKDatabaseValue() );
		tmparray.back()->m_iType = PK_DATABASE_TYPE_INTEGER;
		tmparray.back()->m_iInteger = value[ z ];
	}

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateOrReplaceEntry_RealList( const char *key, const std::vector<double> & value, int source ) {

	CPKDatabaseEntry *pent;

	pent = GetNextEntryByKey( key );

	if (pent == NULL) {

		pent = new CPKDatabaseEntry( this );
		pent->m_sKey = key;
		pent->m_bDuplicateAllowed = false;
		pent->m_bTouched = false;
		pent->m_oValue.m_iType = PK_DATABASE_TYPE_LIST;
		pent->m_oValue.m_pData = (void*)new std::vector<CPKDatabaseValue*>();

		m_oaEntries.push_back( pent );

	} else {

		// GetRealList() reads a single Real or Integer as a list with one entry
		if ((pent->m_oValue.m_iType == PK_DATABASE_TYPE_REAL) || (pent->m_oValue.m_iType == PK_DATABASE_TYPE_INTEGER)) {
			pent->m_oValue.m_iType = PK_DATABASE_TYPE_LIST;
			pent->m_oValue.m_pData = (void*)new std::vector<CPKDatabaseValue*>();
		} else if (pent->m_oValue.m_iType != PK_DATABASE_TYPE_LIST) {
			pkprintf_err( "\nCPKDatabaseSection::CreateOrReplaceEntry_RealList(): Error: Expected entry \"%s\" of section \"%s\" to be a Real or a list, but found %s.\n\n",
				key, m_sName.c_str(), PKDatabaseTypeString( pent->m_oValue.m_iType ) );
			return NULL;
		}
	}

	pent->m_iSource = source;
	pent->m_iLine = -1;

	std::vector<CPKDatabaseValue*> & tmparray = * (std::vector<CPKDatabaseValue*>*)pent->m_oValue.m_pData;

	for (int z=0;z<(int)tmparray.size();z++)
		delete tmparray[ z ];

	tmparray.clear();

	for (int z=0;z<(int)value.size();z++) {
		tmparray.push_back( new CPKDatabaseValue() );
		tmparray.back()->m_iType = PK_DATABASE_TYPE_REAL;
		tmparray.back()->m_fReal = value[ z ];
	}

	return pent;
}




CPKDatabaseEntry* CPKDatabaseSection::CreateOrReplaceEntry_RealMatrix( const char *key, const std::vector<std::vector<double>> & value, int source ) {

	CPKDatabaseEntry *pent;

	pent = GetNextEntryByKey( key );

	if (pent == NULL) {

		pent = new CPKDatabaseEntry( this );
		pent->m_sKey = key;
		pent->m_bDuplicateAllowed = false;
		pent->m_bTouched = false;
		pent->m_oValue.m_iType = PK_DATABASE_TYPE_LIST;
		pent->m_oValue.m_pData = (void*)new std::vector<CPKDatabaseValue*>();

		m_oaEntries.push_back( pent );

	} else if (pent->m_oValue.m_iType != PK_DATABASE_TYPE_LIST) {
		pkprintf_err( "\nCPKDatabaseSection::CreateOrReplaceEntry_RealMatrix(): Error: Expected entry \"%s\" of section \"%s\" to be a list, but found %s.\n\n",
			key, m_sName.c_str(), PKDatabaseTypeString( pent->m_oValue.m_iType ) );
		return NULL;
	}

	pent->m_iSource = source;
	pent->m_iLine = -1;

	std::vector<CPKDatabaseValue*> & rows = * (std::vector<CPKDatabaseValue*>*)pent->m_oValue.m_pData;

	for (int z=0;z<(int)rows.size();z++)
		delete rows[ z ];

	rows.clear();

	for (int zr=0;zr<(int)value.size();zr++) {
		CPKDatabaseValue *row = new CPKDatabaseValue();
		std::vector<CPKDatabaseValue*> *cols = new std::vector<CPKDatabaseValue*>();
		row->m_iType = PK_DATABASE_TYPE_LIST;
		row->m_pData = (void*)cols;
		for (int zc=0;zc<(int)value[ zr ].size();zc++) {
			cols->push_back( new CPKDatabaseValue() );
			cols->back()->m_iType = PK_DATABASE_TYPE_REAL;
			cols->back()->m_fReal = value[ zr ][ zc ];
		}
		rows.push_back( row );
	}

	return pent;
}





CPKDatabase::~CPKDatabase() {

	if (m_pRootNode != NULL) {
		delete m_pRootNode;
		m_pRootNode = NULL;
	}
}




CPKDatabaseSection* CPKDatabase::GetRootSection() {

	return m_pRootNode;
}




const CPKDatabaseSection* CPKDatabase::GetRootSection() const {

	return m_pRootNode;
}




bool CPKDatabase::IsFileLoaded() const {

	return m_bInputFileLoaded;
}




