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


#ifndef INC__PK_DATABASE_H
#define INC__PK_DATABASE_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_file.h"


#include <string>
#include <vector>




#define PK_DATABASE_IDENTIFIER_CHARSET         "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-1234567890"
#define PK_DATABASE_IDENTIFIER_START_CHARSET   "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_"



#define PK_DATABASE_TYPE_UNKNOWN    0
#define PK_DATABASE_TYPE_VOID       1
#define PK_DATABASE_TYPE_STRING     2
#define PK_DATABASE_TYPE_FLAG       3
#define PK_DATABASE_TYPE_INTEGER    4
#define PK_DATABASE_TYPE_REAL       5
#define PK_DATABASE_TYPE_BOOLEAN    6
#define PK_DATABASE_TYPE_LIST       7




static inline const char* PKDatabaseTypeString( int id ) {
	switch( id ) {
		case PK_DATABASE_TYPE_VOID:    return "Void";
		case PK_DATABASE_TYPE_STRING:  return "String";
		case PK_DATABASE_TYPE_FLAG:    return "Flag";
		case PK_DATABASE_TYPE_INTEGER: return "Integer";
		case PK_DATABASE_TYPE_REAL:    return "Real";
		case PK_DATABASE_TYPE_BOOLEAN: return "Boolean";
		case PK_DATABASE_TYPE_LIST:    return "List";
	}
	return "Unknown";
}




class CPKDatabase;
class CPKDatabaseSection;




class CPKDatabaseValue {
public:

	friend class CPKDatabaseSection;


	CPKDatabaseValue() : m_pData( NULL ), m_iType( 0 ) {
	}


	~CPKDatabaseValue();

	int GetType() const;

	PK_INT_TYPE GetInteger() const;

	double GetReal() const ;

	bool GetBoolean() const;

	std::string GetString() const;

	std::string GetFlag() const;

	PK_INT_TYPE GetListSize() const;

	CPKDatabaseValue* GetListEntry( int idx ) const;


private:

	bool ReadFile_internal( CPKDatabase *pdb, CPKMemFile & mf, bool force );

	union {
		void *m_pData;
		double m_fReal;
		PK_INT_TYPE m_iInteger;
	};

	unsigned short m_iType;
};





class CPKDatabaseEntry {
public:

	friend class CPKDatabaseSection;


	CPKDatabaseEntry( CPKDatabaseSection *parent ) : m_pSection( parent ), m_iSource( 0 ), m_iLine( -1 ) {
	}


	~CPKDatabaseEntry() {
	}


	std::string GetKey() const;

	bool KeyMatch( const char *s ) const;

	const CPKDatabaseValue* GetValue() const;

	int GetLineNumber() const;

	bool IsKeyUnique() const;


private:

	CPKDatabaseSection *m_pSection;
	std::string m_sKey;
	CPKDatabaseValue m_oValue;
	int m_iSource;
	int m_iLine;
};





class CPKDatabaseSection {
public:

	friend class CPKDatabase;


	CPKDatabaseSection() : m_pParent( NULL ), m_iSource( 0 ), m_iLine( -1 ) {
	}


	~CPKDatabaseSection();

	std::string GetName() const;

	int GetLineNumber() const;

	bool NameMatch( const char *s ) const;

	int GetSubsectionCount() const;

	const CPKDatabaseSection* GetNextSubsection( const CPKDatabaseSection *previous=NULL ) const;

	int GetSubsectionCountByName( const char *name ) const;

	const CPKDatabaseSection* GetNextSubsectionByName( const char *name, const CPKDatabaseSection *previous=NULL ) const;

	int GetEntryCount() const;

	const CPKDatabaseEntry* GetNextEntry( const CPKDatabaseEntry *previous ) const;

	int GetEntryCountByKey( const char *key ) const;

	const CPKDatabaseEntry* GetNextEntryByKey( const char *key, const CPKDatabaseEntry *previous ) const;


private:

	bool ReadFile_internal( CPKDatabase *pdb, CPKMemFile & mf, int source );

	bool ReadFile_internal_inner( CPKDatabase *pdb, CPKMemFile & mf, int source );


	std::string m_sName;

	std::vector<CPKDatabaseSection*> m_oaChildSections;
	std::vector<CPKDatabaseEntry*> m_oaEntries;
	CPKDatabaseSection *m_pParent;
	int m_iSource;
	int m_iLine;
};





class CPKDatabase {
public:

	friend class CPKDatabaseSection;
	friend class CPKDatabaseValue;


	CPKDatabase() : m_pRootNode( NULL ), m_bInputFileLoaded( false ), m_iCurrentLine( 0 ) {
	}


	~CPKDatabase();

	bool ReadFile( const char *s, int source = 0 );

	void PrintTree( FILE *a = NULL ) const;

	const CPKDatabaseSection* GetRootSection() const;

	bool IsFileLoaded() const;


private:

	bool ReadFile_internal( CPKMemFile & mf, int source );

	void REC_PrintOrFileTree( FILE *a, const CPKDatabaseSection *elem, int depth, unsigned int bitmask, bool w ) const;

	void REC_PrintValue( FILE *a, const CPKDatabaseValue *val ) const;


	CPKDatabaseSection *m_pRootNode;

	bool m_bInputFileLoaded;

	int m_iCurrentLine;
};






#endif



