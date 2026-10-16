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
#define PK_DATABASE_TYPE_STRING     3
#define PK_DATABASE_TYPE_INTEGER    4
#define PK_DATABASE_TYPE_REAL       5
#define PK_DATABASE_TYPE_BOOLEAN    6
#define PK_DATABASE_TYPE_ARRAY      7





class CPKDatabaseValue {
public:

	friend class CPKDatabaseSection;

	CPKDatabaseValue() : m_pData( NULL ), m_iType( 0 ) {
	}


	~CPKDatabaseValue() {
		switch( m_iType ) {
			case PK_DATABASE_TYPE_UNKNOWN:
			case PK_DATABASE_TYPE_VOID:
			case PK_DATABASE_TYPE_INTEGER:
			case PK_DATABASE_TYPE_REAL:
			case PK_DATABASE_TYPE_BOOLEAN:
				// Do nothing
				break;
			case PK_DATABASE_TYPE_STRING:
				delete (std::string*)m_pData;
				break;
			case PK_DATABASE_TYPE_ARRAY:
				std::vector<CPKDatabaseValue*> *tpa = (std::vector<CPKDatabaseValue*>*)m_pData;
				for (int z=0;z<(int)tpa->size();z++)
					delete (*tpa)[ z ];
				tpa->clear();
				break;
		}
		m_pData = NULL;
	}


	int GetType() const {
		return m_iType;
	}


	PK_INT_TYPE GetInteger() const {
		if (m_iType != PK_DATABASE_TYPE_INTEGER) {
			PKABORT;
		}
		return m_iInteger;
	}


	double GetReal() const {
		if (m_iType == PK_DATABASE_TYPE_REAL)
			return m_fReal;
		if (m_iType == PK_DATABASE_TYPE_INTEGER)
			return (double)m_iInteger;
		PKABORT;
	}


	bool GetBoolean() const {
		if (m_iType != PK_DATABASE_TYPE_BOOLEAN) {
			PKABORT;
		}
		return (m_iInteger != 0);
	}


	std::string GetString() const {
		if (m_iType != PK_DATABASE_TYPE_STRING) {
			PKABORT;
		}
		return *(std::string*)m_pData;
	}


	PK_INT_TYPE GetArraySize() const {
		if (m_iType != PK_DATABASE_TYPE_ARRAY) {
			PKABORT;
		}
		return (PK_INT_TYPE)((std::vector<CPKDatabaseValue*>*)m_pData)->size();
	}


	CPKDatabaseValue* GetArrayEntry( int idx ) const {
		if (m_iType != PK_DATABASE_TYPE_ARRAY) {
			PKABORT;
		}
		std::vector<CPKDatabaseValue*> *tpa = (std::vector<CPKDatabaseValue*>*)m_pData;
		if ((idx < 0) || (idx >= (int)tpa->size())) {
			PKABORT;
		}
		return (*tpa)[ idx ];
	}


private:

	bool ReadFile_internal( CPKMemFile & mf );

	union {
		void *m_pData;
		double m_fReal;
		PK_INT_TYPE m_iInteger;
	};

	unsigned short m_iType;
};





class CPKDatabaseEntry {
public:

	CPKDatabaseEntry() : m_oValue(), m_iSource(0) {
	}


	~CPKDatabaseEntry() {
	}


	std::string m_sKey;
	CPKDatabaseValue m_oValue;
	int m_iSource;
};





class CPKDatabaseSection {
public:

	CPKDatabaseSection() : m_pParent(NULL), m_iSource(0) {
	}


	~CPKDatabaseSection() {
		int z;
		for (z=0;z<(int)m_oaChildSections.size();z++)
			delete m_oaChildSections[z];
		m_oaChildSections.clear();
		for (z=0;z<(int)m_oaEntries.size();z++)
			delete m_oaEntries[z];
		m_oaEntries.clear();
	}


	bool ReadFile_internal( CPKMemFile & mf, int source );

	bool ReadFile_internal_inner( CPKMemFile & mf, int source );


	int GetSectionCount( const char *s ) const {
		int z, ti=0;
		for (z=0;z<(int)m_oaChildSections.size();z++)
			if (strcmp_nocase( s, m_oaChildSections[ z ]->m_sName.c_str() ) == 0)
				ti++;
		return ti;
	}


	const CPKDatabaseSection* GetFirstSection( const char *s ) const {
		int z;
		for (z=0;z<(int)m_oaChildSections.size();z++)
			if (strcmp_nocase( s, m_oaChildSections[ z ]->m_sName.c_str() ) == 0)
				return m_oaChildSections[ z ];
		return NULL;
	}


	const CPKDatabaseSection* GetNextSection( const char *s, CPKDatabaseSection* last ) const {
		int z;
		for (z=0;z<(int)m_oaChildSections.size();z++)
			if (m_oaChildSections[ z ] == last)
				break;
		z++;
		for (;z<(int)m_oaChildSections.size();z++)
			if (strcmp_nocase( s, m_oaChildSections[ z ]->m_sName.c_str() ) == 0)
				return m_oaChildSections[ z ];
		return NULL;
	}


	int GetEntryCount() const {
		return (int)m_oaEntries.size();
	}


	int GetEntryCount( const char *s ) const {
		int z, ti=0;
		for (z=0;z<(int)m_oaEntries.size();z++)
			if (strcmp_nocase( s, m_oaEntries[ z ]->m_sKey.c_str() ) == 0)
				ti++;
		return ti;
	}


	CPKDatabaseValue* GetFirstEntry( const char *s ) const {
		int z;
		for (z=0;z<(int)m_oaEntries.size();z++)
			if (strcmp_nocase( s, m_oaEntries[ z ]->m_sKey.c_str() ) == 0)
				return &m_oaEntries[ z ]->m_oValue;
	}


	std::string m_sName;

	std::vector<CPKDatabaseSection*> m_oaChildSections;
	std::vector<CPKDatabaseEntry*> m_oaEntries;
	CPKDatabaseSection *m_pParent;
	int m_iSource;
};





class CPKDatabase {
public:

	CPKDatabase() : m_pRootNode(NULL) {
	}


	~CPKDatabase() {
		if (m_pRootNode != NULL) {
			delete m_pRootNode;
			m_pRootNode = NULL;
		}
	}


	bool ReadFile( const char *s, int source );

	bool ReadFile_internal( CPKMemFile & mf, int source );

	void PrintTree() const;

	void REC_PrintOrFileTree( FILE *a, CPKDatabaseSection *elem, int depth, unsigned int bitmask, bool w ) const;

	void REC_PrintValue( FILE *a, CPKDatabaseValue *val ) const;


	CPKDatabaseSection *m_pRootNode;
};






#endif



