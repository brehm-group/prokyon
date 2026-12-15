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



#define PK_DATABASE_SOURCE_UNKNOWN    0
#define PK_DATABASE_SOURCE_DEFAULT    1
#define PK_DATABASE_SOURCE_INPUTFILE  2
#define PK_DATABASE_SOURCE_HOST       3


// GetLineNumber() of an entry or section set by the host; input file lines count from 1, defaults have 0
#define PK_DATABASE_LINE_HOST         (-1)



// For messages: where a value with this GetLineNumber() came from
static inline std::string PKDatabaseLineString( int line ) {
	if (line == PK_DATABASE_LINE_HOST)
		return "the host settings";
	if (line < 1)
		return "the defaults";
	return "input line " + std::to_string( line );
}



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


	// Avoid copies: Delete copy constructor and assignment operator
	CPKDatabaseValue( const CPKDatabaseValue & ) = delete;
	CPKDatabaseValue & operator = ( const CPKDatabaseValue & ) = delete;


	int GetType() const;

	PK_INT_TYPE GetInteger() const;

	double GetReal() const ;

	bool GetBoolean() const;

	const char* GetString() const;

	const char* GetFlag() const;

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
	friend class CPKDatabase;


	CPKDatabaseEntry( CPKDatabaseSection *parent ) : m_pSection( parent ),m_iSource( PK_DATABASE_SOURCE_UNKNOWN ),
		m_iLine( -1 ), m_bDuplicateAllowed( false ), m_bTouched( false ) {
	}


	~CPKDatabaseEntry() {
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKDatabaseEntry( const CPKDatabaseEntry & ) = delete;
	CPKDatabaseEntry & operator = ( const CPKDatabaseEntry & ) = delete;


	const char* GetKey() const;

	bool KeyMatch( const char *s ) const;

	const CPKDatabaseValue* GetValue() const;

	int GetLineNumber() const;

	int GetSource() const;

	bool IsKeyUnique() const;

	void Touch();

	int GetType() const;

	PK_INT_TYPE GetInteger() const;

	double GetReal() const ;

	bool GetBoolean() const;

	const char* GetString() const;

	const char* GetFlag() const;

	PK_INT_TYPE GetListSize() const;

	CPKDatabaseValue* GetListEntry( int idx ) const;


private:

	CPKDatabaseSection *m_pSection;
	std::string m_sKey;
	std::string m_sUnit;
	CPKDatabaseValue m_oValue;
	int m_iSource;
	int m_iLine;
	bool m_bDuplicateAllowed;
	bool m_bTouched;
};





class CPKDatabaseSection {
public:

	friend class CPKDatabase;


	CPKDatabaseSection() : m_pParent( NULL ), m_iSource( PK_DATABASE_SOURCE_UNKNOWN ),
		m_iLine( -1 ), m_bDuplicateAllowed( false ), m_bTouched( false ) {
	}


	~CPKDatabaseSection();


	// Avoid copies: Delete copy constructor and assignment operator
	CPKDatabaseSection( const CPKDatabaseSection & ) = delete;
	CPKDatabaseSection & operator = ( const CPKDatabaseSection & ) = delete;


	const char* GetName() const;

	int GetLineNumber() const;

	bool NameMatch( const char *s ) const;

	bool IsNameUnique() const;



	void AllowDuplicateSubsection( const char *s );

	void CheckDuplicates( std::vector<std::string> & sa ) const;

	void Touch();

	void ResetTouched();

	void CheckUntouched( std::vector<std::string> & sa ) const;



	int GetSubsectionCount() const;

	int GetSubsectionCountByName( const char *name ) const;

	bool SubsectionExists( const char *name ) const;

	int GetEntryCount() const;

	int GetEntryCountByKey( const char *key ) const;

	bool KeyExists( const char *key ) const;

	void StableSort();



	int DeleteAllSubsectionsByName( const char *name );



	const CPKDatabaseSection* GetNextSubsection( const CPKDatabaseSection *previous=NULL ) const;

	const CPKDatabaseSection* GetNextSubsectionByName( const char *name, const CPKDatabaseSection *previous=NULL ) const;

	CPKDatabaseSection* GetLastSubsectionByName( const char *name );

	const CPKDatabaseEntry* GetNextEntry( const CPKDatabaseEntry *previous=NULL ) const;

	const CPKDatabaseEntry* GetNextEntryByKey( const char *key, const CPKDatabaseEntry *previous=NULL ) const;

	CPKDatabaseSection* GetNextSubsection( const CPKDatabaseSection *previous=NULL );

	CPKDatabaseSection* GetNextSubsectionByName( const char *name, const CPKDatabaseSection *previous=NULL );

	CPKDatabaseEntry* GetNextEntry( const CPKDatabaseEntry *previous=NULL );

	CPKDatabaseEntry* GetNextEntryByKey( const char *key, const CPKDatabaseEntry *previous=NULL );

	std::vector<CPKDatabaseEntry*> GetEntriesStartingWith( const char *key_start ) const;



	bool GetString( std::string & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetFlag( std::string & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetInteger( PK_INT_TYPE & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetInteger( int & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetBoolean( bool & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetReal( double & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetRealList( std::vector<double> & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetIntegerList( std::vector<int> & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetRealMatrix( std::vector<std::vector<double>> & dest, const char *key, const char *fname=NULL, int *pline=NULL );


	bool GetString_Silent( std::string & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetFlag_Silent( std::string & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetInteger_Silent( PK_INT_TYPE & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetInteger_Silent( int & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetBoolean_Silent( bool & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetReal_Silent( double & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetRealList_Silent( std::vector<double> & dest, const char *key, const char *fname=NULL, int *pline=NULL );

	bool GetIntegerList_Silent( std::vector<int> & dest, const char *key, const char *fname=NULL, int *pline=NULL );



	CPKDatabaseSection* CreateSubsection( const char *name, int source );


	CPKDatabaseEntry* CreateEntry_String( const char *key, const char *value, int source );

	CPKDatabaseEntry* CreateEntry_Flag( const char *key, const char *value, int source );

	CPKDatabaseEntry* CreateEntry_Integer( const char *key, PK_INT_TYPE value, int source );

	CPKDatabaseEntry* CreateEntry_Boolean( const char *key, bool value, int source );

	CPKDatabaseEntry* CreateEntry_Real( const char *key, double value, int source );


	CPKDatabaseEntry* CreateMissingEntry_String( const char *key, const char *value, int source );

	CPKDatabaseEntry* CreateMissingEntry_Flag( const char *key, const char *value, int source );

	CPKDatabaseEntry* CreateMissingEntry_Integer( const char *key, PK_INT_TYPE value, int source );

	CPKDatabaseEntry* CreateMissingEntry_Boolean( const char *key, bool value, int source );

	CPKDatabaseEntry* CreateMissingEntry_Real( const char *key, double value, int source );

	CPKDatabaseEntry* CreateMissingEntry_Real_Unit( const char *key, double value, const char *unit, int source );


	CPKDatabaseEntry* CreateOrReplaceEntry_Integer( const char *key, PK_INT_TYPE value, int source );

	CPKDatabaseEntry* CreateOrReplaceEntry_Real( const char *key, double value, int source );

	CPKDatabaseEntry* CreateOrReplaceEntry_Boolean( const char *key, bool value, int source );

	CPKDatabaseEntry* CreateOrReplaceEntry_Flag( const char *key, const char *value, int source );

	// The list setters also replace a single value, which the list getters read as a list with one entry
	CPKDatabaseEntry* CreateOrReplaceEntry_IntList( const char *key, const std::vector<int> & value, int source );

	CPKDatabaseEntry* CreateOrReplaceEntry_RealList( const char *key, const std::vector<double> & value, int source );

	// A list of lists, one per row, as GetRealMatrix() reads it
	CPKDatabaseEntry* CreateOrReplaceEntry_RealMatrix( const char *key, const std::vector<std::vector<double>> & value, int source );


private:

	bool ReadFile_internal( CPKDatabase *pdb, CPKMemFile & mf, int source );

	bool ReadFile_internal_inner( CPKDatabase *pdb, CPKMemFile & mf, int source );

	void FindSourceTypes( std::vector<int> & sources ) const;


	/************************************************************************************************/


	std::string m_sName;
	std::string m_sAbsPath;

	std::vector<CPKDatabaseSection*> m_oaChildSections;
	std::vector<CPKDatabaseEntry*> m_oaEntries;
	CPKDatabaseSection *m_pParent;
	int m_iSource;
	int m_iLine;
	bool m_bDuplicateAllowed;
	bool m_bTouched;
};





class CPKDatabase {
public:

	friend class CPKDatabaseSection;
	friend class CPKDatabaseValue;


	CPKDatabase() : m_pRootNode( NULL ), m_bInputFileLoaded( false ), m_iCurrentLine( 0 ) {
	}


	~CPKDatabase();


	// Avoid copies: Delete copy constructor and assignment operator
	CPKDatabase( const CPKDatabase & ) = delete;
	CPKDatabase & operator = ( const CPKDatabase & ) = delete;


	bool ReadFile( const char *s, int source = PK_DATABASE_SOURCE_INPUTFILE );

	void PrintTree( FILE *a = NULL, bool color = true, bool line = false ) const;

	CPKDatabaseSection* GetRootSection();

	const CPKDatabaseSection* GetRootSection() const;

	// Replaces any existing tree with an empty root section
	CPKDatabaseSection* CreateRootSection( int source );

	bool IsFileLoaded() const;

	void StableSort();

	// Write "key = { ... }" in input file syntax; reals keep all digits
	static void WriteRealList( FILE *a, const char *key, const std::vector<double> & v );

	static void WriteIntegerList( FILE *a, const char *key, const std::vector<int> & v );


private:

	bool ReadFile_internal( CPKMemFile & mf, int source );

	void REC_PrintOrFileTree( FILE *a, const CPKDatabaseSection *elem, int depth, unsigned int bitmask, bool w, bool color ) const;

	void REC_PrintValue( FILE *a, const CPKDatabaseValue *val, PK_CONSOLE_COLOR col = PK_COL_NORMAL ) const;


	/************************************************************************************************/


	CPKDatabaseSection *m_pRootNode;

	bool m_bInputFileLoaded;

	int m_iCurrentLine;
};






#endif



