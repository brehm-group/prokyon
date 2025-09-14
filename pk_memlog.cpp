/*########################################################################
######       ______               _                                 ######
######       | ___ \             | |                                ######
######       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ######
######       |  __/ | '__| / _ \ | |/ /| | | | / _ \ | '_ \         ######
######       | |    | |   | (_) ||   < | |_| || (_) || | | |        ######
######       |_|    |_|    \___/ |_|\_\ \__, | \___/ |_| |_|        ######
######                                   __/ |                      ######
######    On-the-fly machine learning   |___/                       ######
######        force field library                                   ######
######                                                              ######
######    https://prokyon-lib.org/                                  ######
######                                                              ######
######    (c) Hossam Elgabarty, Omid Shayestehpour, Martin Brehm    ######
######        2024-2025                                             ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software, licensed under GNU L-GPL v3                ######
######                                                              ######
########################################################################*/


//>>>HEADER


// This file must always be the first include
#include "pk_config.h"


const char *GetRevisionInfo_pk_memlog( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_memlog() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}


#include "pk_memlog.h"



std::vector<CPKMemLogSlot*> g_oaPKMemLogSlots;



void AddMemLogSlot( const char *name, int id ) {

	CPKMemLogSlot *t;

	t = new CPKMemLogSlot();
	t->m_iID = id;
	t->m_sName = name;

	if ((int)g_oaPKMemLogSlots.size() <= id)
		g_oaPKMemLogSlots.resize( id+1 );

	g_oaPKMemLogSlots[ id ] = t;
}



#define ADD_MEMLOG( X ) AddMemLogSlot( TOSTRING(X), PK_MEMLOG_ ## X );




void PK_MemLog_Init() {

	ADD_MEMLOG( OTHER );
	ADD_MEMLOG( MATRIX_OTHER );
	ADD_MEMLOG( MATRIX_descriptor_force_dervs );
}



void PK_MemLog_Report() {

	int z;


	pkprintf( "\n>>> MemLog Report >>>\n\n" );

	for (z=0;z<(int)g_oaPKMemLogSlots.size();z++) {
		pkprintf( "%d  \"%s\"  %d  " PK_PF_I "\n", z, g_oaPKMemLogSlots[z]->m_sName.c_str(),
			g_oaPKMemLogSlots[z]->m_iCounter, g_oaPKMemLogSlots[z]->m_iCurrentSize );
	}

	pkprintf( "\n<<< MemLog Report <<<\n\n" );
}



#include "pk_linalg.h"



void MemLog_Test() {

/*
	std::vector<CPKMatrixD> matarr;

	for (int z=0;z<4;z++)
		matarr.push_back( CPKMatrixD::Zero( 23, 42, (CPKMemLogID)PK_MEMLOG_MATRIX_OTHER ) );

	PK_MemLog_Report();

	matarr.clear();

	PK_MemLog_Report();*/
}


