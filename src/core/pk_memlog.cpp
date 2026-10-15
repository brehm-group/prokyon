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
######    (c) Hossam Elgabarty, Omid Shayestehpour,                 ######
######        Robert Schade, Martin Brehm                           ######
######        2024 - 2026                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software, licensed under GNU L-GPL v3                ######
######                                                              ######
########################################################################*/


//>>>HEADER


// This file must always be the first include
#include "../pk_config.h"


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

PK_INT_TYPE g_iPKMemlogTotal = 0;
PK_INT_TYPE g_iPKMemlogTotalMax = 0;



#if defined(PK_USE_OMP) && defined(_OPENMP)
	omp_lock_t g_pPKMemlogOMPLock;
#endif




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

	ADD_MEMLOG( MAT_OTHER );

	ADD_MEMLOG( VEC_OTHER );

	ADD_MEMLOG( MAT_SGP_Kuu_kernels );
	ADD_MEMLOG( MAT_SGP_Kuf_kernels );
	ADD_MEMLOG( MAT_SGP_Kuu );
	ADD_MEMLOG( MAT_SGP_Kuf );
	ADD_MEMLOG( MAT_SGP_Kuu_inverse );
	ADD_MEMLOG( MAT_SGP_R_inv );
	ADD_MEMLOG( MAT_SGP_L_inv );
	ADD_MEMLOG( MAT_SGP_Sigma );

	ADD_MEMLOG( MAT_DESCVALS_single_bond_vals      );
	ADD_MEMLOG( MAT_DESCVALS_single_bond_frc_dervs );
	ADD_MEMLOG( MAT_DESCVALS_descriptors );
	ADD_MEMLOG( MAT_DESCVALS_neighbor_coordinates );
	ADD_MEMLOG( MAT_DESCVALS_desc_force_dervs );

	ADD_MEMLOG( MAT_CLDESC_descriptors );

	ADD_MEMLOG( MAT_STRUCTURE_relative_positions );

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		omp_init_lock( &g_pPKMemlogOMPLock );
	#endif
}



void PK_MemLog_Report() {

	int z;
	bool nl=false;


	pkprintf( PK_COL_WHITE, "\n\n>>> Memory Report >>>\n\n" );

	pkprintf( "  Name                                     |  Count  |   Cumu   |        CurrSize         |         MaxSize\n" );
	pkprintf( " ------------------------------------------|---------|----------|-------------------------|-----------------\n" );

	for (z=0;z<(int)g_oaPKMemLogSlots.size();z++) {

		if (g_oaPKMemLogSlots[z] == NULL) {
			nl = true;
			continue;
		}

		if (g_oaPKMemLogSlots[z]->m_iCumulativeCounter == 0)
			continue;

		if (nl) {
			pkprintf( "  %-40s | %7s | %8s | %11s             | %11s    \n", "", "", "", "", "" );
			nl = false;
		}

		PK_CONSOLE_COLOR col;
		if (((double)g_oaPKMemLogSlots[z]->m_iCurrentSize/g_iPKMemlogTotal >= 0.1) ||
			((double)g_oaPKMemLogSlots[z]->m_iMaxSize/g_iPKMemlogTotalMax >= 0.1))
			col = PK_COL_RED;
		else if (((double)g_oaPKMemLogSlots[z]->m_iCurrentSize/g_iPKMemlogTotal >= 0.01) ||
			((double)g_oaPKMemLogSlots[z]->m_iMaxSize/g_iPKMemlogTotalMax >= 0.01))
			col = PK_COL_YELLOW;
		else
			col = PK_COL_NORMAL;

		pkprintf( col, "  %-40s", g_oaPKMemLogSlots[z]->m_sName.c_str() );
		pkprintf( " | " );
		pkprintf( col, "%7d", g_oaPKMemLogSlots[z]->m_iCounter );
		pkprintf( " | " );
		pkprintf( col, "%8d", g_oaPKMemLogSlots[z]->m_iCumulativeCounter );
		pkprintf( " | " );
		pkprintf( col, "%11.3f MiB =%5.1f%%",
			(double)g_oaPKMemLogSlots[z]->m_iCurrentSize/1024.0/1024.0,
			(double)g_oaPKMemLogSlots[z]->m_iCurrentSize/g_iPKMemlogTotal*100.0
		);
		pkprintf( " | " );
		pkprintf( col, "%11.3f MiB", (double)g_oaPKMemLogSlots[z]->m_iMaxSize/1024.0/1024.0 );
		pkprintf( "\n" );
	}

	pkprintf( " ------------------------------------------|---------|----------|-------------------------|-----------------\n" );
	pkprintf( "  Name                                     |  Count  |   Cumu   |        CurrSize         |         MaxSize\n" );

	pkprintf( "\n\n" );
	pkprintf( "  Current allocation: %11s\n", FormatBytes( (double)g_iPKMemlogTotal ).c_str() );
	pkprintf( "  Maximum allocation: %11s\n", FormatBytes( (double)g_iPKMemlogTotalMax ).c_str() );

	pkprintf( PK_COL_WHITE, "\n<<< Memory Report <<<\n\n" );
}



#include "pk_linalg.h"



void MemLog_Test() {

	PK_MemLog_Report();

	std::vector<CPKMatrixD> matarr;

	PK_MemLog_Report();

	for (int z=0;z<4;z++)
		matarr.push_back( CPKMatrixD::Zero( 23, 42 ) );

	PK_MemLog_Report();

	for (int z=0;z<4;z++)
		matarr.push_back( CPKMatrixD::Zero( 23, 42, (CPKMemLogID)PK_MEMLOG_MAT_OTHER ) );

	PK_MemLog_Report();

	matarr.clear();

	PK_MemLog_Report();
}


