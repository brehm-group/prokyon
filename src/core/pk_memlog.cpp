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

#include "pk_instance.h"






CPKMemLogEngine::CPKMemLogEngine( CPKInstance & inst ) : m_IN( inst ), m_iMemlogTotal( 0 ), m_iMemlogTotalMax( 0 ) {
}




CPKMemLogEngine::~CPKMemLogEngine() {

	for (int z=0;z<(int)m_oaMemLogSlots.size();z++)
		delete m_oaMemLogSlots[ z ];
}




void CPKMemLogEngine::AddMemLogSlot( const char *name, int id ) {

	CPKMemLogSlot *t;

	t = new CPKMemLogSlot( *this );
	t->m_iID = id;
	t->m_sName = name;

	if ((int)m_oaMemLogSlots.size() <= id)
		m_oaMemLogSlots.resize( id+1 );

	m_oaMemLogSlots[ id ] = t;
}



#define ADD_MEMLOG( X ) AddMemLogSlot( TOSTRING(X), PK_MEMLOG_ ## X );




void CPKMemLogEngine::Initialize() {

	ADD_MEMLOG( OTHER );

	ADD_MEMLOG( MAT_OTHER );
	ADD_MEMLOG( MAT_SP_OTHER );

	ADD_MEMLOG( VEC_OTHER );

	ADD_MEMLOG( MAT_SGP_Other );
	ADD_MEMLOG( MAT_SGP_Kuu_kernels );
	ADD_MEMLOG( MAT_SGP_Kuf_kernels );
	ADD_MEMLOG( MAT_SGP_Kuu );
	ADD_MEMLOG( MAT_SGP_Kuf );
	ADD_MEMLOG( MAT_SGP_Kuu_inverse );
	ADD_MEMLOG( MAT_SGP_R_inv );
	ADD_MEMLOG( MAT_SGP_L_inv );
	ADD_MEMLOG( MAT_SGP_Sigma );
	ADD_MEMLOG( MAT_SGP_CMat_L );
	ADD_MEMLOG( MAT_SGP_CMat_e );
	ADD_MEMLOG( MAT_SGP_CMat_f );
	ADD_MEMLOG( MAT_SGP_CMat_s );

	ADD_MEMLOG( VEC_SGP_Other );

	ADD_MEMLOG( MAT_DESCVALS_single_bond_vals      );
	ADD_MEMLOG( MAT_DESCVALS_single_bond_frc_dervs );
	ADD_MEMLOG( MAT_SP_DESCVALS_single_bond_frc_dervs );
	ADD_MEMLOG( MAT_DESCVALS_descriptors );
	ADD_MEMLOG( MAT_DESCVALS_neighbor_coordinates );
	ADD_MEMLOG( MAT_DESCVALS_desc_force_dervs );

	ADD_MEMLOG( MAT_CLDESC_descriptors );

	ADD_MEMLOG( MAT_STRUCTURE_relative_positions );
	ADD_MEMLOG( MAT_STRUCTURE_kernel_mat );

	ADD_MEMLOG( LPMAT_OTHER );
	ADD_MEMLOG( LPMAT_DESCVALS_single_bond_frc_dervs );
	ADD_MEMLOG( LPMAT_DESCVALS_descriptors );
	ADD_MEMLOG( LPMAT_CLDESC_descriptors );
	ADD_MEMLOG( LPMAT_DESCVALS_desc_force_dervs );

	ADD_MEMLOG( FAST_Work_Buf      );
	ADD_MEMLOG( FAST_LInv_Cache    );
	ADD_MEMLOG( FAST_Dot_Cache     );
	ADD_MEMLOG( FAST_Pred_Cache_B1 );
	ADD_MEMLOG( FAST_Pred_Cache_B2 );
	ADD_MEMLOG( FAST_Pred_Cache_B3 );

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		omp_init_lock( &m_pMemlogOMPLock );
	#endif
}




void CPKMemLogEngine::Report() {

	int z;
	bool nl=false;


	m_IN.pkiprintf( PK_COL_WHITE, "\n\n>>>>>>>>>>>> Memory Report >>>>>>>>>>>>\n\n" );

	m_IN.pkiprintf( "  Name                                     |      Count |        Cumul |            Current Size |       Max. Size\n" );
	m_IN.pkiprintf( " ------------------------------------------|------------|--------------|-------------------------|-----------------\n" );

	for (z=0;z<(int)m_oaMemLogSlots.size();z++) {

		if (m_oaMemLogSlots[ z ] == NULL) {
			nl = true;
			continue;
		}

		if (m_oaMemLogSlots[ z ]->m_iCumulativeCounter == 0)
			continue;

		if (nl) {
			m_IN.pkiprintf( "  %-40s | %10s | %12s | %11s             | %11s    \n", "", "", "", "", "" );
			nl = false;
		}

		PK_CONSOLE_COLOR col;
		if (((double)m_oaMemLogSlots[ z ]->m_iCurrentSize/m_iMemlogTotal >= 0.1) ||
			((double)m_oaMemLogSlots[ z ]->m_iMaxSize/m_iMemlogTotalMax >= 0.1))
			col = PK_COL_RED;
		else if (((double)m_oaMemLogSlots[ z ]->m_iCurrentSize/m_iMemlogTotal >= 0.01) ||
			((double)m_oaMemLogSlots[ z ]->m_iMaxSize/m_iMemlogTotalMax >= 0.01))
			col = PK_COL_YELLOW;
		else
			col = PK_COL_NORMAL;

		m_IN.pkiprintf( col, "  %-40s", m_oaMemLogSlots[ z ]->m_sName.c_str() );
		m_IN.pkiprintf( " | " );
		m_IN.pkiprintf( col, "%10d", m_oaMemLogSlots[ z ]->m_iCounter );
		m_IN.pkiprintf( " | " );
		m_IN.pkiprintf( col, "%12d", m_oaMemLogSlots[ z ]->m_iCumulativeCounter );
		m_IN.pkiprintf( " | " );
		m_IN.pkiprintf( col, "%11.3f MiB =%5.1f%%",
			(double)m_oaMemLogSlots[ z ]->m_iCurrentSize/1024.0/1024.0,
			(double)m_oaMemLogSlots[ z ]->m_iCurrentSize/m_iMemlogTotal*100.0
		);
		m_IN.pkiprintf( " | " );
		m_IN.pkiprintf( col, "%11.3f MiB", (double)m_oaMemLogSlots[ z ]->m_iMaxSize/1024.0/1024.0 );
		m_IN.pkiprintf( "\n" );
	}

	m_IN.pkiprintf( " ------------------------------------------|------------|--------------|-------------------------|-----------------\n" );
	m_IN.pkiprintf( "  Name                                     |      Count |        Cumul |            Current Size |       Max. Size\n" );

	m_IN.pkiprintf( "\n\n" );
	m_IN.pkiprintf( "  Current total allocation: %11s\n", FormatBytes( (double)m_iMemlogTotal ).c_str() );
	m_IN.pkiprintf( "  Maximum total allocation: %11s\n", FormatBytes( (double)m_iMemlogTotalMax ).c_str() );

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<<<<<<<<<< Memory Report <<<<<<<<<<<<\n\n" );
}




#include "pk_linalg.h"




void CPKMemLogEngine::MemLog_Test() {

	Report();

	std::vector<CPKLAMatrixD> matarr;

	Report();

	for (int z=0;z<4;z++)
		matarr.push_back( CPKLAMatrixD::Zero( m_IN, 23, 42 ) );

	Report();

	for (int z=0;z<4;z++)
		matarr.push_back( CPKLAMatrixD::Zero( m_IN, 23, 42, (CPKMemLogID)PK_MEMLOG_MAT_OTHER ) );

	Report();

	matarr.clear();

	Report();
}




