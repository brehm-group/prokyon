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


#ifndef __PK_MEMLOG_H
#define __PK_MEMLOG_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"

#include <vector>
#include <string>



#define PK_MEMLOG_OTHER           0

#define PK_MEMLOG_MAT_OTHER    1

#define PK_MEMLOG_VEC_OTHER    3

#define PK_MEMLOG_MAT_SGP_Kuu_kernels 10
#define PK_MEMLOG_MAT_SGP_Kuf_kernels 11
#define PK_MEMLOG_MAT_SGP_Kuu 12
#define PK_MEMLOG_MAT_SGP_Kuf 13
#define PK_MEMLOG_MAT_SGP_Kuu_inverse 14
#define PK_MEMLOG_MAT_SGP_R_inv 15
#define PK_MEMLOG_MAT_SGP_L_inv 16
#define PK_MEMLOG_MAT_SGP_Sigma 17

#define PK_MEMLOG_MAT_DESCVALS_single_bond_vals         20
#define PK_MEMLOG_MAT_DESCVALS_single_bond_frc_dervs    21
#define PK_MEMLOG_MAT_DESCVALS_descriptors 22
#define PK_MEMLOG_MAT_DESCVALS_neighbor_coordinates 23
#define PK_MEMLOG_MAT_DESCVALS_desc_force_dervs 24

#define PK_MEMLOG_MAT_CLDESC_descriptors 30

#define PK_MEMLOG_MAT_STRUCTURE_relative_positions 40


void PK_MemLog_Init();

void PK_MemLog_Report();

void MemLog_Test();



class CPKMemLogSlot;



extern std::vector<CPKMemLogSlot*> g_oaPKMemLogSlots;

extern PK_INT_TYPE g_iPKMemlogTotal;
extern PK_INT_TYPE g_iPKMemlogTotalMax;


#if defined(PK_USE_OMP) && defined(_OPENMP)
	extern omp_lock_t g_pPKMemlogOMPLock;
#endif



class CPKMemLogID {
public:

	CPKMemLogID() : m_iID(0) {
	}

	explicit CPKMemLogID( int id ) : m_iID(id) {
	}

	int m_iID;
};




class CPKMemLogSlot {
public:

	CPKMemLogSlot() : m_iCounter(0), m_iCumulativeCounter(0), m_iCurrentSize(0), m_iMaxSize(0) {
	}


	void Allocate( PK_INT_TYPE i ) {
		if (i == 0)
			return;
		m_iCounter++;
		m_iCumulativeCounter++;
		m_iCurrentSize += i;
		if (m_iCurrentSize > m_iMaxSize)
			m_iMaxSize = m_iCurrentSize;
		g_iPKMemlogTotal += i;
		if (g_iPKMemlogTotal > g_iPKMemlogTotalMax)
			g_iPKMemlogTotalMax = g_iPKMemlogTotal;
	}


	void Free( PK_INT_TYPE i ) {
		if (i == 0)
			return;
		m_iCounter--;
		m_iCurrentSize -= i;
		g_iPKMemlogTotal -= i;
	}


	std::string m_sName;
	int m_iID;
	int m_iCounter;
	int m_iCumulativeCounter;
	PK_INT_TYPE m_iCurrentSize;
	PK_INT_TYPE m_iMaxSize;
};






#ifdef PK_MEMLOG
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		#define PK_MEMLOG_ALLOCATE(     X, Y ) omp_set_lock( &g_pPKMemlogOMPLock ); g_oaPKMemLogSlots[ PK_MEMLOG_ ## X ]->Allocate( Y ); omp_unset_lock( &g_pPKMemlogOMPLock );
		#define PK_MEMLOG_FREE(         X, Y ) omp_set_lock( &g_pPKMemlogOMPLock ); g_oaPKMemLogSlots[ PK_MEMLOG_ ## X ]->Free(     Y ); omp_unset_lock( &g_pPKMemlogOMPLock );
		#define PK_MEMLOG_ALLOCATE_VAR( X, Y ) omp_set_lock( &g_pPKMemlogOMPLock ); g_oaPKMemLogSlots[               X ]->Allocate( Y ); omp_unset_lock( &g_pPKMemlogOMPLock );
		#define PK_MEMLOG_FREE_VAR(     X, Y ) omp_set_lock( &g_pPKMemlogOMPLock ); g_oaPKMemLogSlots[               X ]->Free(     Y ); omp_unset_lock( &g_pPKMemlogOMPLock );
	#else
		#define PK_MEMLOG_ALLOCATE(     X, Y ) g_oaPKMemLogSlots[ PK_MEMLOG_ ## X ]->Allocate( Y );
		#define PK_MEMLOG_FREE(         X, Y ) g_oaPKMemLogSlots[ PK_MEMLOG_ ## X ]->Free(     Y );
		#define PK_MEMLOG_ALLOCATE_VAR( X, Y ) g_oaPKMemLogSlots[               X ]->Allocate( Y );
		#define PK_MEMLOG_FREE_VAR(     X, Y ) g_oaPKMemLogSlots[               X ]->Free(     Y );
	#endif
#else
	#define PK_MEMLOG_ALLOCATE(     X, Y )
	#define PK_MEMLOG_FREE(         X, Y ) 
	#define PK_MEMLOG_ALLOCATE_VAR( X, Y )
	#define PK_MEMLOG_FREE_VAR(     X, Y )
#endif



#endif



