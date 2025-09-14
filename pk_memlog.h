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


#ifndef __PK_MEMLOG_H
#define __PK_MEMLOG_H

// This file must always be the first include
#include "pk_config.h"

#include "pk_tools.h"

#include <vector>
#include <string>



#define PK_MEMLOG_OTHER           0

#define PK_MEMLOG_MATRIX_OTHER    1

#define PK_MEMLOG_MATRIX_descriptor_force_dervs    2



void PK_MemLog_Init();

void PK_MemLog_Report();

void MemLog_Test();



class CPKMemLogSlot;



extern std::vector<CPKMemLogSlot*> g_oaPKMemLogSlots;




class CPKMemLogID {
public:

	CPKMemLogID() : m_iID(0) {
	}

	CPKMemLogID( int id ) : m_iID(id) {
	}

	int m_iID;
};




class CPKMemLogSlot {
public:

	CPKMemLogSlot() : m_iCounter(0), m_iCurrentSize(0), m_iMaxSize(0) {
	}


	void Allocate( PK_INT_TYPE i ) {
		m_iCounter++;
		m_iCurrentSize += i;
		if (m_iCurrentSize > m_iMaxSize)
			m_iMaxSize = m_iCurrentSize;
	}


	void Free( PK_INT_TYPE i ) {
		m_iCounter--;
		m_iCurrentSize -= i;
	}


	std::string m_sName;
	int m_iID;
	int m_iCounter;
	PK_INT_TYPE m_iCurrentSize;
	PK_INT_TYPE m_iMaxSize;
};






#ifdef PK_MEMLOG
	#define PK_MEMLOG_ALLOCATE( X, Y ) g_oaPKMemLogSlots[ PK_MEMLOG_ ## X ]->Allocate( Y );
	#define PK_MEMLOG_FREE(     X, Y ) g_oaPKMemLogSlots[ PK_MEMLOG_ ## X ]->Free( Y );
	#define PK_MEMLOG_ALLOCATE_VAR( X, Y ) g_oaPKMemLogSlots[ X ]->Allocate( Y );
	#define PK_MEMLOG_FREE_VAR(     X, Y ) g_oaPKMemLogSlots[ X ]->Free( Y );
#else
	#define PK_MEMLOG_ALLOCATE( X, Y )
	#define PK_MEMLOG_FREE(     X, Y ) 
	#define PK_MEMLOG_ALLOCATE_VAR( X, Y )
	#define PK_MEMLOG_FREE_VAR(     X, Y )
#endif



#endif



