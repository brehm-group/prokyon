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


#ifndef INC__PK_MEMLOG_H
#define INC__PK_MEMLOG_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"

#include <vector>
#include <string>




#define PK_MEMLOG_OTHER                                   0
														 
#define PK_MEMLOG_MAT_OTHER                               1
#define PK_MEMLOG_MAT_SP_OTHER                            2
														 
#define PK_MEMLOG_VEC_OTHER                               4
														 
#define PK_MEMLOG_MAT_SGP_Other                           9
#define PK_MEMLOG_MAT_SGP_Kuu_kernels                    10
#define PK_MEMLOG_MAT_SGP_Kuf_kernels                    11
#define PK_MEMLOG_MAT_SGP_Kuu                            12
#define PK_MEMLOG_MAT_SGP_Kuf                            13
#define PK_MEMLOG_MAT_SGP_Kuu_inverse                    14
#define PK_MEMLOG_MAT_SGP_R_inv                          15
#define PK_MEMLOG_MAT_SGP_L_inv                          16
#define PK_MEMLOG_MAT_SGP_Sigma                          17

#define PK_MEMLOG_MAT_SGP_CMat_L                         20
#define PK_MEMLOG_MAT_SGP_CMat_e                         21
#define PK_MEMLOG_MAT_SGP_CMat_f                         22
#define PK_MEMLOG_MAT_SGP_CMat_s                         23

#define PK_MEMLOG_VEC_SGP_Other                          26
														 
#define PK_MEMLOG_MAT_DESCVALS_single_bond_vals          30
#define PK_MEMLOG_MAT_DESCVALS_single_bond_frc_dervs     31
#define PK_MEMLOG_MAT_SP_DESCVALS_single_bond_frc_dervs  32
#define PK_MEMLOG_MAT_DESCVALS_descriptors               33
#define PK_MEMLOG_MAT_DESCVALS_neighbor_coordinates      34
#define PK_MEMLOG_MAT_DESCVALS_desc_force_dervs          35
														 
#define PK_MEMLOG_MAT_CLDESC_descriptors                 40
														 
#define PK_MEMLOG_MAT_STRUCTURE_relative_positions       45
#define PK_MEMLOG_MAT_STRUCTURE_kernel_mat               46

#define PK_MEMLOG_LPMAT_OTHER                            50
#define PK_MEMLOG_LPMAT_DESCVALS_single_bond_frc_dervs   51
#define PK_MEMLOG_LPMAT_DESCVALS_descriptors             52
#define PK_MEMLOG_LPMAT_CLDESC_descriptors               53
#define PK_MEMLOG_LPMAT_DESCVALS_desc_force_dervs        54

#define PK_MEMLOG_FAST_Work_Buf                          60
#define PK_MEMLOG_FAST_LInv_Cache                        61
#define PK_MEMLOG_FAST_Dot_Cache                         62
#define PK_MEMLOG_FAST_Pred_Cache_B1                     63
#define PK_MEMLOG_FAST_Pred_Cache_B2                     64
#define PK_MEMLOG_FAST_Pred_Cache_B3                     65



class CPKMemLogSlot;
class CPKMemLogEngine;
class CPKInstance;





class CPKMemLogID {
public:

	CPKMemLogID() : m_iID( 0 ) {
	}

	explicit CPKMemLogID( int id ) : m_iID( id ) {
	}

	int m_iID;
};




class CPKMemLogEngine {
public:

	friend class CPKMemLogSlot;


	explicit CPKMemLogEngine( CPKInstance & inst );


	~CPKMemLogEngine();


	// Avoid copies: Delete copy constructor and assignment operator
	CPKMemLogEngine( const CPKMemLogEngine & ) = delete;
	CPKMemLogEngine & operator = ( const CPKMemLogEngine & ) = delete;


	void Initialize();


	void Report();


	void MemLog_Test();


	void AddMemLogSlot( const char *name, int id );


	PK_INT_TYPE GetTotalCurrent() const {
		return m_iMemlogTotal;
	}


	PK_INT_TYPE GetTotalMax() const {
		return m_iMemlogTotalMax;
	}


	std::vector<CPKMemLogSlot*> m_oaMemLogSlots;


	#if defined(PK_USE_OMP) && defined(_OPENMP)
		omp_lock_t m_pMemlogOMPLock;
	#endif


private:

	CPKInstance & m_IN;


	PK_INT_TYPE m_iMemlogTotal;
	PK_INT_TYPE m_iMemlogTotalMax;

};




class CPKMemLogSlot {
public:

	explicit CPKMemLogSlot( CPKMemLogEngine & e ) : m_MLE( e ), m_iID( -1 ), m_iCounter( 0 ),
			m_iCumulativeCounter( 0 ), m_iCurrentSize( 0 ), m_iMaxSize( 0 ) {
	}


	void Allocate( PK_INT_TYPE i ) {
		if (i == 0)
			return;
		m_iCounter++;
		m_iCumulativeCounter++;
		m_iCurrentSize += i;
		if (m_iCurrentSize > m_iMaxSize)
			m_iMaxSize = m_iCurrentSize;
		m_MLE.m_iMemlogTotal += i;
		if (m_MLE.m_iMemlogTotal > m_MLE.m_iMemlogTotalMax)
			m_MLE.m_iMemlogTotalMax = m_MLE.m_iMemlogTotal;
	}


	void Free( PK_INT_TYPE i ) {
		if (i == 0)
			return;
		m_iCounter--;
		m_iCurrentSize -= i;
		m_MLE.m_iMemlogTotal -= i;
	}


	CPKMemLogEngine & m_MLE;
	std::string m_sName;
	int m_iID;
	int m_iCounter;
	int m_iCumulativeCounter;
	PK_INT_TYPE m_iCurrentSize;
	PK_INT_TYPE m_iMaxSize;
};






#ifdef PK_MEMLOG
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		#define PK_MEMLOG_ALLOCATE(      X, Y )    omp_set_lock( &m_IN.m_MemLog.m_pMemlogOMPLock ); m_IN.m_MemLog.m_oaMemLogSlots[ PK_MEMLOG_ ## X ]->Allocate( Y ); omp_unset_lock( &m_IN.m_MemLog.m_pMemlogOMPLock );
		#define PK_MEMLOG_FREE(          X, Y )    omp_set_lock( &m_IN.m_MemLog.m_pMemlogOMPLock ); m_IN.m_MemLog.m_oaMemLogSlots[ PK_MEMLOG_ ## X ]->Free(     Y ); omp_unset_lock( &m_IN.m_MemLog.m_pMemlogOMPLock );
		#define PK_MEMLOG_ALLOCATE_VAR(  X, Y )    omp_set_lock( &m_IN.m_MemLog.m_pMemlogOMPLock ); m_IN.m_MemLog.m_oaMemLogSlots[               X ]->Allocate( Y ); omp_unset_lock( &m_IN.m_MemLog.m_pMemlogOMPLock );
		#define PK_MEMLOG_FREE_VAR(      X, Y )    omp_set_lock( &m_IN.m_MemLog.m_pMemlogOMPLock ); m_IN.m_MemLog.m_oaMemLogSlots[               X ]->Free(     Y ); omp_unset_lock( &m_IN.m_MemLog.m_pMemlogOMPLock );
		#define PK_MEMLOG_ALLOCATE3(     X, Y, Z ) omp_set_lock(    &X.m_MemLog.m_pMemlogOMPLock );    X.m_MemLog.m_oaMemLogSlots[ PK_MEMLOG_ ## Y ]->Allocate( Z ); omp_unset_lock(    &X.m_MemLog.m_pMemlogOMPLock );
		#define PK_MEMLOG_FREE3(         X, Y, Z ) omp_set_lock(    &X.m_MemLog.m_pMemlogOMPLock );    X.m_MemLog.m_oaMemLogSlots[ PK_MEMLOG_ ## Y ]->Free(     Z ); omp_unset_lock(    &X.m_MemLog.m_pMemlogOMPLock );
		#define PK_MEMLOG_ALLOCATE_VAR3( X, Y, Z ) omp_set_lock(    &X.m_MemLog.m_pMemlogOMPLock );    X.m_MemLog.m_oaMemLogSlots[               Y ]->Allocate( Z ); omp_unset_lock(    &X.m_MemLog.m_pMemlogOMPLock );
		#define PK_MEMLOG_FREE_VAR3(     X, Y, Z ) omp_set_lock(    &X.m_MemLog.m_pMemlogOMPLock );    X.m_MemLog.m_oaMemLogSlots[               Y ]->Free(     Z ); omp_unset_lock(    &X.m_MemLog.m_pMemlogOMPLock );
	#else
		#define PK_MEMLOG_ALLOCATE(      X, Y ) m_IN.m_MemLog.m_oaMemLogSlots[ PK_MEMLOG_ ## X ]->Allocate( Y );
		#define PK_MEMLOG_FREE(          X, Y ) m_IN.m_MemLog.m_oaMemLogSlots[ PK_MEMLOG_ ## X ]->Free(     Y );
		#define PK_MEMLOG_ALLOCATE_VAR(  X, Y ) m_IN.m_MemLog.m_oaMemLogSlots[               X ]->Allocate( Y );
		#define PK_MEMLOG_FREE_VAR(      X, Y ) m_IN.m_MemLog.m_oaMemLogSlots[               X ]->Free(     Y );
		#define PK_MEMLOG_ALLOCATE3(     X, Y, Z ) X.m_MemLog.m_oaMemLogSlots[ PK_MEMLOG_ ## Y ]->Allocate( Z );
		#define PK_MEMLOG_FREE3(         X, Y, Z ) X.m_MemLog.m_oaMemLogSlots[ PK_MEMLOG_ ## Y ]->Free(     Z );
		#define PK_MEMLOG_ALLOCATE_VAR3( X, Y, Z ) X.m_MemLog.m_oaMemLogSlots[               Y ]->Allocate( Z );
		#define PK_MEMLOG_FREE_VAR3(     X, Y, Z ) X.m_MemLog.m_oaMemLogSlots[               Y ]->Free(     Z );
	#endif
#else
	#define PK_MEMLOG_ALLOCATE(      X, Y )
	#define PK_MEMLOG_FREE(          X, Y ) 
	#define PK_MEMLOG_ALLOCATE_VAR(  X, Y )
	#define PK_MEMLOG_FREE_VAR(      X, Y )
	#define PK_MEMLOG_ALLOCATE3(     X, Y, Z )
	#define PK_MEMLOG_FREE3(         X, Y, Z ) 
	#define PK_MEMLOG_ALLOCATE_VAR3( X, Y, Z )
	#define PK_MEMLOG_FREE_VAR3(     X, Y, Z )
#endif




#endif



