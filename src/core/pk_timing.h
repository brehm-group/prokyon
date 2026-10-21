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


#ifndef INC__PK_TIMING_H
#define INC__PK_TIMING_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"

#include <string>
#include <vector>
#include <time.h>




class CPKInstance;



// The individual timers

#define PK_TIMER_ALL                                  0

#define PK_TIMER_ReadXYZ                              1

#define PK_TIMER_XFLARE_ML_AddTrainingStructure       2
#define PK_TIMER_XFLARE_ML_PredictStructure           3
#define PK_TIMER_XFLARE_ML_UpdateModel                4
#define PK_TIMER_XFLARE_ML_WriteRestartData           5
#define PK_TIMER_XFLARE_ML_ReadRestartFile            6
#define PK_TIMER_XFLARE_ML_ReadTrajectory             7
#define PK_TIMER_XFLARE_ML_ReadXYZ                    8
#define PK_TIMER_XFLARE_ML_ExportClusters             9

#define PK_TIMER_XFLARE_B1_compute_b1                15
#define PK_TIMER_XFLARE_B1_compute_struc             16
#define PK_TIMER_XFLARE_B1_compute_force_dot         17
#define PK_TIMER_XFLARE_B1_compute_force_dervs       18

#define PK_TIMER_XFLARE_B2_single_bond_mul_cut       20
#define PK_TIMER_XFLARE_B2_compute_b2                21
#define PK_TIMER_XFLARE_B2_compute_struc             22
#define PK_TIMER_XFLARE_B2_compute_force_dot         23
#define PK_TIMER_XFLARE_B2_compute_force_dervs       24

#define PK_TIMER_XFLARE_B2_Norm_comp_b2_norm         25
#define PK_TIMER_XFLARE_B2_Norm_compute_struc        26
#define PK_TIMER_XFLARE_B2_Norm_comp_force_dot       27
#define PK_TIMER_XFLARE_B2_Norm_comp_force_dervs     28

#define PK_TIMER_XFLARE_B2_Simple_comp_b2_simple     30
#define PK_TIMER_XFLARE_B2_Simple_compute_struc      31
#define PK_TIMER_XFLARE_B2_Simple_comp_force_dot     32
#define PK_TIMER_XFLARE_B2_Simple_comp_force_dervs   33

#define PK_TIMER_XFLARE_B3_single_bond_mul_cut       35
#define PK_TIMER_XFLARE_B3_compute_b3                36
#define PK_TIMER_XFLARE_B3_compute_struc             37
#define PK_TIMER_XFLARE_B3_compute_force_dot         38
#define PK_TIMER_XFLARE_B3_compute_force_dervs       39

#define PK_TIMER_XFLARE_calculate_radial             40
#define PK_TIMER_XFLARE_get_Y                        41
#define PK_TIMER_XFLARE_get_complex_Y                42
#define PK_TIMER_XFLARE_compute_neighbors            43

#define PK_TIMER_XFLARE_predict_mean                 50
#define PK_TIMER_XFLARE_predict_local_uncert         51
#define PK_TIMER_XFLARE_predict_SOR                  52
#define PK_TIMER_XFLARE_predict_multiple             53
#define PK_TIMER_XFLARE_predict_DTC                  54
#define PK_TIMER_XFLARE_compute_lkh_stable           55
#define PK_TIMER_XFLARE_compute_lkh_grad_stable      56
#define PK_TIMER_XFLARE_update_Kuu                   57
#define PK_TIMER_XFLARE_update_Kuf                   58
#define PK_TIMER_XFLARE_add_training_structure       59
#define PK_TIMER_XFLARE_stack_Kuu                    60
#define PK_TIMER_XFLARE_stack_Kuf                    61
#define PK_TIMER_XFLARE_add_specific_envs            62
#define PK_TIMER_XFLARE_add_all_envs                 63
#define PK_TIMER_XFLARE_add_uncertain_envs           64
#define PK_TIMER_XFLARE_add_random_envs              65
#define PK_TIMER_XFLARE_add_mix_envs                 66
#define PK_TIMER_XFLARE_update_matrices_QR           67
#define PK_TIMER_XFLARE_STRUCT_constructor           68
#define PK_TIMER_XFLARE_CUR_K                        69

#define PK_TIMER_XFLARE_KERNEL_NDP_envs_envs         75
#define PK_TIMER_XFLARE_KERNEL_NDP_envs_struc        76
#define PK_TIMER_XFLARE_KERNEL_NDP_struc_struc       77
#define PK_TIMER_XFLARE_KERNEL_NDP_self_k_struc      78

#define PK_TIMER_XFLARE_KERNEL_ICM_envs_envs         80
#define PK_TIMER_XFLARE_KERNEL_ICM_envs_struc        81
#define PK_TIMER_XFLARE_KERNEL_ICM_struc_struc       82
#define PK_TIMER_XFLARE_KERNEL_ICM_self_k_struc      83

#define PK_TIMER_XFLARE_KERNEL_SE_envs_envs          85
#define PK_TIMER_XFLARE_KERNEL_SE_envs_struc         86
#define PK_TIMER_XFLARE_KERNEL_SE_struc_struc        87
#define PK_TIMER_XFLARE_KERNEL_SE_self_k_struc       88

#define PK_TIMER_LINALG_Mat_Mat_Mul                  90
#define PK_TIMER_LINALG_Mat_Vec_Mul                  91
#define PK_TIMER_LINALG_DotP                         92
#define PK_TIMER_LINALG_AssignBlock                  93
#define PK_TIMER_LINALG_AddBlock                     94
#define PK_TIMER_LINALG_QR                           95
#define PK_TIMER_LINALG_Cholesky                     96
#define PK_TIMER_LINALG_SelfAdjointEigenSolver       97
#define PK_TIMER_LINALG_DiagInverse                  98
#define PK_TIMER_LINALG_SeqDiscard                   99

// End for the individual timers





class CPKTimerSlot;






class CPKTimerEngine {
public:

	explicit CPKTimerEngine( CPKInstance & inst );


	// Avoid copies: Delete copy constructor and assignment operator
	CPKTimerEngine( const CPKTimerEngine & ) = delete;
	CPKTimerEngine & operator = ( const CPKTimerEngine & ) = delete;


	void Initialize();


	void Report();


	void HRTimer_Init();


	double HRTimer_QueryResolution();


	double HRTimer_Get();


	void AddTimerSlot( const char *name, int id );


	CPKInstance & m_IN;

	std::vector<CPKTimerSlot*> m_oaTimerSlots;

	#ifdef PK_TIMING_SELF_TIME
		std::vector<CPKTimerSlot*> m_oaTimerSlotStack;
	#endif

};




class CPKTimerSlot {
public:

	CPKTimerSlot( CPKTimerEngine & eng ) : m_Engine( eng ), m_iID( -1 ), m_iCounter( 0 ), m_fTime( 0 ), m_fCPUTime( 0 )
		#ifdef PK_TIMING_SELF_TIME
			, m_fSelfMin( 1.0e30 ), m_fSelfMax( 0 ), m_fSelfCPUMin( 1.0e30 ), m_fSelfCPUMax( 0 )
		#endif
	{
	}


	void Start() {
		m_fTempStartTime = m_Engine.HRTimer_Get();
		m_fTempStartCPUTime = (double)clock()/CLOCKS_PER_SEC;
		#ifdef PK_TIMING_SELF_TIME
			m_fTempSubTime = 0;
			m_fTempSubCPUTime = 0;
			m_Engine.m_oaTimerSlotStack.push_back( this );
		#endif
	}


	void Stop() {
		const double t = m_Engine.HRTimer_Get() - m_fTempStartTime;
		m_fTime += t;
		const double tc = (double)clock()/CLOCKS_PER_SEC-m_fTempStartCPUTime;
		m_fCPUTime += tc;
		m_iCounter++;

		#ifdef PK_TIMING_SELF_TIME

			{
				const double t2 = t - m_fTempSubTime; 
				m_fSelfTime += t2;
				const double t2c = tc - m_fTempSubCPUTime; 
				m_fSelfCPUTime += t2c;
				if (t2 > m_fSelfMax)
					m_fSelfMax = t2;
				if (t2 < m_fSelfMin)
					m_fSelfMin = t2;

				if (t2c > m_fSelfCPUMax)
					m_fSelfCPUMax = t2c;
				if (t2c < m_fSelfCPUMin)
					m_fSelfCPUMin = t2c;

				if (m_Engine.m_oaTimerSlotStack.size() == 0) {
					pkprintf_err( "\nCPKTimerSlot::Stop(): Error: Stack is empty.\n\n" );
					PKABORT;
				}
				if (m_Engine.m_oaTimerSlotStack.back()->m_iID != m_iID) {
					pkprintf_err( "\nCPKTimerSlot::Stop(): Error: Stack ID mismatch, stop %s != stack %s.\n\n",
						m_sName.c_str(), m_Engine.m_oaTimerSlotStack.back()->m_sName.c_str() );
					PKABORT;
				}
				m_Engine.m_oaTimerSlotStack.pop_back();
				if (m_Engine.m_oaTimerSlotStack.size() != 0) {
					m_Engine.m_oaTimerSlotStack.back()->m_fTempSubTime += t;
					m_Engine.m_oaTimerSlotStack.back()->m_fTempSubCPUTime += tc;
				}
			}

/*			const double t2 = t - m_fTempSubTime; 
			m_fSelfTime += t2;
			if (t2 > m_fSelfMax)
				m_fSelfMax = t2;
			if (t2 < m_fSelfMin)
				m_fSelfMin = t2;
			if (g_oaPKTimerSlotStack.size() == 0) {
				pkprintf_err( "\nCPKTimerSlot::Stop(): Error: Stack is empty.\n\n" );
				PKABORT;
			}
			if (g_oaPKTimerSlotStack.back()->m_iID != m_iID) {
				pkprintf_err( "\nCPKTimerSlot::Stop(): Error: Stack ID mismatch, stop %s != stack %s.\n\n",
					m_sName.c_str(), g_oaPKTimerSlotStack.back()->m_sName.c_str() );
				PKABORT;
			}
			g_oaPKTimerSlotStack.pop_back();
			if (g_oaPKTimerSlotStack.size() != 0)
				g_oaPKTimerSlotStack.back()->m_fTempSubTime += t;*/

		#endif
	}


	CPKTimerEngine & m_Engine;
	std::string m_sName;
	int m_iID;
	int m_iCounter;
	double m_fTime;
	double m_fCPUTime;
	double m_fTempStartTime;
	double m_fTempStartCPUTime;

	#ifdef PK_TIMING_SELF_TIME
		double m_fSelfTime;
		double m_fSelfMin;
		double m_fSelfMax;
		double m_fTempSubTime;
		double m_fSelfCPUTime;
		double m_fSelfCPUMin;
		double m_fSelfCPUMax;
		double m_fTempSubCPUTime;
	#endif
};






#if defined(PK_TIMING_LEVEL) && (PK_TIMING_LEVEL >= 1)
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		#define PK_TIMER_START_1(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
		#define PK_TIMER_STOP_1(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); }
		#define PK_TIMER_START_1B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
		#define PK_TIMER_STOP_1B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); }
	#else
		#define PK_TIMER_START_1(  X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();
		#define PK_TIMER_STOP_1(   X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();
		#define PK_TIMER_START_1B( X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();
		#define PK_TIMER_STOP_1B(  X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();
	#endif
#else
	#define PK_TIMER_START_1(  X )
	#define PK_TIMER_STOP_1(   X )
	#define PK_TIMER_START_1B( X, Y )
	#define PK_TIMER_STOP_1B(  X, Y )
#endif



#if defined(PK_TIMING_LEVEL) && (PK_TIMING_LEVEL >= 2)
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		#define PK_TIMER_START_2(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
		#define PK_TIMER_STOP_2(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); }
		#define PK_TIMER_START_2B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
		#define PK_TIMER_STOP_2B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); }
	#else
		#define PK_TIMER_START_2(  X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();
		#define PK_TIMER_STOP_2(   X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();
		#define PK_TIMER_START_2B( X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();
		#define PK_TIMER_STOP_2B(  X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();
	#endif
#else
	#define PK_TIMER_START_2(  X )
	#define PK_TIMER_STOP_2(   X )
	#define PK_TIMER_START_2B( X, Y )
	#define PK_TIMER_STOP_2B(  X, Y )
#endif



#if defined(PK_TIMING_LEVEL) && (PK_TIMING_LEVEL >= 3)
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		#define PK_TIMER_START_3(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
		#define PK_TIMER_STOP_3(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); }
		#define PK_TIMER_START_3B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
		#define PK_TIMER_STOP_3B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); }
	#else
		#define PK_TIMER_START_3(  X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();
		#define PK_TIMER_STOP_3(   X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();
		#define PK_TIMER_START_3B( X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();
		#define PK_TIMER_STOP_3B(  X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();
	#endif
#else
	#define PK_TIMER_START_3(  X )
	#define PK_TIMER_STOP_3(   X )
	#define PK_TIMER_START_3B( X, Y )
	#define PK_TIMER_STOP_3B(  X, Y )
#endif



#if defined(PK_TIMING_LEVEL) && (PK_TIMING_LEVEL >= 4)
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		#define PK_TIMER_START_4(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
		#define PK_TIMER_STOP_4(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); }
		#define PK_TIMER_START_4B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
		#define PK_TIMER_STOP_4B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); }
	#else
		#define PK_TIMER_START_4(  X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();
		#define PK_TIMER_STOP_4(   X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();
		#define PK_TIMER_START_4B( X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();
		#define PK_TIMER_STOP_4B(  X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();
	#endif
#else
	#define PK_TIMER_START_4(  X )
	#define PK_TIMER_STOP_4(   X )
	#define PK_TIMER_START_4B( X, Y )
	#define PK_TIMER_STOP_4B(  X, Y )
#endif




#endif


