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


#ifndef INC__PK_TIMING_H
#define INC__PK_TIMING_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"

#include <string>
#include <vector>
#include <time.h>




class CPKInstance;



// The individual timers.
// Any gap between subsequent numbers prints an empty line in the output.

#define PK_TIMER_ALL                                    0

// Number gap here

#define PK_TIMER_IN_ReadXYZ                             2
#define PK_TIMER_IN_NextSnapshot                        3
#define PK_TIMER_IN_ReceiveCanPredict                   4
#define PK_TIMER_IN_Predict                             5
#define PK_TIMER_IN_LoadSnapshot                        6
#define PK_TIMER_IN_TrainOnSnapshot                     7

// Number gap here

#define PK_TIMER_XFLARE_ML_AddTrainingStructure        12
#define PK_TIMER_XFLARE_ML_AddEnvironments             13
#define PK_TIMER_XFLARE_ML_UpdateModel                 14
#define PK_TIMER_XFLARE_ML_OptimizeHyps                15
#define PK_TIMER_XFLARE_ML_Predict                     16
#define PK_TIMER_XFLARE_ML_ReadXYZ                     17
#define PK_TIMER_XFLARE_ML_ReadTrajectory              18
#define PK_TIMER_XFLARE_ML_ExportClusters              19
#define PK_TIMER_XFLARE_ML_WriteRestartData            20
#define PK_TIMER_XFLARE_ML_ReadRestartFile             21
#define PK_TIMER_XFLARE_ML_WriteStateFile              22
#define PK_TIMER_XFLARE_ML_ReadStateFile               23
#define PK_TIMER_XFLARE_ML_RestoreState                24
#define PK_TIMER_XFLARE_ML_ComputeZBL                  25
#define PK_TIMER_XFLARE_ML_ComputeClosestDist          26

// Number gap here

#define PK_TIMER_XFLARE_B1_compute_b1                  30
#define PK_TIMER_XFLARE_B1_compute_struc               31
#define PK_TIMER_XFLARE_B1_compute_force_dot           32
#define PK_TIMER_XFLARE_B1_compute_force_dervs         33

#define PK_TIMER_XFLARE_B2_single_bond_mul_cut         34
#define PK_TIMER_XFLARE_B2_compute_b2                  35
#define PK_TIMER_XFLARE_B2_compute_struc               36
#define PK_TIMER_XFLARE_B2_compute_force_dot           37
#define PK_TIMER_XFLARE_B2_compute_force_dervs         38

#define PK_TIMER_XFLARE_B2_Norm_comp_b2_norm           39
#define PK_TIMER_XFLARE_B2_Norm_compute_struc          40
#define PK_TIMER_XFLARE_B2_Norm_comp_force_dot         41
#define PK_TIMER_XFLARE_B2_Norm_comp_force_dervs       42

#define PK_TIMER_XFLARE_B2_Simple_comp_b2_simple       43
#define PK_TIMER_XFLARE_B2_Simple_compute_struc        44
#define PK_TIMER_XFLARE_B2_Simple_comp_force_dot       45
#define PK_TIMER_XFLARE_B2_Simple_comp_force_dervs     46

#define PK_TIMER_XFLARE_B3_single_bond_mul_cut         47
#define PK_TIMER_XFLARE_B3_compute_b3                  48
#define PK_TIMER_XFLARE_B3_compute_struc               49
#define PK_TIMER_XFLARE_B3_compute_force_dot           50
#define PK_TIMER_XFLARE_B3_compute_force_dervs         51

// Number gap here

#define PK_TIMER_XFLARE_STRUCT_constructor             60
#define PK_TIMER_XFLARE_compute_neighbors              61
#define PK_TIMER_XFLARE_calculate_radial               62
#define PK_TIMER_XFLARE_get_Y                          63
#define PK_TIMER_XFLARE_get_complex_Y                  64
#define PK_TIMER_XFLARE_add_training_structure         65
#define PK_TIMER_XFLARE_add_all_envs                   66
#define PK_TIMER_XFLARE_add_specific_envs              67
#define PK_TIMER_XFLARE_add_uncertain_envs             68
#define PK_TIMER_XFLARE_add_mix_envs                   69
#define PK_TIMER_XFLARE_add_random_envs                70
#define PK_TIMER_XFLARE_CUR_K                          71
#define PK_TIMER_XFLARE_cap_frames                     72
#define PK_TIMER_XFLARE_update_Kuu                     73
#define PK_TIMER_XFLARE_update_Kuf                     74
#define PK_TIMER_XFLARE_stack_Kuu                      75
#define PK_TIMER_XFLARE_stack_Kuf                      76
#define PK_TIMER_XFLARE_update_matrices_QR             77
#define PK_TIMER_XFLARE_update_matrices_Cholesky_M     78
#define PK_TIMER_XFLARE_update_matrices_Cholesky       79
#define PK_TIMER_XFLARE_precompute_KnK                 80
#define PK_TIMER_XFLARE_update_KnK                     81
#define PK_TIMER_XFLARE_precompute_C_mat               82
#define PK_TIMER_XFLARE_update_C_mat                   83
#define PK_TIMER_XFLARE_compute_lkh_stable             84
#define PK_TIMER_XFLARE_compute_lkh_grad_stable        85
#define PK_TIMER_XFLARE_predict_mean                   86
#define PK_TIMER_XFLARE_predict_local_uncert           87
#define PK_TIMER_XFLARE_compute_cluster_uncert         88
#define PK_TIMER_XFLARE_predict_SOR                    89
#define PK_TIMER_XFLARE_predict_DTC                    90
#define PK_TIMER_XFLARE_keep_kernel_mat                91
#define PK_TIMER_XFLARE_DESCVALS_CheckLowPrecRange     92
#define PK_TIMER_XFLARE_DESCVALS_SetNormsFromVals      93

// Number gap here

#define PK_TIMER_XFLARE_CLDESC_AddClusters             95
#define PK_TIMER_XFLARE_CLDESC_AddClustersByType       96
#define PK_TIMER_XFLARE_CLDESC_AddAllClusters          97

// Number gap here

#define PK_TIMER_XFLARE_KERNEL_NDP_envs_envs          100
#define PK_TIMER_XFLARE_KERNEL_NDP_envs_struc         101
#define PK_TIMER_XFLARE_KERNEL_NDP_struc_struc        102
#define PK_TIMER_XFLARE_KERNEL_NDP_self_k_struc       103

#define PK_TIMER_XFLARE_KERNEL_ICM_envs_envs          104
#define PK_TIMER_XFLARE_KERNEL_ICM_envs_struc         105
#define PK_TIMER_XFLARE_KERNEL_ICM_struc_struc        106
#define PK_TIMER_XFLARE_KERNEL_ICM_self_k_struc       107

#define PK_TIMER_XFLARE_KERNEL_SE_envs_envs           108
#define PK_TIMER_XFLARE_KERNEL_SE_envs_struc          109
#define PK_TIMER_XFLARE_KERNEL_SE_struc_struc         110
#define PK_TIMER_XFLARE_KERNEL_SE_self_k_struc        111

// Number gap here

#define PK_TIMER_XFLARE_FNDP_BuildLInvCache           120
#define PK_TIMER_XFLARE_FNDP_BuildPredCache_B1        121
#define PK_TIMER_XFLARE_FNDP_BuildPredCache_B2        122
#define PK_TIMER_XFLARE_FNDP_BuildPredCache_B3        123
#define PK_TIMER_XFLARE_FNDP_ComputeDotVals_B1        124
#define PK_TIMER_XFLARE_FNDP_ComputeDotVals_B2        125
#define PK_TIMER_XFLARE_FNDP_ComputeDotVals_B3        126
#define PK_TIMER_XFLARE_FNDP_CompUncFromDots          127
#define PK_TIMER_XFLARE_FNDP_CompUncertainties        128
#define PK_TIMER_XFLARE_FNDP_EnvsStrucPredMean        129
#define PK_TIMER_XFLARE_FNDP_EnvsStruc                130
#define PK_TIMER_XFLARE_FNDP_EnvsStrucAdhoc           131
#define PK_TIMER_XFLARE_FNDP_EnvsStrucAdhoc_Prep      132

// Number gap here

#define PK_TIMER_LINALG_Mat_Mat_Mul                   150
#define PK_TIMER_LINALG_Mat_Vec_Mul                   151
#define PK_TIMER_LINALG_DotP                          152
#define PK_TIMER_LINALG_Form_A_Matrix                 153
#define PK_TIMER_LINALG_Form_M_Matrix                 154
#define PK_TIMER_LINALG_Form_C_Matrix                 155
#define PK_TIMER_LINALG_QR_Stuff                      156
#define PK_TIMER_LINALG_QR_Actual                     157
#define PK_TIMER_LINALG_Cholesky_M_Stuff              158
#define PK_TIMER_LINALG_Cholesky_Stuff                159
#define PK_TIMER_LINALG_Cholesky_Actual               160
#define PK_TIMER_LINALG_Cholesky_Solve                161
#define PK_TIMER_LINALG_SolveLowerTriangular          162
#define PK_TIMER_LINALG_QR_RemoveRows                 163
#define PK_TIMER_LINALG_QR_RemoveRows_Apply           164
#define PK_TIMER_LINALG_SelfAdjointEigenSolver        165
#define PK_TIMER_LINALG_DiagInverse                   166
#define PK_TIMER_LINALG_SeqDiscard                    167
#define PK_TIMER_LINALG_SeqDiscardGroups              168
#define PK_TIMER_LINALG_ToDiagonalMatrix              169
#define PK_TIMER_LINALG_AssignBlock                   170
#define PK_TIMER_LINALG_AddBlock                      171
#define PK_TIMER_LINALG_AddBlocks_Scale               172
#define PK_TIMER_LINALG_Mat_AssignRow                 173
#define PK_TIMER_LINALG_Mat_AssignRows                174
#define PK_TIMER_LINALG_Mat_AppendRows                175
#define PK_TIMER_LINALG_Mat_InsertRows                176
#define PK_TIMER_LINALG_Mat_ReplaceRows               177
#define PK_TIMER_LINALG_Mat_KeepRows                  178
#define PK_TIMER_LINALG_Mat_KeepCols                  179
#define PK_TIMER_LINALG_Mat_KeepRowsCols              180
#define PK_TIMER_LINALG_Mat_InsertRowsCols            181
#define PK_TIMER_LINALG_Mat_Add                       182
#define PK_TIMER_LINALG_Mat_Diff                      183
#define PK_TIMER_LINALG_Mat_Scale                     184
#define PK_TIMER_LINALG_Mat_Transpose                 185
#define PK_TIMER_LINALG_Mat_Inverse                   186
#define PK_TIMER_LINALG_Mat_Identity                  187
#define PK_TIMER_LINALG_Mat_Constant                  188
#define PK_TIMER_LINALG_Mat_Zero                      189
#define PK_TIMER_LINALG_Mat_ZeroFill                  190
#define PK_TIMER_LINALG_Mat_Unset                     191
#define PK_TIMER_LINALG_Mat_Construct                 192
#define PK_TIMER_LINALG_Mat_Destruct                  193
#define PK_TIMER_LINALG_Mat_CopyConstruct             194
#define PK_TIMER_LINALG_Mat_Assign                    195
#define PK_TIMER_LINALG_Mat_Resize                    196
#define PK_TIMER_LINALG_Mat_ConsResize                197
#define PK_TIMER_LINALG_Mat_HasNonFinite              198
#define PK_TIMER_LINALG_Mat_ToMatrixD                 199

// End for the individual timers





class CPKTimerSlot;






class CPKTimerEngine {
public:

	friend class CPKTimerSlot;

	explicit CPKTimerEngine( CPKInstance & inst );


	~CPKTimerEngine();


	// Avoid copies: Delete copy constructor and assignment operator
	CPKTimerEngine( const CPKTimerEngine & ) = delete;
	CPKTimerEngine & operator = ( const CPKTimerEngine & ) = delete;


	void Initialize( bool active=true );


	void Report();


	void HRTimer_Init();


	double HRTimer_QueryResolution();


	double HRTimer_Get();


	void AddTimerSlot( const char *name, int id );


	void ActivateAllTimers();


	void DeactivateAllTimers();


	CPKInstance & m_IN;

	std::vector<CPKTimerSlot*> m_oaTimerSlots;

	#ifdef PK_TIMING_SELF_TIME
		std::vector<CPKTimerSlot*> m_oaTimerSlotStack;
	#endif


private:
	bool m_bTimersActive;

};




class CPKTimerSlot {
public:

	CPKTimerSlot( CPKTimerEngine & eng ) : m_Engine( eng ), m_iID( -1 ), m_iCounter( 0 ), m_fTime( 0.0 ), m_fCPUTime( 0.0 ),
		m_fTempStartTime( 0.0 ), m_fTempStartCPUTime( 0.0 )
		#ifdef PK_TIMING_SELF_TIME
			, m_fSelfTime( 0.0 ), m_fSelfMin( 1.0e30 ), m_fSelfMax( 0.0 ), m_fTempSubTime( 0.0 ), m_fSelfCPUTime( 0.0 ),
			m_fSelfCPUMin( 1.0e30 ), m_fSelfCPUMax( 0.0 ), m_fTempSubCPUTime( 0.0 )
		#endif
	{
	}


	void Start() {
		if (!m_Engine.m_bTimersActive)
			return;
		m_fTempStartTime = m_Engine.HRTimer_Get();
		m_fTempStartCPUTime = (double)clock()/CLOCKS_PER_SEC;
		#ifdef PK_TIMING_SELF_TIME
			m_fTempSubTime = 0;
			m_fTempSubCPUTime = 0;
			m_Engine.m_oaTimerSlotStack.push_back( this );
		#endif
	}


	void Stop() {
		if (!m_Engine.m_bTimersActive)
			return;
		const double t = m_Engine.HRTimer_Get() - m_fTempStartTime;
		const double tc = (double)clock()/CLOCKS_PER_SEC-m_fTempStartCPUTime;
		m_fTime += t;
		m_fCPUTime += tc;
		m_iCounter++;

		#ifdef PK_TIMING_SELF_TIME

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

		#endif
	}


	CPKTimerEngine & m_Engine;
	std::string m_sName;
	int m_iID;
	PK_UINT_TYPE m_iCounter;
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
	#ifdef PK_TIMING_SECOND_TIMER
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			#define PK_TIMER_START_1(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.ActivateAllTimers();                      m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_1(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();	m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.DeactivateAllTimers();                     }
			#define PK_TIMER_START_1B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)    X.m_SecondTimer.ActivateAllTimers();                         X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_1B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();	X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)       X.m_SecondTimer.DeactivateAllTimers();                     }
		#else
			#define PK_TIMER_START_1(  X )    { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.ActivateAllTimers();                      m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_1(   X )    { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();	m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.DeactivateAllTimers();                     }
			#define PK_TIMER_START_1B( X, Y ) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)    X.m_SecondTimer.ActivateAllTimers();                         X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_1B(  X, Y ) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();	X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)       X.m_SecondTimer.DeactivateAllTimers();                     }
		#endif
	#else
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			#define PK_TIMER_START_1(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_1(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();  }
			#define PK_TIMER_START_1B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_1B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();  }
		#else
			#define PK_TIMER_START_1(  X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();
			#define PK_TIMER_STOP_1(   X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();
			#define PK_TIMER_START_1B( X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();
			#define PK_TIMER_STOP_1B(  X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();
		#endif
	#endif
#else
	#define PK_TIMER_START_1(  X )
	#define PK_TIMER_STOP_1(   X )
	#define PK_TIMER_START_1B( X, Y )
	#define PK_TIMER_STOP_1B(  X, Y )
#endif



#if defined(PK_TIMING_LEVEL) && (PK_TIMING_LEVEL >= 2)
	#ifdef PK_TIMING_SECOND_TIMER
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			#define PK_TIMER_START_2(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.ActivateAllTimers();                      m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_2(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();	m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.DeactivateAllTimers();                     }
			#define PK_TIMER_START_2B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)    X.m_SecondTimer.ActivateAllTimers();                         X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_2B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();	X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)       X.m_SecondTimer.DeactivateAllTimers();                     }
		#else
			#define PK_TIMER_START_2(  X )    { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.ActivateAllTimers();                      m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_2(   X )    { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();	m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.DeactivateAllTimers();                     }
			#define PK_TIMER_START_2B( X, Y ) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)    X.m_SecondTimer.ActivateAllTimers();                         X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_2B(  X, Y ) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();	X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)       X.m_SecondTimer.DeactivateAllTimers();                     }
		#endif
	#else
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			#define PK_TIMER_START_2(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_2(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();  }
			#define PK_TIMER_START_2B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_2B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();  }
		#else
			#define PK_TIMER_START_2(  X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();
			#define PK_TIMER_STOP_2(   X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();
			#define PK_TIMER_START_2B( X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();
			#define PK_TIMER_STOP_2B(  X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();
		#endif
	#endif
#else
	#define PK_TIMER_START_2(  X )
	#define PK_TIMER_STOP_2(   X )
	#define PK_TIMER_START_2B( X, Y )
	#define PK_TIMER_STOP_2B(  X, Y )
#endif



#if defined(PK_TIMING_LEVEL) && (PK_TIMING_LEVEL >= 3)
	#ifdef PK_TIMING_SECOND_TIMER
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			#define PK_TIMER_START_3(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.ActivateAllTimers();                      m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_3(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();	m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.DeactivateAllTimers();                     }
			#define PK_TIMER_START_3B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)    X.m_SecondTimer.ActivateAllTimers();                         X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_3B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();	X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)       X.m_SecondTimer.DeactivateAllTimers();                     }
		#else
			#define PK_TIMER_START_3(  X )    { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.ActivateAllTimers();                      m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_3(   X )    { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();	m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.DeactivateAllTimers();                     }
			#define PK_TIMER_START_3B( X, Y ) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)    X.m_SecondTimer.ActivateAllTimers();                         X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_3B(  X, Y ) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();	X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)       X.m_SecondTimer.DeactivateAllTimers();                     }
		#endif
	#else
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			#define PK_TIMER_START_3(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_3(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();  }
			#define PK_TIMER_START_3B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_3B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();  }
		#else
			#define PK_TIMER_START_3(  X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();
			#define PK_TIMER_STOP_3(   X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();
			#define PK_TIMER_START_3B( X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();
			#define PK_TIMER_STOP_3B(  X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();
		#endif
	#endif
#else
	#define PK_TIMER_START_3(  X )
	#define PK_TIMER_STOP_3(   X )
	#define PK_TIMER_START_3B( X, Y )
	#define PK_TIMER_STOP_3B(  X, Y )
#endif



#if defined(PK_TIMING_LEVEL) && (PK_TIMING_LEVEL >= 4)
	#ifdef PK_TIMING_SECOND_TIMER
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			#define PK_TIMER_START_4(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.ActivateAllTimers();                      m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_4(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();	m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.DeactivateAllTimers();                     }
			#define PK_TIMER_START_4B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)    X.m_SecondTimer.ActivateAllTimers();                         X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_4B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();	X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)       X.m_SecondTimer.DeactivateAllTimers();                     }
		#else
			#define PK_TIMER_START_4(  X )    { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.ActivateAllTimers();                      m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_4(   X )    { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();	m_IN.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## X) m_IN.m_SecondTimer.DeactivateAllTimers();                     }
			#define PK_TIMER_START_4B( X, Y ) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();	if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)    X.m_SecondTimer.ActivateAllTimers();                         X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_4B(  X, Y ) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();	X.m_SecondTimer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop(); if (PK_TIMING_SECOND_TIMER == PK_TIMER_ ## Y)       X.m_SecondTimer.DeactivateAllTimers();                     }
		#endif
	#else
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			#define PK_TIMER_START_4(  X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start(); }
			#define PK_TIMER_STOP_4(   X )    if (omp_get_thread_num() == 0) { m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();  }
			#define PK_TIMER_START_4B( X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start(); }
			#define PK_TIMER_STOP_4B(  X, Y ) if (omp_get_thread_num() == 0) {    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();  }
		#else
			#define PK_TIMER_START_4(  X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Start();
			#define PK_TIMER_STOP_4(   X )    m_IN.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## X ]->Stop();
			#define PK_TIMER_START_4B( X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Start();
			#define PK_TIMER_STOP_4B(  X, Y )    X.m_Timer.m_oaTimerSlots[ PK_TIMER_ ## Y ]->Stop();
		#endif
	#endif
#else
	#define PK_TIMER_START_4(  X )
	#define PK_TIMER_STOP_4(   X )
	#define PK_TIMER_START_4B( X, Y )
	#define PK_TIMER_STOP_4B(  X, Y )
#endif




#endif


