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


const char *GetRevisionInfo_pk_timing( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_timing() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_timing.h"

#include "pk_tools.h"
#include "pk_instance.h"





CPKTimerEngine::CPKTimerEngine( CPKInstance & inst ) : m_IN( inst ), m_bTimersActive( true ) {
}




CPKTimerEngine::~CPKTimerEngine() {

	// Unused timer IDs are NULL
	for (int z=0;z<(int)m_oaTimerSlots.size();z++)
		delete m_oaTimerSlots[ z ];
}




void CPKTimerEngine::AddTimerSlot( const char *name, int id ) {

	CPKTimerSlot *t;

	t = new CPKTimerSlot( *this );
	t->m_iID = id;
	t->m_sName = name;

	if ((int)m_oaTimerSlots.size() <= id)
		m_oaTimerSlots.resize( id+1 );

	m_oaTimerSlots[ id ] = t;
}




#define ADD_TIMER( X ) AddTimerSlot( TOSTRING(X), PK_TIMER_ ## X );




void CPKTimerEngine::Initialize( bool active ) {

	m_bTimersActive = active;

	HRTimer_Init();

	ADD_TIMER( ALL                                 );


	ADD_TIMER( IN_ReadXYZ                          );
	ADD_TIMER( IN_NextSnapshot                     );
	ADD_TIMER( IN_ReceiveCanPredict                );
	ADD_TIMER( IN_Predict                          );
	ADD_TIMER( IN_LoadSnapshot                     );
	ADD_TIMER( IN_TrainOnSnapshot                  );


	ADD_TIMER( XFLARE_ML_AddTrainingStructure      );
	ADD_TIMER( XFLARE_ML_AddEnvironments           );
	ADD_TIMER( XFLARE_ML_UpdateModel               );
	ADD_TIMER( XFLARE_ML_OptimizeHyps              );
	ADD_TIMER( XFLARE_ML_Predict                   );
	ADD_TIMER( XFLARE_ML_ReadXYZ                   );
	ADD_TIMER( XFLARE_ML_ReadTrajectory            );
	ADD_TIMER( XFLARE_ML_ExportClusters            );
	ADD_TIMER( XFLARE_ML_WriteRestartData          );
	ADD_TIMER( XFLARE_ML_ReadRestartFile           );
	ADD_TIMER( XFLARE_ML_WriteStateFile            );
	ADD_TIMER( XFLARE_ML_ReadStateFile             );
	ADD_TIMER( XFLARE_ML_RestoreState              );
	ADD_TIMER( XFLARE_ML_ComputeZBL                );
	ADD_TIMER( XFLARE_ML_ComputeClosestDist        );


	ADD_TIMER( XFLARE_B1_compute_b1                );
	ADD_TIMER( XFLARE_B1_compute_struc             );
	ADD_TIMER( XFLARE_B1_compute_force_dot         );
	ADD_TIMER( XFLARE_B1_compute_force_dervs       );

	ADD_TIMER( XFLARE_B2_single_bond_mul_cut       );
	ADD_TIMER( XFLARE_B2_compute_b2                );
	ADD_TIMER( XFLARE_B2_compute_struc             );
	ADD_TIMER( XFLARE_B2_compute_force_dot         );
	ADD_TIMER( XFLARE_B2_compute_force_dervs       );

	ADD_TIMER( XFLARE_B2_Norm_comp_b2_norm         );
	ADD_TIMER( XFLARE_B2_Norm_compute_struc        );
	ADD_TIMER( XFLARE_B2_Norm_comp_force_dot       );
	ADD_TIMER( XFLARE_B2_Norm_comp_force_dervs     );

	ADD_TIMER( XFLARE_B2_Simple_comp_b2_simple     );
	ADD_TIMER( XFLARE_B2_Simple_compute_struc      );
	ADD_TIMER( XFLARE_B2_Simple_comp_force_dot     );
	ADD_TIMER( XFLARE_B2_Simple_comp_force_dervs   );

	ADD_TIMER( XFLARE_B3_single_bond_mul_cut       );
	ADD_TIMER( XFLARE_B3_compute_b3                );
	ADD_TIMER( XFLARE_B3_compute_struc             );
	ADD_TIMER( XFLARE_B3_compute_force_dot         );
	ADD_TIMER( XFLARE_B3_compute_force_dervs       );


	ADD_TIMER( XFLARE_STRUCT_constructor           );
	ADD_TIMER( XFLARE_compute_neighbors            );
	ADD_TIMER( XFLARE_calculate_radial             );
	ADD_TIMER( XFLARE_get_Y                        );
	ADD_TIMER( XFLARE_get_complex_Y                );
	ADD_TIMER( XFLARE_add_training_structure       );
	ADD_TIMER( XFLARE_add_all_envs                 );
	ADD_TIMER( XFLARE_add_specific_envs            );
	ADD_TIMER( XFLARE_add_uncertain_envs           );
	ADD_TIMER( XFLARE_add_mix_envs                 );
	ADD_TIMER( XFLARE_add_random_envs              );
	ADD_TIMER( XFLARE_CUR_K                        );
	ADD_TIMER( XFLARE_cap_frames                   );
	ADD_TIMER( XFLARE_update_Kuu                   );
	ADD_TIMER( XFLARE_update_Kuf                   );
	ADD_TIMER( XFLARE_stack_Kuu                    );
	ADD_TIMER( XFLARE_stack_Kuf                    );
	ADD_TIMER( XFLARE_update_matrices_QR           );
	ADD_TIMER( XFLARE_update_matrices_Cholesky_M   );
	ADD_TIMER( XFLARE_update_matrices_Cholesky     );
	ADD_TIMER( XFLARE_precompute_KnK               );
	ADD_TIMER( XFLARE_update_KnK                   );
	ADD_TIMER( XFLARE_precompute_C_mat             );
	ADD_TIMER( XFLARE_update_C_mat                 );
	ADD_TIMER( XFLARE_compute_lkh_stable           );
	ADD_TIMER( XFLARE_compute_lkh_grad_stable      );
	ADD_TIMER( XFLARE_predict_mean                 );
	ADD_TIMER( XFLARE_predict_local_uncert         );
	ADD_TIMER( XFLARE_compute_cluster_uncert       );
	ADD_TIMER( XFLARE_predict_SOR                  );
	ADD_TIMER( XFLARE_predict_DTC                  );
	ADD_TIMER( XFLARE_keep_kernel_mat              );
	ADD_TIMER( XFLARE_DESCVALS_CheckLowPrecRange   );
	ADD_TIMER( XFLARE_DESCVALS_SetNormsFromVals    );


	ADD_TIMER( XFLARE_CLDESC_AddClusters           );
	ADD_TIMER( XFLARE_CLDESC_AddClustersByType     );
	ADD_TIMER( XFLARE_CLDESC_AddAllClusters        );


	ADD_TIMER( XFLARE_KERNEL_NDP_envs_envs         );
	ADD_TIMER( XFLARE_KERNEL_NDP_envs_struc        );
	ADD_TIMER( XFLARE_KERNEL_NDP_struc_struc       );
	ADD_TIMER( XFLARE_KERNEL_NDP_self_k_struc      );

	ADD_TIMER( XFLARE_KERNEL_ICM_envs_envs         );
	ADD_TIMER( XFLARE_KERNEL_ICM_envs_struc        );
	ADD_TIMER( XFLARE_KERNEL_ICM_struc_struc       );
	ADD_TIMER( XFLARE_KERNEL_ICM_self_k_struc      );

	ADD_TIMER( XFLARE_KERNEL_SE_envs_envs          );
	ADD_TIMER( XFLARE_KERNEL_SE_envs_struc         );
	ADD_TIMER( XFLARE_KERNEL_SE_struc_struc        );
	ADD_TIMER( XFLARE_KERNEL_SE_self_k_struc       );


	ADD_TIMER( XFLARE_FNDP_BuildLInvCache          );
	ADD_TIMER( XFLARE_FNDP_BuildPredCache_B1       );
	ADD_TIMER( XFLARE_FNDP_BuildPredCache_B2       );
	ADD_TIMER( XFLARE_FNDP_BuildPredCache_B3       );
	ADD_TIMER( XFLARE_FNDP_ComputeDotVals_B1       );
	ADD_TIMER( XFLARE_FNDP_ComputeDotVals_B2       );
	ADD_TIMER( XFLARE_FNDP_ComputeDotVals_B3       );
	ADD_TIMER( XFLARE_FNDP_CompUncFromDots         );
	ADD_TIMER( XFLARE_FNDP_CompUncertainties       );
	ADD_TIMER( XFLARE_FNDP_EnvsStrucPredMean       );
	ADD_TIMER( XFLARE_FNDP_EnvsStruc               );
	ADD_TIMER( XFLARE_FNDP_EnvsStrucAdhoc          );
	ADD_TIMER( XFLARE_FNDP_EnvsStrucAdhoc_Prep     );


	ADD_TIMER( LINALG_Mat_Mat_Mul                  );
	ADD_TIMER( LINALG_Mat_Vec_Mul                  );
	ADD_TIMER( LINALG_DotP                         );
	ADD_TIMER( LINALG_Form_A_Matrix                );
	ADD_TIMER( LINALG_Form_M_Matrix                );
	ADD_TIMER( LINALG_Form_C_Matrix                );
	ADD_TIMER( LINALG_QR_Stuff                     );
	ADD_TIMER( LINALG_QR_Actual                    );
	ADD_TIMER( LINALG_Cholesky_M_Stuff             );
	ADD_TIMER( LINALG_Cholesky_Stuff               );
	ADD_TIMER( LINALG_Cholesky_Actual              );
	ADD_TIMER( LINALG_Cholesky_Solve               );
	ADD_TIMER( LINALG_SolveLowerTriangular         );
	ADD_TIMER( LINALG_QR_RemoveRows                );
	ADD_TIMER( LINALG_QR_RemoveRows_Apply          );
	ADD_TIMER( LINALG_SelfAdjointEigenSolver       );
	ADD_TIMER( LINALG_DiagInverse                  );
	ADD_TIMER( LINALG_SeqDiscard                   );
	ADD_TIMER( LINALG_SeqDiscardGroups             );
	ADD_TIMER( LINALG_ToDiagonalMatrix             );
	ADD_TIMER( LINALG_AssignBlock                  );
	ADD_TIMER( LINALG_AddBlock                     );
	ADD_TIMER( LINALG_AddBlocks_Scale              );
	ADD_TIMER( LINALG_Mat_AssignRow                );
	ADD_TIMER( LINALG_Mat_AssignRows               );
	ADD_TIMER( LINALG_Mat_AppendRows               );
	ADD_TIMER( LINALG_Mat_InsertRows               );
	ADD_TIMER( LINALG_Mat_ReplaceRows              );
	ADD_TIMER( LINALG_Mat_KeepRows                 );
	ADD_TIMER( LINALG_Mat_KeepCols                 );
	ADD_TIMER( LINALG_Mat_KeepRowsCols             );
	ADD_TIMER( LINALG_Mat_InsertRowsCols           );
	ADD_TIMER( LINALG_Mat_Add                      );
	ADD_TIMER( LINALG_Mat_Diff                     );
	ADD_TIMER( LINALG_Mat_Scale                    );
	ADD_TIMER( LINALG_Mat_Transpose                );
	ADD_TIMER( LINALG_Mat_Inverse                  );
	ADD_TIMER( LINALG_Mat_Identity                 );
	ADD_TIMER( LINALG_Mat_Constant                 );
	ADD_TIMER( LINALG_Mat_Zero                     );
	ADD_TIMER( LINALG_Mat_ZeroFill                 );
	ADD_TIMER( LINALG_Mat_Unset                    );
	ADD_TIMER( LINALG_Mat_Construct                );
	ADD_TIMER( LINALG_Mat_Destruct                 );
	ADD_TIMER( LINALG_Mat_CopyConstruct            );
	ADD_TIMER( LINALG_Mat_Assign                   );
	ADD_TIMER( LINALG_Mat_Resize                   );
	ADD_TIMER( LINALG_Mat_ConsResize               );
	ADD_TIMER( LINALG_Mat_HasNonFinite             );
	ADD_TIMER( LINALG_Mat_ToMatrixD                );
}




void CPKTimerEngine::Report() {

	int z;
	PK_CONSOLE_COLOR col;
	double ttot;
	bool nl;


	ttot = m_oaTimerSlots[ PK_TIMER_ALL ]->m_fTime;

	m_IN.pkiprintf( PK_COL_WHITE, "\n\n>>>>>>>>>>>> Timing Report >>>>>>>>>>>>\n\n" );

	#ifdef PK_TIMING_SELF_TIME
		if (m_oaTimerSlotStack.size() != 0) {
			m_IN.pkiprintf_warn( "Warning: Timer stack is not empty.\n" );
			for (z=0;z<(int)m_oaTimerSlotStack.size();z++)
				m_IN.pkiprintf( "    %d.) %s\n", z+1, m_oaTimerSlotStack[ z ]->m_sName.c_str() );
			m_IN.pkiprintf( "\n\n" );
		}
	#endif

	#ifdef PK_TIMING_SELF_TIME
		//                 XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXXX  XXXXXXXXXXXXXXX =XXXXXX   XXXXXXX  XXXXXXXXXXXXXXX =XXXXXX   XXXXXXX  XXXXXXXXXXXXX  XXXXXXXXXXXXX
		m_IN.pkiprintf( "  Name                               |        Count |             Total Time | CPU Use |              Self Time | CPU Use |     Self Min |     Self Max\n" );
		m_IN.pkiprintf( " ------------------------------------|--------------|------------------------|---------|------------------------|---------|--------------|--------------\n" );
	#else
		//                 XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXXX  XXXXXXXXXXXXXXX =XXXXXX   XXXXXXX
		m_IN.pkiprintf( "  Name                               |        Count |             Total Time | CPU Use\n" );
		m_IN.pkiprintf( " ------------------------------------|--------------|------------------------|---------\n" );
	#endif

	nl = false;

	for (z=0;z<(int)m_oaTimerSlots.size();z++) {

		if (m_oaTimerSlots[ z ] == NULL) {
			nl = true;
			continue;
		}

		if (m_oaTimerSlots[ z ]->m_iCounter == 0)
			continue;

		// For readability: empty line after each new timer category
		if (nl) {
			nl = false;
			m_IN.pkiprintf( "  %-35s|%13s |%15s  %5s  | %7s", "", "", "", "", "" );
			#ifdef PK_TIMING_SELF_TIME
				m_IN.pkiprintf( " |%15s  %5s  | %7s |%13s |%13s", "", "", "", "", "" );
			#endif
			m_IN.pkiprintf( "\n" );
		}

		// Without self time, color by total time (parents include their children)
		#ifdef PK_TIMING_SELF_TIME
			const double tcol = m_oaTimerSlots[ z ]->m_fSelfTime;
		#else
			const double tcol = m_oaTimerSlots[ z ]->m_fTime;
		#endif

		if (tcol/ttot*100.0 >= 10.0)
			col = PK_COL_RED;
		else if (tcol/ttot*100.0 >= 1.0)
			col = PK_COL_YELLOW;
		else
			col = PK_COL_NORMAL;

		m_IN.pkiprintf( col, "  %-35s", m_oaTimerSlots[ z ]->m_sName.c_str() );
		m_IN.pkiprintf( "|" );
		m_IN.pkiprintf( col, PK_PFN_UI(13), m_oaTimerSlots[ z ]->m_iCounter );
		m_IN.pkiprintf( " |" );
		m_IN.pkiprintf( "%15.7f =%5.1f%%", m_oaTimerSlots[ z ]->m_fTime, m_oaTimerSlots[ z ]->m_fTime/ttot*100.0 );
		m_IN.pkiprintf( " |" );
		double c1 = m_oaTimerSlots[ z ]->m_fCPUTime / m_oaTimerSlots[ z ]->m_fTime;
		if (c1 > 999.999)
			c1 = 999.999;
		m_IN.pkiprintf( " %7.3f", c1 );

		#ifdef PK_TIMING_SELF_TIME
			m_IN.pkiprintf( " |" );
			if ((m_oaTimerSlots[ z ]->m_fSelfTime < 0) || (m_oaTimerSlots[ z ]->m_fSelfTime > 1.0e6)) {
				m_IN.pkiprintf( col, "%15.7f        ", -1.0 );
				m_IN.pkiprintf( " |" );
				m_IN.pkiprintf( col, "%13s", "" );
				m_IN.pkiprintf( " |" );
				m_IN.pkiprintf( col, "%13s", "" );
			} else {
				m_IN.pkiprintf( col, "%15.7f =%5.1f%%", m_oaTimerSlots[ z ]->m_fSelfTime, m_oaTimerSlots[ z ]->m_fSelfTime/ttot*100.0 );
				m_IN.pkiprintf( " |" );
				double c2 = m_oaTimerSlots[ z ]->m_fSelfCPUTime / m_oaTimerSlots[ z ]->m_fSelfTime;
				if (c2 > 999.999)
					c2 = 999.999;
				m_IN.pkiprintf( " %7.3f", c2 );
				m_IN.pkiprintf( " |" );
				if (m_oaTimerSlots[ z ]->m_iCounter > 1)
					m_IN.pkiprintf( col, "%13.7f", m_oaTimerSlots[ z ]->m_fSelfMin );
				else
					m_IN.pkiprintf( col, "%13s", "" );
				m_IN.pkiprintf( " |" );
				if (m_oaTimerSlots[ z ]->m_iCounter > 1)
					m_IN.pkiprintf( col, "%13.7f", m_oaTimerSlots[ z ]->m_fSelfMax );
				else
					m_IN.pkiprintf( col, "%13s", "" );
			}
		#endif

		m_IN.pkiprintf( "\n" );
	}

	#ifdef PK_TIMING_SELF_TIME
		//                 XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXXX  XXXXXXXXXXXXXXX =XXXXXX   XXXXXXX  XXXXXXXXXXXXXXX =XXXXXX   XXXXXXX  XXXXXXXXXXXXX  XXXXXXXXXXXXX
		m_IN.pkiprintf( " ------------------------------------|--------------|------------------------|---------|------------------------|---------|--------------|--------------\n" );
		m_IN.pkiprintf( "  Name                               |        Count |             Total Time | CPU Use |              Self Time | CPU Use |     Self Min |     Self Max\n" );
	#else
		//                 XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXXX  XXXXXXXXXXXXXXX =XXXXXX   XXXXXXX
		m_IN.pkiprintf( " ------------------------------------|--------------|------------------------|---------\n" );
		m_IN.pkiprintf( "  Name                               |        Count |             Total Time | CPU Use\n" );
	#endif

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<<<<<<<<<< Timing Report <<<<<<<<<<<<\n\n" );
}




void CPKTimerEngine::ActivateAllTimers() {

	const bool tb = m_bTimersActive;

	m_bTimersActive = true;

	if (!tb) {
		//PK_TIMER_START_1( ALL );
		#if defined(PK_USE_OMP) && defined(_OPENMP)
			if (omp_get_thread_num() == 0) { m_oaTimerSlots[ PK_TIMER_ALL ]->Start(); }
		#else
			m_oaTimerSlots[ PK_TIMER_ALL ]->Start();
		#endif
	}
}




void CPKTimerEngine::DeactivateAllTimers() {

	if (m_bTimersActive) {
		#ifdef PK_TIMING_LEVEL
			//PK_TIMER_STOP_1( ALL );
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				if (omp_get_thread_num() == 0) {
					m_oaTimerSlots[ PK_TIMER_ALL ]->Stop();
					m_oaTimerSlots[ PK_TIMER_ALL ]->m_iCounter = 0;
				}
			#else
				m_oaTimerSlots[ PK_TIMER_ALL ]->Stop();
				m_oaTimerSlots[ PK_TIMER_ALL ]->m_iCounter = 0;
			#endif
		#endif
	}

	m_bTimersActive = false;
}










// Low-Level part


#include <time.h>

#ifdef _MSC_VER
	#include <windows.h>
#endif



#ifdef _MSC_VER

	LARGE_INTEGER g_iHRTimer_Frequency;
	LARGE_INTEGER g_iHRTimer_T0;

#else

	time_t g_iHRTimer_T0;
	double g_fHRTimer_Frequency;

#endif



void CPKTimerEngine::HRTimer_Init() {

	#ifdef _MSC_VER

		if (::QueryPerformanceFrequency( &g_iHRTimer_Frequency ) == FALSE) {
			m_IN.pkiprintf_err( "\nHRTimer_Init(): Error: Could not query timer frequency.\n\n" );
			PKABORT;
		}

		if (::QueryPerformanceCounter( &g_iHRTimer_T0 ) == FALSE) {
			m_IN.pkiprintf_err( "\nHRTimer_Init(): Error: Could not query timer value.\n\n" );
			PKABORT;
		}

	#else

		struct timespec t, res;

		clock_gettime( CLOCK_MONOTONIC_RAW, &t );

		g_iHRTimer_T0 = t.tv_sec;

		clock_getres( CLOCK_MONOTONIC_RAW, &res );

		g_fHRTimer_Frequency = res.tv_nsec * 1.0e-9;

	#endif
}



double CPKTimerEngine::HRTimer_QueryResolution() {

	#ifdef _MSC_VER

		return 1.0 / (double)g_iHRTimer_Frequency.QuadPart;

	#else

		return g_fHRTimer_Frequency;

	#endif
}



double CPKTimerEngine::HRTimer_Get() {

	#ifdef _MSC_VER

		LARGE_INTEGER t;

		if (::QueryPerformanceCounter( &t ) == FALSE) {
			m_IN.pkiprintf_err( "\nHRTimer_Get(): Error: Could not query timer value.\n\n" );
			PKABORT;
		}

		return (static_cast<double>(t.QuadPart - g_iHRTimer_T0.QuadPart)) / g_iHRTimer_Frequency.QuadPart;

	#else

		struct timespec t;

		clock_gettime( CLOCK_MONOTONIC_RAW, &t );

		return (double)(t.tv_sec - g_iHRTimer_T0) + ((double)t.tv_nsec*1.0e-9);

	#endif
}





