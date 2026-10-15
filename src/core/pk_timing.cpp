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



std::vector<CPKTimerSlot*> g_oaPKTimerSlots;

#ifdef PK_OPT_RS
	std::vector<CPKTimerSlot*> g_oaPKCPUTimerSlots;
#endif

#ifdef PK_TIMING_SELF_TIME
	std::vector<CPKTimerSlot*> g_oaPKTimerSlotStack;
	#ifdef PK_OPT_RS
		std::vector<CPKTimerSlot*> g_oaPKCPUTimerSlotStack;
	#endif
#endif



void AddTimerSlot( const char *name, int id ) {

	CPKTimerSlot *t;

	t = new CPKTimerSlot();
	t->m_iID = id;
	t->m_sName = name;

	if ((int)g_oaPKTimerSlots.size() <= id)
		g_oaPKTimerSlots.resize( id+1 );

	g_oaPKTimerSlots[ id ] = t;
}



#define ADD_TIMER( X ) AddTimerSlot( TOSTRING(X), PK_TIMER_ ## X );




void PK_Timer_Init() {

	HRTimer_Init();

	ADD_TIMER( ALL );

	ADD_TIMER( FLARE_ML_AddTrainingStructure );
	ADD_TIMER( FLARE_ML_PredictStructure );
	ADD_TIMER( FLARE_ML_UpdateModel );
	ADD_TIMER( FLARE_ML_WriteRestartData );
	ADD_TIMER( FLARE_ML_ReadRestartFile );
	ADD_TIMER( FLARE_ML_ReadTrajectory );
	ADD_TIMER( FLARE_ML_ReadXYZ );
	ADD_TIMER( FLARE_ML_ExportClusters );


	ADD_TIMER( FLARE_B1_compute_b1      );
	ADD_TIMER( FLARE_B1_compute_struc   );
	ADD_TIMER( FLARE_B1_compute_force_dot );
	ADD_TIMER( FLARE_B1_compute_force_dervs );

	ADD_TIMER( FLARE_B2_single_bond_mul_cut );
	ADD_TIMER( FLARE_B2_compute_b2      );
	ADD_TIMER( FLARE_B2_compute_struc   );
	ADD_TIMER( FLARE_B2_compute_force_dot );
	ADD_TIMER( FLARE_B2_compute_force_dervs );

	ADD_TIMER( FLARE_B2_Norm_comp_b2_norm      );
	ADD_TIMER( FLARE_B2_Norm_compute_struc   );
	ADD_TIMER( FLARE_B2_Norm_comp_force_dot );
	ADD_TIMER( FLARE_B2_Norm_comp_force_dervs );

	ADD_TIMER( FLARE_B2_Simple_comp_b2_simple      );
	ADD_TIMER( FLARE_B2_Simple_compute_struc   );
	ADD_TIMER( FLARE_B2_Simple_comp_force_dot );
	ADD_TIMER( FLARE_B2_Simple_comp_force_dervs );

	ADD_TIMER( FLARE_B3_single_bond_mul_cut );
	ADD_TIMER( FLARE_B3_compute_b3      );
	ADD_TIMER( FLARE_B3_compute_struc   );
	ADD_TIMER( FLARE_B3_compute_force_dot );
	ADD_TIMER( FLARE_B3_compute_force_dervs );


	ADD_TIMER( FLARE_calculate_radial   );
	ADD_TIMER( FLARE_get_Y              );
	ADD_TIMER( FLARE_get_complex_Y      );
	ADD_TIMER( FLARE_compute_neighbors  );

	ADD_TIMER( FLARE_predict_mean            );
	ADD_TIMER( FLARE_predict_local_uncert    );
	ADD_TIMER( FLARE_predict_SOR             );
	ADD_TIMER( FLARE_predict_multiple        );
	ADD_TIMER( FLARE_predict_DTC             );
	ADD_TIMER( FLARE_compute_lkh_stable      );
	ADD_TIMER( FLARE_compute_lkh_grad_stable );
	ADD_TIMER( FLARE_update_Kuu              );
	ADD_TIMER( FLARE_update_Kuf              );
	ADD_TIMER( FLARE_add_training_structure  );
	ADD_TIMER( FLARE_stack_Kuu               );
	ADD_TIMER( FLARE_stack_Kuf               );
	ADD_TIMER( FLARE_add_specific_envs       );
	ADD_TIMER( FLARE_add_all_envs            );
	ADD_TIMER( FLARE_add_uncertain_envs      );
	ADD_TIMER( FLARE_add_random_envs         );
	ADD_TIMER( FLARE_add_mix_envs            );
	ADD_TIMER( FLARE_update_matrices_QR      );
	ADD_TIMER( FLARE_STRUCT_constructor      );
	ADD_TIMER( FLARE_CUR_K                   );

	ADD_TIMER( FLARE_KERNEL_NDP_envs_envs      );
	ADD_TIMER( FLARE_KERNEL_NDP_envs_struc     );
	ADD_TIMER( FLARE_KERNEL_NDP_struc_struc    );
	ADD_TIMER( FLARE_KERNEL_NDP_self_k_struc   );

	ADD_TIMER( FLARE_KERNEL_ICM_envs_envs      );
	ADD_TIMER( FLARE_KERNEL_ICM_envs_struc     );
	ADD_TIMER( FLARE_KERNEL_ICM_struc_struc    );
	ADD_TIMER( FLARE_KERNEL_ICM_self_k_struc   );

	ADD_TIMER( FLARE_KERNEL_SE_envs_envs      );
	ADD_TIMER( FLARE_KERNEL_SE_envs_struc     );
	ADD_TIMER( FLARE_KERNEL_SE_struc_struc    );
	ADD_TIMER( FLARE_KERNEL_SE_self_k_struc   );

	ADD_TIMER( LINALG_Mat_Mat_Mul );
	ADD_TIMER( LINALG_Mat_Vec_Mul );
	ADD_TIMER( LINALG_DotP        );
	ADD_TIMER( LINALG_AssignBlock );
	ADD_TIMER( LINALG_AddBlock    );
	ADD_TIMER( LINALG_QR          );
	ADD_TIMER( LINALG_Cholesky    );
	ADD_TIMER( LINALG_SelfAdjointEigenSolver );
	ADD_TIMER( LINALG_DiagInverse );
	ADD_TIMER( LINALG_SeqDiscard  );
}




void PK_Timer_Report() {

	int z, ti;
	PK_CONSOLE_COLOR col;
	double ttot;
	bool nl;


	ttot = g_oaPKTimerSlots[ PK_TIMER_ALL ]->m_fTime;

	pkprintf( PK_COL_WHITE, "\n\n>>>>>>>>> Timing Report >>>>>>>>>>>>\n\n" );

	if (g_oaPKTimerSlotStack.size() != 0) {
		pkprintf_err( PK_COL_PINK, "Warning: Timer stack is not empty.\n" );
		for (z=0;z<(int)g_oaPKTimerSlotStack.size();z++)
			pkprintf( "    %d.) %s\n", z+1, g_oaPKTimerSlotStack[z]->m_sName.c_str() );
		pkprintf( "\n\n" );
	}

	#ifdef PK_TIMING_SELF_TIME
		//           XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXX  XXXXXXXXXXXXXX =XXXXXX  XXXXXXXXXXXXXX =XXXXXX  XXXXXXXXXXXXX  XXXXXXXXXXXXX
		pkprintf( "  Name                               |    Count |    Total Time         |     Self Time         |     Self Min |     Self Max\n" );
		pkprintf( " ------------------------------------|----------|-----------------------|-----------------------|--------------|---------------\n" );
	#else
		//           XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXX  XXXXXXXXXXXXXX =XXXXXX
		pkprintf( "  Name                               |    Count |    Total Time\n" );
		pkprintf( " ------------------------------------|----------|------------------------\n" );
	#endif

	ti = 0;
	nl = false;

	for (z=0;z<(int)g_oaPKTimerSlots.size();z++) {

		if (g_oaPKTimerSlots[z] == NULL) {
			nl = true;
			continue;
		}

		if (g_oaPKTimerSlots[z]->m_iCounter == 0)
			continue;

		// For readability: empty line after each new timer category
		if (nl) {
			nl = false;
			pkprintf( "  %-35s|%9s |%14s  %5s ", "", "", "", "" );
			#ifdef PK_TIMING_SELF_TIME
				pkprintf( " |%14s  %5s  |%13s |%13s", "", "", "", "" );
			#endif
			pkprintf( "\n" );
		}

		if (g_oaPKTimerSlots[z]->m_fSelfTime/ttot*100.0 >= 10.0)
			col = PK_COL_RED;
		else if (g_oaPKTimerSlots[z]->m_fSelfTime/ttot*100.0 >= 1.0)
			col = PK_COL_YELLOW;
		else
			col = PK_COL_NORMAL;

		pkprintf( col, "  %-35s", g_oaPKTimerSlots[z]->m_sName.c_str() );
		pkprintf( "|" );
		pkprintf( col, "%9d", g_oaPKTimerSlots[z]->m_iCounter );
		pkprintf( " |" );
		#ifdef PK_OPT_RS
			pkprintf( "%14.7f =%5.1f%%", g_oaPKTimerSlots[z]->m_fTime, g_oaPKTimerSlots[z]->m_fCPUTime/g_oaPKTimerSlots[z]->m_fTime );
		#else
			pkprintf( "%14.7f =%5.1f%%", g_oaPKTimerSlots[z]->m_fTime, g_oaPKTimerSlots[z]->m_fTime/ttot*100.0 );
		#endif

		#ifdef PK_TIMING_SELF_TIME
			pkprintf( " |" );
			if ((g_oaPKTimerSlots[z]->m_fSelfTime < 0) || (g_oaPKTimerSlots[z]->m_fSelfTime > 1.0e6)) {
				pkprintf( col, "%14.7f        ", -1.0 );
				pkprintf( " |" );
				pkprintf( col, "%13s", "" );
				pkprintf( " |" );
				pkprintf( col, "%13s", "" );
			} else {
				#ifdef PK_OPT_RS
					double c = g_oaPKTimerSlots[z]->m_fSelfCPUTime/g_oaPKTimerSlots[z]->m_fSelfTime;
					if (c > 10000000)
						pkprintf( col, "%14.7f =%5.1f%%", g_oaPKTimerSlots[z]->m_fSelfTime, c*0 );
					else
						pkprintf( col, "%14.7f =%5.1f%%", g_oaPKTimerSlots[z]->m_fSelfTime, c );
				#else
					pkprintf( col, "%14.7f =%5.1f%%", g_oaPKTimerSlots[z]->m_fSelfTime, g_oaPKTimerSlots[z]->m_fSelfTime/ttot*100.0 );
				#endif
				pkprintf( " |" );
				if (g_oaPKTimerSlots[z]->m_iCounter > 1)
					pkprintf( col, "%13.7f", g_oaPKTimerSlots[z]->m_fSelfMin );
				else
					pkprintf( col, "%13s", "" );
				pkprintf( " |" );
				if (g_oaPKTimerSlots[z]->m_iCounter > 1)
					pkprintf( col, "%13.7f", g_oaPKTimerSlots[z]->m_fSelfMax );
				else
					pkprintf( col, "%13s", "" );
			}
		#endif

		pkprintf( "\n" );

		ti++;
	}

	#ifdef PK_TIMING_SELF_TIME
		//           XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXX  XXXXXXXXXXXXXX =XXXXXX  XXXXXXXXXXXXXX =XXXXXX  XXXXXXXXXXXXX  XXXXXXXXXXXXX
		pkprintf( " ------------------------------------|----------|-----------------------|-----------------------|--------------|---------------\n" );
		pkprintf( "  Name                               |    Count |    Total Time         |     Self Time         |     Self Min |     Self Max\n" );
	#else
		//           XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXX  XXXXXXXXXXXXXX =XXXXXX
		pkprintf( " ------------------------------------|----------|------------------------\n" );
		pkprintf( "  Name                               |    Count |    Total Time\n" );
	#endif

	pkprintf( PK_COL_WHITE, "\n<<<<<<<<< Timing Report <<<<<<<<<<<<\n\n" );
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



void HRTimer_Init() {

	#ifdef _MSC_VER

		if (::QueryPerformanceFrequency( &g_iHRTimer_Frequency ) == FALSE) {
			pkprintf_err( "\nHRTimer_Init(): Error: Could not query timer frequency.\n\n" );
			PKABORT;
		}

		if (::QueryPerformanceCounter( &g_iHRTimer_T0 ) == FALSE) {
			pkprintf_err( "\nHRTimer_Init(): Error: Could not query timer value.\n\n" );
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



double HRTimer_QueryResolution() {

	#ifdef _MSC_VER

		return 1.0 / (double)g_iHRTimer_Frequency.QuadPart;

	#else

		return g_fHRTimer_Frequency;

	#endif
}



double HRTimer_Get() {

	#ifdef _MSC_VER

		LARGE_INTEGER t;

		if (::QueryPerformanceCounter( &t ) == FALSE) {
			pkprintf_err( "\nHRTimer_Get(): Error: Could not query timer value.\n\n" );
			PKABORT;
		}

		return (static_cast<double>(t.QuadPart - g_iHRTimer_T0.QuadPart)) / g_iHRTimer_Frequency.QuadPart;

	#else

		struct timespec t;

		clock_gettime( CLOCK_MONOTONIC_RAW, &t );

		return (double)(t.tv_sec - g_iHRTimer_T0) + ((double)t.tv_nsec*1.0e-9);

	#endif
}





