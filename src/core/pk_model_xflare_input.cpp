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


// This file must always be the first include
#include "../pk_config.h"



#ifdef PK_MODEL_XFLARE



const char *GetRevisionInfo_pk_model_xflare_input( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_model_xflare_input() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_model_xflare.h"

#include "pk_model_xflare_selector.h"

#include "pk_tools.h"
#include "pk_database.h"

#include "../xflare/descriptors/b1.h"
#include "../xflare/descriptors/b2.h"
#include "../xflare/descriptors/b2_simple.h"
#include "../xflare/descriptors/b2_norm.h"
#include "../xflare/descriptors/b3.h"
#include "../xflare/descriptors/two_body.h"
#include "../xflare/descriptors/three_body.h"
#include "../xflare/descriptors/three_body_wide.h"
#include "../xflare/descriptors/four_body.h"
#include "../xflare/kernels/normalized_dot_product.h"
#include "../xflare/kernels/norm_dot_icm.h"
#include "../xflare/kernels/squared_exponential.h"
#include "../xflare/sparse_gp.h"


#define PK_MODEL_XFLARE_IMPLEMENTATION // Second time to include the PIMPL class declaration
#include "pk_model_xflare.h"







int CPKModel_XFlare::SetDefaults_XFlare() {

	CPKDatabaseSection *sec_kernel, *sec_desc;
	std::string ts;


	m_pDBModelSection->CreateMissingEntry_Flag(    "solver_method",  "QR",          PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Flag(    "sparse_method",  "CUR",         PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "scoring_matrix", "Kuu",         PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "scoring_method", "sequential",  PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Integer( "avg_nenvs",      2000,          PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Integer( "min_nenvs",      500,           PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Integer( "high_err_nenvs", 0,             PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Real(    "thresh_err",     20.0,          PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Real(    "unit_factor",    1.0,           PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Integer( "optimize_hyps",  5,             PK_DATABASE_SOURCE_DEFAULT );


	// No kernels set yet --> Add default kernel

	if (!m_pDBModelSection->SubsectionExists( "Kernel" )) {

		sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_DEFAULT );

		// All kernel and descriptor entries are inserted below, in the same way as for kernels from the input
		sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_DEFAULT );
	}


	// Go through all kernels (no matter if from input or newly created above) to insert missing entries

	sec_kernel = NULL;

	while ((sec_kernel = m_pDBModelSection->GetNextSubsectionByName( "Kernel", sec_kernel )) != NULL) {

		sec_kernel->CreateMissingEntry_Flag(    "type",                  "NDP",   PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Real(    "power",                 2.0,     PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Real(    "sigma",                 200.0,   PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Flag(    "selector",              "mode1", PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Real(    "mode1_thresh_ref",      0.005,   PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Real(    "mode1_thresh_env",      0.001,   PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Integer( "mode2_nhistory",        5,       PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Real(    "mode2_thresh_refcalc",  15.0,    PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Real(    "mode2_n_refcalc",       10.0,    PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Integer( "mode2_expo",            4,       PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Real(    "mode2_thresh_addenv",   10.0,    PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Integer( "max_nenvs",             0,       PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Integer( "buffer_size",           400,     PK_DATABASE_SOURCE_DEFAULT );

		// A missing descriptor is reported in InitializeModel()
		if ((sec_desc = sec_kernel->GetNextSubsectionByName( "Descriptor" )) == NULL)
			continue;

		sec_desc->CreateMissingEntry_Flag(      "type",                  "B2",    PK_DATABASE_SOURCE_DEFAULT );

		// The defaults depend on the descriptor type; an invalid type is reported in InitializeModel()
		if (!sec_desc->GetFlag_Silent( ts, "type" ))
			continue;

		if (Match( ts, "B1" )) {

			sec_desc->CreateMissingEntry_Real(    "cutoff",   7.0,  PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "nbas_rad", 28,   PK_DATABASE_SOURCE_DEFAULT );

		} else if (Match( ts, "B3" )) {

			sec_desc->CreateMissingEntry_Real(    "cutoff",   2.8,  PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "nbas_rad", 8,    PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "lmax",     3,    PK_DATABASE_SOURCE_DEFAULT );

		} else { // B2 or other

			sec_desc->CreateMissingEntry_Real(    "cutoff",   3.7,  PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "nbas_rad", 12,   PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "lmax",     3,    PK_DATABASE_SOURCE_DEFAULT );
		}

		sec_desc->CreateMissingEntry_Flag( "cutoff_mode", "uniform", PK_DATABASE_SOURCE_DEFAULT );
	}


	return PK_SUCCESS;
}





int CPKModel_XFlare::Parse_Input() {

	int ret, z;


	// Set defaults for all parameters which are neither set in the input file nor via CPKModel::SetParameter calls

	m_IN.pkiprintf( "Setting default values...\n" );

	if ((ret = SetDefaults_XFlare()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Could not set default values (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	m_IN.Database()->StableSort();

	m_IN.pkiprintf( "\nOutput of database tree after defaults have been set:\n" );

	m_IN.Database()->PrintTree();




	// Explicitly state which sections and entries may appear multiple times

	m_pDBModelSection->AllowDuplicateSubsection( "Kernel" );



	// Check for (invalid) duplicates in the input file

	std::vector<std::string> sa_dupli;

	m_pDBModelSection->CheckDuplicates( sa_dupli );

	if (sa_dupli.size() != 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: The following input file elements appear multiple times:\n" );
		for (z=0;z<(int)sa_dupli.size();z++)
			m_IN.pkiprintf_err( "    \"%s\"\n", sa_dupli[ z ].c_str() );
		m_IN.pkiprintf_err( "\n" );
		return PK_ERR_INVALID_FILE_FORMAT;
	}




	// Process input file

	m_pDBModelSection->ResetTouched();
	m_pDBModelSection->Touch();


	std::string ts;
	int li;


	if (!m_pDBModelSection->GetFlag( ts, "solver_method", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "QR" )) {

		m_iSolverMethod = XFLARE_SOLVER_QR;

	} else if (Match( ts, "Cholesky" )) {

		m_iSolverMethod = XFLARE_SOLVER_CHOLESKY;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown solver method \"%s\" in input line %d.\n\n",
			ts.c_str(), li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetFlag( ts, "sparse_method", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "None" )) {

		m_bCUR = false;

	} else if (Match( ts, "CUR" )) {

		m_bCUR = true;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown sparse method \"%s\" in input line %d.\n\n",
			ts.c_str(), li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetFlag( ts, "scoring_matrix", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "Kuu" )) {

		m_iCURMethod = XFLARE_CUR_KUU;

	} else if (Match( ts, "KnK" )) {

		m_iCURMethod = XFLARE_CUR_KNK;

	} else if (Match( ts, "Kuu_KnK" )) {

		m_iCURMethod = XFLARE_CUR_KUU_KNK;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown scoring matrix \"%s\" in input line %d.\n\n",
			ts.c_str(), li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetFlag( ts, "scoring_method", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "sequential" )) {

		m_bCURSeqScores = true;

	} else if (Match( ts, "onetime" )) {

		m_bCURSeqScores = false;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown scoring method \"%s\" in input line %d.\n\n",
			ts.c_str(), li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetInteger( m_iAvgEnvPerType, "avg_nenvs", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iAvgEnvPerType < 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"avg_nenvs\" must be at least 0, but %d was given in input line %d.\n\n",
			m_iAvgEnvPerType, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetInteger( m_iMinEnvPerType, "min_nenvs", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iMinEnvPerType < 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"min_nenvs\" must be at least 0, but %d was given in input line %d.\n\n",
			m_iMinEnvPerType, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if ((m_iAvgEnvPerType > 0) && (m_iMinEnvPerType > m_iAvgEnvPerType)) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"min_nenvs\" (%d) must not exceed \"avg_nenvs\" (%d).\n\n",
			m_iMinEnvPerType, m_iAvgEnvPerType );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	// The CUR settings were read above (so they count as known), but without CUR they have no effect
	if (!m_bCUR) {

		bool cur_given = false;

		const char *cur_keys[ 4 ] = { "scoring_matrix", "scoring_method", "avg_nenvs", "min_nenvs" };
		for (z=0;z<4;z++)
			if (m_pDBModelSection->GetNextEntryByKey( cur_keys[ z ] )->GetSource() != PK_DATABASE_SOURCE_DEFAULT)
				cur_given = true;

		// buffer_size is set per kernel
		const CPKDatabaseSection *sec_cur = NULL;
		while ((sec_cur = m_pDBModelSection->GetNextSubsectionByName( "Kernel", sec_cur )) != NULL)
			if (sec_cur->GetNextEntryByKey( "buffer_size" )->GetSource() != PK_DATABASE_SOURCE_DEFAULT)
				cur_given = true;

		if (cur_given)
			m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKModel_XFlare::Parse_Input(): Warning: CUR settings are ignored because sparse_method = None.\n\n" );
	}


	if (!m_pDBModelSection->GetInteger( m_iHighErrorEnvs, "high_err_nenvs", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iHighErrorEnvs < 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"high_err_nenvs\" must be at least 0, but %d was given in input line %d.\n\n",
			m_iHighErrorEnvs, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetReal( m_fThresh_Error, "thresh_err", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_fThresh_Error <= 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"thresh_err\" must be positive, but %f was given in input line %d.\n\n",
			m_fThresh_Error, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetReal( m_fUnitFactor, "unit_factor", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_fUnitFactor <= 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"unit_factor\" must be positive, but %f was given in input line %d.\n\n",
			m_fUnitFactor, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetIntegerList( m_iaOptimizeHyps, "optimize_hyps", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	// A single 0 switches the optimization off
	if ((m_iaOptimizeHyps.size() == 1) && (m_iaOptimizeHyps[ 0 ] == 0))
		m_iaOptimizeHyps.clear();

	for (z=0;z<(int)m_iaOptimizeHyps.size();z++) {
		if (m_iaOptimizeHyps[ z ] < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"optimize_hyps\" entries must be at least 1 (or a single 0 = off), but %d was given in input line %d.\n\n",
				m_iaOptimizeHyps[ z ], li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		if ((z > 0) && (m_iaOptimizeHyps[ z ] <= m_iaOptimizeHyps[ z-1 ])) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"optimize_hyps\" must be strictly increasing, but %d follows %d in input line %d.\n\n",
				m_iaOptimizeHyps[ z ], m_iaOptimizeHyps[ z-1 ], li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}


	// Always read (so the entry counts as known), but a value set by the host takes precedence
	if (m_pDBModelSection->KeyExists( "energy_offset" )) {

		double e0;

		if (!m_pDBModelSection->GetReal( e0, "energy_offset", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (m_bReferenceEnergyOffsetSet)
			m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKModel_XFlare::Parse_Input(): Warning: Energy offset %f kJ mol^-1 from input line %d is ignored, the host has set %f kJ mol^-1.\n\n",
				e0, li, m_fReferenceEnergyOffset );
		else {
			m_fReferenceEnergyOffset = e0;
			m_bReferenceEnergyOffsetSet = true;
		}
	}



	CPKDatabaseSection *sec_kernel;

	sec_kernel = NULL;

	// Loop over all kernels
	while ((sec_kernel = m_pDBModelSection->GetNextSubsectionByName( "Kernel", sec_kernel )) != NULL) {

		sec_kernel->Touch();

		if (!sec_kernel->GetFlag( ts, "type", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (Match( ts, "NDP" )) {

			double sigma, power;

			if (!sec_kernel->GetReal( power, "power", "CPKModel_XFlare::Parse_Input()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (power <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"power\" must be positive, but %f was given in input line %d.\n\n",
					power, li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			if (!sec_kernel->GetReal( sigma, "sigma", "CPKModel_XFlare::Parse_Input()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (sigma <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"sigma\" must be positive, but %f was given in input line %d.\n\n",
					sigma, li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			// sigma is given in kJ mol^-1
			m_pImpl->m_oaKernels.push_back( new CXF_NormalizedDotProduct( m_IN, sigma * m_fUnitFactor, power ) );

		} else {

			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown kernel type \"%s\" in input line %d.\n\n",
				ts.c_str(), li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		double mode1_thresh_env;

		if (!sec_kernel->GetReal( mode1_thresh_env, "mode1_thresh_env", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (mode1_thresh_env < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"mode1_thresh_env\" must not be negative, but %f was given in input line %d.\n\n",
				mode1_thresh_env, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		//m_faThresh_Env.push_back( thresh_env );


		double mode1_thresh_ref;

		if (!sec_kernel->GetReal( mode1_thresh_ref, "mode1_thresh_ref", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (mode1_thresh_ref <= 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"mode1_thresh_ref\" must be positive, but %f was given in input line %d.\n\n",
				mode1_thresh_ref, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		//m_faThresh_Predict.push_back( thresh_ref );


		int mode2_nhistory;

		if (!sec_kernel->GetInteger( mode2_nhistory, "mode2_nhistory", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (mode2_nhistory < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"mode2_nhistory\" must be positive, but %d was given in input line %d.\n\n",
				mode2_nhistory, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		double mode2_thresh_refcalc;

		if (!sec_kernel->GetReal( mode2_thresh_refcalc, "mode2_thresh_refcalc", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (mode2_thresh_refcalc <= 0.0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"mode2_thresh_refcalc\" must be positive, but %f was given in input line %d.\n\n",
				mode2_thresh_refcalc, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		double mode2_n_refcalc;

		if (!sec_kernel->GetReal( mode2_n_refcalc, "mode2_n_refcalc", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (mode2_n_refcalc <= 0.0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"mode2_n_refcalc\" must be positive, but %f was given in input line %d.\n\n",
				mode2_n_refcalc, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		int mode2_expo;

		if (!sec_kernel->GetInteger( mode2_expo, "mode2_expo", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (mode2_expo < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"mode2_expo\" must not be negative, but %d was given in input line %d.\n\n",
				mode2_expo, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		double mode2_thresh_addenv;

		if (!sec_kernel->GetReal( mode2_thresh_addenv, "mode2_thresh_addenv", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (mode2_thresh_addenv <= 0.0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"mode2_thresh_addenv\" must be positive, but %f was given in input line %d.\n\n",
				mode2_thresh_addenv, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		int max_nenvs;

		if (!sec_kernel->GetInteger( max_nenvs, "max_nenvs", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (max_nenvs < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"max_nenvs\" must be at least 0, but %d was given in input line %d.\n\n",
				max_nenvs, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_iaMaxNEnvs.push_back( max_nenvs );


		int buffer_size;

		if (!sec_kernel->GetInteger( buffer_size, "buffer_size", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (buffer_size < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"buffer_size\" must be at least 1, but %d was given in input line %d.\n\n",
				buffer_size, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_iaCURBuffer.push_back( buffer_size );

		if (mode1_thresh_env > mode1_thresh_ref)
			m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKModel_XFlare::Parse_Input(): Warning: thresh_env = %f > thresh_ref = %f for kernel " PK_PF_ST ". This is most likely not a good idea.\n\n",
				mode1_thresh_env, mode1_thresh_ref, m_pImpl->m_oaKernels.size() );


		CPKDatabaseSection *sec_desc;

		if ((sec_desc = sec_kernel->GetNextSubsectionByName( "Descriptor" )) == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Missing \"Descriptor\" subsection in \"Kernel\" section in input line %d.\n\n",
				sec_kernel->GetLineNumber() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		sec_desc->Touch();

		if (!sec_desc->GetFlag( ts, "type", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		int desc_type;

		if (Match( ts, "B1" ))
			desc_type = XFLARE_DESCRIPTOR_B1;
		else if (Match( ts, "B2" ))
			desc_type = XFLARE_DESCRIPTOR_B2;
		else if (Match( ts, "B2_Simple" ))
			desc_type = XFLARE_DESCRIPTOR_B2_SIMPLE;
		else if (Match( ts, "B2_Norm" ))
			desc_type = XFLARE_DESCRIPTOR_B2_NORM;
		else if (Match( ts, "B3" ))
			desc_type = XFLARE_DESCRIPTOR_B3;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown descriptor type \"%s\" in input line %d.\n\n",
				ts.c_str(), li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		int nbas_rad, lmax;

		if (!sec_desc->GetInteger( nbas_rad, "nbas_rad", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (nbas_rad < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"nbas_rad\" must be at least 1, but %d was given in input line %d.\n\n",
				nbas_rad, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		// B1 has no angular part (an "lmax" entry stays untouched and is reported as unknown)
		lmax = 0;

		if (desc_type != XFLARE_DESCRIPTOR_B1) {

			if (!sec_desc->GetInteger( lmax, "lmax", "CPKModel_XFlare::Parse_Input()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (lmax < 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"lmax\" must be at least 0, but %d was given in input line %d.\n\n",
					lmax, li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}


		std::vector<double> cutoff;
		int cutoff_li;

		if (!sec_desc->GetRealList( cutoff, "cutoff", "CPKModel_XFlare::Parse_Input()", &cutoff_li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		for (z=0;z<(int)cutoff.size();z++) {
			if (cutoff[ z ] <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: All cutoff values must be positive, but %f was given in input line %d.\n\n",
					cutoff[ z ], cutoff_li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}


		int cutoff_mode;

		if (!sec_desc->GetFlag( ts, "cutoff_mode", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (Match( ts, "uniform" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_UNIFORM;
		else if (Match( ts, "central" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_CENTRAL;
		else if (Match( ts, "neighbor" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_NEIGHBOR;
		else if (Match( ts, "pairs" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_PAIRS;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown cutoff mode \"%s\" in input line %d.\n\n",
				ts.c_str(), li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		if (cutoff_mode == XFLARE_CUTOFF_MODE_UNIFORM) {

			if (cutoff.size() != 1) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Cutoff mode \"uniform\" needs exactly 1 value, but %d were given in input line %d.\n\n",
					(int)cutoff.size(), cutoff_li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			switch( desc_type ) {
				case XFLARE_DESCRIPTOR_B1:        AddDescriptor_B1(        cutoff[ 0 ], nbas_rad );       break;
				case XFLARE_DESCRIPTOR_B2:        AddDescriptor_B2(        cutoff[ 0 ], nbas_rad, lmax ); break;
				case XFLARE_DESCRIPTOR_B2_SIMPLE: AddDescriptor_B2_Simple( cutoff[ 0 ], nbas_rad, lmax ); break;
				case XFLARE_DESCRIPTOR_B2_NORM:   AddDescriptor_B2_Norm(   cutoff[ 0 ], nbas_rad, lmax ); break;
				case XFLARE_DESCRIPTOR_B3:        AddDescriptor_B3(        cutoff[ 0 ], nbas_rad, lmax ); break;
			}

		} else {

			// The number of values needed depends on the species, so they must be known here
			if (GetSystem()->m_iNSpecies < 1) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Cutoff mode \"%s\" needs the atom species, which are not yet known.\n\n",
					ts.c_str() );
				return PK_ERR_INVALID_CALL;
			}

			CPKLAMatrixD desc_cutoffs( m_IN );
			std::string err;

			if (BuildCutoffMatrix( cutoff_mode, cutoff, desc_cutoffs, err ) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: %s (input line %d)\n\n",
					err.c_str(), cutoff_li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			m_IN.pkiprintf( "Cutoff matrix of kernel " PK_PF_ST " (cutoff mode \"%s\"):\n", m_pImpl->m_oaKernels.size(), ts.c_str() );
			PrintCutoffMatrix( desc_cutoffs );

			switch( desc_type ) {
				case XFLARE_DESCRIPTOR_B1:        AddDescriptor_B1(        desc_cutoffs, nbas_rad );       break;
				case XFLARE_DESCRIPTOR_B2:        AddDescriptor_B2(        desc_cutoffs, nbas_rad, lmax ); break;
				case XFLARE_DESCRIPTOR_B2_SIMPLE: AddDescriptor_B2_Simple( desc_cutoffs, nbas_rad, lmax ); break;
				case XFLARE_DESCRIPTOR_B2_NORM:   AddDescriptor_B2_Norm(   desc_cutoffs, nbas_rad, lmax ); break;
				case XFLARE_DESCRIPTOR_B3:        AddDescriptor_B3(        desc_cutoffs, nbas_rad, lmax ); break;
			}
		}

		
		// Here, the kind of selector is chosen for each kernel

		CPKXFlareSelector *psel;

		if (!sec_kernel->GetFlag( ts, "selector", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (Match( ts, "mode1" )) {

			psel = new CPKXFlareSelector_Mode1( *this, mode1_thresh_ref, mode1_thresh_env );

		} else if (Match( ts, "mode2" )) {

			psel = new CPKXFlareSelector_Mode2(
				*this,
				mode2_nhistory,        // nhistory
				mode2_thresh_refcalc,  // thresh_refcalc
				mode2_n_refcalc,       // n_refcalc
				mode2_expo,            // expo
				mode2_thresh_addenv    // thresh_addenv
			);

		} else {

			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown selector \"%s\" in input line %d.\n\n",
				ts.c_str(), li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_oaSelectors.push_back( psel );

	} // END loop over all kernels



	// Check for unknown (and therefore untouched) entries in input file

	std::vector<std::string> sa_untouched;

	m_pDBModelSection->CheckUntouched( sa_untouched );

	if (sa_untouched.size() != 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: The following input file elements are unknown:\n" );
		for (z=0;z<(int)sa_untouched.size();z++)
			m_IN.pkiprintf_err( "    %s\n", sa_untouched[ z ].c_str() );
		m_IN.pkiprintf_err( "\n" );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	return PK_SUCCESS;
}







#endif


