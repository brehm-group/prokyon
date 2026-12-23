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
#include "../xflare/radial.h"


#define PK_MODEL_XFLARE_IMPLEMENTATION // Second time to include the PIMPL class declaration
#include "pk_model_xflare.h"







int CPKModel_XFlare::SetDefaults_XFlare() {

	CPKDatabaseSection *sec_kernel, *sec_desc;
	std::string ts;


	m_pDBModelSection->CreateMissingEntry_Boolean( "train_stress",   true,          PK_DATABASE_SOURCE_DEFAULT );

	//m_pDBModelSection->CreateMissingEntry_Flag(    "solver_method",  "QR",          PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "solver_method",  "Cholesky",    PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Flag(    "sparse_method",  "CUR",         PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "scoring_matrix", "Kuu",         PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "scoring_method", "sequential",  PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Integer( "frame_cap",        -1,             PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Integer( "frame_buffer",     20,             PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "frame_cap_method", "scaled_local", PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Integer( "frame_cap_root",   4,              PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Integer( "ref_initial",    2,             PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Flag(    "ref_trigger",    "rms_local",   PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Integer( "ref_history",    5,             PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Real(    "ref_interval",   15.0,          PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Real(    "ref_exponent",   6.0,           PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Real_Unit(    "noise_e",   0.05,   "kJ mol^-1",        PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Real_Unit(    "noise_f",   5.0,    "kJ mol^-1 A^-1",   PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Real_Unit(    "noise_s",   0.01,   "kJ mol^-1 A^-3",   PK_DATABASE_SOURCE_DEFAULT );

	// The default threshold depends on the trigger; an invalid trigger is reported in Parse_Input()
	if (m_pDBModelSection->GetFlag_Silent( ts, "ref_trigger" )) {
		if (Match( ts, "max_local" ))
			m_pDBModelSection->CreateMissingEntry_Real(      "ref_thresh", 0.005,   PK_DATABASE_SOURCE_DEFAULT );
		else
			m_pDBModelSection->CreateMissingEntry_Real_Unit( "ref_thresh", 10.0,  "kJ mol^-1 A^-1",  PK_DATABASE_SOURCE_DEFAULT );
	}

	m_pDBModelSection->CreateMissingEntry_Integer( "high_err_nenvs",   0,           PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Real_Unit( "high_err_thresh", 20.0, "kJ mol^-1 A^-1",   PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Real(    "unit_factor",    1.0,           PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Integer( "optimize_hyps",  10,            PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Boolean( "forced_ml",      false,         PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Boolean( "timing_no_restart",  false,     PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Boolean( "write_archive",  true,          PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Boolean( "write_clusters", false,         PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "archive_unit",   "eV",          PK_DATABASE_SOURCE_DEFAULT );

	// branch_load, branch_pred_mean, branch_pred_var and branch_train have no default: if not set, "branch" applies
	#ifdef PK_NDP_FAST_BRANCH
		m_pDBModelSection->CreateMissingEntry_Flag(    "branch",         "fast",        PK_DATABASE_SOURCE_DEFAULT );
	#else
		m_pDBModelSection->CreateMissingEntry_Flag(    "branch",         "orig",        PK_DATABASE_SOURCE_DEFAULT );
	#endif

	m_pDBModelSection->CreateMissingEntry_Boolean( "zbl_repulsion",        true,          PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Real(    "zbl_alpha",            0.95,          PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Boolean( "zbl_export_pot",       false,         PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Boolean( "export_radial_basis",  false,         PK_DATABASE_SOURCE_DEFAULT );


	// No kernels set yet --> Add default kernels (B2 and B1)

	if (!m_pDBModelSection->SubsectionExists( "Kernel" )) {

		// All other kernel and descriptor entries are inserted below, in the same way as for kernels from the input

		sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_DEFAULT );
		sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Flag( "type", "B2", PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_DEFAULT );
		sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Flag( "type", "B1", PK_DATABASE_SOURCE_DEFAULT );
	}


	// Go through all kernels (no matter if from input or newly created above) to insert missing entries

	sec_kernel = NULL;

	while ((sec_kernel = m_pDBModelSection->GetNextSubsectionByName( "Kernel", sec_kernel )) != NULL) {

		sec_kernel->CreateMissingEntry_Flag(       "type",               "NDP",               PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Integer(    "power",              2,                   PK_DATABASE_SOURCE_DEFAULT );

		// The defaults of sigma and env_thresh depend on the descriptor type
		sec_desc = sec_kernel->GetNextSubsectionByName( "Descriptor" );
		const bool has_type = (sec_desc != NULL) && sec_desc->GetFlag_Silent( ts, "type" );
		const bool is_b1 = has_type && Match( ts, "B1" );
		const bool is_b3 = has_type && Match( ts, "B3" );

		sec_kernel->CreateMissingEntry_Real_Unit(  "sigma",  is_b1 ? 200.0 : 100.0, "kJ mol^-1",  PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Flag(       "env_selector",       "scaled_local",      PK_DATABASE_SOURCE_DEFAULT );

		// The default threshold also depends on the selector; an invalid selector is reported in Parse_Input()
		if (sec_kernel->GetFlag_Silent( ts, "env_selector" )) {
			if (Match( ts, "raw_local" ))
				sec_kernel->CreateMissingEntry_Real(      "env_thresh",  0.001,                    PK_DATABASE_SOURCE_DEFAULT );
			else
				sec_kernel->CreateMissingEntry_Real_Unit( "env_thresh",  is_b1 ? 20.0 : (is_b3 ? 15.0 : 10.0),  "kJ mol^-1 A^-1",  PK_DATABASE_SOURCE_DEFAULT );
		}

		sec_kernel->CreateMissingEntry_Integer( "env_add_max",           0,       PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Integer( "env_buffer",            400,     PK_DATABASE_SOURCE_DEFAULT );

		// The defaults of nenvs_avg and nenvs_min depend on the descriptor type, they are set below

		// A missing descriptor is reported in InitializeModel()
		if ((sec_desc = sec_kernel->GetNextSubsectionByName( "Descriptor" )) == NULL)
			continue;

		sec_desc->CreateMissingEntry_Flag(      "type",                   "B2",         PK_DATABASE_SOURCE_DEFAULT );
		//sec_desc->CreateMissingEntry_Flag(      "cutoff_function",        "quadratic",  PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Flag(      "cutoff_function",        "rational_hermite",  PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Integer(   "cutoff_polynomial_expo", 5,            PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Real(      "cutoff_rh_alpha",        0.0,          PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Real(      "cutoff_rh_k",            0.6,          PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Flag(      "radial_basis",           "chebyshev",  PK_DATABASE_SOURCE_DEFAULT );
		//sec_desc->CreateMissingEntry_Flag(      "radial_basis",           "agnesi",     PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Real(      "agnesi_p",               2.0,          PK_DATABASE_SOURCE_DEFAULT );
		sec_desc->CreateMissingEntry_Real(      "agnesi_q",               4.0,          PK_DATABASE_SOURCE_DEFAULT );

		// The defaults depend on the descriptor type; an invalid type is reported in InitializeModel()
		if (!sec_desc->GetFlag_Silent( ts, "type" ))
			continue;

		if (Match( ts, "B1" )) {

			sec_desc->CreateMissingEntry_Real_Unit( "cutoff",    7.0,  "A",  PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer(   "nbas_rad",  12,         PK_DATABASE_SOURCE_DEFAULT );
			sec_kernel->CreateMissingEntry_Integer( "nenvs_avg", 1200,       PK_DATABASE_SOURCE_DEFAULT );
			sec_kernel->CreateMissingEntry_Integer( "nenvs_min", 400,        PK_DATABASE_SOURCE_DEFAULT );

		} else if (Match( ts, "B3" )) {

			sec_desc->CreateMissingEntry_Real_Unit( "cutoff",    2.8,  "A",  PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer(   "nbas_rad",  6,          PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer(   "lmax",      3,          PK_DATABASE_SOURCE_DEFAULT );
			sec_kernel->CreateMissingEntry_Integer( "nenvs_avg", 1500,       PK_DATABASE_SOURCE_DEFAULT );
			sec_kernel->CreateMissingEntry_Integer( "nenvs_min", 500,        PK_DATABASE_SOURCE_DEFAULT );

		} else { // B2 or other

			sec_desc->CreateMissingEntry_Real_Unit( "cutoff",    3.8,  "A",  PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer(   "nbas_rad",  8,          PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer(   "lmax",      3,          PK_DATABASE_SOURCE_DEFAULT );
			sec_kernel->CreateMissingEntry_Integer( "nenvs_avg", 2000,       PK_DATABASE_SOURCE_DEFAULT );
			sec_kernel->CreateMissingEntry_Integer( "nenvs_min", 600,        PK_DATABASE_SOURCE_DEFAULT );
		}

		sec_desc->CreateMissingEntry_Flag( "cutoff_mode", "uniform", PK_DATABASE_SOURCE_DEFAULT );

		sec_desc->CreateMissingEntry_Flag( "nbas_rad_mode", "uniform", PK_DATABASE_SOURCE_DEFAULT );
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

	m_IN.Database()->PrintTree( NULL, true, true );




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

	} else if (Match( ts, "Cholesky_M" )) {

		m_iSolverMethod = XFLARE_SOLVER_CHOLESKY_M;

	} else if (Match( ts, "Cholesky" )) {

		m_iSolverMethod = XFLARE_SOLVER_CHOLESKY_C;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown solver method \"%s\" in %s.\n\n",
			ts.c_str(), PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetFlag( ts, "sparse_method", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "None" )) {

		m_bCUR = false;

	} else if (Match( ts, "CUR" )) {

		m_bCUR = true;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown sparse method \"%s\" in %s.\n\n",
			ts.c_str(), PKDatabaseLineString( li ).c_str() );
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

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown scoring matrix \"%s\" in %s.\n\n",
			ts.c_str(), PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetFlag( ts, "scoring_method", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "sequential" )) {

		m_bCURSeqScores = true;

	} else if (Match( ts, "onetime" )) {

		m_bCURSeqScores = false;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown scoring method \"%s\" in %s.\n\n",
			ts.c_str(), PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	// The CUR settings were read above (so they count as known), but without CUR they have no effect
	if (!m_bCUR) {

		bool cur_given = false;

		const char *cur_keys[ 2 ] = { "scoring_matrix", "scoring_method" };
		for (z=0;z<2;z++)
			if (m_pDBModelSection->GetNextEntryByKey( cur_keys[ z ] )->GetSource() != PK_DATABASE_SOURCE_DEFAULT)
				cur_given = true;

		// env_buffer, nenvs_avg and nenvs_min are set per kernel
		const char *cur_kernel_keys[ 3 ] = { "env_buffer", "nenvs_avg", "nenvs_min" };
		const CPKDatabaseSection *sec_cur = NULL;
		while ((sec_cur = m_pDBModelSection->GetNextSubsectionByName( "Kernel", sec_cur )) != NULL)
			for (z=0;z<3;z++)
				if (sec_cur->GetNextEntryByKey( cur_kernel_keys[ z ] )->GetSource() != PK_DATABASE_SOURCE_DEFAULT)
					cur_given = true;

		if (cur_given)
			m_IN.pkiprintf_warn( "\nCPKModel_XFlare::Parse_Input(): Warning: CUR settings are ignored because sparse_method = None.\n\n" );
	}


	// The frame cap does not need CUR; -1 sets it automatically
	if (!m_pDBModelSection->GetInteger( m_iFrameCap, "frame_cap", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if ((m_iFrameCap != -1) && (m_iFrameCap != 0) && (m_iFrameCap < 2)) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"frame_cap\" must be -1 (automatic), 0 (no cap) or at least 2, but %d was given in %s.\n\n",
			m_iFrameCap, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	const double max_memory = m_IN.GetMaxMemory();

	if (m_iFrameCap == -1) {

		if (max_memory > 0.0) {

			m_iFrameCap = FrameCapFromMemory( max_memory );

			if (m_iFrameCap < 2) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Could not set \"frame_cap\" automatically from max_memory = %g GiB.\n\n",
					max_memory );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			m_IN.pkiprintf( "The frame count is capped at %d reference frames (set automatically, based on max_memory = %g GiB).\n",
				m_iFrameCap, max_memory );

		} else {

			if (GetAtomCount() <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"frame_cap\" = -1 needs the atom count, but the system has %d atoms.\n\n",
					GetAtomCount() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			// About 200,000 atoms in all kept frames, e.g. 400 frames of 500 atoms
			const int total_atom_count = 200000;
			m_iFrameCap = std::max( 2, total_atom_count / GetAtomCount() );

			m_IN.pkiprintf( "The frame count is capped at %d reference frames (set automatically, based on %d atoms per frame).\n",
				m_iFrameCap, GetAtomCount() );
		}

	} else {

		if (max_memory > 0.0)
			m_IN.pkiprintf_warn( "\nCPKModel_XFlare::Parse_Input(): Warning: max_memory is ignored because frame_cap is set in %s.\n\n",
				PKDatabaseLineString( li ).c_str() );

		if (m_iFrameCap > 0)
			m_IN.pkiprintf( "The frame count is capped at %d reference frames.\n", m_iFrameCap );
	}

	if (!m_pDBModelSection->GetInteger( m_iFrameBuffer, "frame_buffer", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iFrameBuffer < 1) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"frame_buffer\" must be at least 1, but %d was given in %s.\n\n",
			m_iFrameBuffer, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	if (!m_pDBModelSection->GetFlag( ts, "frame_cap_method", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "scaled_local" )) {

		m_iFrameCapMethod = XFLARE_FRAME_CAP_SCALED_LOCAL;

	} else if (Match( ts, "fewest_envs" )) {

		m_iFrameCapMethod = XFLARE_FRAME_CAP_FEWEST_ENVS;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown frame cap method \"%s\" in %s.\n\n",
			ts.c_str(), PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	if (!m_pDBModelSection->GetInteger( m_iFrameCapRoot, "frame_cap_root", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iFrameCapRoot < 1) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"frame_cap_root\" must be at least 1, but %d was given in %s.\n\n",
			m_iFrameCapRoot, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetInteger( m_iHighErrorEnvs, "high_err_nenvs", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iHighErrorEnvs < 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"high_err_nenvs\" must be at least 0, but %d was given in %s.\n\n",
			m_iHighErrorEnvs, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetReal( m_fThresholdError, "high_err_thresh", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_fThresholdError < 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"high_err_thresh\" must be at least 0, but %f was given in %s.\n\n",
			m_fThresholdError, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetReal( m_fUnitFactor, "unit_factor", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_fUnitFactor <= 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"unit_factor\" must be positive, but %f was given in %s.\n\n",
			m_fUnitFactor, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	double noise_e, noise_f, noise_s;

	if (!m_pDBModelSection->GetReal( noise_e, "noise_e", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (noise_e <= 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"noise_e\" must be positive, but %f was given in %s.\n\n",
			noise_e, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	if (!m_pDBModelSection->GetReal( noise_f, "noise_f", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (noise_f <= 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"noise_f\" must be positive, but %f was given in %s.\n\n",
			noise_f, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	if (!m_pDBModelSection->GetReal( noise_s, "noise_s", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (noise_s <= 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"noise_s\" must be positive, but %f was given in %s.\n\n",
			noise_s, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	SetNoise( noise_e, noise_f, noise_s );


	if (!m_pDBModelSection->GetIntegerList( m_iaOptimizeHyps, "optimize_hyps", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	// A single 0 switches the optimization off
	if ((m_iaOptimizeHyps.size() == 1) && (m_iaOptimizeHyps[ 0 ] == 0))
		m_iaOptimizeHyps.clear();

	for (z=0;z<(int)m_iaOptimizeHyps.size();z++) {
		if (m_iaOptimizeHyps[ z ] < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"optimize_hyps\" entries must be at least 1 (or a single 0 = off), but %d was given in %s.\n\n",
				m_iaOptimizeHyps[ z ], PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		if ((z > 0) && (m_iaOptimizeHyps[ z ] <= m_iaOptimizeHyps[ z-1 ])) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"optimize_hyps\" must be strictly increasing, but %d follows %d in %s.\n\n",
				m_iaOptimizeHyps[ z ], m_iaOptimizeHyps[ z-1 ], PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}


	if (!m_pDBModelSection->GetBoolean( m_bForcedML, "forced_ml", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	// forced_ml never trains, so a fresh run has no model for its first step
	if (m_bForcedML && (m_IN.GetRestart() == 0)) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: forced_ml = true in %s predicts with the model from a restart file and needs restart = true.\n\n",
			PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetBoolean( m_bTimingNoRestart, "timing_no_restart", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;


	if (!m_pDBModelSection->GetBoolean( m_bWriteArchive, "write_archive", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;


	if (!m_pDBModelSection->GetBoolean( m_bWriteClusters, "write_clusters", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;


	// Only for structures.xyz; the model and prokyon.restart stay in kJ mol^-1
	if (!m_pDBModelSection->GetFlag( ts, "archive_unit", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "kJ" )) {

		m_sArchiveUnit = "kJ";
		m_fArchiveEnergyFactor = 1.0;

	} else if (Match( ts, "kcal" )) {

		m_sArchiveUnit = "kcal";
		m_fArchiveEnergyFactor = 1.0 / ENER_KCAL2KJ;

	} else if (Match( ts, "eV" )) {

		m_sArchiveUnit = "eV";
		m_fArchiveEnergyFactor = 1.0 / ENER_EV2KJMOL;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown archive unit \"%s\" in %s (allowed: kJ, kcal, eV).\n\n",
			ts.c_str(), PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}



	if (m_pDBModelSection->KeyExists( "branch" )) {

		if (!m_pDBModelSection->GetFlag( ts, "branch", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		#ifdef PK_NDP_FAST_BRANCH
			if (Match( ts, "fast" )) {
				m_bBranchLoadFast     = true;
				m_bBranchPredMeanFast = true;
				m_bBranchPredVarFast  = true;
				m_bBranchTrainFast    = true;
			} else
		#endif
		if (Match( ts, "orig" )) {
			m_bBranchLoadFast     = false;
			m_bBranchPredMeanFast = false;
			m_bBranchPredVarFast  = false;
			m_bBranchTrainFast    = false;
		} else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown branch \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}


	// Each of these overrides "branch" for one code path, only if set
	if (m_pDBModelSection->KeyExists( "branch_load" )) {

		if (!m_pDBModelSection->GetFlag( ts, "branch_load", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		#ifdef PK_NDP_FAST_BRANCH
			if (Match( ts, "fast" ))
				m_bBranchLoadFast = true;
			else
		#endif
		if (Match( ts, "orig" ))
			m_bBranchLoadFast = false;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown branch \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}

	if (m_pDBModelSection->KeyExists( "branch_pred_mean" )) {

		if (!m_pDBModelSection->GetFlag( ts, "branch_pred_mean", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		#ifdef PK_NDP_FAST_BRANCH
			if (Match( ts, "fast" ))
				m_bBranchPredMeanFast = true;
			else
		#endif
		if (Match( ts, "orig" ))
			m_bBranchPredMeanFast = false;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown branch \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}

	if (m_pDBModelSection->KeyExists( "branch_pred_var" )) {

		if (!m_pDBModelSection->GetFlag( ts, "branch_pred_var", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		#ifdef PK_NDP_FAST_BRANCH
			if (Match( ts, "fast" ))
				m_bBranchPredVarFast = true;
			else
		#endif
		if (Match( ts, "orig" ))
			m_bBranchPredVarFast = false;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown branch \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}

	if (m_pDBModelSection->KeyExists( "branch_train" )) {

		if (!m_pDBModelSection->GetFlag( ts, "branch_train", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		#ifdef PK_NDP_FAST_BRANCH
			if (Match( ts, "fast" ))
				m_bBranchTrainFast = true;
			else
		#endif
		if (Match( ts, "orig" ))
			m_bBranchTrainFast = false;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown branch \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}


	// Always read (so the entry counts as known), but a value set by the host takes precedence
	if (m_pDBModelSection->KeyExists( "energy_offset" )) {

		double e0;

		if (!m_pDBModelSection->GetReal( e0, "energy_offset", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (m_bReferenceEnergyOffsetSet)
			m_IN.pkiprintf_warn( "\nCPKModel_XFlare::Parse_Input(): Warning: Energy offset %f kJ mol^-1 from %s is ignored, the host has set %f kJ mol^-1.\n\n",
				e0, PKDatabaseLineString( li ).c_str(), m_fReferenceEnergyOffset );
		else {
			m_fReferenceEnergyOffset = e0;
			m_bReferenceEnergyOffsetSet = true;
		}
	}


	// Switches off what the host or pktool's traj_str turned on
	bool train_stress;

	if (!m_pDBModelSection->GetBoolean( train_stress, "train_stress", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (!train_stress && m_bPredictStress) {
		m_IN.pkiprintf_warn( "\nCPKModel_XFlare::Parse_Input(): Warning: train_stress = false in %s: stress training and prediction are off, the request of the host is ignored. Reference stresses are only stored.\n\n",
			PKDatabaseLineString( li ).c_str() );
		m_bPredictStress = false;
	}



	std::string trigger_ref;
	int trigger_ref_line;

	if (!m_pDBModelSection->GetFlag( trigger_ref, "ref_trigger", "CPKModel_XFlare::Parse_Input()", &trigger_ref_line ))
		return PK_ERR_INVALID_FILE_FORMAT;


	int thresh_ref_line;

	// The range is checked below, as it depends on the trigger
	if (!m_pDBModelSection->GetReal( m_fThresholdRef, "ref_thresh", "CPKModel_XFlare::Parse_Input()", &thresh_ref_line ))
		return PK_ERR_INVALID_FILE_FORMAT;


	if (!m_pDBModelSection->GetInteger( m_iHistoryRef, "ref_history", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iHistoryRef < 1) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"ref_history\" must be at least 1, but %d was given in %s.\n\n",
			m_iHistoryRef, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	int initial_ref_line;

	// rms_local needs at least 2, checked below
	if (!m_pDBModelSection->GetInteger( m_iInitialRef, "ref_initial", "CPKModel_XFlare::Parse_Input()", &initial_ref_line ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iInitialRef < 1) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"ref_initial\" must be at least 1, but %d was given in %s.\n\n",
			m_iInitialRef, PKDatabaseLineString( initial_ref_line ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetReal( m_fIntervalRef, "ref_interval", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_fIntervalRef <= 0.0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"ref_interval\" must be positive, but %f was given in %s.\n\n",
			m_fIntervalRef, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetReal( m_fRMScaledLocalExponent, "ref_exponent", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_fRMScaledLocalExponent < 0.0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"ref_exponent\" must not be negative, but %f was given in %s.\n\n",
			m_fRMScaledLocalExponent, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	// Here, the kind of reference calculation trigger is chosen for the whole model.
	// The two ref_thresh ranges do not overlap, so a value meant for the other trigger is caught.

	if (Match( trigger_ref, "max_local" )) {

		if ((m_fThresholdRef <= 0.0) || (m_fThresholdRef > 1.0)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: With ref_trigger = max_local, \"ref_thresh\" is a raw local uncertainty in (0, 1], but %f was given in %s.\n\n",
				m_fThresholdRef, PKDatabaseLineString( thresh_ref_line ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_pTrigger = new CPKXFlareTrigger_MaxLocal( *this, m_fThresholdRef );

	} else if (Match( trigger_ref, "rms_local" )) {

		if (m_fThresholdRef <= 1.0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: With rms_local as trigger, \"ref_thresh\" is a force error in kJ mol^-1 Angstrom^-1 and should be in the range of the expected force errors, but %f was given in %s.\n\n",
				m_fThresholdRef, PKDatabaseLineString( thresh_ref_line ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (m_iInitialRef < 2) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: With ref_trigger = rms_local, \"ref_initial\" must be at least 2, as the scale factors need one past reference step, but %d was given in %s.\n\n",
				m_iInitialRef, PKDatabaseLineString( initial_ref_line ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_pTrigger = new CPKXFlareTrigger_RMScaledLocal(
			*this,
			m_iHistoryRef,           // nhistory
			m_fThresholdRef,         // thresh
			m_fIntervalRef,          // interval
			m_fRMScaledLocalExponent // expo
		);

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown ref_trigger \"%s\" in %s.\n\n",
			trigger_ref.c_str(), PKDatabaseLineString( trigger_ref_line ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	if (!m_pDBModelSection->GetBoolean( m_bZBLRepulsion, "zbl_repulsion", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (!m_pDBModelSection->GetReal( m_fZBLAlpha, "zbl_alpha", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_fZBLAlpha <= 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"zbl_alpha\" must be positive, but %f was given in %s.\n\n",
			m_fZBLAlpha, PKDatabaseLineString( li ).c_str() );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	if (!m_pDBModelSection->GetBoolean( m_bZBLExportPotential, "zbl_export_pot", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;


	// Read also without ZBL, as the Agnesi overrides are read for any radial basis
	m_mZBLManualBondLengths = CPKLAMatrixD::Constant( m_IN, m_SYS.m_iNSpecies, m_SYS.m_iNSpecies, -1.0 );

	std::vector<CPKDatabaseEntry*> list_zblbl = m_pDBModelSection->GetEntriesStartingWith( "zbl_bond_length_pair_" );

	if (m_pDBModelSection->KeyExists( "zbl_bond_length_matrix" )) {
		if (list_zblbl.size() != 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Cannot specify zbl_bond_length_matrix and zbl_bond_length_pair_X_X at the same time.\n\n" );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		std::vector<std::vector<double>> temp_faa;
		if (!m_pDBModelSection->GetRealMatrix( temp_faa, "zbl_bond_length_matrix", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;
		m_mZBLManualBondLengths = CPKLAMatrixD( m_IN, temp_faa );
		if ((m_mZBLManualBondLengths.GetRows() != m_SYS.m_iNSpecies) || (m_mZBLManualBondLengths.GetCols() != m_SYS.m_iNSpecies)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: zbl_bond_length_matrix must be a square matrix matching species count, but found %d x %d in %s.\n\n",
				m_mZBLManualBondLengths.GetRows(), m_mZBLManualBondLengths.GetCols(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {
			for (int zc=0;zc<m_SYS.m_iNSpecies;zc++) {
				const double tval = m_mZBLManualBondLengths( zr, zc );
				if ((tval != -1.0) && (tval != 0.0) && (tval < 0.1)) {
					m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: The %s - %s entry of zbl_bond_length_matrix must be -1 (automatic), 0 (off) or at least 0.1 Angstrom, but %g was given in %s.\n\n",
						m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str(), tval, PKDatabaseLineString( li ).c_str() );
					return PK_ERR_INVALID_FILE_FORMAT;
				}
			}
		}
		// If X-Y is -1 and Y-X is set (or vice versa), the set value is used for both
		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {
			for (int zc=zr+1;zc<m_SYS.m_iNSpecies;zc++) {
				const double tval = m_mZBLManualBondLengths( zr, zc );
				const double tval_t = m_mZBLManualBondLengths( zc, zr );
				if (tval == tval_t)
					continue;
				if (tval == -1.0)
					m_mZBLManualBondLengths( zr, zc ) = tval_t;
				else if (tval_t == -1.0)
					m_mZBLManualBondLengths( zc, zr ) = tval;
				else {
					m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: zbl_bond_length_matrix must be symmetric, but the %s - %s entry is %g and the %s - %s entry is %g in %s.\n\n",
						m_SYS.m_saTypes[ zr ].c_str(), m_SYS.m_saTypes[ zc ].c_str(), tval,
						m_SYS.m_saTypes[ zc ].c_str(), m_SYS.m_saTypes[ zr ].c_str(), tval_t, PKDatabaseLineString( li ).c_str() );
					return PK_ERR_INVALID_FILE_FORMAT;
				}
			}
		}
	}

	for ( z=0;z<(int)list_zblbl.size();z++) {
		const char *tkey = list_zblbl[ z ]->GetKey() + strlen( "zbl_bond_length_pair_" ); // After "zbl_bond_length_pair_"
		const char *p = strchr( tkey, '_' );
		if (p == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Missing underscore in \"%s\" in %s.\n\n",
				list_zblbl[ z ]->GetKey(), PKDatabaseLineString( list_zblbl[ z ]->GetLineNumber() ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		const std::string species1 = std::string( tkey, p-tkey );
		const std::string species2 = std::string( p+1 );
		const int is1 = m_SYS.FindSpecies( species1 );
		const int is2 = m_SYS.FindSpecies( species2 );
		if (is1 < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Did not find species 1 (\"%s\") from \"%s\" in %s.\n\n",
				species1.c_str(), list_zblbl[ z ]->GetKey(), PKDatabaseLineString( list_zblbl[ z ]->GetLineNumber() ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		if (is2 < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Did not find species 2 (\"%s\") from \"%s\" in %s.\n\n",
				species2.c_str(), list_zblbl[ z ]->GetKey(), PKDatabaseLineString( list_zblbl[ z ]->GetLineNumber() ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		if ((list_zblbl[ z ]->GetType() != PK_DATABASE_TYPE_REAL) && (list_zblbl[ z ]->GetType() != PK_DATABASE_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Expected \"%s\" to be Real, but found \"%s\" in %s.\n\n",
				list_zblbl[ z ]->GetKey(), PKDatabaseTypeString( list_zblbl[ z ]->GetType() ), PKDatabaseLineString( list_zblbl[ z ]->GetLineNumber() ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		const double tval = list_zblbl[ z ]->GetReal();
		if ((tval != -1.0) && (tval != 0.0) && (tval < 0.1)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"%s\" must be -1 (automatic), 0 (off) or at least 0.1 Angstrom, but %g was given in %s.\n\n",
				list_zblbl[ z ]->GetKey(), tval, PKDatabaseLineString( list_zblbl[ z ]->GetLineNumber() ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
		// The zbl_bond_length matrix is always symmetric by definition
		// With both A_B and B_A given, the key later in alphabetical order sets both (the database sorts the keys)
		m_mZBLManualBondLengths( is1, is2 ) = tval;
		m_mZBLManualBondLengths( is2, is1 ) = tval;
		list_zblbl[ z ]->Touch();
	}


	if (!m_pDBModelSection->GetBoolean( m_bExportRadialBasis, "export_radial_basis", "CPKModel_XFlare::Parse_Input()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;


	CPKDatabaseSection *sec_kernel;

	sec_kernel = NULL;

	// Loop over all kernels
	while ((sec_kernel = m_pDBModelSection->GetNextSubsectionByName( "Kernel", sec_kernel )) != NULL) {

		sec_kernel->Touch();

		// Stored in the state file, to warn about changed settings on a restart
		CPKXFlareKernelFingerprint fp;

		if (!sec_kernel->GetFlag( ts, "type", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		fp.m_sKernelType = ts;

		if (Match( ts, "NDP" )) {

			double sigma;
			int power;

			if (!sec_kernel->GetInteger( power, "power", "CPKModel_XFlare::Parse_Input()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (power <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"power\" must be positive, but %d was given in %s.\n\n",
					power, PKDatabaseLineString( li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			if (!sec_kernel->GetReal( sigma, "sigma", "CPKModel_XFlare::Parse_Input()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (sigma <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"sigma\" must be positive, but %f was given in %s.\n\n",
					sigma, PKDatabaseLineString( li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			// sigma is given in kJ mol^-1
			m_pImpl->m_oaKernels.push_back( new CXF_NormalizedDotProduct( m_IN, sigma * m_fUnitFactor, power ) );

			fp.m_iKernelPower = power;

		} else {

			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown kernel type \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		std::string selector_env;
		int selector_env_line;

		if (!sec_kernel->GetFlag( selector_env, "env_selector", "CPKModel_XFlare::Parse_Input()", &selector_env_line ))
			return PK_ERR_INVALID_FILE_FORMAT;


		double thresh_env;
		int thresh_env_line;

		// The range is checked below, as it depends on the selector
		if (!sec_kernel->GetReal( thresh_env, "env_thresh", "CPKModel_XFlare::Parse_Input()", &thresh_env_line ))
			return PK_ERR_INVALID_FILE_FORMAT;

		m_faThresholdEnv.push_back( thresh_env );


		int max_nenvs;

		if (!sec_kernel->GetInteger( max_nenvs, "env_add_max", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (max_nenvs < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"env_add_max\" must be at least 0, but %d was given in %s.\n\n",
				max_nenvs, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_iaMaxNEnvs.push_back( max_nenvs );


		int buffer_size;

		if (!sec_kernel->GetInteger( buffer_size, "env_buffer", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (buffer_size < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"env_buffer\" must be at least 1, but %d was given in %s.\n\n",
				buffer_size, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_iaCURBuffer.push_back( buffer_size );


		CPKDatabaseSection *sec_desc;

		if ((sec_desc = sec_kernel->GetNextSubsectionByName( "Descriptor" )) == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Missing \"Descriptor\" subsection in \"Kernel\" section in %s.\n\n",
				PKDatabaseLineString( sec_kernel->GetLineNumber() ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		sec_desc->Touch();

		if (!sec_desc->GetFlag( ts, "type", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		fp.m_sDescriptorType = ts;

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
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown descriptor type \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		// Read after the descriptor type, which sets their defaults
		int avg_nenvs, min_nenvs;

		if (!sec_kernel->GetInteger( avg_nenvs, "nenvs_avg", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (avg_nenvs < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"nenvs_avg\" must be at least 0, but %d was given in %s.\n\n",
				avg_nenvs, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (!sec_kernel->GetInteger( min_nenvs, "nenvs_min", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (min_nenvs < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"nenvs_min\" must be at least 0, but %d was given in %s.\n\n",
				min_nenvs, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if ((avg_nenvs > 0) && (min_nenvs > avg_nenvs)) {
			// A default nenvs_min the user never set would be confusing in the message
			const bool min_default = (sec_kernel->GetNextEntryByKey( "nenvs_min" )->GetSource() == PK_DATABASE_SOURCE_DEFAULT);
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"nenvs_min\" (%d%s%s) must not exceed \"nenvs_avg\" (%d) in \"Kernel\" section in %s.\n\n",
				min_nenvs, min_default ? ", the default for " : "", min_default ? fp.m_sDescriptorType.c_str() : "",
				avg_nenvs, PKDatabaseLineString( sec_kernel->GetLineNumber() ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_iaAvgEnvPerType.push_back( avg_nenvs );
		m_iaMinEnvPerType.push_back( min_nenvs );


		const char *cutoff_function, *radial_basis;
		int cutoff_polynomial_expo;
		double cutoff_rh_alpha, cutoff_rh_k;

		if (!sec_desc->GetFlag( ts, "cutoff_function", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (Match( ts, "quadratic" ))
			cutoff_function = "quadratic";
		else if (Match( ts, "polynomial" ))
			cutoff_function = "polynomial";
		else if (Match( ts, "rational_hermite" ))
			cutoff_function = "rational_hermite";
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown cutoff function \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (!sec_desc->GetInteger( cutoff_polynomial_expo, "cutoff_polynomial_expo", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (cutoff_polynomial_expo < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"cutoff_polynomial_expo\" must be at least 1, but %d was given in %s.\n\n",
				cutoff_polynomial_expo, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (!sec_desc->GetReal( cutoff_rh_alpha, "cutoff_rh_alpha", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if ((cutoff_rh_alpha < 0) || (cutoff_rh_alpha > 1)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"cutoff_rh_alpha\" must be in [0, 1], but %g was given in %s.\n\n",
				cutoff_rh_alpha, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (!sec_desc->GetReal( cutoff_rh_k, "cutoff_rh_k", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (cutoff_rh_k <= 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"cutoff_rh_k\" must be greater than 0, but %g was given in %s.\n\n",
				cutoff_rh_k, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (!sec_desc->GetFlag( ts, "radial_basis", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (Match( ts, "chebyshev" ))
			radial_basis = "chebyshev";
		else if (Match( ts, "agnesi" ))
			radial_basis = "agnesi";
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown radial basis set \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		double agnesi_p, agnesi_q;

		if (!sec_desc->GetReal( agnesi_p, "agnesi_p", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (agnesi_p <= 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"agnesi_p\" must be greater than 0, but %g was given in %s.\n\n",
				agnesi_p, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (!sec_desc->GetReal( agnesi_q, "agnesi_q", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if ((agnesi_q <= agnesi_p) || (agnesi_q <= 1)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"agnesi_q\" must be greater than agnesi_p (%g) and 1, but %g was given in %s.\n\n",
				agnesi_p, agnesi_q, PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		std::vector<int> nbas_rad;
		int nbas_rad_li, lmax;

		if (!sec_desc->GetIntegerList( nbas_rad, "nbas_rad", "CPKModel_XFlare::Parse_Input()", &nbas_rad_li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		for (z=0;z<(int)nbas_rad.size();z++) {
			if (nbas_rad[ z ] < 1) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"nbas_rad\" must be at least 1, but %d was given in %s.\n\n",
					nbas_rad[ z ], PKDatabaseLineString( nbas_rad_li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}


		// Here, we already have the infrastructure to manually override either all
		// (or some) Agnesi r_min matrix elements or all (or some) Agnesi r0 matrix elements.
		// Entries <= 0.0 mean no override, i.e. take the default or automatic value.
		// As default, we set all entries to -1.0 = automatic.
		// Closest distances given here are used as they are: unlike the automatic ones,
		// they are not scaled by 1/1.1 for thermal vibrations, so the input has to give the final value.

		CPKLAMatrixD agnesi_manual_rmin_mat = CPKLAMatrixD::Constant( m_IN, m_SYS.m_iNSpecies, m_SYS.m_iNSpecies, -1.0 );

		std::vector<CPKDatabaseEntry*> list_rmin = sec_desc->GetEntriesStartingWith( "agnesi_mindist_pair_" );

		if (sec_desc->KeyExists( "agnesi_mindist_matrix" )) {
			if (list_rmin.size() != 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Cannot specify agnesi_mindist_matrix and agnesi_mindist_pair_X_X at the same time.\n\n" );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			std::vector<std::vector<double>> temp_faa;
			if (!sec_desc->GetRealMatrix( temp_faa, "agnesi_mindist_matrix", "CPKModel_XFlare::Parse_Input()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;
			agnesi_manual_rmin_mat = CPKLAMatrixD( m_IN, temp_faa );
			if ((agnesi_manual_rmin_mat.GetRows() != m_SYS.m_iNSpecies) || (agnesi_manual_rmin_mat.GetCols() != m_SYS.m_iNSpecies)) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: agnesi_mindist_matrix must be a square matrix matching species count, but found %d x %d in %s.\n\n",
					agnesi_manual_rmin_mat.GetRows(), agnesi_manual_rmin_mat.GetCols(), PKDatabaseLineString( li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}

		for ( z=0;z<(int)list_rmin.size();z++) {
			const char *tkey = list_rmin[ z ]->GetKey() + strlen( "agnesi_mindist_pair_" ); // After "agnesi_mindist_pair_"
			const char *p = strchr( tkey, '_' );
			if (p == NULL) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Missing underscore in \"%s\" in %s.\n\n",
					list_rmin[ z ]->GetKey(), PKDatabaseLineString( list_rmin[ z ]->GetLineNumber() ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			const std::string species1 = std::string( tkey, p-tkey );
			const std::string species2 = std::string( p+1 );
			const int is1 = m_SYS.FindSpecies( species1 );
			const int is2 = m_SYS.FindSpecies( species2 );
			if (is1 < 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Did not find species 1 (\"%s\") from \"%s\" in %s.\n\n",
					species1.c_str(), list_rmin[ z ]->GetKey(), PKDatabaseLineString( list_rmin[ z ]->GetLineNumber() ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			if (is2 < 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Did not find species 2 (\"%s\") from \"%s\" in %s.\n\n",
					species2.c_str(), list_rmin[ z ]->GetKey(), PKDatabaseLineString( list_rmin[ z ]->GetLineNumber() ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			if ((list_rmin[ z ]->GetType() != PK_DATABASE_TYPE_REAL) && (list_rmin[ z ]->GetType() != PK_DATABASE_TYPE_INTEGER)) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Expected \"%s\" to be Real, but found \"%s\" in %s.\n\n",
					list_rmin[ z ]->GetKey(), PKDatabaseTypeString( list_rmin[ z ]->GetType() ), PKDatabaseLineString( list_rmin[ z ]->GetLineNumber() ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			const double tval = list_rmin[ z ]->GetReal();
			// The rmin matrix is always symmetric by definition
			// With both A_B and B_A given, the key later in alphabetical order sets both (the database sorts the keys)
			agnesi_manual_rmin_mat( is1, is2 ) = tval;
			agnesi_manual_rmin_mat( is2, is1 ) = tval;
			list_rmin[ z ]->Touch();
		}


		CPKLAMatrixD agnesi_manual_r0_mat   = CPKLAMatrixD::Constant( m_IN, m_SYS.m_iNSpecies, m_SYS.m_iNSpecies, -1.0 );

		std::vector<CPKDatabaseEntry*> list_r0 = sec_desc->GetEntriesStartingWith( "agnesi_r0_pair_" );

		if (sec_desc->KeyExists( "agnesi_r0_matrix" )) {
			if (list_r0.size() != 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Cannot specify agnesi_r0_matrix and agnesi_r0_pair_X_X at the same time.\n\n" );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			std::vector<std::vector<double>> temp_faa;
			if (!sec_desc->GetRealMatrix( temp_faa, "agnesi_r0_matrix", "CPKModel_XFlare::Parse_Input()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;
			agnesi_manual_r0_mat = CPKLAMatrixD( m_IN, temp_faa );
			if ((agnesi_manual_r0_mat.GetRows() != m_SYS.m_iNSpecies) || (agnesi_manual_r0_mat.GetCols() != m_SYS.m_iNSpecies)) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: agnesi_r0_matrix must be a square matrix matching species count, but found %d x %d in %s.\n\n",
					agnesi_manual_r0_mat.GetRows(), agnesi_manual_r0_mat.GetCols(), PKDatabaseLineString( li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}

		for ( z=0;z<(int)list_r0.size();z++) {
			const char *tkey = list_r0[ z ]->GetKey() + strlen( "agnesi_r0_pair_" ); // After "agnesi_r0_pair_"
			const char *p = strchr( tkey, '_' );
			if (p == NULL) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Missing underscore in \"%s\" in %s.\n\n",
					list_r0[ z ]->GetKey(), PKDatabaseLineString( list_r0[ z ]->GetLineNumber() ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			const std::string species1 = std::string( tkey, p-tkey );
			const std::string species2 = std::string( p+1 );
			const int is1 = m_SYS.FindSpecies( species1 );
			const int is2 = m_SYS.FindSpecies( species2 );
			if (is1 < 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Did not find species 1 (\"%s\") from \"%s\" in %s.\n\n",
					species1.c_str(), list_r0[ z ]->GetKey(), PKDatabaseLineString( list_r0[ z ]->GetLineNumber() ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			if (is2 < 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Did not find species 2 (\"%s\") from \"%s\" in %s.\n\n",
					species2.c_str(), list_r0[ z ]->GetKey(), PKDatabaseLineString( list_r0[ z ]->GetLineNumber() ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			if ((list_r0[ z ]->GetType() != PK_DATABASE_TYPE_REAL) && (list_r0[ z ]->GetType() != PK_DATABASE_TYPE_INTEGER)) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Expected \"%s\" to be Real, but found \"%s\" in %s.\n\n",
					list_r0[ z ]->GetKey(), PKDatabaseTypeString( list_r0[ z ]->GetType() ), PKDatabaseLineString( list_r0[ z ]->GetLineNumber() ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
			const double tval = list_r0[ z ]->GetReal();
			// The r0 matrix is not necessarily symmetric
			agnesi_manual_r0_mat( is1, is2 ) = tval;
			list_r0[ z ]->Touch();
		}


		// "neighbor": one radial basis size per neighbor species
		bool nbas_rad_by_type;

		if (!sec_desc->GetFlag( ts, "nbas_rad_mode", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		fp.m_sNBasRadMode = ts;

		if (Match( ts, "uniform" ))
			nbas_rad_by_type = false;
		else if (Match( ts, "neighbor" ))
			nbas_rad_by_type = true;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown nbas_rad mode \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (!nbas_rad_by_type && (nbas_rad.size() != 1)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: nbas_rad mode \"uniform\" needs exactly 1 value, but %d were given in %s.\n\n",
				(int)nbas_rad.size(), PKDatabaseLineString( nbas_rad_li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (nbas_rad_by_type) {

			if (GetSystem()->m_iNSpecies < 1) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: nbas_rad mode \"neighbor\" needs the atom species, which are not yet known.\n\n" );
				return PK_ERR_INVALID_CALL;
			}

			if ((int)nbas_rad.size() != GetSystem()->m_iNSpecies) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: nbas_rad mode \"neighbor\" needs %d value(s) for %d species, but %d were given in %s.\n\n",
					GetSystem()->m_iNSpecies, GetSystem()->m_iNSpecies, (int)nbas_rad.size(), PKDatabaseLineString( nbas_rad_li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}

		// B1 has no angular part (an "lmax" entry stays untouched and is reported as unknown)
		lmax = 0;

		if (desc_type != XFLARE_DESCRIPTOR_B1) {

			if (!sec_desc->GetInteger( lmax, "lmax", "CPKModel_XFlare::Parse_Input()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (lmax < 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: \"lmax\" must be at least 0, but %d was given in %s.\n\n",
					lmax, PKDatabaseLineString( li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}


		std::vector<double> cutoff;
		int cutoff_li;

		if (!sec_desc->GetRealList( cutoff, "cutoff", "CPKModel_XFlare::Parse_Input()", &cutoff_li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		for (z=0;z<(int)cutoff.size();z++) {
			if (cutoff[ z ] <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: All cutoff values must be positive, but %f was given in %s.\n\n",
					cutoff[ z ], PKDatabaseLineString( cutoff_li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}


		int cutoff_mode;

		if (!sec_desc->GetFlag( ts, "cutoff_mode", "CPKModel_XFlare::Parse_Input()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		fp.m_sCutoffMode = ts;

		if (Match( ts, "uniform" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_UNIFORM;
		else if (Match( ts, "central" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_CENTRAL;
		else if (Match( ts, "neighbor" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_NEIGHBOR;
		else if (Match( ts, "pairs" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_PAIRS;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown cutoff mode \"%s\" in %s.\n\n",
				ts.c_str(), PKDatabaseLineString( li ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		CutoffType cutoff_type; // Enum for the cutoff function type

		// The parameters for the cutoff function
		std::vector<double> cutoff_params;

		if (strcmp_nocase( cutoff_function, "quadratic" ) == 0) {
			cutoff_type = CutoffType::Quadratic;
			// No parameters
		} else if (strcmp_nocase( cutoff_function, "polynomial" ) == 0) {
			cutoff_type = CutoffType::Polynomial;
			cutoff_params.push_back( cutoff_polynomial_expo );
		} else if (strcmp_nocase( cutoff_function, "rational_hermite" ) == 0) {
			cutoff_type = CutoffType::RationalHermite;
			cutoff_params.push_back( cutoff_rh_alpha );
			cutoff_params.push_back( cutoff_rh_k );
		} else {
			PKABORT; // Never happens
		}


		if ((cutoff_mode == XFLARE_CUTOFF_MODE_UNIFORM) && !nbas_rad_by_type) {

			if (cutoff.size() != 1) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Cutoff mode \"uniform\" needs exactly 1 value, but %d were given in %s.\n\n",
					(int)cutoff.size(), PKDatabaseLineString( cutoff_li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			switch( desc_type ) {
				case XFLARE_DESCRIPTOR_B1:        AddDescriptor_B1(        cutoff[ 0 ], nbas_rad[ 0 ],       cutoff_function, cutoff_params, radial_basis ); break;
				case XFLARE_DESCRIPTOR_B2:        AddDescriptor_B2(        cutoff[ 0 ], nbas_rad[ 0 ], lmax, cutoff_function, cutoff_params, radial_basis ); break;
				case XFLARE_DESCRIPTOR_B2_SIMPLE: AddDescriptor_B2_Simple( cutoff[ 0 ], nbas_rad[ 0 ], lmax, cutoff_function, cutoff_params, radial_basis ); break;
				case XFLARE_DESCRIPTOR_B2_NORM:   AddDescriptor_B2_Norm(   cutoff[ 0 ], nbas_rad[ 0 ], lmax, cutoff_function, cutoff_params, radial_basis ); break;
				case XFLARE_DESCRIPTOR_B3:        AddDescriptor_B3(        cutoff[ 0 ], nbas_rad[ 0 ], lmax, cutoff_function, cutoff_params, radial_basis ); break;
			}


			if (strcmp_nocase( radial_basis, "agnesi" ) == 0) {

				CXF_AgnesiParams *pagnesi = NULL;
				const CPKLAMatrixD *pcutoffs = NULL;
				const std::string *pdesc_name = NULL;
				const std::vector<int> *pnbas_rad = NULL;

				switch( desc_type ) {
					case XFLARE_DESCRIPTOR_B1: {
						CXF_B1 *pdesc = (CXF_B1*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
					case XFLARE_DESCRIPTOR_B2: {
						CXF_B2 *pdesc = (CXF_B2*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
					case XFLARE_DESCRIPTOR_B2_SIMPLE: {
						CXF_B2_Simple *pdesc = (CXF_B2_Simple*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
					case XFLARE_DESCRIPTOR_B2_NORM: {
						CXF_B2_Norm *pdesc = (CXF_B2_Norm*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
					case XFLARE_DESCRIPTOR_B3: {
						CXF_B3 *pdesc = (CXF_B3*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
				}

				if (pagnesi != NULL) {

					CPKLAMatrixD r0_mat = PrepareAgnesiR0Matrix(
						&agnesi_manual_rmin_mat,
						&agnesi_manual_r0_mat,
						*pcutoffs,
						*pnbas_rad,
						agnesi_p,
						agnesi_q,
						cutoff_type,
						cutoff_params
					);

					pagnesi->Init( r0_mat, *pcutoffs, agnesi_p, agnesi_q, pdesc_name->c_str() );
				}
			}


			if (m_bExportRadialBasis) {

				m_IN.pkiprintf( "Exporting radial basis for kernel %d...\n", (int)m_pImpl->m_oaDescriptors.size() );

				char buf1[ 128 ];
				char buf2[ 128 ];

				sprintf( buf1, "radial-basis-kernel%d-%s.csv", (int)m_pImpl->m_oaDescriptors.size(), cutoff_function );
				sprintf( buf2, "radial-basis-kernel%d-nocutoff.csv", (int)m_pImpl->m_oaDescriptors.size() );

				if (strcmp_nocase( radial_basis, "chebyshev" ) == 0) {

					// With cutoff function
					PlotRadBasis_Chebyshev(
						buf1,
						cutoff[ 0 ],
						200,
						nbas_rad[ 0 ],
						cutoff[ 0 ],
						cutoff_function,
						cutoff_params
					);

					// Without cutoff function
					PlotRadBasis_Chebyshev(
						buf2,
						cutoff[ 0 ],
						200,
						nbas_rad[ 0 ],
						cutoff[ 0 ],
						NULL,
						std::vector<double>()
					);

				} else if (strcmp_nocase( radial_basis, "agnesi" ) == 0) {

					CXF_AgnesiParams *pagnesi = NULL;

					switch( desc_type ) {
						case XFLARE_DESCRIPTOR_B1:        pagnesi = &((CXF_B1*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
						case XFLARE_DESCRIPTOR_B2:        pagnesi = &((CXF_B2*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
						case XFLARE_DESCRIPTOR_B2_SIMPLE: pagnesi = &((CXF_B2_Simple*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
						case XFLARE_DESCRIPTOR_B2_NORM:   pagnesi = &((CXF_B2_Norm*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
						case XFLARE_DESCRIPTOR_B3:        pagnesi = &((CXF_B3*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
					}

					// r0 is per species pair, also with a uniform cutoff
					for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {

						for (int zc=0;zc<m_SYS.m_iNSpecies;zc++) {

							sprintf( buf1, "radial-basis-kernel%d-%s-%s-%s.csv",
								(int)m_pImpl->m_oaDescriptors.size(), m_SYS.m_saTypes[ zr ].c_str(),
								m_SYS.m_saTypes[ zc ].c_str(), cutoff_function );

							sprintf( buf2, "radial-basis-kernel%d-%s-%s-nocutoff.csv",
								(int)m_pImpl->m_oaDescriptors.size(), m_SYS.m_saTypes[ zr ].c_str(),
								m_SYS.m_saTypes[ zc ].c_str() );

							// With cutoff function
							PlotRadBasis_Agnesi(
								buf1,
								cutoff[ 0 ],
								200,
								nbas_rad[ 0 ],
								cutoff[ 0 ],
								pagnesi->r0( zr, zc ), // r0
								pagnesi->p, // p
								pagnesi->q, // q
								cutoff_function,
								cutoff_params
							);

							// Without cutoff function
							PlotRadBasis_Agnesi(
								buf2,
								cutoff[ 0 ],
								200,
								nbas_rad[ 0 ],
								cutoff[ 0 ],
								pagnesi->r0( zr, zc ), // r0
								pagnesi->p, // p
								pagnesi->q, // q
								NULL,
								std::vector<double>()
							);
						}
					}

				} else {
					PKABORT;
				}

				m_IN.pkiprintf( "Done.\n" );

			} // END if m_bExportRadialBasis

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
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: %s (%s)\n\n",
					err.c_str(), PKDatabaseLineString( cutoff_li ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			m_IN.pkiprintf( "\nCutoff matrix of kernel %d (cutoff mode \"%s\"):\n", KernelCount(), ts.c_str() );
			PrintCutoffMatrix( desc_cutoffs );

			std::vector<int> desc_nbas_rad;

			if (nbas_rad_by_type) {
				desc_nbas_rad = nbas_rad;
				m_IN.pkiprintf( "Radial basis sizes of kernel %d (mode \"neighbor\"):\n", KernelCount() );
				PrintNBasRad( desc_nbas_rad );
			} else
				desc_nbas_rad.assign( GetSystem()->m_iNSpecies, nbas_rad[ 0 ] );

			switch( desc_type ) {
				case XFLARE_DESCRIPTOR_B1:        AddDescriptor_B1(        desc_cutoffs, desc_nbas_rad,       cutoff_function, cutoff_params, radial_basis ); break;
				case XFLARE_DESCRIPTOR_B2:        AddDescriptor_B2(        desc_cutoffs, desc_nbas_rad, lmax, cutoff_function, cutoff_params, radial_basis ); break;
				case XFLARE_DESCRIPTOR_B2_SIMPLE: AddDescriptor_B2_Simple( desc_cutoffs, desc_nbas_rad, lmax, cutoff_function, cutoff_params, radial_basis ); break;
				case XFLARE_DESCRIPTOR_B2_NORM:   AddDescriptor_B2_Norm(   desc_cutoffs, desc_nbas_rad, lmax, cutoff_function, cutoff_params, radial_basis ); break;
				case XFLARE_DESCRIPTOR_B3:        AddDescriptor_B3(        desc_cutoffs, desc_nbas_rad, lmax, cutoff_function, cutoff_params, radial_basis ); break;
			}


			if (strcmp_nocase( radial_basis, "agnesi" ) == 0) {

				CXF_AgnesiParams *pagnesi = NULL;
				const CPKLAMatrixD *pcutoffs = NULL;
				const std::string *pdesc_name = NULL;
				const std::vector<int> *pnbas_rad = NULL;

				switch( desc_type ) {
					case XFLARE_DESCRIPTOR_B1: {
						CXF_B1 *pdesc = (CXF_B1*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
					case XFLARE_DESCRIPTOR_B2: {
						CXF_B2 *pdesc = (CXF_B2*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
					case XFLARE_DESCRIPTOR_B2_SIMPLE: {
						CXF_B2_Simple *pdesc = (CXF_B2_Simple*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
					case XFLARE_DESCRIPTOR_B2_NORM: {
						CXF_B2_Norm *pdesc = (CXF_B2_Norm*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
					case XFLARE_DESCRIPTOR_B3: {
						CXF_B3 *pdesc = (CXF_B3*)m_pImpl->m_oaDescriptors.back();
						pagnesi    = &pdesc->m_agnesi_params;
						pcutoffs   = &pdesc->m_cutoffs;
						pdesc_name = &pdesc->m_descriptor_name;
						pnbas_rad  = &pdesc->m_nbas_rad;
					}	break;
				}

				if (pagnesi != NULL) {

					CPKLAMatrixD r0_mat = PrepareAgnesiR0Matrix(
						&agnesi_manual_rmin_mat,
						&agnesi_manual_r0_mat,
						*pcutoffs,
						*pnbas_rad,
						agnesi_p,
						agnesi_q,
						cutoff_type,
						cutoff_params
					);

					pagnesi->Init( r0_mat, *pcutoffs, agnesi_p, agnesi_q, pdesc_name->c_str() );
				}
			}


			if (m_bExportRadialBasis) {

				m_IN.pkiprintf( "Exporting radial basis for kernel %d...\n", (int)m_pImpl->m_oaDescriptors.size() );

				for (int zr=0;zr<m_SYS.m_iNSpecies;zr++) {

					for (int zc=0;zc<m_SYS.m_iNSpecies;zc++) {

						char buf1[ 128 ];
						char buf2[ 128 ];

						sprintf( buf1, "radial-basis-kernel%d-%s-%s-%s.csv",
							(int)m_pImpl->m_oaDescriptors.size(), m_SYS.m_saTypes[ zr ].c_str(),
							m_SYS.m_saTypes[ zc ].c_str(), cutoff_function );

						sprintf( buf2, "radial-basis-kernel%d-%s-%s-nocutoff.csv",
							(int)m_pImpl->m_oaDescriptors.size(), m_SYS.m_saTypes[ zr ].c_str(),
							m_SYS.m_saTypes[ zc ].c_str() );

						// zr is the central species, zc the neighbor, whose nbas_rad the descriptors use
						if (strcmp_nocase( radial_basis, "chebyshev" ) == 0) {

							// With cutoff function
							PlotRadBasis_Chebyshev(
								buf1,
								desc_cutoffs( zr, zc ),
								200,
								desc_nbas_rad[ zc ],
								desc_cutoffs( zr, zc ),
								cutoff_function,
								cutoff_params
							);

							// Without cutoff function
							PlotRadBasis_Chebyshev(
								buf2,
								desc_cutoffs( zr, zc ),
								200,
								desc_nbas_rad[ zc ],
								desc_cutoffs( zr, zc ),
								NULL,
								std::vector<double>()
							);

						} else if (strcmp_nocase( radial_basis, "agnesi" ) == 0) {

							CXF_AgnesiParams *pagnesi = NULL;

							switch( desc_type ) {
								case XFLARE_DESCRIPTOR_B1:        pagnesi = &((CXF_B1*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
								case XFLARE_DESCRIPTOR_B2:        pagnesi = &((CXF_B2*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
								case XFLARE_DESCRIPTOR_B2_SIMPLE: pagnesi = &((CXF_B2_Simple*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
								case XFLARE_DESCRIPTOR_B2_NORM:   pagnesi = &((CXF_B2_Norm*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
								case XFLARE_DESCRIPTOR_B3:        pagnesi = &((CXF_B3*)m_pImpl->m_oaDescriptors.back())->m_agnesi_params; break;
							}

							// With cutoff function
							PlotRadBasis_Agnesi(
								buf1,
								desc_cutoffs( zr, zc ),
								200,
								desc_nbas_rad[ zc ],
								desc_cutoffs( zr, zc ),
								pagnesi->r0( zr, zc ), // r0
								pagnesi->p, // p
								pagnesi->q, // q
								cutoff_function,
								cutoff_params
							);

							// Without cutoff function
							PlotRadBasis_Agnesi(
								buf2,
								desc_cutoffs( zr, zc ),
								200,
								desc_nbas_rad[ zc ],
								desc_cutoffs( zr, zc ),
								pagnesi->r0( zr, zc ), // r0
								pagnesi->p, // p
								pagnesi->q, // q
								NULL,
								std::vector<double>()
							);

						} else {
							PKABORT;
						}
					}
				}

				m_IN.pkiprintf( "Done.\n" );

			} // END if m_bExportRadialBasis

		}

		fp.m_iaNBasRad = nbas_rad;
		fp.m_iLMax = lmax;
		fp.m_faCutoff = cutoff;
		fp.m_sRadialBasis = radial_basis;
		fp.m_sCutoffFunction = cutoff_function;
		fp.m_iCutoffPolynomialExpo = cutoff_polynomial_expo;
		fp.m_fCutoffRHAlpha = cutoff_rh_alpha;
		fp.m_fCutoffRHK = cutoff_rh_k;
		fp.m_fAgnesiP = agnesi_p;
		fp.m_fAgnesiQ = agnesi_q;
		fp.m_faAgnesiMinDistMatrix.clear();
		fp.m_faAgnesiR0Matrix.clear();
		for (int zr=0;zr<m_SYS.m_iNSpecies;zr++)
			for (int zc=0;zc<m_SYS.m_iNSpecies;zc++) {
				fp.m_faAgnesiMinDistMatrix.push_back( agnesi_manual_rmin_mat( zr, zc ) );
				fp.m_faAgnesiR0Matrix.push_back( agnesi_manual_r0_mat( zr, zc ) );
			}

		m_oaKernelFingerprints.push_back( fp );


		// Here, the kind of environment selector is chosen for each kernel.
		// The two env_thresh ranges only share 0, so a value meant for the other selector is caught.

		CPKXFlareSelector *psel;

		if (Match( selector_env, "raw_local" )) {

			if ((thresh_env < 0.0) || (thresh_env > 1.0)) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: With env_selector = raw_local, \"env_thresh\" is a raw local uncertainty in [0, 1], but %f was given in %s.\n\n",
					thresh_env, PKDatabaseLineString( thresh_env_line ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			// Only comparable when both are raw local uncertainties
			if (Match( trigger_ref, "max_local" ) && (thresh_env > m_fThresholdRef))
				m_IN.pkiprintf_warn( "\nCPKModel_XFlare::Parse_Input(): Warning: env_thresh = %f > ref_thresh = %f for kernel %d. This is most likely not a good idea.\n\n",
					thresh_env, m_fThresholdRef, KernelCount() );

			psel = new CPKXFlareSelector_RawLocal(
					*this, thresh_env, max_nenvs,
					m_fThresholdError, m_iHighErrorEnvs // These two are for picking high-error atom environments (could be different per kernel in future)
				);

		} else if (Match( selector_env, "scaled_local" )) {

			if ((thresh_env != 0.0) && (thresh_env <= 1.0)) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: With scaled_local as selector, \"env_thresh\" is a force error in kJ mol^-1 Angstrom^-1 and should be 0 or in the range of the expected force errors, but %f was given in %s.\n\n",
					thresh_env, PKDatabaseLineString( thresh_env_line ).c_str() );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			psel = new CPKXFlareSelector_ScaledLocal(
					*this, m_iHistoryRef, thresh_env, max_nenvs,
					m_fThresholdError, m_iHighErrorEnvs  // These two are for picking high-error atom environments (could be different per kernel in future)
				);

		} else {

			m_IN.pkiprintf_err( "\nCPKModel_XFlare::Parse_Input(): Error: Unknown env_selector \"%s\" in %s.\n\n",
				selector_env.c_str(), PKDatabaseLineString( selector_env_line ).c_str() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_oaSelectors.push_back( psel );

		if ((thresh_env == 0.0) && (max_nenvs == 0) && (m_iHighErrorEnvs == 0))
			m_IN.pkiprintf_warn( "\nCPKModel_XFlare::Parse_Input(): Warning: Kernel %d adds no atom environments after the first reference step (env_thresh = 0, env_add_max = 0, high_err_nenvs = 0).\n\n",
				KernelCount() );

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












/******************************************************************************************************
****    Set Model Parameters from Host Side    ********************************************************
******************************************************************************************************/




int CPKModel_XFlare::HostKernelSet() {

	// When there were some kernel(s) defined in the input file, but the host also defines kernels or descriptors,
	// delete all kernels from the input file (override).

	if (!m_bHostKernelSet) {

		// Per-kernel values the host sent before its first kernel would be deleted with the kernels
		std::string lost;
		CPKDatabaseSection *sec_kernel = NULL;

		while ((sec_kernel = m_pDBModelSection->GetNextSubsectionByName( "Kernel", sec_kernel )) != NULL) {

			CPKDatabaseEntry *pe = NULL;

			while ((pe = sec_kernel->GetNextEntry( pe )) != NULL)
				if (pe->GetSource() == PK_DATABASE_SOURCE_HOST)
					lost += std::string( lost.empty() ? "" : ", " ) + pe->GetKey();

			CPKDatabaseSection *sec_desc = NULL;

			while ((sec_desc = sec_kernel->GetNextSubsectionByName( "Descriptor", sec_desc )) != NULL) {
				pe = NULL;
				while ((pe = sec_desc->GetNextEntry( pe )) != NULL)
					if (pe->GetSource() == PK_DATABASE_SOURCE_HOST)
						lost += std::string( lost.empty() ? "" : ", " ) + pe->GetKey();
			}
		}

		if (!lost.empty()) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: \"%s\" replaces all kernels, which would discard the\n",
				m_pTempParameter->m_sParameterName.c_str() );
			m_IN.pkiprintf_err( "    per-kernel values the host has already set: %s.\n", lost.c_str() );
			m_IN.pkiprintf_err( "    Send \"Kernel\" and \"Descriptor\" first, then the per-kernel values.\n\n" );
			return PK_ERR_INVALID_CALL;
		}

		// Only kernels from the input file are left: one made by the host always holds a host value
		// Get number of deleted "Kernel" subsections
		const int ti = m_pDBModelSection->DeleteAllSubsectionsByName( "Kernel" );

		if (ti != 0) {
			m_IN.pkiprintf_warn( "\nCPKModel_XFlare::SetModelParameter_Process(): Warning: Host program sent kernel definitions.\n" );
			m_IN.pkiprintf_warn( "                                              Will ignore %d kernels from input file.\n\n",
				ti );
		}

		m_bHostKernelSet = true;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::SetModelParameter_Process() {

	const CPKModelParameterValue *pval;

	// Parse_Input() reads the database only when the model is initialized
	if (m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Cannot set \"%s\", the model was already initialized.\n\n",
			m_pTempParameter->m_sParameterName.c_str() );
		return PK_ERR_INVALID_CALL;
	}

	// Each branch validates the values before touching the database, so a rejected call changes nothing

	/*******************************************************************************************************/
	if (Match( m_pTempParameter->m_sParameterName, "Kernel" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		const int ret = HostKernelSet();

		if (ret != PK_SUCCESS)
			return ret;

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		sec_kernel->CreateEntry_Flag( "type", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST );

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "Descriptor" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		const int ret = HostKernelSet();

		if (ret != PK_SUCCESS)
			return ret;

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (sec_kernel->SubsectionExists( "Descriptor" )) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Descriptor for current kernel already added.\n\n" );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		sec_desc->CreateEntry_Flag( "type", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST );

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "cutoff" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword
		// Only the last kernel's descriptor gets the value, all other kernels keep their input values

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		std::vector<double> cutoff;

		if (pval->m_iType == PK_PARAMETER_TYPE_REALARRAY)
			cutoff = pval->ConstRealArray();
		else if ((pval->m_iType == PK_PARAMETER_TYPE_REAL) || (pval->m_iType == PK_PARAMETER_TYPE_INTEGER))
			cutoff.assign( 1, pval->ConstReal() );
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real or Real Array after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		// Always as a list, so it replaces both forms in the input file
		if (!sec_desc->CreateOrReplaceEntry_RealList( "cutoff", cutoff, PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "nbas_rad" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword
		// Only the last kernel's descriptor gets the value, all other kernels keep their input values

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		std::vector<int> nbas_rad;

		if (pval->m_iType == PK_PARAMETER_TYPE_INTARRAY)
			nbas_rad = pval->ConstIntArray();
		else if (pval->m_iType == PK_PARAMETER_TYPE_INTEGER)
			nbas_rad.assign( 1, (int)pval->ConstInteger() );
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer or Integer Array after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		// Always as a list, so it replaces both forms in the input file
		if (!sec_desc->CreateOrReplaceEntry_IntList( "nbas_rad", nbas_rad, PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "lmax" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Integer( "lmax", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "cutoff_mode" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Flag( "cutoff_mode", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "cutoff_function" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Flag( "cutoff_function", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "cutoff_polynomial_expo" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Integer( "cutoff_polynomial_expo", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "cutoff_rh_alpha" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Real( "cutoff_rh_alpha", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "cutoff_rh_k" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Real( "cutoff_rh_k", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "radial_basis" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Flag( "radial_basis", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "agnesi_p" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Real( "agnesi_p", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "agnesi_q" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Real( "agnesi_q", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "nbas_rad_mode" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		CPKDatabaseSection *sec_desc = sec_kernel->GetLastSubsectionByName( "Descriptor" );

		if (sec_desc == NULL)
			sec_desc = sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_HOST );

		if (!sec_desc->CreateOrReplaceEntry_Flag( "nbas_rad_mode", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "kernel_pow" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		// "power" is an Integer in the defaults and in Parse_Input()
		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (!sec_kernel->CreateOrReplaceEntry_Integer( "power", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "kernel_sigma" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (!sec_kernel->CreateOrReplaceEntry_Real( "sigma", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "env_thresh" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (!sec_kernel->CreateOrReplaceEntry_Real( "env_thresh", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "env_buffer" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (!sec_kernel->CreateOrReplaceEntry_Integer( "env_buffer", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "env_selector" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (!sec_kernel->CreateOrReplaceEntry_Flag( "env_selector", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "env_add_max" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (!sec_kernel->CreateOrReplaceEntry_Integer( "env_add_max", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "noise_e" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( "noise_e", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "noise_f" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( "noise_f", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "noise_s" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( "noise_s", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "train_stress" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_BOOLEAN) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Boolean after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Boolean( "train_stress", pval->ConstBoolean(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "nenvs_min" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (!sec_kernel->CreateOrReplaceEntry_Integer( "nenvs_min", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "nenvs_avg" )) {
	/*******************************************************************************************************/

		// Do *not* delete existing kernels from the input file when the host overrides just some keyword

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		CPKDatabaseSection *sec_kernel = m_pDBModelSection->GetLastSubsectionByName( "Kernel" );

		if (sec_kernel == NULL)
			sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_HOST );

		if (!sec_kernel->CreateOrReplaceEntry_Integer( "nenvs_avg", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "high_err_nenvs" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Integer( "high_err_nenvs", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "ref_history" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Integer( "ref_history", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "high_err_thresh" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( "high_err_thresh", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "ref_thresh" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( "ref_thresh", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "ref_interval" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( "ref_interval", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "ref_exponent" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( "ref_exponent", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "write_archive" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_BOOLEAN) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Boolean after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Boolean( "write_archive", pval->ConstBoolean(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "write_clusters" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_BOOLEAN) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Boolean after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Boolean( "write_clusters", pval->ConstBoolean(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "forced_ml" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_BOOLEAN) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Boolean after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Boolean( "forced_ml", pval->ConstBoolean(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "optimize_hyps" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType == PK_PARAMETER_TYPE_INTARRAY) {

			if (!m_pDBModelSection->CreateOrReplaceEntry_IntList( "optimize_hyps", pval->ConstIntArray(), PK_DATABASE_SOURCE_HOST ))
				return PK_ERR_INVALID_PARAMETER;

		} else if (pval->m_iType == PK_PARAMETER_TYPE_INTEGER) {

			// As a list with one entry, so it replaces both forms in the input file
			if (!m_pDBModelSection->CreateOrReplaceEntry_IntList( "optimize_hyps", std::vector<int>( 1, (int)pval->ConstInteger() ), PK_DATABASE_SOURCE_HOST ))
				return PK_ERR_INVALID_PARAMETER;

		} else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer or Integer Array after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "solver_method" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Flag( "solver_method", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "sparse_method" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Flag( "sparse_method", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "scoring_matrix" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Flag( "scoring_matrix", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "scoring_method" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Flag( "scoring_method", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "frame_cap" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Integer( "frame_cap", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "frame_buffer" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Integer( "frame_buffer", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "frame_cap_method" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Flag( "frame_cap_method", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "frame_cap_root" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Integer( "frame_cap_root", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "ref_trigger" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_FLAG) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Flag after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Flag( "ref_trigger", pval->ConstFlag().c_str(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "ref_initial" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_INTEGER) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Integer after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Integer( "ref_initial", pval->ConstInteger(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "zbl_repulsion" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_BOOLEAN) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Boolean after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Boolean( "zbl_repulsion", pval->ConstBoolean(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "zbl_alpha" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( "zbl_alpha", pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (Match( m_pTempParameter->m_sParameterName, "zbl_bond_length_matrix" )) {
	/*******************************************************************************************************/

		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if (pval->m_iType != PK_PARAMETER_TYPE_REALARRAY) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real Array after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		// The n x n matrix as one array in row order; Parse_Input() checks n against the species count
		const std::vector<double> fa = pval->ConstRealArray();
		int n = 0;

		while ((n + 1) * (n + 1) <= (int)fa.size())
			n++;

		if (n * n != (int)fa.size()) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: \"%s\" needs n x n values in row order, but " PK_PF_ST " were given.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), fa.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		std::vector<std::vector<double>> faa( n );

		for (int zr=0;zr<n;zr++)
			faa[ zr ].assign( fa.begin() + zr * n, fa.begin() + (zr + 1) * n );

		if (!m_pDBModelSection->CreateOrReplaceEntry_RealMatrix( "zbl_bond_length_matrix", faa, PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;

	/*******************************************************************************************************/
	} else if (strcmp_nocase( "zbl_bond_length_pair_", m_pTempParameter->m_sParameterName.c_str(), (int)strlen( "zbl_bond_length_pair_" ) ) == 0) {
	/*******************************************************************************************************/

		// The species pair is part of the name, e.g. zbl_bond_length_pair_O_H; Parse_Input() checks it
		if (m_pTempParameter->m_oaValues.size() != 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected one value after \"%s\", found " PK_PF_ST ".\n\n",
				m_pTempParameter->m_sParameterName.c_str(), m_pTempParameter->m_oaValues.size() );
			return PK_ERR_INVALID_PARAMETER;
		}

		pval = m_pTempParameter->m_oaValues[ 0 ];

		if ((pval->m_iType != PK_PARAMETER_TYPE_REAL) && (pval->m_iType != PK_PARAMETER_TYPE_INTEGER)) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Expected Real after \"%s\", found %s.\n\n",
				m_pTempParameter->m_sParameterName.c_str(), PKModelParameterTypeString( pval->m_iType ) );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (!m_pDBModelSection->CreateOrReplaceEntry_Real( m_pTempParameter->m_sParameterName.c_str(), pval->ConstReal(), PK_DATABASE_SOURCE_HOST ))
			return PK_ERR_INVALID_PARAMETER;


	/*******************************************************************************************************/
	} else {
	/*******************************************************************************************************/

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetModelParameter_Process(): Error: Unknown parameter name \"%s\".\n\n",
			m_pTempParameter->m_sParameterName.c_str() );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}







#endif


