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



const char *GetRevisionInfo_pk_model_xflare( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_model_xflare() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_model_xflare.h"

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




#define XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT       1
#define XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM   2
#define XFLARE_KERNEL_SQUARED_EXPONENTIAL          3



#define XFLARE_DESCRIPTOR_B1               1
#define XFLARE_DESCRIPTOR_B2               2
#define XFLARE_DESCRIPTOR_B2_SIMPLE        3
#define XFLARE_DESCRIPTOR_B2_NORM          4
#define XFLARE_DESCRIPTOR_B3               5
#define XFLARE_DESCRIPTOR_TWOBODY          6
#define XFLARE_DESCRIPTOR_THREEBODY        7
#define XFLARE_DESCRIPTOR_THREEBODY_WIDE   8
#define XFLARE_DESCRIPTOR_FOURBODY         9



// How the per-type-pair cutoff matrix is built from the values given on the
// command line. Element (i, j) of the matrix is the cutoff for a central atom
// of species i and a neighbor of species j.
#define XFLARE_CUTOFF_MODE_UNIFORM             1  // One value for every pair.
#define XFLARE_CUTOFF_MODE_PER_PAIR            2  // Symmetric; n*(n+1)/2 values, upper triangle incl. diagonal.
#define XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE    3  // n values c_i, matrix(i, j) = c_i (every column identical).
#define XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE   4  // n values c_j, matrix(i, j) = c_j (every row identical).




/** True for the B-family descriptors, which carry a radial basis, an L_max, a
* per-descriptor uncertainty threshold, and a per-type-pair cutoff matrix. The
* n-body descriptors carry only a single scalar cutoff.
*/
/*
static bool IsBFamilyDescriptor( int id ) {
	return (id == XFLARE_DESCRIPTOR_B1) || (id == XFLARE_DESCRIPTOR_B2) ||
		(id == XFLARE_DESCRIPTOR_B2_SIMPLE) || (id == XFLARE_DESCRIPTOR_B2_NORM) ||
		(id == XFLARE_DESCRIPTOR_B3);
}
*/




/** Name of a cutoff mode, for printing and error messages. */
/*
static const char* CutoffModeName( int mode ) {
	switch( mode ) {
		case XFLARE_CUTOFF_MODE_UNIFORM:           return "uniform";
		case XFLARE_CUTOFF_MODE_PER_PAIR:          return "per-pair";
		case XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE:  return "per-central-type";
		case XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE: return "per-neighbor-type";
	}
	return "unknown";
}
*/




// PIMPL idiom
class CPKModel_XFlare_Implementation {
public:

	CPKModel_XFlare_Implementation() : m_pSGPModel( NULL ) {
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKModel_XFlare_Implementation( const CPKModel_XFlare_Implementation & ) = delete;
	CPKModel_XFlare_Implementation & operator = ( const CPKModel_XFlare_Implementation & ) = delete;


	std::vector<CXF_Descriptor*> m_oaDescriptors;
	std::vector<CXF_Kernel*> m_oaKernels;
	CXF_SparseGP *m_pSGPModel;
};




/******************************************************************************************************
****    Initialization and Release    *****************************************************************
******************************************************************************************************/




CPKModel_XFlare::CPKModel_XFlare( CPKInstance & inst, CPKSystem & sys ) : CPKModel( inst, sys ), m_fUnitFactor( 0.01 ),
		m_fMaxCutoff( 0.0 ), m_fDefaultKernelSigma( 2.0 ), m_iDefaultKernelPower( 2 ), m_fDefaultCutoff( 3.7 ),
		m_iDefault_NBas_Rad( 12 ), m_iDefault_LMax( 3 ), m_fThresh_Predict( 0.005 ), m_fThresh_Env( 0.001 ),
		m_iHighErrorEnvs( 0 ), m_fThresh_Error( 20.0 ), m_fNoiseEnergy( 0.0 ), m_fNoiseForce( 0.0 ), m_fNoiseStress( 0.0 ),
		m_bArchiveStarted( false ), m_bRestartStarted( false ), m_iSolverMethod( XFLARE_SOLVER_QR ), m_bCUR( true ),
		m_bCURSeqScores( true ), m_iCURMethod( XFLARE_CUR_KUU ), m_iCURBuffer( 400 ), m_iAvgEnvPerType( 2000 ), m_iMinEnvPerType( 500 ),
		m_bReferenceEnergyOffsetSet( false ), m_fReferenceEnergyOffset( 0.0 ), m_pImpl( NULL ) {

	// PIMPL idiom
	m_pImpl = new CPKModel_XFlare_Implementation();

	// Default noise values; converted to the model units in InitializeModel(), where the atom count is known.
	SetNoise(
		0.5,     // Energy noise (in kJ/mol/atom, so about 5 meV/atom)
		0.5,     // Force noise (in kJ/mol/A, so about 5 meV/A)
		0.059    // Stress noise (in kJ/A^3, so about 0.1 GPa)
	);
}




CPKModel_XFlare::~CPKModel_XFlare() {


	// This has been shifted to ::ReleaseModel()

	/*
	int i;

	for (i=0;i<(int)m_pImpl->m_oaKernels.size();i++)
		delete m_pImpl->m_oaKernels[ i ];
	m_pImpl->m_oaKernels.clear();

	for (i=0;i<(int)m_pImpl->m_oaDescriptors.size();i++)
		delete m_pImpl->m_oaDescriptors[ i ];
	m_pImpl->m_oaDescriptors.clear();

	if (m_pImpl->m_pSGPModel != NULL) {
		delete m_pImpl->m_pSGPModel;
		m_pImpl->m_pSGPModel = NULL;
	}

	for (i=0;i<(int)m_oaTrainingStructures.size();i++)
		delete m_oaTrainingStructures[ i ];
	m_oaTrainingStructures.clear();
	*/

	if (m_bModelInitialized) {
		m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKModel_XFlare::~CPKModel_XFlare(): Warning: Model has not been released yet.\n\n" );
		ReleaseModel();
	}

	if (m_pImpl != NULL) {
		delete m_pImpl;
		m_pImpl = NULL;
	}
}




int CPKModel_XFlare::SetPredictEnergy( bool b ) {
	
	m_bPredictEnergy = b;

	return PK_SUCCESS;
}




int CPKModel_XFlare::SetPredictStressTensor( bool b ) {
	
	#ifdef PK_XFLARE_STRESS

		m_bPredictStress = b;

	#else

		if (b) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetPredictStressTensor(): Error: Cannot predict stress tensor, PK_XFLARE_STRESS is not defined.\n\n" );
			return PK_ERR_NOT_SUPPORTED;
		} else
			m_bPredictStress = false;

	#endif

	return PK_SUCCESS;
}




int CPKModel_XFlare::SetEnergyOffset( double e0 ) {

	m_fReferenceEnergyOffset = e0;
	m_bReferenceEnergyOffsetSet = true;

	return PK_SUCCESS;
}




bool CPKModel_XFlare::IsEnergyOffsetSet() {

	return m_bReferenceEnergyOffsetSet;
}




int CPKModel_XFlare::SetDefaults_XFlare() {

	CPKDatabaseSection *sec_kernel, *sec_desc;
	std::string ts;


	m_pDBModelSection->CreateMissingEntry_Flag(    "solver_method",  "QR",          PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Flag(    "sparse_method",  "CUR",         PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "scoring_matrix", "Kuu",         PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Flag(    "scoring_method", "sequential",  PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Integer( "buffer_size",    400,           PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Integer( "avg_nenvs",      2000,          PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Integer( "min_nenvs",      500,           PK_DATABASE_SOURCE_DEFAULT );

	m_pDBModelSection->CreateMissingEntry_Integer( "high_err_nenvs", 0,             PK_DATABASE_SOURCE_DEFAULT );
	m_pDBModelSection->CreateMissingEntry_Real(    "thresh_err",     20.0,          PK_DATABASE_SOURCE_DEFAULT );


	// No kernels set yet --> Add default kernel

	if (!m_pDBModelSection->SubsectionExists( "Kernel" )) {

		sec_kernel = m_pDBModelSection->CreateSubsection( "Kernel", PK_DATABASE_SOURCE_DEFAULT );

		// All kernel and descriptor entries are inserted below, in the same way as for kernels from the input
		sec_kernel->CreateSubsection( "Descriptor", PK_DATABASE_SOURCE_DEFAULT );
	}


	// Go through all kernels (no matter if from input or newly created above) to insert missing entries

	sec_kernel = NULL;

	while ((sec_kernel = m_pDBModelSection->GetNextSubsectionByName( "Kernel", sec_kernel )) != NULL) {

		sec_kernel->CreateMissingEntry_Flag(    "type",      "NDP", PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Real(    "power",     2.0,   PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Real(    "sigma",     2.0,   PK_DATABASE_SOURCE_DEFAULT );
		sec_kernel->CreateMissingEntry_Integer( "max_nenvs", 0,     PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Real( "thresh_env", 0.001, PK_DATABASE_SOURCE_DEFAULT );

		sec_kernel->CreateMissingEntry_Real( "thresh_ref", 0.005, PK_DATABASE_SOURCE_DEFAULT );

		// A missing descriptor is reported in InitializeModel()
		if ((sec_desc = sec_kernel->GetNextSubsectionByName( "Descriptor" )) == NULL)
			continue;

		sec_desc->CreateMissingEntry_Flag( "type", "B2", PK_DATABASE_SOURCE_DEFAULT );

		// The defaults depend on the descriptor type; an invalid type is reported in InitializeModel()
		if (!sec_desc->GetFlag_Silent( ts, "type" ))
			continue;

		if (Match( ts, "B1" )) {

			sec_desc->CreateMissingEntry_Real(    "cutoff",   7.0, PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "nbas_rad", 28,  PK_DATABASE_SOURCE_DEFAULT );

		} else if (Match( ts, "B3" )) {

			sec_desc->CreateMissingEntry_Real(    "cutoff",   2.8, PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "nbas_rad", 8,   PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "lmax",     3,   PK_DATABASE_SOURCE_DEFAULT );

		} else {

			sec_desc->CreateMissingEntry_Real(    "cutoff",   3.7, PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "nbas_rad", 12,  PK_DATABASE_SOURCE_DEFAULT );
			sec_desc->CreateMissingEntry_Integer( "lmax",     3,   PK_DATABASE_SOURCE_DEFAULT );
		}

		sec_desc->CreateMissingEntry_Flag( "cutoff_mode", "uniform", PK_DATABASE_SOURCE_DEFAULT );
	}


	return PK_SUCCESS;
}




int CPKModel_XFlare::InitializeModel() {

	int z, ret;

	if ((ret = InitializeModel_Before()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error before model initialization (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	m_sModelName = "XFlare";




	// Set defaults for all parameters which are neither set in the input file nor via CPKModel::SetParameter calls

	m_IN.pkiprintf( "Setting default values...\n" );

	if ((ret = SetDefaults_XFlare()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Could not set default values (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	m_IN.pkiprintf( "\nOutput of database tree after defaults have been set:\n" );

	m_IN.Database()->PrintTree();




	// Explicitly state which sections and entries may appear multiple times

	m_pDBModelSection->AllowDuplicateSubsection( "Kernel" );



	// Check for (invalid) duplicates in the input file

	std::vector<std::string> sa_dupli;

	m_pDBModelSection->CheckDuplicates( sa_dupli );

	if (sa_dupli.size() != 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: The following input file elements appear multiple times:\n" );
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


	if (!m_pDBModelSection->GetFlag( ts, "solver_method", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "QR" )) {

		m_iSolverMethod = XFLARE_SOLVER_QR;

	} else if (Match( ts, "Cholesky" )) {

		m_iSolverMethod = XFLARE_SOLVER_CHOLESKY;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown solver method \"%s\" in input line %d.\n\n",
			ts.c_str(), li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetFlag( ts, "sparse_method", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "None" )) {

		m_bCUR = false;

	} else if (Match( ts, "CUR" )) {

		m_bCUR = true;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown sparse method \"%s\" in input line %d.\n\n",
			ts.c_str(), li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetFlag( ts, "scoring_matrix", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "Kuu" )) {

		m_iCURMethod = XFLARE_CUR_KUU;

	} else if (Match( ts, "KnK" )) {

		m_iCURMethod = XFLARE_CUR_KNK;

	} else if (Match( ts, "Kuu_KnK" )) {

		m_iCURMethod = XFLARE_CUR_KUU_KNK;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown scoring matrix \"%s\" in input line %d.\n\n",
			ts.c_str(), li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetFlag( ts, "scoring_method", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (Match( ts, "sequential" )) {

		m_bCURSeqScores = true;

	} else if (Match( ts, "onetime" )) {

		m_bCURSeqScores = false;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown scoring method \"%s\" in input line %d.\n\n",
			ts.c_str(), li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetInteger( m_iCURBuffer, "buffer_size", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iCURBuffer < 1) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"buffer_size\" must be at least 1, but %d was given in input line %d.\n\n",
			m_iCURBuffer, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetInteger( m_iAvgEnvPerType, "avg_nenvs", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iAvgEnvPerType < 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"avg_nenvs\" must be at least 0, but %d was given in input line %d.\n\n",
			m_iAvgEnvPerType, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetInteger( m_iMinEnvPerType, "min_nenvs", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iMinEnvPerType < 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"min_nenvs\" must be at least 0, but %d was given in input line %d.\n\n",
			m_iMinEnvPerType, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if ((m_iAvgEnvPerType > 0) && (m_iMinEnvPerType > m_iAvgEnvPerType)) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"min_nenvs\" (%d) must not exceed \"avg_nenvs\" (%d).\n\n",
			m_iMinEnvPerType, m_iAvgEnvPerType );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	// The CUR settings were read above (so they count as known), but without CUR they have no effect
	if (!m_bCUR) {
		const char *cur_keys[ 5 ] = { "scoring_matrix", "scoring_method", "buffer_size", "avg_nenvs", "min_nenvs" };
		for (z=0;z<5;z++)
			if (m_pDBModelSection->GetNextEntryByKey( cur_keys[ z ] )->GetSource() != PK_DATABASE_SOURCE_DEFAULT) {
				m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKModel_XFlare::InitializeModel(): Warning: CUR settings are ignored because sparse_method = None.\n\n" );
				break;
			}
	}


	if (!m_pDBModelSection->GetInteger( m_iHighErrorEnvs, "high_err_nenvs", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_iHighErrorEnvs < 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"high_err_nenvs\" must be at least 0, but %d was given in input line %d.\n\n",
			m_iHighErrorEnvs, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	if (!m_pDBModelSection->GetReal( m_fThresh_Error, "thresh_err", "CPKModel_XFlare::InitializeModel()", &li ))
		return PK_ERR_INVALID_FILE_FORMAT;

	if (m_fThresh_Error <= 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"thresh_err\" must be positive, but %f was given in input line %d.\n\n",
			m_fThresh_Error, li );
		return PK_ERR_INVALID_FILE_FORMAT;
	}


	// Always read (so the entry counts as known), but a value set by the host takes precedence
	if (m_pDBModelSection->KeyExists( "energy_offset" )) {

		double e0;

		if (!m_pDBModelSection->GetReal( e0, "energy_offset", "CPKModel_XFlare::InitializeModel()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (m_bReferenceEnergyOffsetSet)
			m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKModel_XFlare::InitializeModel(): Warning: Energy offset %f kJ mol^-1 from input line %d is ignored, the host has set %f kJ mol^-1.\n\n",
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

		if (!sec_kernel->GetFlag( ts, "type", "CPKModel_XFlare::InitializeModel()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (Match( ts, "NDP" )) {

			double sigma, power;

			if (!sec_kernel->GetReal( power, "power", "CPKModel_XFlare::InitializeModel()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (power <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"power\" must be positive, but %f was given in input line %d.\n\n",
					power, li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			if (!sec_kernel->GetReal( sigma, "sigma", "CPKModel_XFlare::InitializeModel()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (sigma <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"sigma\" must be positive, but %f was given in input line %d.\n\n",
					sigma, li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			m_pImpl->m_oaKernels.push_back( new CXF_NormalizedDotProduct( m_IN, sigma, power ) );

		} else {

			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown kernel type \"%s\" in input line %d.\n\n",
				ts.c_str(), li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		double thresh_env;

		if (!sec_kernel->GetReal( thresh_env, "thresh_env", "CPKModel_XFlare::InitializeModel()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (thresh_env < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"thresh_env\" must not be negative, but %f was given in input line %d.\n\n",
				thresh_env, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_faThresh_Env.push_back( thresh_env );


		double thresh_ref;

		if (!sec_kernel->GetReal( thresh_ref, "thresh_ref", "CPKModel_XFlare::InitializeModel()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (thresh_ref <= 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"thresh_ref\" must be positive, but %f was given in input line %d.\n\n",
				thresh_ref, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_faThresh_Predict.push_back( thresh_ref );


		int max_nenvs;

		if (!sec_kernel->GetInteger( max_nenvs, "max_nenvs", "CPKModel_XFlare::InitializeModel()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (max_nenvs < 0) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"max_nenvs\" must be at least 0, but %d was given in input line %d.\n\n",
				max_nenvs, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		m_iaMaxNEnvs.push_back( max_nenvs );

		if (thresh_env > thresh_ref)
			m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKModel_XFlare::InitializeModel(): Warning: thresh_env = %f > thresh_ref = %f for kernel " PK_PF_ST ". This is most likely not a good idea.\n\n",
				thresh_env, thresh_ref, m_pImpl->m_oaKernels.size() );


		CPKDatabaseSection *sec_desc;

		if ((sec_desc = sec_kernel->GetNextSubsectionByName( "Descriptor" )) == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Missing \"Descriptor\" subsection in \"Kernel\" section in input line %d.\n\n",
				sec_kernel->GetLineNumber() );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		sec_desc->Touch();

		if (!sec_desc->GetFlag( ts, "type", "CPKModel_XFlare::InitializeModel()", &li ))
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
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown descriptor type \"%s\" in input line %d.\n\n",
				ts.c_str(), li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		int nbas_rad, lmax;

		if (!sec_desc->GetInteger( nbas_rad, "nbas_rad", "CPKModel_XFlare::InitializeModel()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (nbas_rad < 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"nbas_rad\" must be at least 1, but %d was given in input line %d.\n\n",
				nbas_rad, li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		// B1 has no angular part (an "lmax" entry stays untouched and is reported as unknown)
		lmax = 0;

		if (desc_type != XFLARE_DESCRIPTOR_B1) {

			if (!sec_desc->GetInteger( lmax, "lmax", "CPKModel_XFlare::InitializeModel()", &li ))
				return PK_ERR_INVALID_FILE_FORMAT;

			if (lmax < 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"lmax\" must be at least 0, but %d was given in input line %d.\n\n",
					lmax, li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}


		std::vector<double> cutoff;
		int cutoff_li;

		if (!sec_desc->GetRealList( cutoff, "cutoff", "CPKModel_XFlare::InitializeModel()", &cutoff_li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		for (z=0;z<(int)cutoff.size();z++) {
			if (cutoff[ z ] <= 0) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: All cutoff values must be positive, but %f was given in input line %d.\n\n",
					cutoff[ z ], cutoff_li );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}


		int cutoff_mode;

		if (!sec_desc->GetFlag( ts, "cutoff_mode", "CPKModel_XFlare::InitializeModel()", &li ))
			return PK_ERR_INVALID_FILE_FORMAT;

		if (Match( ts, "uniform" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_UNIFORM;
		else if (Match( ts, "central" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE;
		else if (Match( ts, "neighbor" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE;
		else if (Match( ts, "pairs" ))
			cutoff_mode = XFLARE_CUTOFF_MODE_PER_PAIR;
		else {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown cutoff mode \"%s\" in input line %d.\n\n",
				ts.c_str(), li );
			return PK_ERR_INVALID_FILE_FORMAT;
		}


		if (cutoff_mode == XFLARE_CUTOFF_MODE_UNIFORM) {

			if (cutoff.size() != 1) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Cutoff mode \"uniform\" needs exactly 1 value, but %d were given in input line %d.\n\n",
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
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Cutoff mode \"%s\" needs the atom species, which are not yet known.\n\n",
					ts.c_str() );
				return PK_ERR_INVALID_CALL;
			}

			CPKLAMatrixD desc_cutoffs( m_IN );
			std::string err;

			if (BuildCutoffMatrix( cutoff_mode, cutoff, desc_cutoffs, err ) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: %s (input line %d)\n\n",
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

	}



	// Check for unknown (and therefore untouched) entries in input file

	std::vector<std::string> sa_untouched;

	m_pDBModelSection->CheckUntouched( sa_untouched );

	if (sa_untouched.size() != 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: The following input file elements are unknown:\n" );
		for (z=0;z<(int)sa_untouched.size();z++)
			m_IN.pkiprintf_err( "    %s\n", sa_untouched[ z ].c_str() );
		m_IN.pkiprintf_err( "\n" );
		return PK_ERR_INVALID_FILE_FORMAT;
	}



	// The model works in units of m_fUnitFactor * kJ/mol, so the noises are converted to them
	m_pImpl->m_pSGPModel = new CXF_SparseGP(
		m_IN,
		m_pImpl->m_oaKernels,
		m_fNoiseEnergy * GetAtomCount() * m_fUnitFactor, // Energy noise of the frame
		m_fNoiseForce * m_fUnitFactor,                   // Force noise
		m_fNoiseStress                                   // Stress noise (should it be scaled?)
	);



	
#if 0

	//////////////// This code is from pktool.cpp

	if ((m_oaKernelList.size() != 0) || (m_oaDescriptorList.size() != 0)) {

		if (m_oaKernelList.size() != m_oaDescriptorList.size()) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Number of kernel entries (" PK_PF_ST ") and descriptor entries (" PK_PF_ST ") does not match.\n\n",
				m_oaKernelList.size(), m_oaDescriptorList.size() );
			return PK_ERR_INTERNAL;
		}

		for (z=0;z<(int)m_oaKernelList.size();z++) {

			const std::vector<double> & kernel_hyps = m_oaKernelList[ z ].second;

			// The ICM kernel couples clusters of different central species. Cutoff modes 2
			// and 3 make the cutoff depend on the central species, so those clusters end up
			// on different radial basis and the coupling would compare unlike quantities.
			if ((m_oaKernelList[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM) &&
				(m_oaCutoffModeList[ z ].first != XFLARE_CUTOFF_MODE_UNIFORM) &&
				(m_oaCutoffModeList[ z ].first != XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE)) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Kernel %d of " PK_PF_ST ": The \"ndp_icm\" kernel only supports cutoff modes 1 (uniform) "
					"and 4 (per_neighbor_type), but mode %d (%s) was given.\n\n",
					z+1, m_oaKernelList.size(), m_oaCutoffModeList[ z ].first, CutoffModeName( m_oaCutoffModeList[ z ].first ) );
				return PK_ERR_NOT_SUPPORTED;
			}

			if (m_oaKernelList[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT)
				AddKernel( XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT, kernel_hyps[ 0 ], kernel_hyps[ 1 ] );
			else if (m_oaKernelList[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM)
				AddKernel( XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM, kernel_hyps[ 0 ], kernel_hyps[ 1 ],
					std::vector<double>( kernel_hyps.begin() + 2, kernel_hyps.end() ) );
			else if (m_oaKernelList[ z ].first == XFLARE_KERNEL_SQUARED_EXPONENTIAL)
				AddKernel( XFLARE_KERNEL_SQUARED_EXPONENTIAL, kernel_hyps[ 0 ], kernel_hyps[ 1 ] );
			else {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown kernel type %d.\n\n",
					m_oaKernelList[ z ].first );
				return PK_ERR_INVALID_PARAMETER;
			}

			// A non-uniform cutoff mode resolves into a matrix here, where the
			// species (and hence the expected number of values) are known.
			const bool matrix_cutoffs = (m_oaCutoffModeList[ z ].first != XFLARE_CUTOFF_MODE_UNIFORM);
			CPKLAMatrixD desc_cutoffs( m_IN );

			if (!matrix_cutoffs && (m_oaCutoffModeList[ z ].second.size() != 1)) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Descriptor %d of " PK_PF_ST ": Cutoff mode \"uniform\" needs exactly 1 value, but " PK_PF_ST " were given.\n\n",
					z+1, m_oaDescriptorList.size(), m_oaCutoffModeList[ z ].second.size() );
				return PK_ERR_INVALID_PARAMETER;
			}

			if (matrix_cutoffs) {
				std::string err;
				if (BuildCutoffMatrix( m_oaCutoffModeList[ z ].first, m_oaCutoffModeList[ z ].second, desc_cutoffs, err ) != PK_SUCCESS) {
					m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Descriptor %d of " PK_PF_ST ": %s\n\n", z+1, m_oaDescriptorList.size(), err.c_str() );
					return PK_ERR_INVALID_PARAMETER;
				}
				m_IN.pkiprintf( "  Descriptor %d of " PK_PF_ST ", cutoff mode \"%s\":\n", z+1, m_oaDescriptorList.size(),
					CutoffModeName( m_oaCutoffModeList[ z ].first ) );
				PrintCutoffMatrix( desc_cutoffs );
			}

			if (m_oaDescriptorList[ z ].first == XFLARE_DESCRIPTOR_B1) {
				if (matrix_cutoffs)
					AddDescriptor_B1( desc_cutoffs, (int)m_oaDescriptorList[ z ].second[ 1 ] );
				else
					AddDescriptor_B1( m_oaDescriptorList[ z ].second[ 0 ], (int)m_oaDescriptorList[ z ].second[ 1 ] );
			} else if (m_oaDescriptorList[z].first == XFLARE_DESCRIPTOR_B2) {
				if (matrix_cutoffs)
					AddDescriptor_B2( desc_cutoffs, (int)m_oaDescriptorList[ z ].second[ 1 ], (int)m_oaDescriptorList[ z ].second[ 2 ] );
				else
					AddDescriptor_B2( m_oaDescriptorList[ z ].second[ 0 ], (int)m_oaDescriptorList[ z ].second[ 1 ], (int)m_oaDescriptorList[ z ].second[ 2 ] );
			} else if (m_oaDescriptorList[z].first == XFLARE_DESCRIPTOR_B2_SIMPLE) {
				if (matrix_cutoffs)
					AddDescriptor_B2_Simple( desc_cutoffs, (int)m_oaDescriptorList[z].second[ 1 ], (int)m_oaDescriptorList[ z ].second[2] );
				else
					AddDescriptor_B2_Simple( m_oaDescriptorList[ z ].second[ 0 ], (int)m_oaDescriptorList[z].second[ 1 ], (int)m_oaDescriptorList[ z ].second[2] );
			} else if (m_oaDescriptorList[z].first == XFLARE_DESCRIPTOR_B2_NORM) {
				if (matrix_cutoffs)
					AddDescriptor_B2_Norm( desc_cutoffs, (int)m_oaDescriptorList[z].second[ 1 ], (int)m_oaDescriptorList[ z ].second[2] );
				else
					AddDescriptor_B2_Norm( m_oaDescriptorList[ z ].second[ 0 ], (int)m_oaDescriptorList[z].second[ 1 ], (int)m_oaDescriptorList[ z ].second[2] );
			} else if (m_oaDescriptorList[z].first == XFLARE_DESCRIPTOR_B3) {
				if (matrix_cutoffs)
					AddDescriptor_B3( desc_cutoffs, (int)m_oaDescriptorList[ z ].second[ 1 ], (int)m_oaDescriptorList[ z ].second[ 2 ] );
				else
					AddDescriptor_B3( m_oaDescriptorList[ z ].second[ 0 ], (int)m_oaDescriptorList[ z ].second[ 1 ], (int)m_oaDescriptorList[ z ].second[ 2 ] );
			} else if (m_oaDescriptorList[z].first == XFLARE_DESCRIPTOR_TWOBODY)
				AddDescriptor_TwoBody( m_oaDescriptorList[ z ].second[ 0 ] );
			else if (m_oaDescriptorList[z].first == XFLARE_DESCRIPTOR_THREEBODY)
				AddDescriptor_ThreeBody( m_oaDescriptorList[ z ].second[ 0 ] );
			else if (m_oaDescriptorList[z].first == XFLARE_DESCRIPTOR_THREEBODY_WIDE)
				AddDescriptor_ThreeBody_Wide( m_oaDescriptorList[ z ].second[ 0 ] );
			else if (m_oaDescriptorList[z].first == XFLARE_DESCRIPTOR_FOURBODY)
				AddDescriptor_FourBody( m_oaDescriptorList[ z ].second[ 0 ] );
			else {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown descriptor type %d.\n\n",
					m_oaDescriptorList[z].first );
				return PK_ERR_INVALID_PARAMETER;
			}
		}

		m_IN.pkiprintf( "Added " PK_PF_ST " kernel(s) as specified in the command line.\n\n\n", m_oaKernelList.size() );
		
	} else { // Not specified: Use defaults

		AddKernel( XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT, m_fDefaultKernelSigma, m_iDefaultKernelPower );

/*		if ((custom_cutoff.length() != 0) || (custom_radial.length() != 0)) {
			// A custom radial basis brings its own hyperparameters, which the
			// cutoff matrix would have to stay consistent with.
			if (cutoff_mode != XFLARE_CUTOFF_MODE_UNIFORM) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: \"-cutoff_mode %s\" cannot be combined with \"-custom_cutoff\" or \"-custom_radial\".\n\n",
					CutoffModeName( cutoff_mode ) );
				return -1;
			}
			AddDescriptor_B2_Custom( cutoff, nbas_rad, nbas_ang, custom_cutoff, custom_cutoff_hyps, custom_radial, custom_radial_hyps );
		} else if (cutoff_mode != XFLARE_CUTOFF_MODE_UNIFORM) {
			CPKLAMatrixD desc_cutoffs;
			std::string err;
			if (BuildCutoffMatrix( cutoff_mode, cutoff_list, desc_cutoffs, err ) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: %s\n\n", err.c_str() );
				return -1;
			}
			m_IN.pkiprintf( "Cutoff mode \"%s\":\n", CutoffModeName( cutoff_mode ) );
			PrintCutoffMatrix( desc_cutoffs );
			AddDescriptor_B2( desc_cutoffs, nbas_rad, nbas_ang );
		} else if (cutoff_list.size() > 1) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Cutoff mode \"uniform\" needs exactly 1 value, but " PK_PF_ST " were given.\n\n",
				cutoff_list.size() );
			return -1;
		} else*/
			AddDescriptor_B2( m_fDefaultCutoff, m_iDefault_NBas_Rad, m_iDefault_LMax );

		m_IN.pkiprintf( "Added one kernel (default NDP/B2).\n\n\n" );
	}


	// Per-descriptor uncertainty thresholds (one per kernel)
	if (m_oaDescriptorList.size() != 0) {
		for (z=0;z<(int)m_oaDescriptorList.size();z++) {
			if (IsBFamilyDescriptor( m_oaDescriptorList[ z ].first ))
				m_faThresh_Env.push_back( m_oaDescriptorList[ z ].second[ 3 ] );
			else
				m_faThresh_Env.push_back( m_fThresh_Env );
		}
	} else
		m_faThresh_Env.push_back( m_fThresh_Env );



	///////  This is the code from CMLModel::Initialize()

	if (m_pImpl->m_oaDescriptors.size() != m_oaKernelList.size()) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Number of descriptors (" PK_PF_ST ") does not match number of kernels (" PK_PF_ST ").\n\n",
			m_pImpl->m_oaDescriptors.size(), m_oaKernelList.size() );
		return PK_ERR_INTERNAL;
	}

	for (z=0;z<(int)m_oaKernelList.size();z++) {

		switch( m_oaKernelList[z].first ) {

			case XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT:
				m_pImpl->m_oaKernels.push_back( new CXF_NormalizedDotProduct( m_IN, m_oaKernelList[z].second[0], m_oaKernelList[z].second[1] ) );
				break;

			case XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM: {

				const int n_types = GetSystem()->m_iNSpecies;
				const int n_off   = n_types * ( n_types - 1 ) / 2;
				const int n_given = (int)m_oaKernelList[z].second.size() - 2;

				if ((n_given != 0) && (n_given != n_off)) {
					m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: The ICM kernel needs %d off-diagonal coefficient(s) for %d species, but %d were given.\n\n",
						n_off, n_types, n_given );
					return PK_ERR_INVALID_PARAMETER;
				}

				// Symmetric, unit diagonal; the identity when no coefficients were supplied.
				CPKLAMatrixD icm_coeffs = CPKLAMatrixD::Identity( m_IN, n_types, n_types );

				int counter = 0;
				for (int a = 0; a < n_types; a++) {
					for (int b = a + 1; b < n_types; b++) {
						if (n_given != 0) {
							icm_coeffs( a, b ) = m_oaKernelList[z].second[ 2 + counter ];
							icm_coeffs( b, a ) = m_oaKernelList[z].second[ 2 + counter ];
						}
						counter++;
					}
				}

				m_pImpl->m_oaKernels.push_back( new CXF_NormalizedDotProduct_ICM( m_IN, m_oaKernelList[z].second[0], m_oaKernelList[z].second[1], icm_coeffs ) );
				break;
			}

			case XFLARE_KERNEL_SQUARED_EXPONENTIAL:
				m_pImpl->m_oaKernels.push_back( new CXF_SquaredExponential( m_IN, m_oaKernelList[z].second[0], m_oaKernelList[z].second[1] ) );
				break;

			default:
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error: Unknown kernel type: %d.\n\n",
					m_oaKernelList[z].first );
				return PK_ERR_INVALID_PARAMETER;
		}
	}


	m_pImpl->m_pSGPModel = new CXF_SparseGP(
		m_IN,
		m_pImpl->m_oaKernels,
		m_fNoiseEnergy * GetAtomCount() * m_fUnitFactor, // Energy noise of the frame
		m_fNoiseForce * m_fUnitFactor,                   // Force noise
		m_fNoiseStress                                   // Stress noise (should it be scaled?)
	);

#endif

	m_pImpl->m_pSGPModel->m_CUR_seq_scores = m_bCURSeqScores;
	m_pImpl->m_pSGPModel->m_CUR_method = m_iCURMethod;
	m_pImpl->m_pSGPModel->m_CUR_buffer_threshold = m_iCURBuffer;
	m_pImpl->m_pSGPModel->m_avg_env_per_type = m_iAvgEnvPerType;
	m_pImpl->m_pSGPModel->m_min_env_per_type = m_iMinEnvPerType;
	m_pImpl->m_pSGPModel->m_counts_per_type = GetSystem()->m_iaTypeCount;

	// Flare is not agnostic to units! Depending on the energy scaling factor,
	// the predictions become better or worse. This value worked well in some tests.
	// We definitely need to further investigate this...
	m_pImpl->m_pSGPModel->m_fEnergyUnitFactor = /* 0.5 * */ m_fUnitFactor * 100.0; // Work with eV internally

	m_bArchiveStarted = false; // structures.xyz is started on the first write
	m_bRestartStarted = false; // prokyon.restart is started on the first write


	//////////////////////////////////


	if ((ret = InitializeModel_After()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::InitializeModel(): Error after model initialization (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::ReleaseModel() {

	int z, ret;

	if (!m_bModelInitialized)
		return PK_SUCCESS;

	if ((ret = ReleaseModel_Before()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReleaseModel(): Error before model release (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}


	for (z=0;z<(int)m_pImpl->m_oaKernels.size();z++)
		delete m_pImpl->m_oaKernels[ z ];
	m_pImpl->m_oaKernels.clear();

	for (z=0;z<(int)m_pImpl->m_oaDescriptors.size();z++)
		delete m_pImpl->m_oaDescriptors[ z ];
	m_pImpl->m_oaDescriptors.clear();

	// The instance's current snapshot is handed back to the instance, which frees it
	for (z=0;z<(int)m_oaTrainingStructures.size();z++) {
		if (m_oaTrainingStructures[ z ] == m_IN.GetCurrentSnapshot())
			m_oaTrainingStructures[ z ]->m_bSnapshotKeptForTraining = false;
		else
			delete m_oaTrainingStructures[ z ];
	}
	m_oaTrainingStructures.clear();

	m_faThresh_Env.clear();
	m_faThresh_Predict.clear();
	m_iaMaxNEnvs.clear();

	if (m_pImpl->m_pSGPModel != NULL) {
		delete m_pImpl->m_pSGPModel;
		m_pImpl->m_pSGPModel = NULL;
	}


	if ((ret = ReleaseModel_After()) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReleaseModel(): Error after model release (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::ParseModelInputSection( CPKDatabaseSection *ps ) {

	m_pDBModelSection = ps;

	return PK_SUCCESS;
}




/******************************************************************************************************
****    Miscellaneous    ******************************************************************************
******************************************************************************************************/




CPKSnapshot_XFlare* CPKModel_XFlare::CreateSnapshot() {

	CPKSnapshot_XFlare *ps = new CPKSnapshot_XFlare( m_SYS );

	return ps;
}




/******************************************************************************************************
****    Set Model Parameters    ***********************************************************************
******************************************************************************************************/




int CPKModel_XFlare::SetModelParameter_Process() {

	return PK_SUCCESS;
}




/******************************************************************************************************
****    Querying Model Statistics    ******************************************************************
******************************************************************************************************/




int CPKModel_XFlare::QueryModelStatus_Int( const char *s, int idx, int *presult ) {

	UNUSED(idx);

	if (strcmp_nocase( s, "Bla" ) == 0) {

		if (presult != NULL)
			*presult = 0;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_Int(): Error: Status integer \"%s\" is unknown.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::QueryModelStatus_Real( const char *s, int idx, double *presult ) {

	UNUSED(idx);

	if (strcmp_nocase( s, "Bla" ) == 0) {

		if (presult != NULL)
			*presult = 0.0;

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_Real(): Error: Status real \"%s\" is unknown.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::QueryModelStatus_String( const char *s, int idx, std::string *presult ) {

	UNUSED(idx);

	if (strcmp_nocase( s, "Bla" ) == 0) {

		if (presult != NULL)
			*presult = "";

	} else {

		m_IN.pkiprintf_err( "\nCPKModel_XFlare::QueryModelStatus_String(): Error: Status string \"%s\" is unknown.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::LoadSnapshot( CPKSnapshot *s ) {

	m_pCurrentSnapshot = s;

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;


	// When the energy offset was never set, set it according to the first loaded frame.
	// This is important, as an offset value of zero will lead to huge energy numbers and numeric precision loss.

	if (m_bPredictEnergy && !m_bReferenceEnergyOffsetSet && pfs->m_bRefEnergySet) {

		// Simple heuristic, guessing 70 KJ mol^-1 average attractive interaction energy per atom
		SetEnergyOffset( pfs->m_fReferenceEnergy + 70.0*GetSystem()->GetAtomCount() );

		m_IN.pkiprintf_err( PK_COL_PINK, "\nCPKModel_XFlare::LoadSnapshot(): Warning: Energy offset not set yet, using a value of %f kJ mol^-1.\n\n",
			m_fReferenceEnergyOffset );
	}


	CXF_Structure *str;

	if (GetSystem()->IsPeriodic())
		str = new CXF_Structure(
			m_IN,
			pfs->m_mCell,
			GetSystem()->m_iaType,
			pfs->m_vaPositions,
			m_fMaxCutoff,
			m_pImpl->m_oaDescriptors
		);
	else
		str = new CXF_Structure(
			m_IN,
			GetSystem()->m_iaType,
			pfs->m_vaPositions,
			m_fMaxCutoff,
			m_pImpl->m_oaDescriptors
		);

	pfs->m_pStructure = (void*)str;

	return PK_SUCCESS;
}




int CPKModel_XFlare::ReceiveCanPredict( int & i ) {

	int z;

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	if (!pfs->m_bSnapshotLoaded) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReceiveCanPredict(): Error: No snapshot is loaded.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	// No training structures yet: Can't predict anything
	if (m_oaTrainingStructures.size() == 0) {
		i = 0;
		return PK_SUCCESS;
	}

	// In XFlare, we actually predict to obtain the confidence...
	int ret = Predict();

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReceiveCanPredict(): Error: Could not determine confidence (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}


	bool canpredict = true;


	#if 0 // Either do it globally for all kernels

		double maxloc = 0.0;

		for (z=0;z<GetSystem()->GetAtomCount();z++)
			if (pfs->m_faLoc[ z ] > maxloc)
				maxloc = pfs->m_faLoc[ z ];

		if (maxloc >= m_fThresh_Predict)
			canpredict = false;

	#else // ... or locally with thresholds for each kernel

		int z2;

		std::vector<double> amaxloc( m_pImpl->m_oaKernels.size() );

		for (z=0;z<(int)m_pImpl->m_oaKernels.size();z++) {
			amaxloc[ z ] = 0;
			for (z2=0;z2<GetSystem()->GetAtomCount();z2++)
				if (pfs->m_faaLoc[ z ][ z2 ] > amaxloc[ z ])
					amaxloc[ z ] = pfs->m_faaLoc[ z ][ z2 ];
		}

		// When one kernel is over its threshold, we can't predict
		for (z=0;z<(int)m_pImpl->m_oaKernels.size();z++) {
			//m_IN.pkiprintf( "@%d: %f <--> %f\n", z+1, amaxloc[ z ], m_faThresh_Predict[ z ] );
			if (amaxloc[ z ] > m_faThresh_Predict[ z ])
				canpredict = false;
		}

	#endif


	// First 2 steps are always reference steps...
	if (m_oaTrainingStructures.size() < 2)
		canpredict = false;

	// Return result
	if (canpredict)
		i = 1;
	else
		i = 0;

	return PK_SUCCESS;
}




int CPKModel_XFlare::Predict() {

	PK_TIMER_START_1( XFLARE_ML_Predict );

	const bool mean = true;
	const bool local = true;
	const bool sor = true;
	const bool dtc = false;

	int z, z2;

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	if (!pfs->m_bSnapshotLoaded) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Predict(): Error: No snapshot is loaded.\n\n" );
		PK_TIMER_STOP_1( XFLARE_ML_Predict );
		return PK_ERR_INVALID_CALL;
	}

	// No training structures yet: Can't predict anything
	if (m_oaTrainingStructures.size() == 0) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Predict(): Error: Cannot predict before any training.\n\n" );
		PK_TIMER_STOP_1( XFLARE_ML_Predict );
		return PK_ERR_INVALID_CALL;
	}

	if (pfs->m_bSnapshotPredicted) {
		PK_TIMER_STOP_1( XFLARE_ML_Predict );
		return PK_SUCCESS;
	}

	CXF_Structure *str = (CXF_Structure*)pfs->m_pStructure;

	m_pImpl->m_pSGPModel->predict_multiple( *str, mean, local, sor );


	if (mean) {

		if (m_bPredictEnergy) {
			if (m_bReferenceEnergyOffsetSet)
				pfs->m_fPredictedEnergy = (str->m_mean_efs( 0 ) / m_fUnitFactor) + m_fReferenceEnergyOffset;
			else
				pfs->m_fPredictedEnergy = str->m_mean_efs( 0 ) / m_fUnitFactor;
		}

		if (m_bPredictStress) {
			// ...
		}

		pfs->m_vaPredictedForces.resize( GetSystem()->m_iAtomCount );

		for (z=0;z<GetSystem()->m_iAtomCount;z++) {
			pfs->m_vaPredictedForces[ z ][ 0 ] = str->m_mean_efs( z*3+1 ) / m_fUnitFactor;
			pfs->m_vaPredictedForces[ z ][ 1 ] = str->m_mean_efs( z*3+2 ) / m_fUnitFactor;
			pfs->m_vaPredictedForces[ z ][ 2 ] = str->m_mean_efs( z*3+3 ) / m_fUnitFactor;
		}
	}


	if (local) {

		const int n_kernel = (int)m_pImpl->m_oaKernels.size();

		pfs->m_faLoc.resize( GetSystem()->m_iAtomCount );
		pfs->m_faaLoc.resize( n_kernel );
		for (z=0;z<n_kernel;z++)
			pfs->m_faaLoc[ z ].resize( GetSystem()->m_iAtomCount );

		for (z=0;z<GetSystem()->m_iAtomCount;z++) {
			pfs->m_faLoc[ z ] = 0;
			for (z2=0;z2<n_kernel;z2++)
				pfs->m_faaLoc[ z2 ][ z ] = 0;
		}

		// The local uncertainties are indexed by cluster (grouped by type), not by atom:
		// cluster cumulative_type_count[ s ] + i belongs to atom atom_indices[ s ][ i ]
		for (z2=0;z2<n_kernel;z2++) {

			const CXF_DescriptorValues & desc = str->m_descriptors[ z2 ];

			if (desc.m_n_clusters != str->m_local_uncertainties[ z2 ].GetDim()) {
				m_IN.pkiprintf_err( PK_COL_PINK, "\nWarning: Cluster count mismatch for kernel %d (%d vs %d), skipping its local uncertainties.\n\n",
					z2 + 1, desc.m_n_clusters, str->m_local_uncertainties[ z2 ].GetDim() );
				continue;
			}

			for (int s = 0; s < desc.m_n_types; s++) {
				for (int i = 0; i < (int)desc.m_atom_indices[ s ].size(); i++) {

					const int a = desc.m_atom_indices[ s ][ i ];
					const double val = str->m_local_uncertainties[ z2 ]( desc.m_cumulative_type_count[ s ] + i );

					if (val > pfs->m_faLoc[ a ])
						pfs->m_faLoc[ a ] = val;
					if (val > pfs->m_faaLoc[ z2 ][ a ])
						pfs->m_faaLoc[ z2 ][ a ] = val;
				}
			}
		}
	}


	if (sor) { // SOR = "Subset of Regressors"

		pfs->m_faSOR.resize( GetSystem()->m_iAtomCount );

		// Std as per-component RMS, the convention of CalcAtomForceDeviation()
		for (z=0;z<GetSystem()->m_iAtomCount;z++)
			pfs->m_faSOR[ z ] = sqrt( ( str->m_variance_efs( z*3+1 ) + str->m_variance_efs( z*3+2 ) + str->m_variance_efs( z*3+3 ) ) / 3.0 ) / m_fUnitFactor;
	}


	if (dtc) { // DTC = "Deterministic Training Conditional"

		pfs->m_faDTC.resize( GetSystem()->m_iAtomCount );

		m_pImpl->m_pSGPModel->predict_DTC( *str );

		// Std as per-component RMS
		for (z=0;z<GetSystem()->m_iAtomCount;z++)
			pfs->m_faDTC[ z ] = sqrt( ( str->m_variance_efs( z*3+1 ) + str->m_variance_efs( z*3+2 ) + str->m_variance_efs( z*3+3 ) ) / 3.0 ) / m_fUnitFactor;
	}


	pfs->m_bSnapshotPredicted = true;

	PK_TIMER_STOP_1( XFLARE_ML_Predict );

	return PK_SUCCESS;
}




int CPKModel_XFlare::TrainOnSnapshot() {

	int ret;

	CPKSnapshot_XFlare *pfs = (CPKSnapshot_XFlare*)m_pCurrentSnapshot;

	if (!pfs->m_bSnapshotLoaded) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: No snapshot loaded.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!pfs->m_bRefForcesSet) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Reference forces were not sent for this snapshot.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	// The first structure contributes all its environments
	if (m_oaTrainingStructures.size() != 0)
		ret = AddTrainingStructure( pfs, m_iaMaxNEnvs, m_faThresh_Env, m_iHighErrorEnvs, m_fThresh_Error );
	else
		ret = AddTrainingStructure( pfs, std::vector<int>( m_iaMaxNEnvs.size(), 0 ), { 0.0 } );

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Could not add training structure (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	ret = UpdateModel();

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::TrainOnSnapshot(): Error: Could not update model (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddTrainingStructure( CPKSnapshot_XFlare *pfs, const std::vector<int> & nenvs, const std::vector<double> & threshold, const int high_err_nenvs, const double thresh_err ) {

	int ret, z;

	PK_TIMER_START_1( XFLARE_ML_AddTrainingStructure );

	CXF_Structure *str = (CXF_Structure*)pfs->m_pStructure;

	str->m_forces.Resize( 3*GetSystem()->GetAtomCount() );

	for (z=0;z<3*GetSystem()->GetAtomCount();z++)
		str->m_forces( z ) = pfs->m_vaReferenceForces[ z/3 ][ z%3 ] * m_fUnitFactor;

	if (m_bPredictEnergy && pfs->m_bRefEnergySet) {
		str->m_energy.Resize( 1 );
		if (m_bReferenceEnergyOffsetSet)
			str->m_energy( 0 ) = (pfs->m_fReferenceEnergy - m_fReferenceEnergyOffset) * m_fUnitFactor;
		else
			str->m_energy( 0 ) = pfs->m_fReferenceEnergy * m_fUnitFactor;
	} else
		str->m_energy.Clear();

	if (m_bPredictStress && pfs->m_bRefStressTensorSet) {
		// ...
	}

	m_oaTrainingStructures.push_back( pfs );
	pfs->m_bSnapshotKeptForTraining = true;

	// Store every reference frame as added, before any later CUR can drop it from the active model/restart
	ret = WriteStructureToArchive( pfs );

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddTrainingStructure(): Error: Could not write structure to archive (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
		return ret;
	}

	m_pImpl->m_pSGPModel->add_training_structure( *str );


	ret = AddEnvironments( pfs, str, nenvs, threshold, high_err_nenvs, thresh_err );

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddTrainingStructure(): Error: Could not add environments (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
		return ret;
	}


	pfs->m_iaEnvsAdded.assign( m_pImpl->m_pSGPModel->m_iaEnvsAdded.begin(), m_pImpl->m_pSGPModel->m_iaEnvsAdded.end() );

	// Mark all atoms which are part of some cluster

	if (str->m_iaaaClusters.size() > 0) {
		for (z=0; z<(int)str->m_iaaaClusters[0].size(); z++) {
			if (pfs->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ 0 ] ] < 2) 
				continue;
			for (int z2=0;z2<(int)str->m_iaaaClusters[ 0 ][ z ].size();z2++) // cluster atoms
				if (pfs->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ z2 ] ] == 0)
					pfs->m_iaEnvsAdded[ str->m_iaaaClusters[ 0 ][ z ][ z2 ] ] = 1;
		}
	}

	#ifdef PK_STORE_CLUSTERS
		// Export clusters to Pseudo-XYZ file
		if ((str->m_iaaaClusters.size() > 0) && (m_pImpl->m_pSGPModel->m_new_restart == false)) {
			ret = ExportClusters( pfs, "clusters.xyz" );
			if (ret != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddTrainingStructure(): Error: Could not export clusters (%s).\n\n",
					PK_GetErrorIDString( ret ) );
				PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
				return ret;
			}
		}
	#endif


	ret = UpdateRestartFile( pfs, str );

	if (ret != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddTrainingStructure(): Error: Could not update restart file (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );
		return ret;
	}

	PK_TIMER_STOP_1( XFLARE_ML_AddTrainingStructure );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddEnvironments( CPKSnapshot_XFlare *pfs, /*Structure*/void *str, const std::vector<int> & nenvs, const std::vector<double> & threshold, const int high_err_nenvs, const double thresh_err ) {

	PK_TIMER_START_1( XFLARE_ML_AddEnvironments );

	// Maximum number of uncertain envs per kernel (0 = all); an empty vector means 0 for every kernel
	std::vector<int> n_added( m_pImpl->m_pSGPModel->m_n_kernels, 0 );

	if (nenvs.size() != 0) {
		if ((int)nenvs.size() != m_pImpl->m_pSGPModel->m_n_kernels) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::AddEnvironments(): Error: Expected one \"max_nenvs\" value per kernel, but got " PK_PF_ST " values for %d kernels.\n\n",
				nenvs.size(), m_pImpl->m_pSGPModel->m_n_kernels );
			PK_TIMER_STOP_1( XFLARE_ML_AddEnvironments );
			return PK_ERR_INTERNAL;
		}
		n_added = nenvs;
	}

	bool any_nenvs = false;

	for (std::size_t i = 0; i < n_added.size(); i++)
		if (n_added[ i ] != 0)
			any_nenvs = true;

	// Build the per-kernel uncertainty thresholds. A single value is replicated across
	// all kernels, otherwise a per-kernel vector populated from descriptor-specific inputs
	std::vector<double> thresholds;

	if (threshold.size() == 1)
		thresholds.assign( m_pImpl->m_pSGPModel->m_n_kernels, threshold[ 0 ] );
	else
		thresholds = threshold;

	// Highest threshold over all kernels
	double max_threshold = 0.0;

	for (std::size_t i = 0; i < thresholds.size(); i++)
		if (thresholds[ i ] > max_threshold)
			max_threshold = thresholds[ i ];

	// Add uncertain envs
	if (any_nenvs || (max_threshold >= 1.0e-12)) {

		// Also add N highest-error envs
		if (high_err_nenvs > 0) {

			std::vector<int> atoms;
			pfs->GetHighErrorAtomIndices( atoms, thresh_err );

			if ((int)atoms.size() > high_err_nenvs)
				atoms.resize( high_err_nenvs );

			// The same atoms for every kernel
			const std::vector<std::vector<int> > high_err_atoms( m_pImpl->m_pSGPModel->m_n_kernels, atoms );

			m_pImpl->m_pSGPModel->add_mix_environments( *(CXF_Structure*)str, n_added, thresholds, high_err_atoms, m_bCUR );

		} else
			m_pImpl->m_pSGPModel->add_uncertain_environments( *(CXF_Structure*)str, n_added, thresholds, m_bCUR );

	} else {

		// Add only high-error envs using thresh_err (triggered by a `thresh_env` < 1.0e-12)
		if (high_err_nenvs > 0) {

			std::vector<int> atoms;
			pfs->GetHighErrorAtomIndices( atoms, thresh_err );

			// The same atoms for every kernel
			const std::vector<std::vector<int> > high_err_atoms( m_pImpl->m_pSGPModel->m_n_kernels, atoms );

			m_pImpl->m_pSGPModel->add_specific_environments( *(CXF_Structure*)str, high_err_atoms, m_bCUR );

		} else // Add all envs
			m_pImpl->m_pSGPModel->add_all_environments( *(CXF_Structure*)str, m_bCUR );
	}

	PK_TIMER_STOP_1( XFLARE_ML_AddEnvironments );

	return PK_SUCCESS;
}




int CPKModel_XFlare::UpdateRestartFile( CPKSnapshot_XFlare *pfs, /*Structure*/void *str ) {

	// WARNING if not PK_STORE_CLUSTERS then the first bit of m_iaEnvsAdded is potentially left in a dirty state

	if (m_pImpl->m_pSGPModel->m_new_restart == true) {

		// Mirror any frames removed by cur_Kuu/remove_reference_strucs:
		// erase the same training structures here (descending, pre-removal indices)
		// so m_oaTrainingStructures stays parallel to the SparseGP arrays before the
		// recompute loop below and WriteNewRestart
		for (int r = (int)m_pImpl->m_pSGPModel->m_removed_frames.size() - 1; r >= 0; r--) {
			const int idx = m_pImpl->m_pSGPModel->m_removed_frames[ r ];
			// CUR never drops the just-added (current) frame; if it ever does, the instance frees it
			if (m_oaTrainingStructures[ idx ] == m_IN.GetCurrentSnapshot())
				m_oaTrainingStructures[ idx ]->m_bSnapshotKeptForTraining = false;
			else
				delete m_oaTrainingStructures[ idx ];
			m_oaTrainingStructures.erase( m_oaTrainingStructures.begin() + idx );
		}

		m_pImpl->m_pSGPModel->m_removed_frames.clear();

		// recompute m_iaEnvsAdded for all training structures
		for (int ikernel = 0; ikernel < (int)m_pImpl->m_pSGPModel->m_sparse_indices.size(); ikernel++) {

			// last structure already taken care of while cleaning after CUR
			for (int istr =0; istr < (int)m_pImpl->m_pSGPModel->m_sparse_indices[ikernel].size()-1; istr++) { 

				// clear the bit
				for (int ienv=0; ienv < GetSystem()->GetAtomCount() ; ienv++)
					m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ] = bit_set_to( m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ], ikernel+1, 0 );

				if (m_pImpl->m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].size() == 0)
					continue;

				for (int ienv=0; ienv < GetSystem()->GetAtomCount(); ienv++) {

					for (int index=0; index < (int)m_pImpl->m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].size(); index++ ) {
						if (ienv == m_pImpl->m_pSGPModel->m_sparse_indices[ ikernel ][ istr ].at( index )) {
							m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ] = bit_set_to( m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ienv ], ikernel+1, 1 );
							break;
						}
					}
				}
			}
		}

		// recompute first bit in m_iaEnvsAdded
		for (int istr=0; istr < (int)m_pImpl->m_pSGPModel->m_sparse_indices[ 0 ].size()-1; istr++) {
			if ((m_pImpl->m_pSGPModel->m_sparse_indices[ 0 ][ istr ].size() > 0) && (((CXF_Structure*)str)->m_iaaaClusters.size() > 0)) {
				for (int ienv=0; ienv<(int)((CXF_Structure*)str)->m_iaaaClusters[ 0 ].size(); ienv++) {
					if (m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ((CXF_Structure*)str)->m_iaaaClusters[ 0 ][ ienv ][ 0 ] ] < 2) {
						//std::cout << "structure " << istr << " skipping " << ienv << std::endl;
						continue;
					}
					for (int z2=0;z2<(int)((CXF_Structure*)str)->m_iaaaClusters[ 0 ][ ienv ].size();z2++)
						if (m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ((CXF_Structure*)str)->m_iaaaClusters[ 0 ][ ienv ][ z2 ] ] == 0)
							m_oaTrainingStructures[ istr ]->m_iaEnvsAdded[ ((CXF_Structure*)str)->m_iaaaClusters[ 0 ][ ienv ][ z2 ] ] = 1;
				}
			}

			#ifdef PK_STORE_CLUSTERS
				// Export clusters to Pseudo-XYZ file
				if (((CXF_Structure*)str)->m_iaaaClusters.size() > 0) {
					if (istr == 0)
						ExportClusters( m_oaTrainingStructures[ istr ], "clusters.xyz", true );
					else
						ExportClusters( m_oaTrainingStructures[ istr ], "clusters.xyz", false );
				}
			#endif
		}

		// write last frame clusters
		#ifdef PK_STORE_CLUSTERS
			if (((CXF_Structure*)str)->m_iaaaClusters.size() > 0 )
				ExportClusters( m_oaTrainingStructures.back(), "clusters.xyz", false );
		#endif

		WriteNewRestart();

	} else
		WriteStructureToRestart( pfs );

	return PK_SUCCESS;
}




int CPKModel_XFlare::WriteNewRestart() {

	//std::cout << "Writing new restart!" << std::endl;
	for (std::size_t istr = 0; istr < m_oaTrainingStructures.size(); istr++) {
		if (istr == 0)
			WriteStructureToRestart( m_oaTrainingStructures[ istr ], true );
		else
			WriteStructureToRestart( m_oaTrainingStructures[ istr ], false );
	}

	m_pImpl->m_pSGPModel->m_new_restart = false;

	return PK_SUCCESS;
}




int CPKModel_XFlare::ExportClusters( const CPKSnapshot_XFlare *snap, const char *s, const bool new_restart ) {

	PK_TIMER_START_1( XFLARE_ML_ExportClusters );

	FILE *a;
	int z, z0, ti, ti2;
	const CXF_Structure *str;


	// Export clusters to Pseudo-XYZ file

	str = (CXF_Structure*)snap->m_pStructure;

	if (str == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ExportClusters(): Error: Structure == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (new_restart) {

		// This function opens a new file (including error checking if not permitted),
		// and renames existing files to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.

		a = OpenFileWrite( s );

/*		if ((a = fopen( s, "rb" )) != NULL) {
			FILE *backup = fopen( "clusters-bkup-1.restart", "wb" );
			char ch;
			while ((ch = fgetc(a)) != EOF)
				fputc( ch, backup );
			fclose( a );
			fclose( backup );
		}
		a = fopen( s, "wb" );
		if (a == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::ExportClusters(): Error: Unable to create restart file.\n\n" );
			PKABORT;
		}*/

	} else {

		a = fopen( s, "a+b" );
		if (a == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::ExportClusters(): Error: Unable to write to restart file \"%s\".\n\n",
				s );
			PKABORT;
		}
	}

	for (z0=0;z0<(int)str->m_iaaaClusters.size();z0++) {

		ti = 0;
		for (z=0;z<(int)str->m_iaaaClusters[ z0 ].size();z++)
			if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] > 1)
				ti++;

		ti2 = 0;
		for (z=0;z<(int)str->m_iaaaClusters[ z0 ].size();z++) {

			if (snap->m_iaEnvsAdded[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] < 2)
				continue;

			fprintf( a, "%d\n", (int)str->m_iaaaClusters[ z0 ][ z ].size() );

			fprintf( a, "# Frame %d, Kernel %d / " PK_PF_ST ", Cluster %d / %d, Central atom %s, ID %d, Forces in CP2k units\n",
				snap->m_iID+1,
				z0+1, str->m_iaaaClusters.size(),
				ti2+1, ti,
				GetSystem()->m_saLabels[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ].c_str(),
				str->m_iaaaClusters[ z0 ][ z ][ 0 ]+1
			);

			for (int z2=0;z2<(int)str->m_iaaaClusters[ z0 ][ z ].size();z2++) {
				const CPKVector3 tv = snap->WrapVector(
					snap->m_vaPositions[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ] -
					snap->m_vaPositions[ str->m_iaaaClusters[ z0 ][ z ][ 0 ] ] );
				fprintf( a, "%2s  %13.9f  %13.9f  %13.9f  %12.9f  %12.9f  %12.9f\n",
					GetSystem()->m_saLabels[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ].c_str(),
					tv[ 0 ], tv[ 1 ], tv[ 2 ],
					snap->m_vaReferenceForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 0 ],
					snap->m_vaReferenceForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 1 ],
					snap->m_vaReferenceForces[ str->m_iaaaClusters[ z0 ][ z ][ z2 ] ][ 2 ]
				);
			}

			ti2++;
		}
	}

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_ExportClusters );

	return PK_SUCCESS;
}




int CPKModel_XFlare::UpdateModel() {

	PK_TIMER_START_1( XFLARE_ML_UpdateModel );

	if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky( false /* silent */ );
	else if (m_iSolverMethod == XFLARE_SOLVER_QR)
		m_pImpl->m_pSGPModel->update_matrices_QR( false /* silent */ );
	else {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::UpdateModel(): Error: Unknown solver method %d.\n\n",
			m_iSolverMethod );
		PKABORT;
	}

	PK_TIMER_STOP_1( XFLARE_ML_UpdateModel );

	return PK_SUCCESS;
}




int CPKModel_XFlare::StartArchiveAndRestart() {

	FILE *a;

	if (!m_bArchiveStarted) {
		a = OpenFileWrite( "structures.xyz" );
		m_bArchiveStarted = true;
		fclose( a );
	}

	if (!m_bRestartStarted) {
		a = OpenFileWrite( "prokyon.restart" );
		m_bRestartStarted = true;
		fclose( a );
	}

	return PK_SUCCESS;
}




/**
 * @brief Append one reference frame to the `structures.xyz` archive.
 *
 * Unlike `prokyon.restart` (which is kept consistent with the active model and
 * loses frames pruned by CUR), this archive keeps every training structure ever
 * added, for future use. It is plain XYZ with no `m_iaEnvsAdded` bitmask column.
 * Called at add-time, before any later pruning can drop the frame.
 */
int CPKModel_XFlare::WriteStructureToArchive( const CPKSnapshot_XFlare *snap ) {

	PK_TIMER_START_1( XFLARE_ML_WriteRestartData );

	FILE *a;
	int z;

	// On the first write of a _fresh_ run, back up any existing structures.xyz and
	// start a clean one. So this does not append to a file from a previous run.
	// A restart pre-sets the flag, so a continued run keeps appending to the existing file
	if (!m_bArchiveStarted) {

		// This function opens a new file (including error checking if not permitted),
		// and renames existing files to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.

		a = OpenFileWrite( "structures.xyz" );

	/*	if ((a = fopen( "structures.xyz", "rb" )) != NULL) {
			FILE *backup = fopen( "structures-bkup-1.xyz", "wb" );
			char ch;
			while ((ch = fgetc(a)) != EOF)
				fputc( ch, backup );
			fclose( a );
			fclose( backup );
		}
		a = fopen( "structures.xyz", "wb" );
		if (a == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::WriteStructureToArchive(): Error: Unable to create structures archive file.\n\n" );
			PKABORT;
		}*/

		m_bArchiveStarted = true;

	} else {

		a = fopen( "structures.xyz", "a+b" );
		if (a == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::WriteStructureToArchive(): Error: Unable to write to structures archive file.\n\n" );
			PKABORT;
		}
	}

	fprintf( a, "%d\n", GetSystem()->GetAtomCount() );
	fprintf( a, "Lattice=\"%f %f %f %f %f %f %f %f %f\"",
			 snap->m_mCell[ 0 ], snap->m_mCell[ 1 ], snap->m_mCell[ 2 ],
			 snap->m_mCell[ 3 ], snap->m_mCell[ 4 ], snap->m_mCell[ 5 ],
			 snap->m_mCell[ 6 ], snap->m_mCell[ 7 ], snap->m_mCell[ 8 ]
	);
	if (GetSystem()->IsPeriodic())
		fprintf( a, " pbc=\"T T T\"" );
	else
		fprintf( a, " pbc=\"F F F\"" );
	fprintf( a, " Properties=species:S:1:pos:R:3:forces:R:3" );
	if (snap->m_iID != -1)
		fprintf( a, " frame_index=%d", snap->m_iID+1 );
	if (snap->m_bRefEnergySet)
		fprintf( a, " energy=%.12f", snap->m_fReferenceEnergy );
	fprintf( a, "\n" );

	for (z=0;z<GetSystem()->GetAtomCount();z++)
		fprintf( a, "%2s  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f\n",
				 GetSystem()->m_saLabels[ z ].c_str(),
				 snap->m_vaPositions[ z ][ 0 ], snap->m_vaPositions[ z ][ 1 ], snap->m_vaPositions[ z ][ 2 ],
				 snap->m_vaReferenceForces[ z ][ 0 ], snap->m_vaReferenceForces[ z ][ 1 ], snap->m_vaReferenceForces[ z ][ 2 ]
		);

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_WriteRestartData );

	return PK_SUCCESS;
}




int CPKModel_XFlare::WriteStructureToRestart( const CPKSnapshot_XFlare *snap, const bool new_restart ) {

	// #ifdef PK_OPT_RS
	// 	return;
	// #endif

	PK_TIMER_START_1( XFLARE_ML_WriteRestartData );

	FILE *a;
	int z;

	// On the first write of a _fresh_ run, back up any existing prokyon.restart and
	// start a clean one. So this does not append to a file from a previous run.
	// A restart pre-sets the flag, so a continued run keeps appending to the existing file
	if (new_restart || !m_bRestartStarted) {

		// This function opens a new file (including error checking if not permitted),
		// and renames existing files to "#1#filename.ext" (number increasing),
		// so that never anything gets overwritten or deleted.

		a = OpenFileWrite( "prokyon.restart" );

	/*	if ((a = fopen( "prokyon.restart", "rb" )) != NULL) {
			FILE *backup = fopen( "prokyon-bkup-1.restart", "wb" );
			char ch;
			while ((ch = fgetc(a)) != EOF)
				fputc( ch, backup );
			fclose( a );
			fclose( backup );
		}
		a = fopen( "prokyon.restart", "wb" );
		if (a == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::WriteStructureToRestart(): Error: Unable to create restart file.\n\n" );
			PKABORT;
		}*/

	} else {

		a = fopen( "prokyon.restart", "a+b" );
		if (a == NULL) {
			m_IN.pkiprintf_err( "\nCPKModel_XFlare::WriteStructureToRestart(): Error: Unable to write to restart file.\n\n" );
			PKABORT;
		}
	}

	m_bRestartStarted = true;



	fprintf( a, "%d\n", GetSystem()->GetAtomCount() );
	fprintf( a, "Lattice=\"%f %f %f %f %f %f %f %f %f\"",
			 snap->m_mCell[0], snap->m_mCell[1], snap->m_mCell[2],
			 snap->m_mCell[3], snap->m_mCell[4], snap->m_mCell[5],
			 snap->m_mCell[6], snap->m_mCell[7], snap->m_mCell[8]
	);
	if (GetSystem()->IsPeriodic())
		fprintf( a, " pbc=\"T T T\"" );
	else
		fprintf( a, " pbc=\"F F F\"" );
	fprintf( a, " Properties=species:S:1:pos:R:3:forces:R:3:pk_type:I:1" );
	if (snap->m_iID != -1)
		fprintf( a, " frame_index=%d", snap->m_iID+1 );
	if (snap->m_bRefEnergySet)
		fprintf( a, " energy=%.12f", snap->m_fReferenceEnergy );
	fprintf( a, "\n" );

	for (z=0;z<GetSystem()->GetAtomCount();z++)
		fprintf( a, "%2s  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %18.12f  %d\n",
				 GetSystem()->m_saLabels[ z ].c_str(),
				 snap->m_vaPositions[ z ][ 0 ], snap->m_vaPositions[ z ][ 1 ], snap->m_vaPositions[ z ][ 2 ],
				 snap->m_vaReferenceForces[ z ][ 0 ], snap->m_vaReferenceForces[ z ][ 1 ], snap->m_vaReferenceForces[ z ][ 2 ],
				 snap->m_iaEnvsAdded[ z ]
		);

	fclose( a );

	PK_TIMER_STOP_1( XFLARE_ML_WriteRestartData );

	return PK_SUCCESS;
}




/*
int CPKModel_XFlare::AddKernel( int id, double sigma, double hyp_2 ) {

	m_oaKernelList.push_back( std::pair<int,std::vector<double> >( id, std::vector<double>() ) );
	m_oaKernelList.back().second.push_back( sigma );
	m_oaKernelList.back().second.push_back( hyp_2 );

	return PK_SUCCESS;
}




// ICM variant: the trailing values are the off-diagonal coregionalization coefficients,
// in the order ( 0,1 ), ( 0,2 ), ... ( 0,n-1 ), ( 1,2 ), ... ( n-2,n-1 ). An empty list
// leaves the coregionalization matrix as the identity.
int CPKModel_XFlare::AddKernel( int id, double sigma, double power, const std::vector<double> & icm_coeffs ) {

	m_oaKernelList.push_back( std::pair<int,std::vector<double> >( id, std::vector<double>() ) );
	m_oaKernelList.back().second.push_back( sigma );
	m_oaKernelList.back().second.push_back( power );

	for (int z = 0; z < (int)icm_coeffs.size(); z++)
		m_oaKernelList.back().second.push_back( icm_coeffs[ z ] );

	return PK_SUCCESS;
}
*/




int CPKModel_XFlare::AddDescriptor_B1( double cutoff, int n_rad ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( 0 ); // l_max, this zero is *required*

	m_pImpl->m_oaDescriptors.push_back( new CXF_B1(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B1( const CPKLAMatrixD & cutoffs, int n_rad ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	// The neighbor list has to reach the largest pair cutoff, and radial_hyps[1]
	// is only the fallback endpoint of the radial basis (each pair overrides it
	// with its own cutoff), so the maximum is the honest value for both.
	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( 0 ); // l_max, this zero is *required*

	m_pImpl->m_oaDescriptors.push_back( new CXF_B1(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B2(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2( const CPKLAMatrixD & cutoffs, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B2(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Simple( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B2_Simple(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Simple( const CPKLAMatrixD & cutoffs, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B2_Simple(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Norm( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B2_Norm(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Norm( const CPKLAMatrixD & cutoffs, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B2_Norm(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B3( double cutoff, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B3(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B3( const CPKLAMatrixD & cutoffs, int n_rad, int l_max ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	const double cutoff = max_cutoff( cutoffs );

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	radial_hyps.push_back( 0 );
	radial_hyps.push_back( cutoff );

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B3(
		m_IN,
		"chebyshev", // Radial basis set
		"quadratic", // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings,
		cutoffs
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_TwoBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_pImpl->m_oaDescriptors.push_back( new CXF_TwoBody(
		m_IN,
		cutoff,
		GetSystem()->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_ThreeBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_pImpl->m_oaDescriptors.push_back( new CXF_ThreeBody(
		m_IN,
		cutoff,
		GetSystem()->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_ThreeBody_Wide( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_pImpl->m_oaDescriptors.push_back( new CXF_ThreeBodyWide(
		m_IN,
		cutoff,
		GetSystem()->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_FourBody( double cutoff ) {

	std::vector<double> cutoff_hyps;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	m_pImpl->m_oaDescriptors.push_back( new CXF_FourBody(
		m_IN,
		cutoff,
		GetSystem()->m_iNSpecies,
		"quadratic", // Cutoff function
		cutoff_hyps
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::AddDescriptor_B2_Custom( double cutoff, int n_rad, int l_max, std::string custom_cut,
		std::vector<double> custom_cut_hyps, std::string custom_rad, std::vector<double> custom_rad_hyps ) {

	std::vector<double> radial_hyps;
	std::vector<double> cutoff_hyps;
	std::vector<int> descriptor_settings;

	if (cutoff > m_fMaxCutoff)
		m_fMaxCutoff = cutoff;

	if (custom_cut.length() != 0)
		cutoff_hyps = custom_cut_hyps;
	else
		custom_cut = "quadratic";

	if (custom_rad.length() != 0) {
		if (custom_rad_hyps.size() != 0)
			radial_hyps = custom_rad_hyps;
		else {
			radial_hyps.push_back( 0 );
			radial_hyps.push_back( cutoff );
		}
	} else {
		custom_rad = "chebyshev";
		radial_hyps.push_back( 0 );
		radial_hyps.push_back( cutoff );
	}

	descriptor_settings.push_back( GetSystem()->m_iNSpecies );
	descriptor_settings.push_back( n_rad );
	descriptor_settings.push_back( l_max );

	m_pImpl->m_oaDescriptors.push_back( new CXF_B2(
		m_IN,
		custom_rad, // Radial basis set
		custom_cut, // Cutoff function
		radial_hyps,
		cutoff_hyps,
		descriptor_settings
	) );

	return PK_SUCCESS;
}




int CPKModel_XFlare::BuildCutoffMatrix(
		int mode, const std::vector<double> & values, CPKLAMatrixD & cutoffs, std::string & err
	) const {

	char buf[ 256 ];

	const int n_types = GetSystem()->m_iNSpecies;
	const int n_given = (int)values.size();

	int n_needed; // how many values this mode expects
	const char *mode_name;

	switch( mode ) {
		case XFLARE_CUTOFF_MODE_UNIFORM:
			n_needed = 1;
			mode_name = "uniform";
			break;
		case XFLARE_CUTOFF_MODE_PER_PAIR:
			n_needed = n_types * ( n_types + 1 ) / 2;
			mode_name = "pairs";
			break;
		case XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE:
			n_needed = n_types;
			mode_name = "central";
			break;
		case XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE:
			n_needed = n_types;
			mode_name = "neighbor";
			break;
		default:
			snprintf( buf, sizeof(buf), "Unknown cutoff mode %d.", mode );
			err = buf;
			return PK_ERR_INVALID_PARAMETER;
	}

	if (n_given != n_needed) {
		snprintf( buf, sizeof(buf), "Cutoff mode \"%s\" needs %d value(s) for %d species, but %d were given.",
			mode_name, n_needed, n_types, n_given );
		err = buf;
		return PK_ERR_INVALID_PARAMETER;
	}

	for (int z = 0; z < n_given; z++) {
		if (!std::isfinite( values[ z ] ) || (values[ z ] <= 0)) {
			snprintf( buf, sizeof(buf), "Cutoff value %d is %f; every cutoff must be finite and positive.",
				z + 1, values[ z ] );
			err = buf;
			return PK_ERR_INVALID_PARAMETER;
		}
	}

	cutoffs = CPKLAMatrixD::Zero( m_IN, n_types, n_types );

	switch( mode ) {

		case XFLARE_CUTOFF_MODE_UNIFORM:
			cutoffs = CPKLAMatrixD::Constant( m_IN, n_types, n_types, values[ 0 ] );
			break;

		// Row-major upper triangle including the diagonal:
		// ( 0,0 ), ( 0,1 ), ... ( 0,n-1 ), ( 1,1 ), ... ( n-1,n-1 ).
		case XFLARE_CUTOFF_MODE_PER_PAIR: {
			int counter = 0;
			for (int a = 0; a < n_types; a++) {
				for (int b = a; b < n_types; b++) {
					cutoffs( a, b ) = values[ counter ];
					cutoffs( b, a ) = values[ counter ];
					counter++;
				}
			}
			break;
		}

		// Depends on the central species only, i.e. every column is identical.
		case XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE:
			for (int a = 0; a < n_types; a++)
				for (int b = 0; b < n_types; b++)
					cutoffs( a, b ) = values[ a ];
			break;

		// Depends on the neighbor species only, i.e. every row is identical.
		case XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE:
			for (int a = 0; a < n_types; a++)
				for (int b = 0; b < n_types; b++)
					cutoffs( a, b ) = values[ b ];
			break;
	}

	return PK_SUCCESS;
}




void CPKModel_XFlare::PrintCutoffMatrix( const CPKLAMatrixD & cutoffs ) const {

	const int n_types = GetSystem()->m_iNSpecies;

	m_IN.pkiprintf( "Cutoff matrix (rows: central atom type, columns: neighbor atom type), in Angstrom:\n" );

	m_IN.pkiprintf( "        %-4s", "" );
	for (int b = 0; b < n_types; b++)
		m_IN.pkiprintf( "%8s", GetSystem()->m_saTypes[ b ].c_str() );
	m_IN.pkiprintf( "\n" );

	for (int a = 0; a < n_types; a++) {
		m_IN.pkiprintf( "        %-4s", GetSystem()->m_saTypes[ a ].c_str() );
		for (int b = 0; b < n_types; b++)
			m_IN.pkiprintf( "%8.3f", cutoffs( a, b ) );
		m_IN.pkiprintf( "\n" );
	}

	m_IN.pkiprintf( "\n\n" );
}




int CPKModel_XFlare::GetNumEnvironments() const {

//	int z, z2, nenv;
//
//	nenv = 0;
//
//	for (z=0;z<(int)m_pSGPModel->sparse_indices.size();z++)
//		for (z2=0;z2<(int)m_pSGPModel->sparse_indices[ z ].size();z2++)
//			nenv += (int)m_pSGPModel->sparse_indices[ z ][ z2 ].size();
//
//	return nenv;

	return m_pImpl->m_pSGPModel->m_n_sparse;
}




void CPKModel_XFlare::GetNumEnvironmentsBySpecies( std::vector<int> & res, int kernel ) const {

	int z /*, z2, z3, idx*/;

	res.resize( GetSystem()->m_iNSpecies );
	for (z=0;z<GetSystem()->m_iNSpecies;z++)
		res[ z ] = 0;

	for (z=0;z<GetSystem()->m_iNSpecies;z++) {
		if (kernel == -1) {
			res[ z ] = m_pImpl->m_pSGPModel->m_sparse_descriptors[ 0 ].m_n_clusters_by_type[ z ];
			//for (z=0;z<(int)m_pSGPModel->sparse_indices.size();z++) {
			//	for (z2=0;z2<(int)m_pSGPModel->sparse_indices[ z ].size();z2++) {
			//		for (z3=0;z3<(int)m_pSGPModel->sparse_indices[ z ][ z2 ].size();z3++) {
			//			idx = m_pSGPModel->sparse_indices[ z ][ z2 ][ z3 ];
			//			res[ m_pSystem->m_iaType[ idx ] ]++;
			//		}
			//		res[ z ] = m_pSGPModel->sparse_descriptors[0].n_clusters_by_type[z];
			//	}
			//}
		} else {
			res[ z ] = m_pImpl->m_pSGPModel->m_sparse_descriptors[ kernel ].m_n_clusters_by_type[ z ];
			//for (z2=0;z2<(int)m_pSGPModel->sparse_indices[ kernel ].size();z2++) {
			//	for (z3=0;z3<(int)m_pSGPModel->sparse_indices[ kernel ][ z2 ].size();z3++) {
			//		idx = m_pSGPModel->sparse_indices[ kernel ][ z2 ][ z3 ];
			//		res[ m_pSystem->m_iaType[ idx ] ]++;
			//	}
			//	//m_IN.pkiprintf( "NC0 %d %d\n", z2, res[z2] );
			//	//m_IN.pkiprintf( "NC1 %d %d\n", z2, m_pSGPModel->sparse_descriptors[kernel].n_clusters_by_type[z2] );
			//}
		}
	}
}




int CPKModel_XFlare::ReadRestartFile( const char *fname ) {

	PK_TIMER_START_1( XFLARE_ML_ReadRestartFile );

	// No CUR from restart file
	const bool CUR_requested = m_bCUR;
	if (CUR_requested)
		m_bCUR = false;

	// Reloaded frames are already stored in the existing "structures.xyz" / "prokyon.restart" from
	// a prior run, flag the archive/restart file as started so subsequent writes append to it
	m_bArchiveStarted = true;
	m_bRestartStarted = true;

	FILE *a;
	char buf[1024], *p, *q;
	CPKSnapshot_XFlare *snap;
	std::vector<CPKSnapshot_XFlare*> snaparr;
	double t0, t1, t2;
	int z, z2;
	bool copy_restart_data;


	t0 = PKGetTime();

	m_IN.pkiprintf( PK_COL_WHITE, "\n>>>>>> Restart >>>>>>\n\n" );

	if (strcmp_nocase( fname, "prokyon.restart" ) == 0) {
		m_IN.pkiprintf( "Input and output restart file name is identical, will append this file...\n\n" );
		copy_restart_data = false;
	} else {
		m_IN.pkiprintf( "Copying restart data to new restart file...\n\n" );
		copy_restart_data = true;
	}

	a = fopen( fname, "rb" );

	if (a == NULL) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFile(): Error: Could not open \"%s\" for reading.\n\n", fname );
		PKABORT;
	}

	/*************************************************************************/

	m_IN.pkiprintf( "(a) Reading...\n" );

	t1 = PKGetTime();

	while (true) {

		snap = CreateSnapshot();

		m_IN.pkiprintf_err( "Currently not implemented.\n\n" );
		PKABORT;

		// Will soon be re-implemented using CPKInstance::ReadXYZ() ...

	/*	if (!snap->ReadXYZ( a, false, true )) {
			delete snap; // not stored in snaparr, free before leaving the loop
			break;
		}*/

		snaparr.push_back( snap );

		strcpy( buf, snap->m_sComment.c_str() );
		p = strstr( buf, "energy=" );
		if (p != NULL) {
			p += 7;
			while ((*p == ' ') || (*p == '\t'))
				p++;
			q = p;
			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
				q++;
			*q = 0;

			if (IsValidFloat( p )) {
				snap->m_fReferenceEnergy = atof( p ) * ENER_HARTREE2KJMOL;
				if (!m_bReferenceEnergyOffsetSet) {
					// Simple heuristic, guessing 70 KJ mol^-1 average attractive interaction energy per atom
					m_fReferenceEnergyOffset = snap->m_fReferenceEnergy + 70.0*GetSystem()->GetAtomCount();
					m_bReferenceEnergyOffsetSet = true;
					m_IN.pkiprintf( "    Set reference energy offset to %f\n", m_fReferenceEnergyOffset );
				}
				snap->m_bRefEnergySet = true;
			} else
				m_IN.pkiprintf_err( PK_COL_PINK, "\nWarning: Energy \"%s\" is not a valid float.\n\n", p );
		} else
			m_IN.pkiprintf_err( PK_COL_PINK, "\nWarning: Energy not found in comment line.\n\n" );

		strcpy( buf, snap->m_sComment.c_str() );
		p = strstr( buf, "frame_index=" );
		if (p != NULL) {
			p += 12;
			while ((*p == ' ') || (*p == '\t'))
				p++;
			q = p;
			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
				q++;
			*q = 0;
			if (IsValidInteger( p ))
				snap->m_iID = atoi( p ) - 1;
			else
				m_IN.pkiprintf_err( PK_COL_PINK, "\nWarning: Frame number \"%s\" is not a valid integer.\n\n", p );
		} else
			snap->m_iID = -1;

		// How should the first copied frame handle an existing 'prokyon.restart' when restarting from a differently-named file?
		// For the first copied frame, start a fresh 'prokyon.restart' (backs up any existing one) instead of appending to a
		// stale file left by a previous run.
		if (copy_restart_data)
			WriteStructureToRestart( snap, snaparr.size() == 1 );
	}

	m_IN.pkiprintf( "    Read " PK_PF_ST " frames in %.3f seconds.\n\n", snaparr.size(), PKGetTime()-t1 );

	fclose( a );

	// No frames parsed: sparse_descriptors was never initialized, so the Kuu/Kuf
	// rebuild below would index empty vectors. Abort with a clear message instead.
	if (snaparr.empty()) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFile(): Error: No frames could be read from \"%s\".\n\n", fname );
		PKABORT;
	}

	/*************************************************************************/

	m_IN.pkiprintf( "(b) Adding environments...\n\n" );

	t1 = PKGetTime();

	m_IN.pkiprintf( "     Frame    comp_desc   add_envs  add_struc     #envs\n" );
	m_IN.pkiprintf( "    ---------------------------------------------------\n" );

	for (z=0;z<(int)snaparr.size();z++) {

		/*
		bool last;

		if (z+1 == (int)snaparr.size())
			last = true;
		else
			last = false;
		*/

		m_IN.pkiprintf( "     %5d", z+1 );

		snap = snaparr[ z ];

		CXF_Structure *str;

		t2 = PKGetTime(); // comp_desc: start (Structure build: descriptors + neighbor lists)

		if (GetSystem()->IsPeriodic())
			str = new CXF_Structure(
				m_IN,
				snap->m_mCell,
				GetSystem()->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_pImpl->m_oaDescriptors
			);
		else
			str = new CXF_Structure(
				m_IN,
				GetSystem()->m_iaType,
				snap->m_vaPositions,
				m_fMaxCutoff,
				m_pImpl->m_oaDescriptors
			);

		m_IN.pkiprintf( "      %7.3f", PKGetTime()-t2 ); // comp_desc: stop

		snap->m_pStructure = (void*)str;

		str->m_forces.Resize( 3*GetSystem()->GetAtomCount() );
		for (z2=0;z2<3*GetSystem()->GetAtomCount();z2++)
			str->m_forces( z2 ) = snap->m_vaReferenceForces[ z2/3 ][ z2%3 ] * m_fUnitFactor;

		// Mirror the AddTrainingStructure: only attach an energy label when energy training is enabled for this run
		if (m_bPredictEnergy && snap->m_bRefEnergySet) {
			str->m_energy.Resize( 1 );
			if (m_bReferenceEnergyOffsetSet)
				str->m_energy( 0 ) = (snap->m_fReferenceEnergy - m_fReferenceEnergyOffset) * m_fUnitFactor;
			else
				str->m_energy( 0 ) = snap->m_fReferenceEnergy * m_fUnitFactor;
		} else
			str->m_energy.Clear();

		if (m_bPredictStress && snap->m_bRefStressTensorSet) {
			// ...
		}

		m_oaTrainingStructures.push_back( snap );

		t2 = PKGetTime(); // add_env: start (gather + store sparse environments)

		std::vector<std::vector<int> > iaenvs( m_pImpl->m_pSGPModel->m_n_kernels );

		//iaenvs.clear();
		for (z2=0;z2<GetSystem()->GetAtomCount();z2++)
			for (int ikernel=0; ikernel < m_pImpl->m_pSGPModel->m_n_kernels; ikernel++)
				if (bit_check( snap->m_iaEnvsAdded[ z2 ], ikernel+1 ))
					iaenvs[ ikernel ].push_back( z2 );

		//========================================================================

		const bool no_kernel_update = true;

		// Add sparse envs

		//TODO call function only if sparse_set.size != 0
		m_pImpl->m_pSGPModel->initialize_sparse_descriptors( *str );

		// Gather clusters with central atom in the given list.
		std::vector<std::vector<std::vector<int> > > indices_1;

		for (int ikernel = 0; ikernel < m_pImpl->m_pSGPModel->m_n_kernels; ikernel++) {

			const int n_types = str->m_descriptors[ ikernel ].m_n_types;
			std::vector<std::vector<int> > indices_2;
			for (int j = 0; j < n_types; j++) {
				const int n_clusters = str->m_descriptors[ ikernel ].m_n_clusters_by_type[ j ];
				//std::cout << "type " << j << " n_clusters " << n_clusters << std::endl;
				std::vector<int> indices_3;
				for (int k = 0; k < n_clusters; k++) {
					const int atom_index_1 = str->m_descriptors[ ikernel ].m_atom_indices[ j ][ k ];
					for (int l = 0; l < (int)iaenvs[ ikernel ].size(); l++) {
						const int atom_index_2 = iaenvs[ ikernel ][ l ];
						if (atom_index_1 == atom_index_2) {
							indices_3.push_back( k );
							break; // A repeated atom must not add the same cluster twice
						}
					}
				}
				indices_2.push_back( indices_3 );
			}
			indices_1.push_back( indices_2 );
		}

		//	// Create cluster descriptors.
		//	std::vector<ClusterDescriptor> cluster_descriptors;
		//	for (int i = 0; i < m_pSGPModel->n_kernels; i++)
		//		cluster_descriptors.push_back( ClusterDescriptor( str->descriptors[ i ], indices_1[ i ] ) );

		// Store sparse environments.
		for (int i = 0; i < m_pImpl->m_pSGPModel->m_n_kernels; i++) {

			m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ].add_clusters_by_type( str->m_descriptors[ i ], indices_1[ i ] );

			// Recover the atom indices from `indices_1`, in the same per-type order
			// in which the clusters were just appended to sparse_descriptors.
			std::vector<int> added_indices;
			for (int j = 0; j < str->m_descriptors[ i ].m_n_types; j++) {
				for (int k = 0; k < (int)indices_1[ i ][ j ].size(); k++) {
					const int rel_index = indices_1[ i ][ j ][ k ];
					added_indices.push_back( str->m_descriptors[ i ].m_atom_indices[ j ][ rel_index ] );
				}
			}

			m_pImpl->m_pSGPModel->m_sparse_indices[ i ].push_back( added_indices );
		}

		m_IN.pkiprintf( "    %7.3f", PKGetTime()-t2 ); // add_env: stop

		t2 = PKGetTime(); // add_struc: start (add_training_structure)

		// Add training data without kernel update
		m_pImpl->m_pSGPModel->add_training_structure( *str, {-1}, 1.0, 1.0, 1.0, no_kernel_update );

		//m_IN.pkiprintf( "  %7.3f   " PK_PFN_ST(4) "/%4d", PKGetTime()-t2, iaenvs[0].size(), m_pSystem->m_iNOA );
		m_IN.pkiprintf( "    %7.3f     (", PKGetTime()-t2 ); // add_struc: stop
		for (int ikernel=0; ikernel < m_pImpl->m_pSGPModel->m_n_kernels; ikernel++) {
			if (ikernel != 0)
				m_IN.pkiprintf( "," );
			m_IN.pkiprintf( PK_PFN_ST(4), iaenvs[ ikernel ].size() );
		}
		m_IN.pkiprintf( ") / %4d\n", GetSystem()->GetAtomCount() );
	}

	// Restore m_iaEnvsAdded from the last frame
	m_pImpl->m_pSGPModel->m_iaEnvsAdded.assign( snaparr.back()->m_iaEnvsAdded.begin(), snaparr.back()->m_iaEnvsAdded.end() );

	// Restore the stable frame ids from the "frame_index" comment tags, so
	// the indices of frames dropped by CUR remain consistent across restarts.
	bool have_all_ids = true;
	for (z=0;z<(int)snaparr.size();z++)
		if (snaparr[ z ]->m_iID < 0) {
			have_all_ids = false;
			break;
		}

	if (have_all_ids) {
		int max_id = -1;
		for (z=0;z<(int)snaparr.size();z++) {
			m_pImpl->m_pSGPModel->m_ref_frame_ids[ z ] = snaparr[ z ]->m_iID;
			if (snaparr[ z ]->m_iID > max_id)
				max_id = snaparr[ z ]->m_iID;
		}
		m_pImpl->m_pSGPModel->m_frame_id_counter = max_id + 1; // Frames added later continue after the restored ones
	} else
		m_IN.pkiprintf( PK_COL_PINK, "\n    Warning: Not all frames carry a \"frame_index\" tag, the restored frames are re-numbered from 0.\n" );

	// Restart Kuu
	for (int i = 0; i < m_pImpl->m_pSGPModel->m_n_kernels; i++) {
		m_pImpl->m_pSGPModel->m_Kuu_kernels[ i ] =
			m_pImpl->m_pSGPModel->m_kernels[ i ]->envs_envs( m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ],
			                                                 m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ],
			                                                 m_pImpl->m_pSGPModel->m_kernels[ i ]->m_kernel_hyperparameters );
		// Required: stack_Kuu()/stack_Kuf() below size Kuu and Kuf from n_sparse,
		// (is 0 on entry: fresh model from Initialize(), untouched by the no_kernel_update adds above).
		m_pImpl->m_pSGPModel->m_n_sparse += m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ].m_n_clusters;
	}

	m_pImpl->m_pSGPModel->stack_Kuu();


	// Restart Kuf
	for (int i_str=0; i_str < (int)m_pImpl->m_pSGPModel->m_training_structures.size(); i_str++) {

		const CXF_Structure *str = m_pImpl->m_pSGPModel->m_training_structures[ i_str ];
		const int n_atoms = str->m_noa;
		const int n_energy = str->m_energy.GetDim();
		// Only the atoms that actually carry force labels, exactly as update_Kuf() does it
		const std::vector<int> & atom_indices = m_pImpl->m_pSGPModel->m_training_atom_indices[ i_str ];
		const int n_force = (int)atom_indices.size() * 3;
		const int n_stress = str->m_stresses.GetDim();
		// Use SparseGP's own label bookkeeping: label_count[ i_str ] is the true
		// starting column of this structure and n_labels the true total width.
		const int n_prev_labels = m_pImpl->m_pSGPModel->m_label_count[ i_str ];

		for (int i = 0; i < m_pImpl->m_pSGPModel->m_n_kernels; i++) {

			const int n_sparse = m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ].m_n_clusters;

			if (i_str == 0)
				m_pImpl->m_pSGPModel->m_Kuf_kernels[ i ].Resize( n_sparse, m_pImpl->m_pSGPModel->m_n_labels );

			//TODO implement fast envs_struc?
			CPKLAMatrixD envs_struc_kernels =
				m_pImpl->m_pSGPModel->m_kernels[ i ]->envs_struc(
					m_pImpl->m_pSGPModel->m_sparse_descriptors[ i ],
					str->m_descriptors[ i ],
					m_pImpl->m_pSGPModel->m_kernels[ i ]->m_kernel_hyperparameters
				);

			m_pImpl->m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_energy, 0, 0, 0, n_prev_labels );
			m_pImpl->m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, n_stress, 0, 1 + n_atoms * 3, 0, n_prev_labels + n_energy + n_force );

			for (int ta = 0; ta < (int)atom_indices.size(); ta++)
				// if n_energy=0 we can not use n_energy but 1
				m_pImpl->m_pSGPModel->m_Kuf_kernels[ i ].AssignBlock( envs_struc_kernels, n_sparse, 3, 0, 1 + atom_indices[ ta ] * 3, 0, n_prev_labels + n_energy + ta * 3 );
		}
		//m_pSGPModel->stack_Kuf();
	}
	m_pImpl->m_pSGPModel->stack_Kuf();
	//m_IN.pkiprintf( "Kuu %d %d\n", m_pSGPModel->Kuu.GetRows(), m_pSGPModel->Kuu.GetCols() );
	//m_IN.pkiprintf( "Kuf %d %d\n", m_pSGPModel->Kuf.GetRows(), m_pSGPModel->Kuf.GetCols() );

	m_IN.pkiprintf( "\n" );
	m_IN.pkiprintf( "    The total number of restarted environments:\n" );

	for (int ikernel=0; ikernel < m_pImpl->m_pSGPModel->m_n_kernels; ikernel++) {
		std::vector<int> iaenvs_kernel;// = iaenvs[ikernel];

		GetNumEnvironmentsBySpecies( iaenvs_kernel, ikernel );
		m_IN.pkiprintf( "      Kernel %d:  ", ikernel );
		for (z2=0;z2<GetSystem()->m_iNSpecies;z2++) {
			if (z2 != 0)
				m_IN.pkiprintf ( " , " );
			m_IN.pkiprintf( "%s %4d", GetSystem()->m_saTypes[ z2 ].c_str(), iaenvs_kernel[ z2 ] );
		}
		m_IN.pkiprintf( "\n" );
	}

	m_IN.pkiprintf( "\n" );
	m_IN.pkiprintf( "    Execution time: %.3f seconds.\n\n", PKGetTime()-t1 );

	/*************************************************************************/

	m_IN.pkiprintf( "(c) Re-building model...\n" );

	t1 = PKGetTime();

	if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky();
	else if (m_iSolverMethod == XFLARE_SOLVER_QR)
		m_pImpl->m_pSGPModel->update_matrices_QR();
	else {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::ReadRestartFile(): Error: Unknown solver method %d.\n\n",
			m_iSolverMethod );
		PKABORT;
	}

	m_IN.pkiprintf( "    Execution time: %.3f seconds.\n\n", PKGetTime()-t1 );

	/*************************************************************************/

	m_IN.pkiprintf( "The total restart time: %.3f seconds.\n", PKGetTime()-t0 );

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<<<< Restart <<<<<<\n\n\n" );

	if (CUR_requested)
		m_bCUR = true;

	PK_TIMER_STOP_1( XFLARE_ML_ReadRestartFile );

	return PK_SUCCESS;
}




int CPKModel_XFlare::GetKernelCount() const {

	return (int)m_pImpl->m_oaKernels.size();
}




int CPKModel_XFlare::SetHyperparameters( const std::vector<double> & hyps ) {

	m_pImpl->m_pSGPModel->set_hyperparameters( hyps );

	if (m_iSolverMethod == XFLARE_SOLVER_CHOLESKY)
		m_pImpl->m_pSGPModel->update_matrices_Cholesky( true /* silent */ );
	else if (m_iSolverMethod == XFLARE_SOLVER_QR)
		m_pImpl->m_pSGPModel->update_matrices_QR( true /* silent */ );
	else {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::SetHyperparameters(): Error: Unknown solver method %d.\n\n",
			m_iSolverMethod );
		PKABORT;
	}

	return PK_SUCCESS;
}




int CPKModel_XFlare::Scan_Hyperparameters( CPKSnapshot_XFlare *snap ) {

	int z, z2;


	m_IN.pkiprintf( PK_COL_WHITE, "\n>>>>>> Hyperparameter Scan >>>>>>\n\n" );

	//m_pImpl->m_pSGPModel->m_fEnergyUnitFactor = 0.5 * m_fUnitFactor * 100.0; // Work with eV internally
	m_pImpl->m_pSGPModel->m_fEnergyUnitFactor = m_fUnitFactor * 100.0; // Work with eV internally

	m_IN.pkiprintf( "Current values:\n" );
	for (z=0;z<(int)m_pImpl->m_pSGPModel->m_hyperparameters.size();z++)
		m_IN.pkiprintf( "%3d:  %f\n", z+1, m_pImpl->m_pSGPModel->m_hyperparameters[ z ] );

	m_pImpl->m_pSGPModel->compute_likelihood_stable();

	m_IN.pkiprintf( "\nLog likelihood: %f\n", m_pImpl->m_pSGPModel->m_log_marginal_likelihood );

	m_pImpl->m_pSGPModel->compute_likelihood_gradient_stable( false );

	m_IN.pkiprintf( "Log likelihood: %f\n", m_pImpl->m_pSGPModel->m_log_marginal_likelihood );

	m_IN.pkiprintf( "\n" );

	m_IN.pkiprintf( "Gradient:\n" );
	for (z=0;z<(int)m_pImpl->m_pSGPModel->m_hyperparameters.size();z++)
		m_IN.pkiprintf( "%3d:  %f\n", z+1, m_pImpl->m_pSGPModel->m_likelihood_gradient( z ) );

	std::vector<double> local_hyps = m_pImpl->m_pSGPModel->m_hyperparameters;


	/*************************************************************/

	//local_hyps[ 0 ] = 2.7;
	//local_hyps[ 1 ] = 220.0;
	//local_hyps[ 2 ] = 0.17;

	m_IN.pkiprintf( "-------------------------------------------------------------------------\n" );

	const int steps = 50;
	const double fn_min = 0.1;
	const double fn_max = 10.0;
	double factor = pow( fn_max / fn_min, 1.0 / (steps-1) );
	double fn = fn_min;
	double mae = 0.0, rmse = 0.0, max = 0.0;

	m_pImpl->m_pSGPModel->precompute_KnK();

	for (z=0;z<steps;z++) {

		//local_hyps[ 2 ] = fn * m_fUnitFactor;
		//local_hyps[ 2 ] = fn;
		local_hyps[ 0 ] = fn;

		SetHyperparameters( local_hyps );

		//m_IN.pkiprintf( "\nNew values:\n" );
		//for (z=0;z<(int)m_pSGPModel->hyperparameters.size();z++)
		//	m_IN.pkiprintf( "%3d:  %f\n", z+1, m_pSGPModel->hyperparameters[ z ] );

		//m_IN.pkiprintf( "A\n" );

		if (snap != NULL) {

			m_pImpl->m_pSGPModel->predict_multiple( *(CXF_Structure*)snap->m_pStructure, true, false, false );

			snap->m_vaPredictedForces.resize( GetSystem()->GetAtomCount() );

			for (z2=0;z2<GetSystem()->GetAtomCount();z2++) {
				snap->m_vaPredictedForces[ z2 ][ 0 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+1 ) / m_fUnitFactor;
				snap->m_vaPredictedForces[ z2 ][ 1 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+2 ) / m_fUnitFactor;
				snap->m_vaPredictedForces[ z2 ][ 2 ] = ((CXF_Structure*)snap->m_pStructure)->m_mean_efs( z2*3+3 ) / m_fUnitFactor;
			}

			//m_IN.pkiprintf( "B\n" );

			snap->CalcForceDeviation( mae, rmse, max );
		}

		//m_IN.pkiprintf( "C\n" );

		//m_pSGPModel->compute_likelihood_stable();
		m_pImpl->m_pSGPModel->compute_likelihood_gradient_stable( true );

	/*	m_IN.pkiprintf( "\nLog likelihood: %f\n", m_pSGPModel->log_marginal_likelihood );

		m_IN.pkiprintf( "\n" );

		m_IN.pkiprintf( "Gradient:\n" );
		for (z=0;z<(int)m_pSGPModel->hyperparameters.size();z++)
			m_IN.pkiprintf( "%3d:  %f\n", z+1, m_pSGPModel->likelihood_gradient( z ) );*/

		m_IN.pkiprintf( "%10.6f  %20.6f  %20.6f", fn, m_pImpl->m_pSGPModel->m_log_marginal_likelihood,
			m_pImpl->m_pSGPModel->m_likelihood_gradient( 0 ) );

		if (snap != NULL)
			m_IN.pkiprintf( "  %9.3f  %9.3f  %9.3f", mae, rmse, max );

		m_IN.pkiprintf( "\n" );

		fn *= factor;
	}

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<<<< Hyperparameter Scan <<<<<<\n\n\n" );

	return PK_SUCCESS;
}





/**************************************************************************************
****                                        *******************************************
****    CPKSnapshot_XFlare implementation   *******************************************
****                                        *******************************************
**************************************************************************************/




int CPKSnapshot_XFlare::WritePDB_LocalUncertainty( const char *s ) const {

	// Based on the file format description found on
	// ftp://ftp.wwpdb.org/pub/pdb/doc/format_descriptions/Format_v33_A4.pdf

	int z;
	time_t now;
	struct tm *tm_now;
	const char *month;
	char elStr[5];
	FILE *f;


	//f = fopen( s, "a+b" );
	f = OpenFileWrite( s );

	if (f == NULL) {
		m_IN.pkiprintf_err( "\nCSnapshot::WritePDB(): Error: Could not open \"%s\" for writing.\n\n", s );
		return PK_ERR_ACCESS_DENIED;
	}

	now = time( NULL );
	tm_now = localtime( &now );

	switch(tm_now->tm_mon) {
		case  0: month = "JAN"; break;
		case  1: month = "FEB"; break;
		case  2: month = "MAR"; break;
		case  3: month = "APR"; break;
		case  4: month = "MAY"; break;
		case  5: month = "JUN"; break;
		case  6: month = "JUL"; break;
		case  7: month = "AUG"; break;
		case  8: month = "SEP"; break;
		case  9: month = "OCT"; break;
		case 10: month = "NOV"; break;
		case 11: month = "DEC"; break;
		default: month = "???";
	}

	fprintf(
		f,
		"HEADER    %-40s%02d-%3s-%02d   1ORC\n",
		"Prokyon ML Trajectory Frame",
		tm_now->tm_mday,
		month,
		(tm_now->tm_year+1900)%100
	);

	fprintf( f, "TITLE     (no comment)\n" );

	fprintf( f, "COMPND    UNNAMED\n" );

	fprintf( f, "AUTHOR    GENERATED BY Prokyon\n" );

	for (z=0;z<m_SYS.GetAtomCount();z++) {

		sprintf( elStr, "%2s", m_SYS.m_saLabels[z].c_str() );

		double tf;

		if (m_faLoc.size() != 0)
			tf = m_faLoc[z] * 50.0; // To fill the "%6.2f" format...
		else
			tf = 0;

		fprintf(
			f,
			"HETATM%5d %3s  LIG  %4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s  \n",
			z+1,
			m_SYS.m_saLabels[z].c_str(),
			1,
			m_vaPositions[z][0],
			m_vaPositions[z][1],
			m_vaPositions[z][2],
			0.0,
			tf,
			elStr
		);
	}

	fprintf( f, "END\n" );

	fclose( f );

	return PK_SUCCESS;
}




void CPKSnapshot_XFlare::FreeData() {

	if (m_pStructure != NULL) {
		delete (CXF_Structure*)m_pStructure;
		m_pStructure = NULL;
	}
}




int CPKSnapshot_XFlare::GetDescriptorCount( int kernel ) const {

	return ((CXF_Structure*)m_pStructure)->m_descriptors[ kernel ].m_n_descriptors;
}




#if 0


int CPKSnapshot_XFlare::ReadXYZ( FILE *f, bool force, bool restart ) {

	UNUSED( f ); UNUSED( force ); UNUSED( restart );

	PKABORT;

	PK_TIMER_START_1( XFLARE_ML_ReadXYZ );

/*	int ret;
	std::vector<CPKVector3> coord;
	std::vector<std::vector<double> > additional_columns;
	std::vector<std::string> labels;
	std::string comment;

	ret = m_IN.ReadXYZ( f, coord, &labels, &comment, &additional_columns );*/

	PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );

	return PK_SUCCESS;



/*	PK_TIMER_START_1( XFLARE_ML_ReadXYZ );

	char buf[1024], *p, *q;
	int n, z, z2, nc;
	bool needlabels;


	if (f == NULL) {
		m_IN.pkiprintf_err( "\nCSnapshot::ReadXYZ(): Error: File handle is NULL.\n\n" );
		PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
		return PK_ERR_FILE_NOT_FOUND;
	}

	fgets( buf, 1023, f );

	if (feof(f)) {
		PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
		return -1;
	}

	n = atoi( buf );

	fgets( buf, 1023, f );

	if (!force || restart)
		m_sComment = (const char*)buf;

	if (!restart && (m_SYS.GetAtomCount() == 0)) {
		m_SYS.m_iAtomCount = n;
		m_SYS.m_saLabels.resize( n );
		needlabels = true;
	} else {
		if (m_SYS.GetAtomCount() != n) {
			m_IN.pkiprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected atom count %d != %d.\n\n",
				n, m_SYS.GetAtomCount() );
			PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
			return -1;
		}
		needlabels = false;
	}

	m_vaPositions.resize( n );
	m_vaReferenceForces.resize( n );

	if (restart)
		m_iaEnvsAdded.resize( n );

	nc = 0;

	for (z=0;z<n;z++) {
		fgets( buf, 1023, f );
		if (feof( f )) {
			m_IN.pkiprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected end of file at coordinate line %d/%d.\n\n",
				z+1, n );
			PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
			return -1;
		}
		p = buf;
		for (z2=0;z2<8;z2++) {
			while ((*p == ' ') || (*p == '\t'))
				p++;
			q = p;
			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
				q++;
			if ((*q == 0) || (q == p)) {
				if (z != 0) {
					if (nc != z2) {
						m_IN.pkiprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected number of columns (%d != %d) in line %d.\n\n",
							z2, nc, z+1 );
						PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
						return -1;
					}
				} else {
					nc = z2;
					// A restart file has to carry the 8th column, which holds the m_iaEnvsAdded bitmask.
					if (restart) {
						if (nc != 8) {
							m_IN.pkiprintf_err( "\nCSnapshot::ReadXYZ(): Error: A restart file needs 8 columns, but %d were found.\n\n",
								nc );
							PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
							return -1;
						}
					} else if ((nc != 4) && (nc != 7)) {
						m_IN.pkiprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected number of columns %d.\n\n",
							nc );
						PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
						return -1;
					}
				}
				break;
			}
			*q = 0;
			switch(z2) {
				case 0:
					if (needlabels)
						m_SYS.m_saLabels[z] = (const char*)p;
					else if (strcmp( p, m_SYS.m_saLabels[z].c_str() ) != 0) {
						m_IN.pkiprintf_err( "\nCSnapshot::ReadXYZ(): Error: Unexpected label at position %d/%d: \"%s\" != \"%s\".\n\n",
							z+1, n, p, m_SYS.m_saLabels[z].c_str() );
						PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );
						return -1;
					}
					break;
				case 1:
					if (force)
						m_vaReferenceForces[z][0] = atof( p );
					else
						m_vaPositions[z][0] = atof( p );
					break;
				case 2:
					if (force)
						m_vaReferenceForces[z][1] = atof( p );
					else
						m_vaPositions[z][1] = atof( p );
					break;
				case 3:
					if (force)
						m_vaReferenceForces[z][2] = atof( p );
					else
						m_vaPositions[z][2] = atof( p );
					break;
				case 4:
					m_vaReferenceForces[z][0] = atof( p );
					break;
				case 5:
					m_vaReferenceForces[z][1] = atof( p );
					break;
				case 6:
					m_vaReferenceForces[z][2] = atof( p );
					break;
				case 7:
					if (restart)
						m_iaEnvsAdded[z] = atoi( p );
					break;
			}
			p = q+1;
		}
	}

	PK_TIMER_STOP_1( XFLARE_ML_ReadXYZ );

	return PK_SUCCESS;*/
}

#endif




#endif



