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


const char *GetRevisionInfo_pk_instance( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_instance() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_instance.h"

#include "pk_system.h"
#include "pk_model.h"
#include "pk_model_xflare.h"
#include "pk_timing.h"
#include "pk_memlog.h"
#include "pk_linalg.h"
#include "pk_misc.h"
#include "pk_database.h"





std::vector<CPKInstance*> gpk_oaPKInstances;

int gpk_iPKInitialized = 0; // 0 = no, 1 = early, 2 = initialized





#if defined(PK_USE_BLAS) && defined(PK_USE_BLAS_OPENBLAS)
	// Function signature
	extern "C" {
		int openblas_get_num_threads();
		void openblas_set_num_threads( int num_threads );
	}
#endif




int CPKInstance::InitializeInstance( bool first, const char *exename ) {

	if (m_sLogFileName.length() == 0)
		m_sLogFileName = GetOutputFileName( "prokyon.log" );

	m_fLogFile = OpenFileWrite( m_sLogFileName.c_str() );

	if (HostIsCP2k()) {

		// In CP2k, we should never print directly to the screen.
		// We use output line buffers instead.

		m_fStreamOut     = NULL;
		m_fStreamError   = NULL;
		m_fStreamWarning = NULL;
		m_bUseOutLineBuf = true;

	} else {

		m_fStreamOut     = stdout;
		m_fStreamError   = stderr;
		m_fStreamWarning = stderr;
		m_bUseOutLineBuf = false;
	}

	m_pFuncOut     = NULL;
	m_pFuncError   = NULL;
	m_pFuncWarning = NULL;

	m_bOutStreamIsTTY     = IsTTY( m_fStreamOut );
	m_bErrorStreamIsTTY   = IsTTY( m_fStreamError );
	m_bWarningStreamIsTTY = IsTTY( m_fStreamWarning );

	if (!m_bOutStreamIsTTY)
		m_bNoConsoleColor = true;

	if (!m_bErrorStreamIsTTY)
		m_bNoConsoleErrorColor = true;

	if (!m_bWarningStreamIsTTY)
		m_bNoConsoleWarningColor = true;


	pkiprintf( "\nWill write log file to \"%s\".\n", m_sLogFileName.c_str() );


	m_fStartTime = PKGetTime();

	#ifdef PK_TIMING_LEVEL
		m_Timer.Initialize();
		#ifdef PK_TIMING_SECOND_TIMER
			m_SecondTimer.Initialize( false );
		#endif
		PK_TIMER_START_1( ALL );
	#endif


	#ifdef PK_MEMLOG
		m_MemLog.Initialize();
	#endif



	if (first) {

		m_bGlobalLogInstance = true;

		if (exename != NULL) {

			strcpy( g_sExeName, exename );

			const char *p;

			if ((p = strrchr( g_sExeName, '/' )) != NULL)
				p++;
			else if ((p = strrchr( g_sExeName, '\\' )) != NULL)
				p++;
			else
				p = g_sExeName;

			strcpy( g_sExeNameShort, p );

			if (strlen( g_sExeNameShort ) > 4)
				if (strcmp_nocase( &g_sExeNameShort[ strlen( g_sExeNameShort )-4 ], ".exe" ) == 0)
					g_sExeNameShort[ strlen( g_sExeNameShort )-4 ] = 0;

		} else {

			g_sExeName[ 0 ] = 0;
			g_sExeNameShort[ 0 ] = 0;
		}

		// *Don't* install signal handlers when inside other software!
		if (m_iHostSoftware == PK_HOST_STANDALONE)
			PK_InstallSignalHandler();

		AddLibraryCredits();

		InitColor();


		// Set the global variables to those of the first instance
		g_fPKLog = m_fLogFile;

		g_fStreamOut     = m_fStreamOut;
		g_fStreamError   = m_fStreamError;
		g_fStreamWarning = m_fStreamWarning;

		g_bTTYOut     = m_bOutStreamIsTTY;
		g_bTTYError   = m_bErrorStreamIsTTY;
		g_bTTYWarning = m_bWarningStreamIsTTY;

		g_iPKPrintLevel = m_iPrintLevel;

		g_bNoConsoleColor     = m_bNoConsoleColor;
		g_bNoConsoleErrColor  = m_bNoConsoleErrorColor;
		g_bNoConsoleWarnColor = m_bNoConsoleWarningColor;

		g_bUseOutLineBuf = m_bUseOutLineBuf;

		if (m_bUseOutLineBuf) {
			g_pOutLineBuf_Info    = &m_oOutLineBuf_Info;
			g_pOutLineBuf_Warning = &m_oOutLineBuf_Warning;
			g_pOutLineBuf_Error   = &m_oOutLineBuf_Error;
		} else {
			g_pOutLineBuf_Info    = NULL;
			g_pOutLineBuf_Warning = NULL;
			g_pOutLineBuf_Error   = NULL;
		}


		WriteHeader( *this );


		// Test if NaNs are properly detected...
		double tf1 = log( atof( "-1.0" ) );
		if (CheckFinite( tf1 )) {
			pkiprintf_err( "\nError: isfinite( log( -1.0 ) ) == true.\n" );
			pkiprintf_err( "Please specify \"-fno-finite-math-only\" when compiling Prokyon.\n\n" );
			PKABORT;
		}
		double tf2 = 1.0 / atof( "0.0" );
		if (CheckFinite( tf2 )) {
			pkiprintf_err( "\nError: isfinite( 1.0 / 0.0 ) == true.\n" );
			pkiprintf_err( "Please specify \"-fno-finite-math-only\" when compiling Prokyon.\n\n" );
			PKABORT;
		}



		CheckSourceVersion();

		gpk_iPKInitialized = 2;
	}


	m_pDatabase = new CPKDatabase();

	if (m_sInputFileName.length() != 0) {

		if (!FileExists( m_sInputFileName.c_str() )) {
			pkiprintf_warn( "Warning: Input file \"%s\" does not exist.\n\n",
				m_sInputFileName.c_str() );
			goto _noinp;
		}

		pkiprintf( "  Reading input file \"%s\"...\n", m_sInputFileName.c_str() );

		if (!m_pDatabase->ReadFile( m_sInputFileName.c_str(), PK_DATABASE_SOURCE_INPUTFILE )) {
			pkiprintf_err( "Error: Could not read input file.\n\n" );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		pkiprintf( "  Success.\n\n" );

		m_pDatabase->PrintTree();
	}


_noinp:

	InitParallelization();

	if (m_iDoRestart < 0) { // If >= 0, it was already set from the host

		m_iDoRestart = 0;

		if (m_pDatabase->IsFileLoaded() && m_pDatabase->GetRootSection()->KeyExists( "restart" )) {

			bool b;

			if (!m_pDatabase->GetRootSection()->GetBoolean( b, "restart", "CPKInstance::InitializeInstance()" )) {
				pkiprintf_err( "\nCPKInstance::InitializeInstance(): Error: Could not get restart flag from input file.\n\n" );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			m_iDoRestart = b ? 1 : 0;
		}
	}

	if (m_iDoRestart != 0)
		pkiprintf( "  Will restart from \"%s\".\n\n", GetRestartFileName().c_str() );

	if (m_fMaxMemory < 0.0) { // If >= 0, it was already set from the host

		m_fMaxMemory = 0.0;

		if (m_pDatabase->IsFileLoaded() && m_pDatabase->GetRootSection()->KeyExists( "max_memory" )) {

			double tf;

			if (!m_pDatabase->GetRootSection()->GetReal( tf, "max_memory", "CPKInstance::InitializeInstance()" )) {
				pkiprintf_err( "\nCPKInstance::InitializeInstance(): Error: Could not get max_memory from input file.\n\n" );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			if (tf < 0.0) {
				pkiprintf_err( "\nCPKInstance::InitializeInstance(): Error: \"max_memory\" must not be negative, but %f GiB was given.\n\n", tf );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			m_fMaxMemory = tf;
		}
	}

	m_pSystem = new CPKSystem( *this );

	m_bInitialized = true;

	return PK_SUCCESS;
}




void CPKInstance::InitParallelization() {

	pkiprintf( "\n  -----------------------------------------------\n\n" );

	pkiprintf( PK_COL_WHITE, "  Parallelization:\n\n" );


	if (m_iMaxThreadCount < 1) { // If >= 1, it was already set from the host

		if (m_pDatabase->IsFileLoaded() && m_pDatabase->GetRootSection()->KeyExists( "max_threads" )) {

			int ti;

			if (!m_pDatabase->GetRootSection()->GetInteger( ti, "max_threads", "CPKInstance::InitParallelization()" )) {
				pkiprintf_err( "\nCPKInstance::InitParallelization(): Error: Could not get max thread count from input file.\n\n" );
				PKABORT;
			}

			if (ti < 1) {
				pkiprintf_err( "\nCPKInstance::InitParallelization(): Error: \"max_threads\" must be at least 1, but %d was given.\n\n", ti );
				PKABORT;
			}

			m_iMaxThreadCount = ti;

			#if !defined(PK_USE_OMP) || !defined(_OPENMP)
				pkiprintf_warn( "  Warning: Input file contains max thread count, but OpenMP is not active.\n\n" );
			#endif
		}
	}


	#ifdef PK_USE_OMP
		pkiprintf( PK_COL_WHITE, "  " );
		pkiprintf( "OpenMP is " );
		pkiprintf( PK_COL_GREEN, "enabled" );
		pkiprintf( " in the source code.   (\"#define PK_USE_OMP\")\n" );
	#else
		pkiprintf( PK_COL_WHITE, "  " );
		pkiprintf( "OpenMP is " );
		pkiprintf( PK_COL_RED, "disabled" );
		pkiprintf( " in the source code.  (\"#define PK_USE_OMP\")\n" );
	#endif

    #ifdef _OPENMP
		pkiprintf( PK_COL_WHITE, "  " );
		pkiprintf( "OpenMP is " );
		pkiprintf( PK_COL_GREEN, "enabled" );
		pkiprintf( " in the compiler.      (\"-fopenmp\")\n" );
	#else
		pkiprintf( PK_COL_WHITE, "  " );
		pkiprintf( "OpenMP is " );
		pkiprintf( PK_COL_RED, "disabled" );
		pkiprintf( " in the compiler.     (\"-fopenmp\")\n" );
	#endif

	pkiprintf( "\n" );

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		pkiprintf( PK_COL_WHITE, "  --> " );
		pkiprintf( PK_COL_GREEN, "Will use OpenMP parallelization.\n\n" );
		pkiprintf( "  Original host values:\n" );
		pkiprintf( "    Hardware threads avail.: %4d\n", omp_get_num_procs() );
		pkiprintf( "    Host/Global max threads: %4d\n", omp_get_max_threads() );
		pkiprintf( "    Eigen max threads:       %4d\n", m_LA.GetMaxThreads() );
		#if defined(PK_USE_BLAS) && defined(PK_USE_BLAS_OPENBLAS)
			pkiprintf( "    OpenBLAS max threads:    %4d\n", openblas_get_num_threads() );
		#endif
		if (m_iMaxThreadCount < 1) {
			m_iMaxThreadCount = omp_get_max_threads();
			pkiprintf( "  Prokyon max_threads unspecified, will use the above values.\n" );
		} else if (m_iMaxThreadCount == omp_get_max_threads()) {
			pkiprintf( "  Prokyon max_threads:       %4d", m_iMaxThreadCount );
			pkiprintf( PK_COL_GREEN, " --> matches" );
			pkiprintf( "\n" );
			pkiprintf( "  Will use the above values.\n" );
		} else {
			pkiprintf( "  Prokyon max_threads:       %4d", m_iMaxThreadCount );
			pkiprintf( PK_COL_RED, " --> overriding host value" );
			pkiprintf( "\n" );
			#if defined(PK_USE_BLAS) && defined(PK_USE_BLAS_OPENBLAS)
				openblas_set_num_threads( m_iMaxThreadCount );
			#endif
			omp_set_num_threads( m_iMaxThreadCount );
			pkiprintf( "  New values:\n" );
			pkiprintf( "    Host/Global max threads: %4d\n", omp_get_max_threads() );
			pkiprintf( "    Eigen max threads:       %4d\n", m_LA.GetMaxThreads() );
			#if defined(PK_USE_BLAS) && defined(PK_USE_BLAS_OPENBLAS)
				pkiprintf( "    OpenBLAS max threads:    %4d\n", openblas_get_num_threads() );
				if (openblas_get_num_threads() < m_iMaxThreadCount)
					pkiprintf_warn( "  Warning: OpenBLAS capped the thread count at a lower number than specified.\n" );
			#endif
		}
	#else
		pkiprintf( PK_COL_WHITE, "  --> " );
		pkiprintf( PK_COL_RED, "Will not use OpenMP (serial run).\n" );
	#endif

	pkiprintf( "\n  -----------------------------------------------\n\n" );
}




void CPKInstance::DestroyInstance() {

	// Started in InitializeInstance()
	#ifdef PK_TIMING_LEVEL
		PK_TIMER_STOP_1( ALL );
		m_Timer.Report();
		#ifdef PK_TIMING_SECOND_TIMER
			pkiprintf( PK_COL_WHITE, "\n\n### Report from Second Timer ###\n" );
			m_SecondTimer.Report();
		#endif
	#endif

	if (m_pModel != NULL) {
		m_pModel->ReleaseModel();
		delete m_pModel;
		m_pModel = NULL;
	}

	// On release, the model hands the current snapshot back to the instance
	if (m_pCurrentSnapshot != NULL) {
		if (!m_pCurrentSnapshot->m_bSnapshotKeptForTraining)
			delete m_pCurrentSnapshot;
		m_pCurrentSnapshot = NULL;
	}

	if (m_pSystem != NULL) {
		delete m_pSystem;
		m_pSystem = NULL;
	}

	if (m_pDatabase != NULL) {
		delete m_pDatabase;
		m_pDatabase = NULL;
	}


	pkiprintf( "\nProkyon was running for %.3f seconds.\n\n", PKGetTime() - m_fStartTime );

	pkiprintf( "\n---------------------------------------------------------------------------------\n\n" );


	/*** Below this line, the log file is already closed --> no log file output anymore ***/

	if (m_bGlobalLogInstance) {

		if (m_fLogFile != NULL) {
			fclose( m_fLogFile );
			m_fLogFile = NULL;
		}

		g_fStreamOut = stdout;
		g_fStreamError = stderr;
		g_fStreamWarning = stderr;
		g_pFuncOut = NULL;
		g_pFuncError = NULL;
		g_pFuncWarning = NULL;
		g_fPKLog = NULL;

		g_bUseOutLineBuf = false;
		g_pOutLineBuf_Info = NULL;
		g_pOutLineBuf_Warning = NULL;
		g_pOutLineBuf_Error = NULL;

		// Added by the first instance in InitializeInstance()
		ClearLibraryCredits();
	}

	m_bInitialized = false;
}




int CPKInstance::SetHostSoftware( int id ) {

	if (m_bInitialized) {
		pkiprintf_err( "\nCPKInstance::SetHostSoftware(): Error: Needs to be called before instance is initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_iHostSoftware != PK_HOST_UNKNOWN) {
		pkiprintf_err( "\nCPKInstance::SetHostSoftware(): Error: Host software was already set before.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_iHostSoftware = id;

	if (m_iHostSoftware == PK_HOST_STANDALONE) {

		//...

	} else if (m_iHostSoftware == PK_HOST_CP2K) {

		//...

	} else {

		pkiprintf_err( "\nCPKInstance::SetHostSoftware(): Error: Unknown host ID %d.\n\n", id );
		return PK_ERR_INVALID_PARAMETER;
	}

	return PK_SUCCESS;
}




int CPKInstance::SetMaxThreadCount( int nthreads ) {

	if (m_bInitialized) {
		pkiprintf_err( "\nCPKInstance::SetMaxThreadCount(): Error: Needs to be called before instance is initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_iMaxThreadCount = nthreads;

	#if !defined(PK_USE_OMP) || !defined(_OPENMP)

		pkiprintf_warn( "\nCPKInstance::SetMaxThreadCount(): Warning: Trying to set max thread count, but OpenMP is not active.\n\n" );

	#endif

	return PK_SUCCESS;
}




void CPKInstance::HostToProkyon() {

	if (m_bInsideProkyon) {
		pkiprintf_err( "\nCPKInstance::HostToProkyon(): Error: Already inside Prokyon.\n\n" );
		PKABORT;
	}

	#if defined(PK_USE_OMP) && defined(_OPENMP)

		// The "max_threads" vs "num_threads" is not an oversight.
		// According to the documentation, it shall work as written here...
		// Saved even if m_iMaxThreadCount is still 0
		m_iHostMaxThreadCount = omp_get_max_threads();

		#if defined(PK_USE_BLAS) && defined(PK_USE_BLAS_OPENBLAS)
			m_iHostOpenBLASThreadCount = openblas_get_num_threads();
		#endif

		if (m_iMaxThreadCount > 0) {
			#if defined(PK_USE_BLAS) && defined(PK_USE_BLAS_OPENBLAS)
				openblas_set_num_threads( m_iMaxThreadCount );
			#endif
			omp_set_num_threads( m_iMaxThreadCount );
		}

	#endif

	m_bInsideProkyon = true;
}




void CPKInstance::ProkyonToHost() {

	if (!m_bInsideProkyon) {
		pkiprintf_err( "\nCPKInstance::ProkyonToHost(): Error: Was not inside Prokyon.\n\n" );
		PKABORT;
	}

	#if defined(PK_USE_OMP) && defined(_OPENMP)

		if (m_iHostMaxThreadCount > 0) {
			#if defined(PK_USE_BLAS) && defined(PK_USE_BLAS_OPENBLAS)
				openblas_set_num_threads( m_iHostOpenBLASThreadCount );
			#endif
			omp_set_num_threads( m_iHostMaxThreadCount );
		}

	#endif

	m_bInsideProkyon = false;
}




int CPKInstance::SelectModel( const char *s ) {

	int ret;
	bool section_passed = false;

	if (m_pSystem == NULL) {
		pkiprintf_err( "\nCPKInstance::SelectModel(): Error: Instance is not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pModel != NULL) {
		pkiprintf_err( "\nCPKInstance::SelectModel(): Error: A model was already selected before.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (strcmp_nocase( s, "xFlare" ) == 0) {

		m_pModel = new CPKModel_XFlare( *this, *m_pSystem );

	} else {

		pkiprintf_err( "\nCPKInstance::SelectModel(): Error: Model \"%s\" not known.\n\n", s );
		return PK_ERR_INVALID_PARAMETER;
	}


	// Pass corresponding input file section to model

	if (m_pDatabase->IsFileLoaded()) {

		int ti = m_pDatabase->GetRootSection()->GetSubsectionCountByName( s );

		if (ti > 1) {
			pkiprintf_err( "\nCPKInstance::SelectModel(): Error: The input file contains more than one \"%s\" section.\n\n",
				s );
			return PK_ERR_INVALID_PARAMETER;
		}

		if (ti == 1) {

			ret = m_pModel->SetModelInputSection( m_pDatabase->GetRootSection()->GetNextSubsectionByName( s ) );

			if (ret != PK_SUCCESS) {
				pkiprintf_err( "\nCPKInstance::SelectModel(): Error: The model failed to parse the \"%s\" section.\n\n",
					s );
				return ret;
			}

			pkiprintf( "\nPassed input file section \"%s\" to model.\n\n", s );

			section_passed = true;

		} else {

			pkiprintf_warn( "\nWarning: Input file loaded, but section \"%s\" was not present.\n\n", s );
		}

	} else {

		pkiprintf( "\nNo input file was loaded.\n\n" );
	}


	// Without an input file section, the model gets an empty one for its defaults and the host parameters

	if (!section_passed) {

		if (m_pDatabase->GetRootSection() == NULL)
			m_pDatabase->CreateRootSection( PK_DATABASE_SOURCE_DEFAULT );

		ret = m_pModel->SetModelInputSection( m_pDatabase->GetRootSection()->CreateSubsection( s, PK_DATABASE_SOURCE_DEFAULT ) );

		if (ret != PK_SUCCESS) {
			pkiprintf_err( "\nCPKInstance::SelectModel(): Error: The model failed to accept an empty \"%s\" section.\n\n",
				s );
			return ret;
		}
	}


	return PK_SUCCESS;
}




CPKDatabaseSection* CPKInstance::DBRoot() {

	return m_pDatabase->GetRootSection();
}




int CPKInstance::SetPredictEnergy( bool b ) {

	int ret;

	if (m_pSystem == NULL) {
		pkiprintf_err( "\nCPKInstance::SetPredictEnergy(): Error: Instance is not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pModel == NULL) {
		pkiprintf_err( "\nCPKInstance::SetPredictEnergy(): Error: No model was selected yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (Model()->m_bModelInitialized) {
		pkiprintf_err( "\nCPKInstance::SetPredictEnergy(): Error: Model was already initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((ret = Model()->SetPredictEnergy( b )) != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::SetPredictEnergy(): Error: Could not set energy prediction in model (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




int CPKInstance::SetPredictStressTensor( bool b ) {

	int ret;

	if (m_pSystem == NULL) {
		pkiprintf_err( "\nCPKInstance::SetPredictStressTensor(): Error: Instance is not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pModel == NULL) {
		pkiprintf_err( "\nCPKInstance::SetPredictStressTensor(): Error: No model was selected yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (Model()->m_bModelInitialized) {
		pkiprintf_err( "\nCPKInstance::SetPredictStressTensor(): Error: Model was already initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	// The stress divides by the cell volume
	if (b && ((m_pSystem->m_iPeriodic[ 0 ] == 0) || (m_pSystem->m_iPeriodic[ 1 ] == 0) || (m_pSystem->m_iPeriodic[ 2 ] == 0))) {
		pkiprintf_err( "\nCPKInstance::SetPredictStressTensor(): Error: Stress needs a system that is periodic in all three directions (set the periodicity first).\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((ret = Model()->SetPredictStressTensor( b )) != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::SetPredictStressTensor(): Error: Could not set stress tensor prediction in model (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




int CPKInstance::SetEnergyOffset( double e0 ) {

	int ret;

	if (m_pSystem == NULL) {
		pkiprintf_err( "\nCPKInstance::SetEnergyOffset(): Error: Instance is not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pModel == NULL) {
		pkiprintf_err( "\nCPKInstance::SetEnergyOffset(): Error: No model was selected yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pModel->m_bModelInitialized) {
		pkiprintf_err( "\nCPKInstance::SetEnergyOffset(): Error: Model was already initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((ret = m_pModel->SetEnergyOffset( e0 )) != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::SetEnergyOffset(): Error: Could not set energy offset in model (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




bool CPKInstance::IsEnergyOffsetSet() {

	if (m_pSystem == NULL) {
		pkiprintf_err( "\nCPKInstance::IsEnergyOffsetSet(): Error: Instance is not yet initialized.\n\n" );
		PKABORT;
	}

	if (m_pModel == NULL) {
		pkiprintf_err( "\nCPKInstance::IsEnergyOffsetSet(): Error: No model was selected yet.\n\n" );
		PKABORT;
	}

	if (m_pModel->m_bModelInitialized) {
		pkiprintf_err( "\nCPKInstance::IsEnergyOffsetSet(): Error: Model was already initialized.\n\n" );
		PKABORT;
	}

	return m_pModel->IsEnergyOffsetSet();
}




int CPKInstance::SetPeriodicity( bool px, bool py, bool pz ) {

	if (m_pSystem->m_bPeriodicitySet) {
		pkiprintf_err( "\nCPKInstance::SetPeriodicity(): Error: System periodicity was already set.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((px != py) || (py != pz)) {
		pkiprintf_err( "\nCPKInstance::SetPeriodicity(): Error: The system is only periodic in some directions (X %d, Y %d, Z %d). Only systems periodic in all three directions or in none are supported.\n\n",
			px ? 1 : 0, py ? 1 : 0, pz ? 1 : 0 );
		return PK_ERR_NOT_SUPPORTED;
	}

	m_pSystem->SetPeriodicity( px, py, pz );

	m_pSystem->m_bPeriodicitySet = true;

	return PK_SUCCESS;
}




int CPKInstance::NextSnapshot() {

	if (m_pModel == NULL) {
		pkiprintf_err( "\nCPKInstance::NextSnapshot(): Error: No model was selected yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	PK_TIMER_START_1( IN_NextSnapshot );

	m_pModel->FinishSnapshot();

	// Snapshots not kept for training are freed here
	if ((m_pCurrentSnapshot != NULL) && !m_pCurrentSnapshot->m_bSnapshotKeptForTraining)
		delete m_pCurrentSnapshot;

	m_pCurrentSnapshot = m_pModel->CreateSnapshot();

	m_pCurrentSnapshot->m_iID = m_iSnapshotCounter;

	m_iSnapshotCounter++;

	m_pPreviewSnapshot = NULL;
	m_pModel->m_pPreviewSnapshot = NULL;

	PK_TIMER_STOP_1( IN_NextSnapshot );

	return PK_SUCCESS;
}




int CPKInstance::PreviewSnapshot() {

	if (m_pModel == NULL) {
		pkiprintf_err( "\nCPKInstance::PreviewSnapshot(): Error: No model was selected yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	PK_TIMER_START_1( IN_NextSnapshot );

	m_pModel->FinishSnapshot();

	// Snapshots not kept for training are freed here
	if ((m_pCurrentSnapshot != NULL) && !m_pCurrentSnapshot->m_bSnapshotKeptForTraining)
		delete m_pCurrentSnapshot;

	m_pCurrentSnapshot = m_pModel->CreateSnapshot();

	m_pCurrentSnapshot->m_iID = -1;

	m_pPreviewSnapshot = m_pCurrentSnapshot;
	m_pModel->m_pPreviewSnapshot = m_pPreviewSnapshot;

	// Note: It will be deallocated when NextSnapshot() is called first.

	PK_TIMER_STOP_1( IN_NextSnapshot );

	return PK_SUCCESS;
}




int CPKInstance::SetCellVectors( const CPKVector3 & va, const CPKVector3 & vb, const CPKVector3 & vc ) {

	int ret;

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::SetCellVectors(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_pSystem->IsPeriodic()) {

		// A host may also send a cell for non-periodic systems
		if (m_pSystem->m_bPeriodicitySet)
			return PK_SUCCESS;

		pkiprintf_err( "\nCPKInstance::SetCellVectors(): Error: The periodicity was not set, call prokyon_set_periodicity() first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot->m_bCellSet) {
		pkiprintf_err( "\nCPKInstance::SetCellVectors(): Error: Cell vector already set for this snapshot.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((ret = m_pCurrentSnapshot->SetCellVectors( va, vb, vc )) != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::SetCellVectors(): Error: Could not set the cell vectors (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	m_pCurrentSnapshot->m_bCellSet = true;

	return PK_SUCCESS;
}




int CPKInstance::SetCellOrtho( double x, double y, double z ) {

	int ret;

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::SetCellOrtho(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_pSystem->IsPeriodic()) {

		// As in SetCellVectors()
		if (m_pSystem->m_bPeriodicitySet)
			return PK_SUCCESS;

		pkiprintf_err( "\nCPKInstance::SetCellOrtho(): Error: The periodicity was not set, call prokyon_set_periodicity() first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot->m_bCellSet) {
		pkiprintf_err( "\nCPKInstance::SetCellOrtho(): Error: Cell vector already set for this snapshot.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	ret = m_pCurrentSnapshot->SetCellVectors(
		CPKVector3( x, 0, 0 ),
		CPKVector3( 0, y, 0 ),
		CPKVector3( 0, 0, z )
	);

	if (ret != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::SetCellOrtho(): Error: Could not set the cell vectors (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	m_pCurrentSnapshot->m_bCellSet = true;

	return PK_SUCCESS;
}




int CPKInstance::SetPositions( const std::vector<CPKVector3> & pos ) {

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::SetPositions(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot->m_bPositionsSet) {
		pkiprintf_err( "\nCPKInstance::SetPositions(): Error: Positions already set for this snapshot.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((int)pos.size() != m_pSystem->GetAtomCount()) {
		pkiprintf_err( "\nCPKInstance::SetPositions(): Error: Vector dimension mismatch: %d != %d.\n\n",
			(int)pos.size(), m_pSystem->GetAtomCount() );
		return PK_ERR_INVALID_PARAMETER;
	}

	m_pCurrentSnapshot->m_vaPositions.resize( m_pSystem->GetAtomCount() );

	for (int z=0;z<m_pSystem->GetAtomCount();z++)
		m_pCurrentSnapshot->m_vaPositions[ z ] = pos[ z ];

	m_pCurrentSnapshot->m_bPositionsSet = true;

	return PK_SUCCESS;
}




int CPKInstance::SetFrozenAtoms( const std::vector<int> & idx_frozen ) {

	int ret;

	if (m_pSystem == NULL) {
		pkiprintf_err( "\nCPKInstance::SetFrozenAtoms(): Error: m_pSystem == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((m_pModel != NULL) && m_pModel->m_bModelInitialized) {
		pkiprintf_err( "\nCPKInstance::SetFrozenAtoms(): Error: Model was already initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	ret = m_pSystem->SetFrozenAtomList( idx_frozen );

	if (ret != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::SetFrozenAtoms(): Error: Could not set frozen atom list (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




int CPKInstance::SetIsolatedAtomEnergies( const std::vector<double> & ener ) {

	int ret;

	if (m_pSystem == NULL) {
		pkiprintf_err( "\nCPKInstance::SetIsolatedAtomEnergies(): Error: m_pSystem == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((m_pModel != NULL) && m_pModel->m_bModelInitialized) {
		pkiprintf_err( "\nCPKInstance::SetIsolatedAtomEnergies(): Error: Model was already initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	ret = m_pSystem->SetIsolatedAtomEnergies( ener );

	if (ret != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::SetIsolatedAtomEnergies(): Error: Could not set isolated-atom energies (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		return ret;
	}

	return PK_SUCCESS;
}




int CPKInstance::SetHostStepNumber( int nstep ) {

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::SetHostStepNumber(): Error: m_pCurrentSnapshot == NULL.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot->m_bSnapshotLoaded) {
		pkiprintf_err( "\nCPKInstance::SetHostStepNumber(): Error: Snapshot has already been loaded.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pCurrentSnapshot->m_iHostStepNumber = nstep;

	return PK_SUCCESS;
}




int CPKInstance::SetReferenceForces( const std::vector<CPKVector3> & frc ) {

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::SetReferenceForces(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot->m_bRefForcesSet) {
		pkiprintf_err( "\nCPKInstance::SetReferenceForces(): Error: Reference forces already set for this snapshot.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if ((int)frc.size() != m_pSystem->GetAtomCount()) {
		pkiprintf_err( "\nCPKInstance::SetReferenceForces(): Error: Vector dimension mismatch: %d != %d.\n\n",
			(int)frc.size(), m_pSystem->GetAtomCount() );
		return PK_ERR_INVALID_PARAMETER;
	}


	// Check for large forces

	if (!ArrayCheckFinite( frc )) {
		pkiprintf_err( "\nCPKInstance::SetReferenceForces(): Error: Some reference forces are non-numeric.\n\n" );
		return PK_ERR_INVALID_PARAMETER;
	}

	const double tfpos = ArrayAbsMax( frc );

	if (m_bRefFrcLimited && (tfpos > PK_WARN_LARGEFRC)) {
		pkiprintf_warn( "\nCPKInstance::SetReferenceForces(): Warning: Some reference force components are very large (%E).\n\n",
			tfpos );
		m_bRefFrcLimited = false; // Show this warning only once
	}


	m_pCurrentSnapshot->m_vaReferenceForces.resize( frc.size() );

	for (int z=0;z<m_pSystem->GetAtomCount();z++)
		m_pCurrentSnapshot->m_vaReferenceForces[ z ] = frc[ z ];

	m_pCurrentSnapshot->m_bRefForcesSet = true;

	return PK_SUCCESS;
}




int CPKInstance::SetReferenceStressTensor( const CPKMatrix3 & stress ) {

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::SetReferenceStressTensor(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot->m_bRefStressTensorSet) {
		pkiprintf_err( "\nCPKInstance::SetReferenceStressTensor(): Error: Reference stress tensor already set for this snapshot.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	for (int z=0;z<9;z++) {
		if (!CheckFinite( stress[ z ] )) {
			pkiprintf_err( "\nCPKInstance::SetReferenceStressTensor(): Error: Some reference stress tensor components are non-numeric.\n\n" );
			return PK_ERR_INVALID_PARAMETER;
		}
	}

	m_pCurrentSnapshot->m_mReferenceStressTensor = stress;

	m_pCurrentSnapshot->m_bRefStressTensorSet = true;

	return PK_SUCCESS;
}




int CPKInstance::SetReferenceEnergy( double e ) {

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::SetReferenceEnergy(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot->m_bRefEnergySet) {
		pkiprintf_err( "\nCPKInstance::SetReferenceEnergy(): Error: Reference energy already set for this snapshot.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	m_pCurrentSnapshot->m_fReferenceEnergy = e;

	m_pCurrentSnapshot->m_bRefEnergySet = true;

	return PK_SUCCESS;
}




int CPKInstance::ReceiveCanPredict( int & i ) {

	if (m_pModel == NULL) {
		m_IN.pkiprintf_err( "\nCPKInstance::ReceiveCanPredict(): Error: No model was selected.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_pModel->m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKInstance::ReceiveCanPredict(): Error: The model was not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot == NULL) {
		m_IN.pkiprintf_err( "\nCPKInstance::ReceiveCanPredict(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	PK_TIMER_START_1( IN_ReceiveCanPredict );

	if (!m_pCurrentSnapshot->m_bSnapshotLoaded) {
		pkiprintf_err( "\nCPKInstance::ReceiveCanPredict(): Error: No snapshot is loaded.\n\n" );
		PK_TIMER_STOP_1( IN_ReceiveCanPredict );
		return PK_ERR_INVALID_CALL;
	}

	int ret = m_pModel->ReceiveCanPredict( i );

	if (ret != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::ReceiveCanPredict(): Error: Could not query prediction confidence (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( IN_ReceiveCanPredict );
		return ret;
	}

	PK_TIMER_STOP_1( IN_ReceiveCanPredict );

	return PK_SUCCESS;
}




int CPKInstance::Predict() {

	if (m_pModel == NULL) {
		m_IN.pkiprintf_err( "\nCPKInstance::Predict(): Error: No model was selected.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_pModel->m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKInstance::Predict(): Error: The model was not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot == NULL) {
		m_IN.pkiprintf_err( "\nCPKInstance::Predict(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	PK_TIMER_START_1( IN_Predict );

	if (!m_pCurrentSnapshot->m_bSnapshotLoaded) {
		pkiprintf_err( "\nCPKInstance::Predict(): Error: No snapshot is loaded.\n\n" );
		PK_TIMER_STOP_1( IN_Predict );
		return PK_ERR_INVALID_CALL;
	}

	//if (m_pCurrentSnapshot->m_bSnapshotPredicted)
	//	return PK_SUCCESS;

	int ret = m_pModel->Predict();

	if (ret != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::Predict(): Error: Could not perform prediction (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( IN_Predict );
		return ret;
	}

	PK_TIMER_STOP_1( IN_Predict );

	return PK_SUCCESS;
}




int CPKInstance::LoadSnapshot() {

	if (m_pModel == NULL) {
		m_IN.pkiprintf_err( "\nCPKInstance::LoadSnapshot(): Error: No model was selected.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_pModel->m_bModelInitialized) {
		m_IN.pkiprintf_err( "\nCPKInstance::LoadSnapshot(): Error: The model was not yet initialized.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot == NULL) {
		m_IN.pkiprintf_err( "\nCPKInstance::LoadSnapshot(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	PK_TIMER_START_1( IN_LoadSnapshot );

	if (!m_pCurrentSnapshot->m_bPositionsSet) {
		pkiprintf_err( "\nCPKInstance::LoadSnapshot(): Error: Positions have not been set yet.\n\n" );
		PK_TIMER_STOP_1( IN_LoadSnapshot );
		return PK_ERR_INVALID_CALL;
	}

	if (((m_pSystem->m_iPeriodic[ 0 ] != 0) || (m_pSystem->m_iPeriodic[ 1 ] != 0) || (m_pSystem->m_iPeriodic[ 2 ] != 0))
		&& !m_pCurrentSnapshot->m_bCellSet) {
		pkiprintf_err( "\nCPKInstance::LoadSnapshot(): Error: Cell vector needs to be set for periodic systems.\n\n" );
		PK_TIMER_STOP_1( IN_LoadSnapshot );
		return PK_ERR_INVALID_CALL;
	}

	if (m_pCurrentSnapshot->m_bSnapshotLoaded) {
		pkiprintf_err( "\nCPKInstance::LoadSnapshot(): Error: The current snapshot has already been loaded.\n\n" );
		PK_TIMER_STOP_1( IN_LoadSnapshot );
		return PK_ERR_INVALID_CALL;
	}


	// Check for large position coordinates

	if (!ArrayCheckFinite( m_pCurrentSnapshot->m_vaPositions )) {
		pkiprintf_err( "\nCPKInstance::LoadSnapshot(): Error: Some atom positions are non-numeric.\n\n" );
		PK_TIMER_STOP_1( IN_LoadSnapshot );
		return PK_ERR_INVALID_CALL;
	}

	const double tfpos = ArrayAbsMax( m_pCurrentSnapshot->m_vaPositions );

	if (m_bPosLimited && (tfpos > PK_WARN_LARGEPOS)) {
		pkiprintf_warn( "\nCPKInstance::LoadSnapshot(): Warning: Some atom position components are very large (%E).\n\n",
			tfpos );
		m_bPosLimited = false; // Show this warning only once
	}


	// Check for overlapping atoms

	double closest_dist = -1.0;
	int idx1, idx2;

	if ((m_pSystem->m_iPeriodic[ 0 ] != 0) || (m_pSystem->m_iPeriodic[ 1 ] != 0) || (m_pSystem->m_iPeriodic[ 2 ] != 0)) {

		closest_dist = CPKClosestPairSolver_Periodic::findClosestPair(
				m_pCurrentSnapshot->m_vaPositions,
				m_pCurrentSnapshot->m_mCell,
				&idx1,
				&idx2
			);

	} else {

		closest_dist = CPKClosestPairSolver_Nonperiodic::findClosestPair(
				m_pCurrentSnapshot->m_vaPositions,
				&idx1,
				&idx2
			);
	}

	// The solvers return -1 for fewer than two atoms
	if ((closest_dist >= 0.0) && (closest_dist < PK_WARN_SMALLDIST)) {
		pkiprintf_warn( "\nCPKInstance::LoadSnapshot(): Warning: Some atoms are very close to each other.\n" );
		pkiprintf_warn(   "                             Closest pair distance: %.5f Angstrom (Atoms %d <--> %d).\n\n",
			closest_dist, idx1+1, idx2+1 );
	}


	int ret = m_pModel->LoadSnapshot( m_pCurrentSnapshot );

	if (ret != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::LoadSnapshot(): Error: Could not load snapshot (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( IN_LoadSnapshot );
		return ret;
	}

	m_pCurrentSnapshot->m_bSnapshotLoaded = true;

	PK_TIMER_STOP_1( IN_LoadSnapshot );

	return PK_SUCCESS;
}




int CPKInstance::TrainOnSnapshot() {

	// A snapshot comes from the model, so a snapshot also means a model
	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::TrainOnSnapshot(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	PK_TIMER_START_1( IN_TrainOnSnapshot );

	if (!m_pCurrentSnapshot->m_bSnapshotLoaded) {
		pkiprintf_err( "\nCPKInstance::TrainOnSnapshot(): Error: No snapshot is loaded.\n\n" );
		PK_TIMER_STOP_1( IN_TrainOnSnapshot );
		return PK_ERR_INVALID_CALL;
	}

	int ret = m_pModel->TrainOnSnapshot();

	if (ret != PK_SUCCESS) {
		pkiprintf_err( "\nCPKInstance::TrainOnSnapshot(): Error: Could not train on snapshot (%s).\n\n",
			PK_GetErrorIDString( ret ) );
		PK_TIMER_STOP_1( IN_TrainOnSnapshot );
		return ret;
	}

	PK_TIMER_STOP_1( IN_TrainOnSnapshot );

	return PK_SUCCESS;
}




int CPKInstance::ReceivePredictedForces( std::vector<CPKVector3> & va ) {

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedForces(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_pCurrentSnapshot->m_bSnapshotPredicted) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedForces(): Error: Need to perform prediction first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	va.resize( m_pCurrentSnapshot->m_vaPredictedForces.size() );

	for (int z=0;z<(int)m_pCurrentSnapshot->m_vaPredictedForces.size();z++)
		va[ z ] = m_pCurrentSnapshot->m_vaPredictedForces[ z ];


	// Check for large forces

	if (!ArrayCheckFinite( va )) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedForces(): Error: Some predicted forces are non-numeric.\n\n" );
		return PK_ERR_INTERNAL;
	}

	const double tfpos = ArrayAbsMax( va );

	if (m_bPredFrcLimited && (tfpos > PK_WARN_LARGEFRC)) {
		pkiprintf_warn( "\nCPKInstance::ReceivePredictedForces(): Warning: Some predicted force components are very large (%E).\n\n",
			tfpos );
		m_bPredFrcLimited = false; // Show this warning only once
	}


	return PK_SUCCESS;
}




int CPKInstance::ReceivePredictedStressTensor( CPKMatrix3 & stress ) {

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedStressTensor(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_pCurrentSnapshot->m_bSnapshotPredicted) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedStressTensor(): Error: Need to perform prediction first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!Model()->m_bPredictStress) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedStressTensor(): Error: Stress prediction is turned off in the model.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	// Without stress labels only forces and energies constrain the predicted stress, which at fixed volume is unreliable
	if (m_bPredStressLimited) {
		int n_stress_labels;
		if ((Model()->QueryModelStatus_Int( "Stress_Label_Count", 0, n_stress_labels ) == PK_SUCCESS) && (n_stress_labels == 0)) {
			pkiprintf_warn( "\nCPKInstance::ReceivePredictedStressTensor(): Warning: The model has no stress labels yet, the predicted stress is not trained.\n\n" );
			m_bPredStressLimited = false; // Show this warning only once
		}
	}

	stress = m_pCurrentSnapshot->m_mPredictedStressTensor;

	return PK_SUCCESS;
}




int CPKInstance::ReceivePredictedEnergy( double & f ) {

	if (m_pCurrentSnapshot == NULL) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedEnergy(): Error: No snapshot was started yet.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!m_pCurrentSnapshot->m_bSnapshotPredicted) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedEnergy(): Error: Need to perform prediction first.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	if (!Model()->m_bPredictEnergy) {
		pkiprintf_err( "\nCPKInstance::ReceivePredictedEnergy(): Error: Energy prediction is turned off in the model.\n\n" );
		return PK_ERR_INVALID_CALL;
	}

	f = m_pCurrentSnapshot->m_fPredictedEnergy;

	return PK_SUCCESS;
}











int CPKInstance::ReadXYZ( FILE *f, std::vector<CPKVector3> & coords, std::vector<std::string> *labels,
		std::string *comment, std::vector<std::vector<double> > *additional_columns ) {

	PK_TIMER_START_1( IN_ReadXYZ );

	char buf[ 1024 ], *p, *q;
	int n, z, z2, nc;
	bool last;


	if (f == NULL) {
		m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: File handle is NULL.\n\n" );
		PK_TIMER_STOP_1( IN_ReadXYZ );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (fgets( buf, 1023, f ) == NULL) { // end of file / error
		if (feof( f )) { // Nothing was read due to EOF
			// This is *not* an error, this is just the signal that the file has ended
			PK_TIMER_STOP_1( IN_ReadXYZ );
			return PK_ERR_END_OF_FILE;
		} else { // Some other error than EOF...
			m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Could not read atom count.\n\n" );
			PK_TIMER_STOP_1( IN_ReadXYZ );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}

	if (!IsValidUnsigned( buf )) {
		m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Atom count field \"%s\" is not a valid unsigned integer.\n\n",
			buf );
		PK_TIMER_STOP_1( IN_ReadXYZ );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	n = atoi( buf );

	if (n <= 0) {
		m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Invalid atom count: %d.\n\n", n );
		PK_TIMER_STOP_1( IN_ReadXYZ );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	if (fgets( buf, 1023, f ) == NULL) {
		if (feof( f ))
			m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Unexpected end of file at comment line.\n\n" );
		else
			m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Could not read comment line.\n\n" );
		PK_TIMER_STOP_1( IN_ReadXYZ );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	if (comment != NULL)
		*comment = (const char*)buf;

	coords.resize( n );

	if (labels != NULL)
		labels->resize( n );

	if (additional_columns != NULL)
		additional_columns->resize( n );

	nc = 0;

	for (z=0;z<n;z++) {

		if (fgets( buf, 1023, f ) == NULL) {
			if (feof( f ))
				m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Unexpected end of file at coordinate line %d/%d.\n\n",
					z+1, n );
			else
				m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Could not read coordinate line %d/%d.\n\n",
					z+1, n );
			PK_TIMER_STOP_1( IN_ReadXYZ );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (strlen( buf ) > 1000) {
			m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Line too long ( > 1000) in XYZ file.\n\n" );
			PK_TIMER_STOP_1( IN_ReadXYZ );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		p = buf;
		z2 = 0;
		last = false;

		while (true) {

			while ((*p == ' ') || (*p == '\t'))
				p++;

			q = p;

			while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
				q++;

			if (q == p) // Just whitespace at the end of the line
				break;

			if ((*q == '\r') || (*q == '\n') || (*q == 0))
				last = true;

			*q = 0;

			switch( z2 ) {
				case 0:
					if (labels != NULL)
						(*labels)[ z ] = (const char*)p;
					break;
				case 1:
				case 2:
				case 3:
					if (!IsValidFloat( p )) {
						m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Entry \"%s\" in column %d is not a valid float.\n\n",
							p, z2+1 );
						PK_TIMER_STOP_1( IN_ReadXYZ );
						return PK_ERR_INVALID_FILE_FORMAT;
					}
					coords[ z ][ z2-1 ] = atof( p );
					break;
				default:
					if (!IsValidFloat( p )) {
						m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Entry \"%s\" in column %d is not a valid float.\n\n",
							p, z2+1 );
						PK_TIMER_STOP_1( IN_ReadXYZ );
						return PK_ERR_INVALID_FILE_FORMAT;
					}
					if (additional_columns != NULL) {
						if ((int)(*additional_columns)[ z ].size() < z2-3)
							(*additional_columns)[ z ].resize( z2-3 );
						(*additional_columns)[ z ][ z2-4 ] = atof( p );
					}
			}

			z2++;

			if (last)
				break;

			p = q+1;
		}

		if (nc == 0) {

			if (z2 < 4) {
				m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Found only %d colums, require at least 4.\n\n",
					z2 );
				PK_TIMER_STOP_1( IN_ReadXYZ );
				return PK_ERR_INVALID_FILE_FORMAT;
			}

			nc = z2;

			if ((additional_columns != NULL) && (nc > 4))
				for (z2=1;z2<n;z2++)
					(*additional_columns)[ z2 ].resize( nc-4 );

		} else {

			if (nc != z2) {
				m_IN.pkiprintf_err( "\nCPKInstance::ReadXYZ(): Error: Column count changed to %d (before: %d).\n\n",
					z2, nc );
				PK_TIMER_STOP_1( IN_ReadXYZ );
				return PK_ERR_INVALID_FILE_FORMAT;
			}
		}
	}

	PK_TIMER_STOP_1( IN_ReadXYZ );

	return PK_SUCCESS;
}




int CPKInstance::SkipXYZ( FILE *f ) {

	PK_TIMER_START_1( IN_ReadXYZ );

	char buf[ 1024 ];
	int n, z;


	if (f == NULL) {
		m_IN.pkiprintf_err( "\nCPKInstance::SkipXYZ(): Error: File handle is NULL.\n\n" );
		PK_TIMER_STOP_1( IN_ReadXYZ );
		return PK_ERR_INVALID_PARAMETER;
	}

	if (fgets( buf, 1023, f ) == NULL) {
		if (feof( f )) {
			// This is *not* an error, this is just the signal that the file has ended
			PK_TIMER_STOP_1( IN_ReadXYZ );
			return PK_ERR_END_OF_FILE;
		} else {
			m_IN.pkiprintf_err( "\nCPKInstance::SkipXYZ(): Error: Could not read atom count.\n\n" );
			PK_TIMER_STOP_1( IN_ReadXYZ );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}

	n = atoi( buf );

	if (fgets( buf, 1023, f ) == NULL) {
		if (feof( f ))
			m_IN.pkiprintf_err( "\nCPKInstance::SkipXYZ(): Error: Unexpected end of file at comment line.\n\n" );
		else
			m_IN.pkiprintf_err( "\nCPKInstance::SkipXYZ(): Error: Could not read comment line.\n\n" );
		PK_TIMER_STOP_1( IN_ReadXYZ );
		return PK_ERR_INVALID_FILE_FORMAT;
	}

	for (z=0;z<n;z++) {

		if (fgets( buf, 1023, f ) == NULL) {
			if (feof( f))
				m_IN.pkiprintf_err( "\nCPKInstance::SkipXYZ(): Error: Unexpected end of file at coordinate line %d/%d.\n\n",
					z+1, n );
			else
				m_IN.pkiprintf_err( "\nCPKInstance::SkipXYZ(): Error: Could not read coordinate line %d/%d.\n\n",
					z+1, n );
			PK_TIMER_STOP_1( IN_ReadXYZ );
			return PK_ERR_INVALID_FILE_FORMAT;
		}

		if (strlen( buf ) > 1000) {
			// Despite skipping (we ignore the line contents), this is still an error,
			// because the next "fgets" call would still read from the same old line,
			// so we get out of sync.
			m_IN.pkiprintf_err( "\nCPKInstance::SkipXYZ(): Error: Line too long (> 1000) in XYZ file.\n\n" );
			PK_TIMER_STOP_1( IN_ReadXYZ );
			return PK_ERR_INVALID_FILE_FORMAT;
		}
	}

	PK_TIMER_STOP_1( IN_ReadXYZ );

	return PK_SUCCESS;
}





/*************************************************************************************
******    Infrastructure Output    ***************************************************
*************************************************************************************/




int CPKInstance::pkiprintf( int level, const char *s, ... ) {

	va_list args;
	int i=0;

	if ((level > g_iPKPrintLevel) || (level > m_iPrintLevel))
		return 0;

	if (m_fStreamOut != NULL) {
		va_start( args, s );
		i = vfprintf( m_fStreamOut, s, args );
		va_end( args );
		fflush( m_fStreamOut );
	}

	if (m_pFuncOut != NULL) {
		va_start( args, s );
		(*m_pFuncOut)( s, args );
		va_end( args );
	}

	if (m_fLogFile != NULL) {
		va_start( args, s );
		vfprintf( m_fLogFile, s, args );
		va_end( args );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf) {
		va_start( args, s );
		m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int CPKInstance::pkiprintf_or_file( int level, FILE *a, const char *s, ... ) {

	va_list args;
	int i=0;

	if (a != NULL) {

		va_start( args, s );
		i = vfprintf( a, s, args );
		va_end( args );
		fflush( a );

	} else {

		if ((level > g_iPKPrintLevel) || (level > m_iPrintLevel))
			return 0;

		if (m_fStreamOut != NULL) {
			va_start( args, s );
			i = vfprintf( m_fStreamOut, s, args );
			va_end( args );
			fflush( m_fStreamOut );
		}

		if (m_pFuncOut != NULL) {
			va_start( args, s );
			(*m_pFuncOut)( s, args );
			va_end( args );
		}

		if (m_fLogFile != NULL) {
			va_start( args, s );
			vfprintf( m_fLogFile, s, args );
			va_end( args );
			fflush( m_fLogFile );
		}

		if (m_bUseOutLineBuf) {
			va_start( args, s );
			m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args ) );
			va_end( args );
		}
	}

	return i;
}




int CPKInstance::pkiprintf( const char *s, ... ) {

	va_list args;
	int i=0;

	if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
		return 0;

	if (m_fStreamOut != NULL) {
		va_start( args, s );
		i = vfprintf( m_fStreamOut, s, args );
		va_end( args );
		fflush( m_fStreamOut );
	}

	if (m_pFuncOut != NULL) {
		va_start( args, s );
		(*m_pFuncOut)( s, args );
		va_end( args );
	}

	if (m_fLogFile != NULL) {
		va_start( args, s );
		vfprintf( m_fLogFile, s, args );
		va_end( args );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf) {
		va_start( args, s );
		m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int CPKInstance::pkiprintf_onlylog( const char *s, ... ) {

	va_list args;
	int i=0;

	if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
		return 0;

	if (m_fLogFile != NULL) {
		va_start( args, s );
		i = vfprintf( m_fLogFile, s, args );
		va_end( args );
		fflush( m_fLogFile );
	}

	return i;
}




int CPKInstance::pkiprintf_err( const char *s, ... ) {

	va_list args;
	int i=0;

	if (m_fStreamError != NULL) {

		if (m_bUseConsoleColor)
			TextColorErr();

		va_start( args, s );
		i = vfprintf( m_fStreamError, s, args );
		va_end( args );

		if (m_bUseConsoleColor)
			TextNormalErr();

		fflush( m_fStreamError );
	}

	if (m_pFuncError != NULL) {
		va_start( args, s );
		(*m_pFuncError)( s, args );
		va_end( args );
	}

	if (m_fLogFile != NULL) {
		va_start( args, s );
		vfprintf( m_fLogFile, s, args );
		va_end( args );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf) {
		va_start( args, s );
		m_oOutLineBuf_Error.DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int CPKInstance::pkiprintf_err( PK_CONSOLE_COLOR col, const char *s, ... ) {

	va_list args;
	int i=0;

	if (m_fStreamError != NULL) {

		if (m_bUseConsoleColor && !m_bNoConsoleErrorColor)
			TextColorErr( col );

		va_start( args, s );
		i = vfprintf( m_fStreamError, s, args );
		va_end( args );

		if (m_bUseConsoleColor && !m_bNoConsoleErrorColor)
			TextNormalErr();

		fflush( m_fStreamError );
	}

	if (m_pFuncError != NULL) {
		va_start( args, s );
		(*m_pFuncError)( s, args );
		va_end( args );
	}

	if (m_fLogFile != NULL) {
		va_start( args, s );
		vfprintf( m_fLogFile, s, args );
		va_end( args );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf) {
		va_start( args, s );
		m_oOutLineBuf_Error.DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int CPKInstance::pkiprintf_warn( const char *s, ... ) {

	va_list args;
	int i=0;

	if (m_fStreamWarning != NULL) {

		if (m_bUseConsoleColor)
			TextColorWarn();

		va_start( args, s );
		i = vfprintf( m_fStreamWarning, s, args );
		va_end( args );

		if (m_bUseConsoleColor)
			TextNormalWarn();

		fflush( m_fStreamWarning );
	}

	if (m_pFuncWarning != NULL) {
		va_start( args, s );
		(*m_pFuncWarning)( s, args );
		va_end( args );
	}

	if (m_fLogFile != NULL) {
		va_start( args, s );
		vfprintf( m_fLogFile, s, args );
		va_end( args );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf) {
		va_start( args, s );
		m_oOutLineBuf_Warning.DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int CPKInstance::pkiprintf_warn( PK_CONSOLE_COLOR col, const char *s, ... ) {

	va_list args;
	int i=0;

	if (m_fStreamWarning != NULL) {

		if (m_bUseConsoleColor && !m_bNoConsoleWarningColor)
			TextColorWarn( col );

		va_start( args, s );
		i = vfprintf( m_fStreamWarning, s, args );
		va_end( args );

		if (m_bUseConsoleColor && !m_bNoConsoleWarningColor)
			TextNormalWarn();

		fflush( m_fStreamWarning );
	}

	if (m_pFuncWarning != NULL) {
		va_start( args, s );
		(*m_pFuncWarning)( s, args );
		va_end( args );
	}

	if (m_fLogFile != NULL) {
		va_start( args, s );
		vfprintf( m_fLogFile, s, args );
		va_end( args );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf) {
		va_start( args, s );
		m_oOutLineBuf_Warning.DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int CPKInstance::pkiprintf( PK_CONSOLE_COLOR col, const char *s, ... ) {

	va_list args;
	int i=0;

	if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
		return 0;

	if (m_fStreamOut != NULL) {

		if (m_bUseConsoleColor && !m_bNoConsoleColor)
			TextColor( col );

		va_start( args, s );
		i = vfprintf( m_fStreamOut, s, args );
		va_end( args );

		if (m_bUseConsoleColor && !m_bNoConsoleColor)
			TextNormal();

		fflush( m_fStreamOut );
	}

	if (m_pFuncOut != NULL) {
		va_start( args, s );
		(*m_pFuncOut)( s, args );
		va_end( args );
	}

	if (m_fLogFile != NULL) {
		va_start( args, s );
		vfprintf( m_fLogFile, s, args );
		va_end( args );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf) {
		va_start( args, s );
		m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args ) );
		va_end( args );
	}

	return i;
}




int CPKInstance::pkiprintf_or_file( FILE *a, const char *s, ... ) {

	va_list args;
	int i=0;

	if (a != NULL) {

		va_start( args, s );
		i = vfprintf( a, s, args );
		va_end( args );
		fflush( a );

	} else {

		if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
			return 0;

		if (m_fStreamOut != NULL) {
			va_start( args, s );
			i = vfprintf( m_fStreamOut, s, args );
			va_end( args );
			fflush( m_fStreamOut );
		}

		if (m_pFuncOut != NULL) {
			va_start( args, s );
			(*m_pFuncOut)( s, args );
			va_end( args );
		}

		if (m_fLogFile != NULL) {
			va_start( args, s );
			vfprintf( m_fLogFile, s, args );
			va_end( args );
			fflush( m_fLogFile );
		}

		if (m_bUseOutLineBuf) {
			va_start( args, s );
			m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args ) );
			va_end( args );
		}
	}

	return i;
}




int CPKInstance::pkiprintf_or_file( PK_CONSOLE_COLOR col, FILE *a, const char *s, ... ) {

	va_list args;
	int i=0;

	if (a != NULL) {

		va_start( args, s );
		i = vfprintf( a, s, args );
		va_end( args );
		fflush( a );

	} else {

		if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
			return 0;

		if (m_fStreamOut != NULL) {

			if (m_bUseConsoleColor && !m_bNoConsoleColor)
				TextColor( col );

			va_start( args, s );
			i = vfprintf( m_fStreamOut, s, args );
			va_end( args );

			if (m_bUseConsoleColor && !m_bNoConsoleColor)
				TextNormal();

			fflush( m_fStreamOut );
		}

		if (m_pFuncOut != NULL) {
			va_start( args, s );
			(*m_pFuncOut)( s, args );
			va_end( args );
		}

		if (m_fLogFile != NULL) {
			va_start( args, s );
			vfprintf( m_fLogFile, s, args );
			va_end( args );
			fflush( m_fLogFile );
		}

		if (m_bUseOutLineBuf) {
			va_start( args, s );
			m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args ) );
			va_end( args );
		}
	}

	return i;
}




int CPKInstance::pkivprintf( int level, const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	if ((level > g_iPKPrintLevel) || (level > m_iPrintLevel))
		return 0;

	va_copy( args2, args );
	va_copy( args3, args );
	va_copy( args4, args );

	if (m_fStreamOut != NULL) {
		i = vfprintf( m_fStreamOut, s, args );
		fflush( m_fStreamOut );
	}

	if (m_pFuncOut != NULL)
		(*m_pFuncOut)( s, args2 );

	if (m_fLogFile != NULL) {
		vfprintf( m_fLogFile, s, args3 );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf)
		m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args4 ) );

	va_end( args4 );
	va_end( args3 );
	va_end( args2 );

	return i;
}




int CPKInstance::pkivprintf_or_file( int level, FILE *a, const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	if (a != NULL) {

		i = vfprintf( a, s, args );
		fflush( a );

	} else {

		if ((level > g_iPKPrintLevel) || (level > m_iPrintLevel))
			return 0;

		va_copy( args2, args );
		va_copy( args3, args );
		va_copy( args4, args );

		if (m_fStreamOut != NULL) {
			i = vfprintf( m_fStreamOut, s, args );
			fflush( m_fStreamOut );
		}

		if (m_pFuncOut != NULL)
			(*m_pFuncOut)( s, args2 );

		if (m_fLogFile != NULL) {
			vfprintf( m_fLogFile, s, args3 );
			fflush( m_fLogFile );
		}

		if (m_bUseOutLineBuf)
			m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args4 ) );

		va_end( args4 );
		va_end( args3 );
		va_end( args2 );
	}

	return i;
}




int CPKInstance::pkivprintf( const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
		return 0;

	va_copy( args2, args );
	va_copy( args3, args );
	va_copy( args4, args );

	if (m_fStreamOut != NULL) {
		i = vfprintf( m_fStreamOut, s, args );
		fflush( m_fStreamOut );
	}

	if (m_pFuncOut != NULL)
		(*m_pFuncOut)( s, args2 );

	if (m_fLogFile != NULL) {
		vfprintf( m_fLogFile, s, args3 );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf)
		m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args4 ) );

	va_end( args4 );
	va_end( args3 );
	va_end( args2 );

	return i;
}




int CPKInstance::pkivprintf_onlylog( const char *s, va_list args ) {

	int i=0;

	if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
		return 0;

	if (m_fLogFile != NULL) {
		i = vfprintf( m_fLogFile, s, args );
		fflush( m_fLogFile );
	}

	return i;
}




int CPKInstance::pkivprintf( PK_CONSOLE_COLOR col, const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
		return 0;

	va_copy( args2, args );
	va_copy( args3, args );
	va_copy( args4, args );

	if (m_fStreamOut != NULL) {

		if (m_bUseConsoleColor && !m_bNoConsoleColor)
			TextColor( col );

		i = vfprintf( m_fStreamOut, s, args );

		if (m_bUseConsoleColor && !m_bNoConsoleColor)
			TextNormal();

		fflush( m_fStreamOut );
	}

	if (m_pFuncOut != NULL)
		(*m_pFuncOut)( s, args2 );

	if (m_fLogFile != NULL) {
		vfprintf( m_fLogFile, s, args3 );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf)
		m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args4 ) );

	va_end( args4 );
	va_end( args3 );
	va_end( args2 );

	return i;
}




int CPKInstance::pkivprintf_or_file( FILE *a, const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	if (a != NULL) {

		i = vfprintf( a, s, args );
		fflush( a );

	} else {

		if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
			return 0;

		va_copy( args2, args );
		va_copy( args3, args );
		va_copy( args4, args );

		if (m_fStreamOut != NULL) {
			i = vfprintf( m_fStreamOut, s, args );
			fflush( m_fStreamOut );
		}

		if (m_pFuncOut != NULL)
			(*m_pFuncOut)( s, args2 );

		if (m_fLogFile != NULL) {
			vfprintf( m_fLogFile, s, args3 );
			fflush( m_fLogFile );
		}

		if (m_bUseOutLineBuf)
			m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args4 ) );

		va_end( args4 );
		va_end( args3 );
		va_end( args2 );
	}

	return i;
}




int CPKInstance::pkivprintf_or_file( PK_CONSOLE_COLOR col, FILE *a, const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	if (a != NULL) {

		i = vfprintf( a, s, args );
		fflush( a );

	} else {

		if ((g_iPKPrintLevel == PK_PL_SILENT) || (m_iPrintLevel == PK_PL_SILENT))
			return 0;

		va_copy( args2, args );
		va_copy( args3, args );
		va_copy( args4, args );

		if (m_fStreamOut != NULL) {

			if (m_bUseConsoleColor && !m_bNoConsoleColor)
				TextColor( col );

			i = vfprintf( m_fStreamOut, s, args );

			if (m_bUseConsoleColor && !m_bNoConsoleColor)
				TextNormal();

			fflush( m_fStreamOut );
		}

		if (m_pFuncOut != NULL)
			(*m_pFuncOut)( s, args2 );

		if (m_fLogFile != NULL) {
			vfprintf( m_fLogFile, s, args3 );
			fflush( m_fLogFile );
		}

		if (m_bUseOutLineBuf)
			m_oOutLineBuf_Info.DigestMultiLineString( pk_vstring_format( s, args4 ) );

		va_end( args4 );
		va_end( args3 );
		va_end( args2 );
	}

	return i;
}




int CPKInstance::pkivprintf_err( const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	va_copy( args2, args );
	va_copy( args3, args );
	va_copy( args4, args );

	if (m_fStreamError != NULL) {

		if (m_bUseConsoleColor)
			TextColorErr();

		i = vfprintf( m_fStreamError, s, args );

		if (m_bUseConsoleColor)
			TextNormalErr();

		fflush( m_fStreamError );
	}

	if (m_pFuncError != NULL)
		(*m_pFuncError)( s, args2 );

	if (m_fLogFile != NULL) {
		vfprintf( m_fLogFile, s, args3 );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf)
		m_oOutLineBuf_Error.DigestMultiLineString( pk_vstring_format( s, args4 ) );

	va_end( args4 );
	va_end( args3 );
	va_end( args2 );

	return i;
}




int CPKInstance::pkivprintf_err( PK_CONSOLE_COLOR col, const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	va_copy( args2, args );
	va_copy( args3, args );
	va_copy( args4, args );

	if (m_fStreamError != NULL) {

		if (m_bUseConsoleColor && !m_bNoConsoleErrorColor)
			TextColorErr( col );

		i = vfprintf( m_fStreamError, s, args );

		if (m_bUseConsoleColor && !m_bNoConsoleErrorColor)
			TextNormalErr();

		fflush( m_fStreamError );
	}

	if (m_pFuncError != NULL)
		(*m_pFuncError)( s, args2 );

	if (m_fLogFile != NULL) {
		vfprintf( m_fLogFile, s, args3 );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf)
		m_oOutLineBuf_Error.DigestMultiLineString( pk_vstring_format( s, args4 ) );

	va_end( args4 );
	va_end( args3 );
	va_end( args2 );

	return i;
}




int CPKInstance::pkivprintf_warn( const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	va_copy( args2, args );
	va_copy( args3, args );
	va_copy( args4, args );

	if (m_fStreamWarning != NULL) {

		if (m_bUseConsoleColor)
			TextColorWarn();

		i = vfprintf( m_fStreamWarning, s, args );

		if (m_bUseConsoleColor)
			TextNormalWarn();

		fflush( m_fStreamWarning );
	}

	if (m_pFuncWarning != NULL)
		(*m_pFuncWarning)( s, args2 );

	if (m_fLogFile != NULL) {
		vfprintf( m_fLogFile, s, args3 );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf)
		m_oOutLineBuf_Warning.DigestMultiLineString( pk_vstring_format( s, args4 ) );

	va_end( args4 );
	va_end( args3 );
	va_end( args2 );

	return i;
}




int CPKInstance::pkivprintf_warn( PK_CONSOLE_COLOR col, const char *s, va_list args ) {

	va_list args2, args3, args4;
	int i=0;

	va_copy( args2, args );
	va_copy( args3, args );
	va_copy( args4, args );

	if (m_fStreamWarning != NULL) {

		if (m_bUseConsoleColor && !m_bNoConsoleWarningColor)
			TextColorWarn( col );

		i = vfprintf( m_fStreamWarning, s, args );

		if (m_bUseConsoleColor && !m_bNoConsoleWarningColor)
			TextNormalWarn();

		fflush( m_fStreamWarning );
	}

	if (m_pFuncWarning != NULL)
		(*m_pFuncWarning)( s, args2 );

	if (m_fLogFile != NULL) {
		vfprintf( m_fLogFile, s, args3 );
		fflush( m_fLogFile );
	}

	if (m_bUseOutLineBuf)
		m_oOutLineBuf_Warning.DigestMultiLineString( pk_vstring_format( s, args4 ) );

	va_end( args4 );
	va_end( args3 );
	va_end( args2 );

	return i;
}






