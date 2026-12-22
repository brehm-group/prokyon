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


#ifndef INC__PK_INSTANCE_H
#define INC__PK_INSTANCE_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"
#include "pk_math.h"
#include "../interface/pk_interface.h"
#include "pk_linalg.h"


#include <vector>
#include <string>




// Thresholds for absolute values of per-atom position, velocity, force
// above which a "large value" warning is printed out.
#define PK_WARN_SMALLDIST        (0.6)     // Angstrom
#define PK_WARN_LARGEPOS         (1.0e4)   // Angstrom
#define PK_WARN_LARGEFRC         (1.0e4)   // kJ mol^-1 Angstrom^-1




#define PK_HOST_UNKNOWN      0
#define PK_HOST_STANDALONE   1
#define PK_HOST_CP2K         2



class CPKInstance;
class CPKModel;
class CPKSystem;
class CPKSnapshot;
class CPKDatabase;
class CPKDatabaseSection;




extern std::vector<CPKInstance*> gpk_oaPKInstances;

extern int gpk_iPKInitialized; // 0 = no, 1 = early, 2 = initialized




// This is just a trick to have a data type for the instance ID:
// The instance ID is just an integer. This type also, but it will
// not implicitly cast from / to integer.
class CPKInsID {
public:

	explicit CPKInsID( int id ) : m_iInstanceID( id ) {
	}

	explicit operator int & () noexcept	{
		return m_iInstanceID;
	}

	explicit operator const int & () const noexcept	{
		return m_iInstanceID;
	}

private:
	int m_iInstanceID;
};




class CPKInstance {

	friend int prokyon_create_instance( int *pinstance );
	friend int prokyon_get_output_linecount_info( const int instance );
	friend int prokyon_get_next_output_line_info( const int instance, int *pnbuflen, char *pbuf );
	friend int prokyon_get_output_linecount_warning( const int instance );
	friend int prokyon_get_next_output_line_warning( const int instance, int *pnbuflen, char *pbuf );
	friend int prokyon_get_output_linecount_error( const int instance );
	friend int prokyon_get_next_output_line_error( const int instance, int *pnbuflen, char *pbuf );

	friend int CreateProkyonInstance( CPKInstance **ppinst );

public:


	CPKInstance() : m_LA( *this ),
			#ifdef PK_MEMLOG
				m_MemLog( *this ),
			#endif
			#ifdef PK_TIMING_LEVEL
				m_Timer( *this ),
				#ifdef PK_TIMING_SECOND_TIMER
					m_SecondTimer( *this ),
				#endif
			#endif
			m_IN( *this ), m_iInstanceID( -1 ), m_bInitialized( false ), m_iHostSoftware( PK_HOST_UNKNOWN ),
			m_bUseConsoleColor( true ), m_iPrintLevel( PK_PL_HIGH ), m_fLogFile( NULL ), m_fStreamOut( stdout ),
			m_pFuncOut( NULL ), m_bOutStreamIsTTY( true ), m_bNoConsoleColor( false ), m_fStreamError( stderr ),
			m_pFuncError( NULL ), m_bErrorStreamIsTTY( true ), m_bNoConsoleErrorColor( false ), m_fStreamWarning( stderr ),
			m_pFuncWarning( NULL ), m_bWarningStreamIsTTY( true ), m_bNoConsoleWarningColor( false ), m_iDoRestart( -1 ),
			m_iMaxThreadCount( 0 ), m_iHostMaxThreadCount( 0 ), m_iHostOpenBLASThreadCount( 0 ), m_fMaxMemory( -1.0 ),
			m_pModel( NULL ), m_pSystem( NULL ), m_pCurrentSnapshot( NULL ), m_pPreviewSnapshot( NULL ), m_iSnapshotCounter( 0 ),
			m_pDatabase( NULL ), m_bInsideProkyon( false ), m_bGlobalLogInstance( false ), m_fStartTime( 0.0 ),
			m_bPosLimited( true ), m_bRefFrcLimited( true ), m_bPredFrcLimited( true), m_bPredStressLimited( true ),
			m_bUseOutLineBuf( false ) {
	}


	~CPKInstance() {
		if (m_bInitialized) {
			pkiprintf_warn( "\nCPKInstance::~CPKInstance(): Warning: Instance was not destroyed.\n\n" );
			DestroyInstance();
		}
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKInstance( const CPKInstance & ) = delete;
	CPKInstance & operator = ( const CPKInstance & ) = delete;


	int GetInstanceID() const {
		return m_iInstanceID;
	}


	int InitializeInstance( bool first, const char *exename = NULL );


	void InitParallelization();


	void DestroyInstance();


	bool IsInitialized() const {
		return m_bInitialized;
	}


	int GetHostSoftware() const {
		return m_iHostSoftware;
	}


	bool HostIsCP2k() const {
		return (m_iHostSoftware == PK_HOST_CP2K);
	}


	CPKSystem* GetSystem() {
		return m_pSystem;
	}


	CPKSnapshot* GetCurrentSnapshot() {
		return m_pCurrentSnapshot;
	}


	int SelectModel( const char *s );


	CPKModel* Model() {
		return m_pModel;
	}


	CPKDatabase* Database() {
		return m_pDatabase;
	}


	CPKDatabaseSection* DBRoot();


	int SetHostSoftware( int id );


	void HostToProkyon();


	void ProkyonToHost();


	int SetUseConsoleColor( bool usecolor ) {
		m_bUseConsoleColor = usecolor;
		return PK_SUCCESS;
	}


	int SetMaxThreadCount( int nthreads );


	int SetPrintLevel( int printlevel ) {
		m_iPrintLevel = printlevel;
		return PK_SUCCESS;
	}


	int SetBaseName( const char *s ) {
		if (m_bInitialized) {
			pkiprintf_err( "\nCPKInstance::SetBaseName(): Error: Must be called before the instance is initialized.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		if (m_sBaseName.length() != 0) {
			pkiprintf_err( "\nCPKInstance::SetBaseName(): Error: Base name was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_sBaseName = s;
		return PK_SUCCESS;
	}


	// Output file name "<base name>-s", or just s without a base name
	std::string GetOutputFileName( const char *s ) const {
		if (m_sBaseName.length() == 0)
			return std::string( s );
		return m_sBaseName + "-" + s;
	}


	int SetLogFileName( const char *s ) {
		if (m_bInitialized) {
			pkiprintf_err( "\nCPKInstance::SetLogFileName(): Error: Must be called before the instance is initialized.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		if (m_sLogFileName.length() != 0) {
			pkiprintf_err( "\nCPKInstance::SetLogFileName(): Error: Log file name was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_sLogFileName = s;
		return PK_SUCCESS;
	}


	int SetInputFileName( const char *s ) {
		if (m_bInitialized) {
			pkiprintf_err( "\nCPKInstance::SetInputFileName(): Error: Must be called before the instance is initialized.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		if (m_sInputFileName.length() != 0) {
			pkiprintf_err( "\nCPKInstance::SetInputFileName(): Error: Input file name was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_sInputFileName = s;
		return PK_SUCCESS;
	}


	int SetRestartFileName( const char *s ) {
		if (m_bInitialized) {
			pkiprintf_err( "\nCPKInstance::SetRestartFileName(): Error: Must be called before the instance is initialized.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		if (m_sRestartFileName.length() != 0) {
			pkiprintf_err( "\nCPKInstance::SetRestartFileName(): Error: Restart file name was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_sRestartFileName = s;
		return PK_SUCCESS;
	}


	std::string GetRestartFileName() const {
		if (m_sRestartFileName.length() != 0)
			return m_sRestartFileName;
		return GetOutputFileName( "prokyon.restart" );
	}


	int SetRestart( int i ) {
		if (m_bInitialized) {
			pkiprintf_err( "\nCPKInstance::SetRestart(): Error: Must be called before the instance is initialized.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		if (m_iDoRestart != -1) {
			pkiprintf_err( "\nCPKInstance::SetRestart(): Error: Restart behavior was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_iDoRestart = i;
		return PK_SUCCESS;
	}


	// 1 = restart from the restart file, 0 = fresh run (-1 before initialization, if not set by the host)
	int GetRestart() const {
		return m_iDoRestart;
	}


	// Memory in GiB that sizes xFlare's frame cap; takes precedence over the input key max_memory
	int SetMaxMemory( double gib ) {
		if (m_bInitialized) {
			pkiprintf_err( "\nCPKInstance::SetMaxMemory(): Error: Must be called before the instance is initialized.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		if (gib < 0.0) {
			pkiprintf_err( "\nCPKInstance::SetMaxMemory(): Error: The memory must not be negative, but %f GiB was given.\n\n", gib );
			return PK_ERR_INVALID_PARAMETER;
		}
		m_fMaxMemory = gib;
		return PK_SUCCESS;
	}


	// In GiB, 0 = not set
	double GetMaxMemory() const {
		return (m_fMaxMemory > 0.0) ? m_fMaxMemory : 0.0;
	}


	int SetPeriodicity( bool px, bool py, bool pz );


	int SetPredictEnergy( bool b );


	int SetPredictStressTensor( bool b );


	int SetEnergyOffset( double e0 );


	bool IsEnergyOffsetSet();


	int NextSnapshot();


	int PreviewSnapshot();


	// Continues the snapshot numbering of a restarted run; only before the first snapshot (a preview is not numbered)
	int SetSnapshotCounter( int i ) {
		if ((m_pCurrentSnapshot != NULL) && (m_pCurrentSnapshot != m_pPreviewSnapshot)) {
			pkiprintf_err( "\nCPKInstance::SetSnapshotCounter(): Error: Must be called before the first snapshot.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_iSnapshotCounter = i;
		return PK_SUCCESS;
	}


	// The number the next snapshot gets, which is the frame_index of the last one
	int GetSnapshotCounter() const {
		return m_iSnapshotCounter;
	}


	int SetCellVectors( const CPKVector3 & va, const CPKVector3 & vb, const CPKVector3 & vc );


	int SetCellOrtho( double x, double y, double z );


	int SetPositions( const std::vector<CPKVector3> & pos );


	int SetFrozenAtoms( const std::vector<int> & idx_frozen );


	int SetIsolatedAtomEnergies( const std::vector<double> & ener );


	int SetHostStepNumber( int nstep );


	int SetReferenceForces( const std::vector<CPKVector3> & frc );


	int SetReferenceStressTensor( const CPKMatrix3 & stress );


	int SetReferenceEnergy( double e );


	int ReceiveCanPredict( int & i );


	int Predict();


	int LoadSnapshot();


	int TrainOnSnapshot();


	int ReceivePredictedForces( std::vector<CPKVector3> & va );


	int ReceivePredictedStressTensor( CPKMatrix3 & stress );


	int ReceivePredictedEnergy( double & f );


	int ReadXYZ( FILE *f, std::vector<CPKVector3> & coords, std::vector<std::string> *labels=NULL,
			std::string *comment=NULL, std::vector<std::vector<double> > *additional_columns=NULL );


	int SkipXYZ( FILE *f );


	#ifdef __GNUG__ // Variadic Argument Type Checking of GCC

		int pkiprintf(         int level,                         const char *s, ... )            __attribute__ (( format( printf, 3, 4 ) ));
		int pkiprintf(                                            const char *s, ... )            __attribute__ (( format( printf, 2, 3 ) ));
		int pkiprintf_onlylog(                                    const char *s, ... )            __attribute__ (( format( printf, 2, 3 ) ));

//		int pkiprintf(         int level, PK_CONSOLE_COLOR col,   const char *s, ... )            __attribute__ (( format( printf, 4, 5 ) ));
		int pkiprintf(                    PK_CONSOLE_COLOR col,   const char *s, ... )            __attribute__ (( format( printf, 3, 4 ) ));

		int pkiprintf_err(                                        const char *s, ... )            __attribute__ (( format( printf, 2, 3 ) ));
		int pkiprintf_err(                PK_CONSOLE_COLOR col,   const char *s, ... )            __attribute__ (( format( printf, 3, 4 ) ));

		int pkiprintf_warn(                                       const char *s, ... )            __attribute__ (( format( printf, 2, 3 ) ));
		int pkiprintf_warn(               PK_CONSOLE_COLOR col,   const char *s, ... )            __attribute__ (( format( printf, 3, 4 ) ));

		int pkiprintf_or_file( int level,             FILE *a,    const char *s, ... )            __attribute__ (( format( printf, 4, 5 ) ));
		int pkiprintf_or_file(                        FILE *a,    const char *s, ... )            __attribute__ (( format( printf, 3, 4 ) ));

		int pkiprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,    const char *s, ... )            __attribute__ (( format( printf, 4, 5 ) ));

		int pkivprintf(         int level,                        const char *s, va_list args )   __attribute__ (( format( printf, 3, 0 ) ));
		int pkivprintf(                                           const char *s, va_list args )   __attribute__ (( format( printf, 2, 0 ) ));
		int pkivprintf_onlylog(                                   const char *s, va_list args )   __attribute__ (( format( printf, 2, 0 ) ));

	//	int pkivprintf(         int level, PK_CONSOLE_COLOR col,  const char *s, va_list args )   __attribute__ (( format( printf, 4, 0 ) ));
		int pkivprintf(                    PK_CONSOLE_COLOR col,  const char *s, va_list args )   __attribute__ (( format( printf, 3, 0 ) ));

		int pkivprintf_err(                                       const char *s, va_list args )   __attribute__ (( format( printf, 2, 0 ) ));
		int pkivprintf_err(                PK_CONSOLE_COLOR col,  const char *s, va_list args )   __attribute__ (( format( printf, 3, 0 ) ));

		int pkivprintf_warn(                                      const char *s, va_list args )   __attribute__ (( format( printf, 2, 0 ) ));
		int pkivprintf_warn(               PK_CONSOLE_COLOR col,  const char *s, va_list args )   __attribute__ (( format( printf, 3, 0 ) ));

		int pkivprintf_or_file( int level,             FILE *a,   const char *s, va_list args )   __attribute__ (( format( printf, 4, 0 ) ));
		int pkivprintf_or_file(                        FILE *a,   const char *s, va_list args )   __attribute__ (( format( printf, 3, 0 ) ));

		int pkivprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,   const char *s, va_list args )   __attribute__ (( format( printf, 4, 0 ) ));

	#else

		int pkiprintf(         int level,                         const char *s, ... );
		int pkiprintf(                                            const char *s, ... );
		int pkiprintf_onlylog(                                    const char *s, ... );

//		int pkiprintf(         int level, PK_CONSOLE_COLOR col,   const char *s, ... );
		int pkiprintf(                    PK_CONSOLE_COLOR col,   const char *s, ... );

		int pkiprintf_err(                                        const char *s, ... );
		int pkiprintf_err(                PK_CONSOLE_COLOR col,   const char *s, ... );

		int pkiprintf_warn(                                       const char *s, ... );
		int pkiprintf_warn(               PK_CONSOLE_COLOR col,   const char *s, ... );

		int pkiprintf_or_file( int level,             FILE *a,    const char *s, ... );
		int pkiprintf_or_file(                        FILE *a,    const char *s, ... );

		int pkiprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,    const char *s, ... );

		int pkivprintf(         int level,                        const char *s, va_list args );
		int pkivprintf(                                           const char *s, va_list args );
		int pkivprintf_onlylog(                                   const char *s, va_list args );

	//	int pkivprintf(         int level, PK_CONSOLE_COLOR col,  const char *s, va_list args );
		int pkivprintf(                    PK_CONSOLE_COLOR col,  const char *s, va_list args );

		int pkivprintf_err(                                       const char *s, va_list args );
		int pkivprintf_err(                PK_CONSOLE_COLOR col,  const char *s, va_list args );

		int pkivprintf_warn(                                      const char *s, va_list args );
		int pkivprintf_warn(               PK_CONSOLE_COLOR col,  const char *s, va_list args );

		int pkivprintf_or_file( int level,             FILE *a,   const char *s, va_list args );
		int pkivprintf_or_file(                        FILE *a,   const char *s, va_list args );

		int pkivprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,   const char *s, va_list args );

	#endif


	/********************************************************************************************************/


	// Some public member variables which are often used (LinAlg, Memlog, Timer)

	CPKLinAlg m_LA;


	#ifdef PK_MEMLOG
		CPKMemLogEngine m_MemLog;
	#endif


	#ifdef PK_TIMING_LEVEL
		CPKTimerEngine m_Timer;
		#ifdef PK_TIMING_SECOND_TIMER
			CPKTimerEngine m_SecondTimer;
		#endif
	#endif


private:

	// Reference to *this for all macros to work
	CPKInstance & m_IN;

	int m_iInstanceID;
	bool m_bInitialized;

	int m_iHostSoftware;

	bool m_bUseConsoleColor;
	int m_iPrintLevel;

	FILE *m_fLogFile;

	FILE *m_fStreamOut;
	void (*m_pFuncOut)( const char *s, va_list args );
	bool m_bOutStreamIsTTY;
	bool m_bNoConsoleColor;

	FILE *m_fStreamError;
	void (*m_pFuncError)( const char *s, va_list args );
	bool m_bErrorStreamIsTTY;
	bool m_bNoConsoleErrorColor;

	FILE *m_fStreamWarning;
	void (*m_pFuncWarning)( const char *s, va_list args );
	bool m_bWarningStreamIsTTY;
	bool m_bNoConsoleWarningColor;

	std::string m_sBaseName;
	std::string m_sLogFileName;
	std::string m_sInputFileName;
	std::string m_sRestartFileName;

	int m_iDoRestart; // -1 = not set by the host
	int m_iMaxThreadCount;
	int m_iHostMaxThreadCount;
	int m_iHostOpenBLASThreadCount;
	double m_fMaxMemory; // GiB, -1 = not set by the host

	std::string m_sPrintPrefix;

	CPKModel *m_pModel;
	CPKSystem *m_pSystem;
	CPKSnapshot *m_pCurrentSnapshot;
	CPKSnapshot *m_pPreviewSnapshot;

	int m_iSnapshotCounter;

	CPKDatabase *m_pDatabase;

	bool m_bInsideProkyon;

	// Is this the instance via which the global print functions print?
	bool m_bGlobalLogInstance;

	double m_fStartTime;

	bool m_bPosLimited;
	bool m_bRefFrcLimited;
	bool m_bPredFrcLimited;
	bool m_bPredStressLimited;

	bool m_bUseOutLineBuf;
	CPKOutputLineBuffer m_oOutLineBuf_Info;
	CPKOutputLineBuffer m_oOutLineBuf_Warning;
	CPKOutputLineBuffer m_oOutLineBuf_Error;
};





#endif


