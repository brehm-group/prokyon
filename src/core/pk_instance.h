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


#ifndef INC__PK_INSTANCE_H
#define INC__PK_INSTANCE_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_tools.h"
#include "../interface/pk_interface.h"
#include "pk_linalg.h"


#include <vector>



#define PK_HOST_STANDALONE   0
#define PK_HOST_CP2K         1



class CPKInstance;
class CPKModel;
class CPKSystem;
class CPKSnapshot;




extern std::vector<CPKInstance*> gpk_oaPKInstances;

extern int gpk_iPKInitialized; // 0 = no, 1 = early, 2 = initialized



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
	friend int CreateProkyonInstance( CPKInstance **ppinst );


/*	friend int prokyon_next_snapshot( const int instance );
	friend int prokyon_set_cell_vectors( const int instance, int nval, const double *pval );
	friend int prokyon_send_positions( const int instance, int npos, const double *ppos );
	friend int prokyon_set_console_color( const int instance, const int i );
	friend int prokyon_set_max_threads( const int instance, const int i );
	friend int prokyon_set_printlevel( const int instance, const int i );

	friend void compute_b2( CPKInstance &, CPKMatrixD &, CPKMatrixD &, CPKVectorD &, CPKVectorD &,
			const CPKMatrixD &, const CPKMatrixD &, const std::vector<int> &, const std::vector<int> &,
			const std::vector<int> &, int, int, int, bool );

	friend void compute_b1( CPKInstance &, CPKMatrixD &, CPKMatrixD &, CPKVectorD &, CPKVectorD &,
			const CPKMatrixD &, const CPKMatrixD &, const std::vector<int> &, const std::vector<int> &,
			const std::vector<int> &, int, int, int );

	friend void compute_b2_simple( CPKInstance &, CPKMatrixD &, CPKMatrixD &, CPKVectorD &, CPKVectorD &,
			const CPKMatrixD &, const CPKMatrixD &, const std::vector<int> &, const std::vector<int> &,
			const std::vector<int> &, int, int, int );

	friend class CPKModel_XFlare;
	friend class SparseGP;
	friend class Structure;
	friend class Kernel;
	friend class Descriptor;
	friend class B3;
	friend class CPKVectorD_Eigen;
	friend class CPKVectorC_Eigen;
	friend class CPKMatrixD_Eigen;
	friend class CPKMatrixC_Eigen;*/

public:


	CPKInstance() : m_LA( *this ),
			#ifdef PK_MEMLOG
				m_MemLog( *this ),
			#endif
			#ifdef PK_TIMING_LEVEL
				m_Timer( *this ),
			#endif
			m_iInstanceID(-1), m_bInitialized(false), m_iHostSoftware(PK_HOST_STANDALONE), m_bUseConsoleColor(true),
			m_iPrintLevel(PK_PL_HIGH), m_fLogFile(NULL), m_fStreamOut(stdout), m_pFuncOut(NULL), m_bOutStreamIsTTY(true),
			m_bNoConsoleColor(false), m_fStreamError(stderr), m_pFuncError(NULL), m_bErrorStreamIsTTY(true), m_bNoConsoleErrorColor(false),
			m_iDoRestart(0), m_iMaxThreadCount(0), m_pModel(NULL), m_pSystem(NULL), m_pCurrentSnapshot(NULL) /*, m_fHostForceFactor(1.0),
			m_fHostPositionFactor(1.0), m_fHostEnergyFactor(1.0)*/ {
	}


	~CPKInstance() {
		if (m_bInitialized) {
			pkiprintf_err( PK_COL_PINK, "\nCPKInstance::~CPKInstance(): Warning: Instance was not destroyed.\n\n" );
			DestroyInstance();
		}
	}


	int GetInstanceID() const {
		return m_iInstanceID;
	}


	int InitializeInstance( bool first, const char *exename = NULL );


	void DestroyInstance();


	bool IsInitialized() const {
		return m_bInitialized;
	}


	CPKSystem* GetSystem() {
		return m_pSystem;
	}


	int SelectModel( const char *s );


	CPKModel* Model() {
		return m_pModel;
	}


	int SetHostSoftware( int id );


	int SetUseConsoleColor( bool usecolor ) {
		m_bUseConsoleColor = usecolor;
		return PK_SUCCESS;
	}


	int SetMaxThreadCount( int nthreads ) {
		m_iMaxThreadCount = nthreads;
		return PK_SUCCESS;
	}


	int SetPrintLevel( int printlevel ) {
		m_iPrintLevel = printlevel;
		return PK_SUCCESS;
	}


	int SetBaseName( const char *s ) {
		if (m_sBaseName.length() != 0) {
			pkiprintf_err( "\nCPKInstance::SetBaseName(): Error: Base name was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_sBaseName = s;
		if (m_sLogFileName.length() == 0)
			m_sLogFileName = m_sBaseName + "-prokyon.log";
		if (m_sRestartFileName.length() == 0)
			m_sRestartFileName = m_sBaseName + "-prokyon.restart";
		return PK_SUCCESS;
	}


	int SetLogFileName( const char *s ) {
		if (m_sLogFileName.length() != 0) {
			pkiprintf_err( "\nCPKInstance::SetLogFileName(): Error: Log file name was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_sLogFileName = s;
		return PK_SUCCESS;
	}


	int SetInputFileName( const char *s ) {
		if (m_sInputFileName.length() != 0) {
			pkiprintf_err( "\nCPKInstance::SetInputFileName(): Error: Input file name was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_sInputFileName = s;
		return PK_SUCCESS;
	}


	int SetRestartFileName( const char *s ) {
		if (m_sRestartFileName.length() != 0) {
			pkiprintf_err( "\nCPKInstance::SetRestartFileName(): Error: Restart file name was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_sRestartFileName = s;
		return PK_SUCCESS;
	}


	int SetRestart( int i ) {
		if (m_iDoRestart != 0) {
			pkiprintf_err( "\nCPKInstance::SetRestart(): Error: Restart behavior was already set before.\n\n" );
			return PK_ERR_INVALID_CALL;
		}
		m_iDoRestart = i;
		return PK_SUCCESS;
	}


	int SetPeriodicity( bool px, bool py, bool pz );


	int NextSnapshot();


	int SetCellVectors( CPKVector3 va, CPKVector3 vb, CPKVector3 vc );


	int SetCellOrtho( double x, double y, double z );


	int SetPositions( std::vector<CPKVector3> pos );


	int SetFrozenAtoms( std::vector<int> idx_frozen );


	int SetReferenceForces( std::vector<CPKVector3> frc );


	int SetReferenceEnergy( double e );


	int ReceiveCanPredict( int & i );


	int Predict();


	int LoadSnapshot();


	int TrainOnSnapshot();


	int ReceivePredictedForces( std::vector<CPKVector3> & va );


	int ReceivePredictedEnergy( double & f );



	#ifdef __GNUG__ // Variadic Argument Type Checking of GCC

		int pkiprintf(         int level,                        const char *s, ... )      __attribute__ (( format( printf, 3, 4 ) ));
		int pkiprintf(                                           const char *s, ... )      __attribute__ (( format( printf, 2, 3 ) ));
		int pkiprintf_onlylog(                                   const char *s, ... )      __attribute__ (( format( printf, 2, 3 ) ));

		int pkiprintf(         int level, PK_CONSOLE_COLOR col,  const char *s, ... )      __attribute__ (( format( printf, 4, 5 ) ));
		int pkiprintf(                    PK_CONSOLE_COLOR col,  const char *s, ... )      __attribute__ (( format( printf, 3, 4 ) ));

		int pkiprintf_err(                                       const char *s, ... )      __attribute__ (( format( printf, 2, 3 ) ));
		int pkiprintf_err(                PK_CONSOLE_COLOR col,  const char *s, ... )      __attribute__ (( format( printf, 3, 4 ) ));

		int pkiprintf_or_file( int level,             FILE *a,   const char *s, ... )      __attribute__ (( format( printf, 4, 5 ) ));
		int pkiprintf_or_file(                        FILE *a,   const char *s, ... )      __attribute__ (( format( printf, 3, 4 ) ));

		int pkiprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,   const char *s, ... )      __attribute__ (( format( printf, 4, 5 ) ));

	#else

		int pkiprintf(         int level,                        const char *s, ... );
		int pkiprintf(                                           const char *s, ... );
		int pkiprintf_onlylog(                                   const char *s, ... );

		int pkiprintf(         int level, PK_CONSOLE_COLOR col,  const char *s, ... );
		int pkiprintf(                    PK_CONSOLE_COLOR col,  const char *s, ... );

		int pkiprintf_err(                                       const char *s, ... );
		int pkiprintf_err(                PK_CONSOLE_COLOR col,  const char *s, ... );

		int pkiprintf_or_file( int level,             FILE *a,   const char *s, ... );
		int pkiprintf_or_file(                        FILE *a,   const char *s, ... );

		int pkiprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,   const char *s, ... );

	#endif

	int pkivprintf(         int level,                        const char *s, va_list args );
	int pkivprintf(                                           const char *s, va_list args );
	int pkivprintf_onlylog(                                   const char *s, va_list args );

	int pkivprintf(         int level, PK_CONSOLE_COLOR col,  const char *s, va_list args );
	int pkivprintf(                    PK_CONSOLE_COLOR col,  const char *s, va_list args );

	int pkivprintf_err(                                       const char *s, va_list args );
	int pkivprintf_err(                PK_CONSOLE_COLOR col,  const char *s, va_list args );

	int pkivprintf_or_file( int level,             FILE *a,   const char *s, va_list args );
	int pkivprintf_or_file(                        FILE *a,   const char *s, va_list args );

	int pkivprintf_or_file( PK_CONSOLE_COLOR col,  FILE *a,   const char *s, va_list args );



	CPKLinAlg m_LA;


	#ifdef PK_MEMLOG
		CPKMemLogEngine m_MemLog;
	#endif

	#ifdef PK_TIMING_LEVEL
		CPKTimerEngine m_Timer;
	#endif


private:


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

	std::string m_sBaseName;
	std::string m_sLogFileName;
	std::string m_sInputFileName;
	std::string m_sRestartFileName;

	int m_iDoRestart;
	int m_iMaxThreadCount;

	std::string m_sPrintPrefix;

	CPKModel *m_pModel;
	CPKSystem *m_pSystem;
	CPKSnapshot *m_pCurrentSnapshot;

	//double m_fHostForceFactor;
	//double m_fHostPositionFactor;
	//double m_fHostEnergyFactor;

};





#endif


