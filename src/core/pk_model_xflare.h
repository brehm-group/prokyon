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




#ifdef PK_MODEL_XFLARE_IMPLEMENTATION

	// This part is active *only* when the header was included from inside the actual implementation.
	// Please keep it here outside of the include guard.

	// PIMPL idiom, private and hidden to outside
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

#endif




#ifndef INC__PK_MODEL_XFLARE_H
#define INC__PK_MODEL_XFLARE_H

// This file must always be the first include
#include "../pk_config.h"

#include "../xflare/cutoffs.h"

#include "pk_model.h"
#include "pk_instance.h"
#include "pk_system.h"
#include "pk_math.h"
#include "pk_linalg.h"

#include <vector>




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



// How the per-type-pair cutoff matrix is built from the "cutoff" values of a <Descriptor> ("cutoff_mode").
// Element (i, j) of the matrix is the cutoff for a central atom of species i and a neighbor of species j.
#define XFLARE_CUTOFF_MODE_UNIFORM    1  // One value for every pair
#define XFLARE_CUTOFF_MODE_CENTRAL    2  // n values c_i, matrix(i, j) = c_i (every column identical)
#define XFLARE_CUTOFF_MODE_NEIGHBOR   3  // n values c_j, matrix(i, j) = c_j (every row identical)
#define XFLARE_CUTOFF_MODE_PAIRS      4  // Symmetric; n*(n+1)/2 values, upper triangle incl. diagonal




// Forward declaration for PIMPL idiom
class CPKModel_XFlare_Implementation;



class CPKXFlareTrigger;
class CPKXFlareTrigger_MaxLocal;
class CPKXFlareTrigger_RMScaledLocal;
class CPKXFlareSelector;
class CPKXFlareSelector_RawLocal;
class CPKXFlareSelector_ScaledLocal;
class CPKSnapshot_XFlare;
class CXF_Structure;




double cordero_covalent_radius( int Z );


// Agnesi r0 for each (central, neighbor) pair of species from their atomic numbers, the cutoff matrix and nbas_rad
CPKLAMatrixD agnesi_r0_matrix(
	CPKInstance & inst,
	const CPKLAMatrixD *p_manual_rmin,
	const CPKLAMatrixD *p_manual_r0,
	const std::vector<std::string> & labels,
	const std::vector<int> & ordinals,
	const CPKLAMatrixD & cutoffs,
	const std::vector<int> & nbas_rad,
	CPKSnapshot_XFlare *previewsnap,
	double agnesi_p,
	double agnesi_q,
	CutoffType cutoff_function,
	const std::vector<double> & cutoff_hyps,
	bool print
);




// What the trigger and the selectors receive at a reference step, kept for the restart state
class CPKXFlareHistoryFrame {
public:

	CPKXFlareHistoryFrame( const std::vector<std::vector<double> > & loc, const std::vector<double> & realerr ) :
		m_faaLocalUncertainty( loc ), m_faRealError( realerr ) {
	}


	std::vector<std::vector<double> > m_faaLocalUncertainty; // One per kernel
	std::vector<double> m_faRealError;
};



// The descriptor and kernel settings of one kernel as parsed, stored in the state file to detect changed input
class CPKXFlareKernelFingerprint {
public:

	std::string m_sKernelType, m_sDescriptorType, m_sCutoffMode, m_sNBasRadMode, m_sRadialBasis, m_sCutoffFunction;
	int m_iKernelPower;
	int m_iLMax, m_iCutoffPolynomialExpo;
	double m_fCutoffRHAlpha, m_fCutoffRHK, m_fAgnesiP, m_fAgnesiQ;
	std::vector<int> m_iaNBasRad; // As given, before the expansion by nbas_rad_mode
	std::vector<double> m_faCutoff; // As given, before the expansion by cutoff_mode
	std::vector<double> m_faAgnesiMinDistMatrix, m_faAgnesiR0Matrix; // Manual overrides, n x n row-major, -1 = automatic
};





class CPKSnapshot_XFlare : public CPKSnapshot {

	friend class CPKModel_XFlare;

public:

	~CPKSnapshot_XFlare() {
		FreeData();
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKSnapshot_XFlare( const CPKSnapshot_XFlare & ) = delete;
	CPKSnapshot_XFlare & operator = ( const CPKSnapshot_XFlare & ) = delete;


	#ifdef UNUSED_CODE
		int WritePDB_LocalUncertainty( const char *s ) const;
	#endif


	void FreeData();


	int GetDescriptorCount( int kernel ) const;


	/* Structure* */ void *m_pStructure;

	// Result of ReceiveCanPredict(): -1 = not asked, 0 = reference step, 1 = ML step
	int m_iCanPredict;

	std::vector<unsigned int> m_iaEnvsAdded;

	std::vector<double> m_faSOR;
	std::vector<double> m_faDTC;
	std::vector<double> m_faLoc;
	std::vector<std::vector<double> > m_faaLoc;


private:
	explicit CPKSnapshot_XFlare( CPKSystem & sys ) : CPKSnapshot( sys ), m_pStructure( NULL ),
			m_iCanPredict( -1 ) {
	}
};





class CPKModel_XFlare : public CPKModel {
public:

	friend class CPKXFlareTrigger_MaxLocal;
	friend class CPKXFlareTrigger_RMScaledLocal;
	friend class CPKXFlareSelector;
	friend class CPKXFlareSelector_RawLocal;
	friend class CPKXFlareSelector_ScaledLocal;


	CPKModel_XFlare( CPKInstance & inst, CPKSystem & sys );


	~CPKModel_XFlare();


	// Avoid copies: Delete copy constructor and assignment operator
	CPKModel_XFlare( const CPKModel_XFlare & ) = delete;
	CPKModel_XFlare & operator = ( const CPKModel_XFlare & ) = delete;


	int InitializeModel() override;


	int ReleaseModel() override;


	int SetPredictEnergy( bool b ) override;


	int SetPredictStressTensor( bool b ) override;


	int SetEnergyOffset( double e0 ) override;


	bool IsEnergyOffsetSet() override;


	int SetModelInputSection( CPKDatabaseSection *ps ) override;


	CPKSnapshot_XFlare* CreateSnapshot() override;


	int SetModelParameter_Process() override;


	int QueryModelStatus_Int( const char *s, int idx, int & result ) override;


	int QueryModelStatus_Real( const char *s, int idx, double & result ) override;


	int QueryModelStatus_String( const char *s, int idx, std::string & result ) override;


	int QueryModelStatus_IntArray( const char *s, int idx, std::vector<int> & ia ) override;


	int QueryModelStatus_StringArray( const char *s, int idx, std::vector<std::string> & sa ) override;


	int LoadSnapshot( CPKSnapshot *s ) override;


	int ReceiveCanPredict( int & i ) override;


	int Predict() override;


	int TrainOnSnapshot() override;


	void FinishSnapshot() override;


	//////////////////////////


	void SetNoise( double ne, double nf, double ns ) {
		m_fNoiseEnergy = ne;
		m_fNoiseForce = nf;
		m_fNoiseStress = ns;
	}


	int GetNumEnvironments() const;


	void GetNumEnvironmentsBySpecies( std::vector<int> & res, int kernel ) const;


	int GetNumRefStructs() const;


	int StartRestart();


	int StartArchive();


	int StartClustersFile();


	int KernelCount() const;


	int AtomCount() const;


	int SpeciesCount() const;


	bool IsTrainActive() const {
		return m_bTrain;
	}


	bool IsZBLActive() const {
		return m_bZBLRepulsion;
	}


	bool IsStressActive() const {
		return m_bPredictStress;
	}


	void PrintDescriptorStatistics( const CPKSnapshot_XFlare *psnap );


private:

	int SetDefaults_XFlare();


	int Parse_Input();


	void FreeModelData();


	int AddDescriptor_B1( double cutoff, int n_rad, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	// n_rad: radial basis size for each neighbor species
	int AddDescriptor_B1( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_B2( double cutoff, int n_rad, int l_max, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_B2( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, int l_max, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_B2_Simple( double cutoff, int n_rad, int l_max, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_B2_Simple( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, int l_max, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_B2_Norm( double cutoff, int n_rad, int l_max, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_B2_Norm( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, int l_max, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_B3( double cutoff, int n_rad, int l_max, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_B3( const CPKLAMatrixD & cutoffs, const std::vector<int> & n_rad, int l_max, const char *cutoff_function="quadratic",
		std::vector<double> cutoff_hyps=std::vector<double>(), const char *radial_basis="chebyshev" );


	int AddDescriptor_TwoBody( double cutoff );


	int AddDescriptor_ThreeBody( double cutoff );


	int AddDescriptor_ThreeBody_Wide( double cutoff );


	int AddDescriptor_FourBody( double cutoff );


	int AddDescriptor_B2_Custom( double cutoff, int n_rad, int l_max, std::string custom_cut,
		std::vector<double> custom_cut_hyps, std::string custom_rad, std::vector<double> custom_rad_hyps );


	int UpdateModel();


	// Computes the local uncertainties, and SOR / DTC in builds with their switches, unless already done for this snapshot
	int PredictUncertainties();


	// Prints one line for an ML step, or the first block of a reference step (only for CP2k as host)
	void PrintStepMessage( bool ml_step );


	// env_ids: atoms whose environments are added, one list per kernel. NULL adds all environments
	int AddTrainingStructure( CPKSnapshot_XFlare *pfs, const std::vector<std::vector<int> > *env_ids );


	int AddEnvironments( /*Structure*/ void *str, const std::vector<std::vector<int> > *env_ids );


	int UpdateRestartFile( CPKSnapshot_XFlare *pfs );


	int WriteStructureToArchive( const CPKSnapshot_XFlare *snap );


	// One single-atom frame per species, only if the host has set the isolated-atom energies
	void WriteIsolatedAtomsToArchive( FILE *a ) const;


	// ref_id: stable training frame ID, written as "ref_index". new_file: start s without a backup
	int WriteStructureToRestart( const CPKSnapshot_XFlare *snap, int ref_id, const char *s, const bool new_file = false );


	int ExportClusters( const CPKSnapshot_XFlare *snap, const char *s, const bool new_file = false );


	int WriteNewRestart();


	int BuildCutoffMatrix( int mode, const std::vector<double> & values, CPKLAMatrixD & cutoffs, std::string & err ) const;


	void PrintCutoffMatrix( const CPKLAMatrixD & cutoffs ) const;


	void PrintNBasRad( const std::vector<int> & nbas_rad ) const;


	void PrintCURTypeCaps() const;


	// Structure of the preview snapshot for the memory estimate, to be deleted by the caller.
	// NULL without a preview snapshot, or without its positions or cell vectors
	CXF_Structure* BuildPreviewStructure() const;


	// Peak memory in bytes with n_strucs reference frames like pstr (frame_cap + frame_buffer)
	double EstimateMaxMemory( const CXF_Structure *pstr, int n_strucs ) const;


	// The frame cap for max_memory GiB, with room for frame_buffer more frames; below 2 = not enough memory
	int FrameCapFromMemory( const CXF_Structure *pstr, double max_memory ) const;


	int ReadRestartFile();


	// Returns PK_ERR_END_OF_FILE after the last frame. ref_id is -1 without a "ref_index" tag
	int ReadRestartFrame( FILE *a, CPKSnapshot_XFlare *snap, int & ref_id );


	// Hyperparameters, energy offset, counters and the history frames, everything the restart frames do not hold
	int WriteStateFile();


	// The <State> section if the state file fits the restored frames, else NULL (with a warning).
	// `pdb` receives the database that owns the section
	CPKDatabaseSection* ReadStateFile( CPKDatabase *& pdb, const std::vector<CPKSnapshot_XFlare*> & snaparr, int ref_id_last );


	// Applies a state section from ReadStateFile() to the restored model, part by part
	void RestoreState( CPKDatabaseSection *ps );


	// Warns if the stored settings of a kernel differ from the input; changes nothing
	void CheckKernelFingerprint( CPKDatabaseSection *pk, int ikernel );


	// Warns if the stored ZBL settings differ from the input; changes nothing
	void CheckZBLSettings( CPKDatabaseSection *ps );


	// Uses the adapted ZBL bond lengths of the earlier run, so a restart does not adapt to its own first frame
	void RestoreZBLBondLengths( CPKDatabaseSection *ps );


	// On a restart, the preview snapshot gets the closest distances of the earlier run's first frame from the
	// state file, before the Agnesi r0 and the ZBL bond lengths are adapted to them
	void RestorePreviewClosestDistances();


	// Prints the ZBL cutoffs in use: the adapted bond lengths times alpha
	void PrintZBLCutoffs();


	int SetHyperparameters( const std::vector<double> & hyps );


	#ifdef UNUSED_CODE
		int Scan_Hyperparameters( CPKSnapshot_XFlare *snap );
	#endif


	int Optimize_Hyperparameters_LBFGS( int nsteps, double thresh, double trust_radius );


	int HostKernelSet();


	CPKLAMatrixD PrepareAgnesiR0Matrix(
		const CPKLAMatrixD *p_manual_rmin,
		const CPKLAMatrixD *p_manual_r0,
		const CPKLAMatrixD & cutoffs,
		const std::vector<int> & nbas_rad,
		double agnesi_p,
		double agnesi_q,
		CutoffType cutoff_function,
		const std::vector<double> & cutoff_hyps
	);


	/***************************************************************************/


	// Units and noise
	double m_fUnitFactor;
	double m_fNoiseEnergy;
	double m_fNoiseForce;
	double m_fNoiseStress;

	// Reference energy offset
	bool m_bReferenceEnergyOffsetSet;
	double m_fReferenceEnergyOffset;

	// Largest cutoff over all descriptors
	double m_fMaxCutoff;

	// High-error environments
	int m_iHighErrorEnvs;
	double m_fThresholdError;

	// Reference calculation trigger
	int m_iHistoryRef;
	int m_iInitialRef;
	double m_fThresholdRef;
	double m_fIntervalRef;
	double m_fRMScaledLocalExponent;

	// Per-kernel settings, one entry per <Kernel>
	std::vector<int> m_iaMaxNEnvs;
	std::vector<int> m_iaCURBuffer;
	std::vector<int> m_iaAvgEnvPerType;
	std::vector<int> m_iaMinEnvPerType;
	std::vector<double> m_faThresholdEnv;
	std::vector<CPKXFlareKernelFingerprint> m_oaKernelFingerprints;

	// Solver
	int m_iSolverMethod;

	// Sparsification
	bool m_bCUR;
	bool m_bCURSeqScores;
	int m_iCURMethod;

	// Frame cap
	int m_iFrameCap;       // Maximum number of reference frames kept (0 = no cap)
	int m_iFrameBuffer;    // Frames above m_iFrameCap that trigger a pass
	int m_iFrameCapMethod; // XFLARE_FRAME_CAP_*
	int m_iFrameCapRoot;   // Root n of the scaled_local frame score

	// Hyperparameter optimization
	std::vector<int> m_iaOptimizeHyps; // Reference step counts after which to optimize, ascending
	int m_iRefSteps;                   // TrainOnSnapshot() calls so far

	// Training structures and output files
	std::vector<CPKSnapshot_XFlare*> m_oaTrainingStructures;
	std::string m_sRestartFileName;

	double m_fArchiveEnergyFactor;   // kJ mol^-1 --> archive_unit
	std::string m_sArchiveUnit;      // "kJ", "kcal" or "eV", as stored in the state file
	std::string m_sArchiveUnitLast;  // Unit of the earlier structures.xyz, empty if unknown

	std::string m_sArchiveFileName;
	std::string m_sClustersFileName;
	std::string m_sStatisticsFileName;
	std::string m_sStateFileName;

	bool m_bWriteStatisticsFile;
	FILE *m_pStatisticsFile;

	bool m_bWriteArchive;
	bool m_bArchiveStarted;

	bool m_bRestartStarted;

	bool m_bWriteClusters;
	bool m_bClustersStarted;

	bool m_bStateStarted;
	bool m_bStateOutdated; // ML steps since the last write, ReleaseModel() writes the state again

	CPKXFlareTrigger *m_pTrigger;
	std::vector<CPKXFlareSelector*> m_oaSelectors; // One per kernel

	// The last ref_history + 1 reference frames, from which the restart rebuilds the trigger and selector histories
	CPKRingBuffer<CPKXFlareHistoryFrame> m_oaHistoryFrames;

	bool m_bHostKernelSet;

	// Timings from last frame
	double m_fLast_t_load;
	double m_fLast_t_predict;
	double m_fLast_t_train;

	// Scalar uncertainties and errors from last frame
	double m_fLast_unc_maxloc;
	double m_fLast_err_mae;
	double m_fLast_err_rmse;
	double m_fLast_err_max;
	double m_fLast_err_rmse_s;  // -1 without a stress error, m_fLast_err_delta_p is then 0
	double m_fLast_err_delta_p;

	double m_fLast_est_rmse;    // The trigger's estimate of the force RMSE, -1 without one for this snapshot

	// False after a reference step: the next ML step message then starts with a blank line
	bool m_bLastStepML;

	// Steps of this run (without those before a restart), for the summary at the end
	int m_iRunStepsML;
	int m_iRunStepsRef;

	// If false, always do ML steps, even if uncertain
	bool m_bTrain;

	// Exclude restart from timing measurement
	bool m_bTimingNoRestart;

	bool m_bBranchLoadFast;
	bool m_bBranchPredMeanFast;
	bool m_bBranchPredVarFast;
	bool m_bBranchTrainFast;

	bool m_bZBLRepulsion;
	double m_fZBLAlpha;
	bool m_bZBLExportPotential;
	std::vector<double> m_faZBLBondLengths; // Adapted bond lengths before alpha, n x n row-major
	std::vector<double> m_faClosestDistances; // Closest species pair distances of the first frame, n x n row-major

	bool m_bExportRadialBasis;

	CPKLAMatrixD m_mZBLManualBondLengths; // Input bond lengths per species pair before alpha: -1 automatic, 0 off

	// PIMPL idiom
	CPKModel_XFlare_Implementation *m_pImpl;
};



#endif


