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


#ifndef INC__ML_H
#define INC__ML_H


#include "../core/pk_tools.h"
#include "../core/pk_math.h"
#include "../core/pk_linalg.h"
#include "../core/pk_instance.h"

#include <cstdio>

#include <vector>
#include <string>



class CXF_SparseGP;
class CXF_Kernel;
class CXF_Structure;
class CXF_Descriptor;

class CSnapshot;
class CSystem;
class CMLModel;



bool SkipXYZ( FILE *f );



#define XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT     1
#define XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM 2
#define XFLARE_KERNEL_SQUARED_EXPONENTIAL        3



#define XFLARE_DESCRIPTOR_B1 1
#define XFLARE_DESCRIPTOR_B2 2
#define XFLARE_DESCRIPTOR_B2_SIMPLE 3
#define XFLARE_DESCRIPTOR_B2_NORM 4
#define XFLARE_DESCRIPTOR_B3 5
#define XFLARE_DESCRIPTOR_TWOBODY 6
#define XFLARE_DESCRIPTOR_THREEBODY 7
#define XFLARE_DESCRIPTOR_THREEBODY_WIDE 8
#define XFLARE_DESCRIPTOR_FOURBODY 9



// How the per-type-pair cutoff matrix is built from the values given on the
// command line. Element (i, j) of the matrix is the cutoff for a central atom
// of species i and a neighbor of species j.
#define XFLARE_CUTOFF_MODE_UNIFORM           1  // One value for every pair.
#define XFLARE_CUTOFF_MODE_PER_PAIR          2  // Symmetric; n*(n+1)/2 values, upper triangle incl. diagonal.
#define XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE  3  // n values c_i, matrix(i, j) = c_i (every column identical).
#define XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE 4  // n values c_j, matrix(i, j) = c_j (every row identical).



class CSnapshot {
public:

	CSnapshot( CPKInstance & inst, CSystem *sys ) : m_IN( inst ), m_pSystem(sys), m_pStructure(NULL), m_fDFTEnergy(0),
		m_fMLEnergy(0), m_bHaveEnergy(false), m_iID(0) {
	}


	~CSnapshot();

	bool ReadXYZ( FILE *f, bool force=false, bool restart=false );

	void CalcForceDeviation( double & mae, double & rmse, double & max );

	void CalcAtomForceDeviation( std::vector<double> & atomic );

	void GetHighErrorAtomIndices( std::vector<int> & indices, double threshold );

	void WritePDB( const char *s );

	void FreeData();

	int GetDescriptorCount( int kernel );


	CPKInstance & m_IN;

	CSystem *m_pSystem;
	/* CXF_Structure* */ void *m_pStructure;

	std::vector<CPKVector3> m_vaPositions;
	std::vector<CPKVector3> m_vaDFTForces;
	std::vector<CPKVector3> m_vaMLForces;

	std::vector<unsigned int> m_iaEnvsAdded;

	std::vector<double> m_faSOR;
	std::vector<double> m_faDTC;
	std::vector<double> m_faLoc;
	std::vector<std::vector<double> > m_faaLoc;

	//double m_fTimePredictMean;
	//double m_fTimePredictLoc;
	//double m_fTimePredictSOR;
	//double m_fTimePredictDTC;

	std::string m_sComment;

	double m_fDFTEnergy;
	double m_fDFTEnergy_Original;
	double m_fMLEnergy;
	bool m_bHaveEnergy;

	int m_iID;
};



class CSystem {
public:

	CSystem( CPKInstance & inst ) : m_IN( inst ), m_bPeriodic(false), m_iNOA(0), m_iNSpecies(0), m_fDFTEnergyOffset(0) {
	}

	~CSystem();

	void ReadTrajectory( const char *pos, const char *frc, const bool energies, const int start, const int steps, const int stride );

	void ShuffleFrames( unsigned long seed=0 );

	void BuildTypes( bool element=false );

	void PrintTypeInfo() const;

	void SetCell_Cubic( double f );

	CPKVector3 WrapVector( CPKVector3 v ) const;


	CPKInstance & m_IN;

	std::vector<CSnapshot*> m_oaSnapshots;

	std::vector<std::string> m_saLabels;
	std::vector<int> m_iaType;
	std::vector<std::string> m_saTypes;
	std::vector<int> m_iaTypeCount;

	CPKMatrix3 m_mCell;
	CPKMatrix3 m_mCellInverse;

	bool m_bPeriodic;

	double m_fForceUnit;

	int m_iNOA;
	int m_iNSpecies;

	double m_fDFTEnergyOffset;
};




class CMLModel {
public:

	CMLModel( CPKInstance & inst, CSystem *sys ) : m_IN( inst ), m_pSGPModel(NULL), m_pSystem(sys), m_fMaxCutoff(0), m_fUnitFactor(1.0), m_bEnergy(false),
		m_bNewQR(false), m_bCUR(true), m_bCURSeqScores(true), m_iCURMethod(1), m_iAvgEnvPerType(2000), m_iMinEnvPerType(500) {
	}

	~CMLModel();


	// hyp_2 is the exponent for the dot product kernels and the length scale for the squared exponential.
	void AddKernel( int id, double sigma, double hyp_2 ) {
		m_oaKernelList.push_back( std::pair<int,std::vector<double> >( id, std::vector<double>() ) );
		m_oaKernelList.back().second.push_back( sigma );
		m_oaKernelList.back().second.push_back( hyp_2 );
	}


	// ICM variant: the trailing values are the off-diagonal coregionalization coefficients,
	// in the order ( 0,1 ), ( 0,2 ), ... ( 0,n-1 ), ( 1,2 ), ... ( n-2,n-1 ). An empty list
	// leaves the coregionalization matrix as the identity.
	void AddKernel( int id, double sigma, double power, const std::vector<double> & icm_coeffs ) {
		m_oaKernelList.push_back( std::pair<int,std::vector<double> >( id, std::vector<double>() ) );
		m_oaKernelList.back().second.push_back( sigma );
		m_oaKernelList.back().second.push_back( power );
		for (int z = 0; z < (int)icm_coeffs.size(); z++)
			m_oaKernelList.back().second.push_back( icm_coeffs[ z ] );
	}


	void SetNoise( double noise_e, double noise_f, double noise_s ) {
		m_fNoiseEnergy = noise_e;
		m_fNoiseForce = noise_f;
		m_fNoiseStress = noise_s;
	}


	// Turn the values given on the command line into a cutoff matrix, according to the requested mode.
	// Returns false and error instead of aborting, so the caller can report the offending descriptor.
	// Must not be called before the trajectory has been read, since it needs the species count.
	bool BuildCutoffMatrix( int mode, const std::vector<double> & values, CPKLAMatrixD & cutoffs, std::string & err ) const;

	// Print a cutoff matrix labelled with the element names.
	void PrintCutoffMatrix( const CPKLAMatrixD & cutoffs ) const;


	// The matrix-taking overloads use the descriptors' per-type-pair cutoff
	// constructors; the scalar ones keep using the single-cutoff constructors.
	void AddDescriptor_B1( double cutoff, int n_rad );
	void AddDescriptor_B1( const CPKLAMatrixD & cutoffs, int n_rad );

	void AddDescriptor_B2( double cutoff, int n_rad, int l_max );
	void AddDescriptor_B2( const CPKLAMatrixD & cutoffs, int n_rad, int l_max );

	void AddDescriptor_B2_Simple( double cutoff, int n_rad, int l_max );
	void AddDescriptor_B2_Simple( const CPKLAMatrixD & cutoffs, int n_rad, int l_max );

	void AddDescriptor_B2_Norm( double cutoff, int n_rad, int l_max );
	void AddDescriptor_B2_Norm( const CPKLAMatrixD & cutoffs, int n_rad, int l_max );

	void AddDescriptor_B3( double cutoff, int n_rad, int l_max );
	void AddDescriptor_B3( const CPKLAMatrixD & cutoffs, int n_rad, int l_max );

	void AddDescriptor_TwoBody( double cutoff );

	void AddDescriptor_ThreeBody( double cutoff );

	void AddDescriptor_ThreeBody_Wide( double cutoff );

	void AddDescriptor_FourBody( double cutoff );

	void AddDescriptor_B2_Custom( double cutoff, int n_rad, int l_max, std::string custom_cut, std::vector<double> custom_cut_hyps, std::string custom_rad, std::vector<double> custom_rad_hyps );

	void Initialize();

	void AddTrainingStructure( CSnapshot *snap, const int nenvs=0, const std::vector<double> & threshold=std::vector<double>(), const int n_high_err=0, const double err_threshold=20.0 );

	void PrepareStructure( CSnapshot *snap );

	void PredictStructure( CSnapshot *snap, bool mean, bool local, bool sor, bool dtc );

	void UpdateModel();

	int GetNumEnvironments() const;

	void GetNumEnvironmentsBySpecies( std::vector<int> & res, int kernel=-1 ) const;

	void WriteStructureToRestart( const CSnapshot *snap, const bool new_restart = false );

	void WriteStructureToArchive( const CSnapshot *snap );

	void WriteNewRestart();

	void ReadRestartFile( const char *fname );

	void ExportClusters( const CSnapshot *snap, const char *s, const bool new_restart = false );

	void SetHyperparameters( const std::vector<double> & hyps );

	void Scan_Hyperparameters( CSnapshot *snap );

	void Optimize_Hyperparameters( int nsteps, double thresh, double trust_radius,
		const std::vector<double> *lower_bounds=NULL, const std::vector<double> *upper_bounds=NULL );

	void Optimize_Hyperparameters_LBFGS( int nsteps, double thresh, double trust_radius,
		const std::vector<double> *lower_bounds=NULL, const std::vector<double> *upper_bounds=NULL );

	void Optimize_Hyperparameters_CG( int nsteps, double thresh, double trust_radius,
		const std::vector<double> *lower_bounds=NULL, const std::vector<double> *upper_bounds=NULL );


	CPKInstance & m_IN;

	CXF_SparseGP *m_pSGPModel;
	CSystem *m_pSystem;

	double m_fMaxCutoff;

	std::vector<CXF_Descriptor*> m_oaDescriptors;
	std::vector<CXF_Kernel*> m_oaKernels;

	std::vector<CSnapshot*> m_oaTrainingStructures;

	bool m_bArchiveStarted;
	bool m_bRestartStarted;

	double m_fNoiseEnergy;
	double m_fNoiseForce;
	double m_fNoiseStress;

	double m_fUnitFactor;

	bool m_bEnergy;

	bool m_bNewQR;

	bool m_bCUR;
	bool m_bCURSeqScores;
	int m_iCURMethod;
	int m_iCURBuffer;
	int m_iAvgEnvPerType;
	int m_iMinEnvPerType;

	std::vector<std::pair<int,std::vector<double> > > m_oaKernelList;
};




#endif




