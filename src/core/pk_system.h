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
######        2024 - 2027                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software under MIT license                           ######
######                                                              ######
########################################################################*/


//>>>HEADER


#ifndef INC__PK_SYSTEM_H
#define INC__PK_SYSTEM_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_math.h"
#include "pk_instance.h"

#include <functional>
#include <map>
#include <utility>
#include <vector>




class CPKSystem;
class CPKZBLPotential;




class CPKSnapshot {

	friend class CPKSystem;
	friend class CPKModel_XFlare;
	friend class CPKSnapshot_XFlare;

public:

	virtual ~CPKSnapshot() {
	}


	CPKSnapshot() = delete;


	// Avoid copies: Delete copy constructor and assignment operator
	CPKSnapshot( const CPKSnapshot & ) = delete;
	CPKSnapshot & operator = ( const CPKSnapshot & ) = delete;


	int SetCellVectors( CPKVector3 a, CPKVector3 b, CPKVector3 c );


	void SetCellOrtho( double x, double y, double z );


	CPKVector3 WrapVector( CPKVector3 v ) const;


	CPKVector3 WrapVector_Positive( CPKVector3 v ) const;


	double Wrapped_Length( CPKVector3 v ) const {

		return WrapVector( v ).GetLength();
	}


	CPKVector3 Wrapped_Position( int i ) const {

		return WrapVector( m_vaPositions[ i ] );
	}


	double Wrapped_Distance( int i, int j ) const {

		return WrapVector( m_vaPositions[ i ] - m_vaPositions[ j ] ).GetLength();
	}


	int CalcForceDeviation( double & mae, double & rmse, double & max ) const;


	int CalcAtomForceDeviation( std::vector<double> & atomic ) const;


	// RMSE over the 9 components and signed pressure error (trace / 3), predicted - reference
	int CalcStressDeviation( double & rmse, double & delta_p ) const;


	// Step number for the messages: the host's one, or the running number (frame_index) if the host sent none
	int GetStepNumber() const {

		return (m_iHostStepNumber != -1) ? m_iHostStepNumber : m_iID+1;
	}


	// warn_close_pairs: warn about a pair below 0.8 times its ZBL cutoff (false for the frames restored on a restart)
	bool ComputeZBLForces( bool warn_close_pairs );


	bool ComputeClosestSpeciesDistance();


	// Unused
	//int GetHighErrorAtomIndices( std::vector<int> & indices, double threshold ) const;


	/***************************************************************/


	CPKInstance & m_IN;
	CPKSystem & m_SYS;

	int m_iID;

	std::vector<CPKVector3> m_vaPositions;         // In Angstrom
	std::vector<CPKVector3> m_vaReferenceForces;   // In kJ mol^-1 Angstrom^-1
	std::vector<CPKVector3> m_vaPredictedForces;   // In kJ mol^-1 Angstrom^-1
	std::vector<CPKVector3> m_vaZBLForces;         // In kJ mol^-1 Angstrom^-1

	double m_fReferenceEnergy;            // In kJ mol^-1
	double m_fPredictedEnergy;            // In kJ mol^-1

	std::vector<double> m_faRealForceError;  // In kJ mol^-1 Angstrom^-1

	CPKMatrix3 m_mReferenceStressTensor;     // In kJ mol^-1 Angstrom^-3
	CPKMatrix3 m_mPredictedStressTensor;     // In kJ mol^-1 Angstrom^-3

	bool m_bCellOrtho;
	CPKMatrix3 m_mCell;            // In Angstrom, cell vectors {a,b,c} are the *columns* of the matrix
	CPKMatrix3 m_mCellInverse;     // In Angstrom^-1

	std::string m_sComment;

	int m_iHostStepNumber;

	bool m_bPositionsSet;
	bool m_bCellSet;
	bool m_bRefEnergySet;
	bool m_bRefForcesSet;
	bool m_bRefStressTensorSet;
	bool m_bSnapshotLoaded;
	bool m_bSnapshotPredicted;
	bool m_bSnapshotKeptForTraining;

	double m_fZBLEnergy;         // Total ZBL energy in kJ mol^-1
	double m_fHighestZBLEnergy;  // Max ZBL energy in kJ mol^-1
	CPKMatrix3 m_mZBLVirial;     // W = sum r_ij F_ij = -dE/d(strain) of the ZBL pairs, in kJ mol^-1

	std::vector<std::vector<double>> m_faaClosestSpeciesDistance;


private:
	// Constructor is private: Only CPKModel-derived classes may construct Snapshots
	explicit CPKSnapshot( CPKSystem & sys );
};




class CPKSystem {
public:

	explicit CPKSystem( CPKInstance & inst ) : m_IN( inst ), m_iAtomCount( 0 ), m_iNSpecies( 0 ),
			m_bUnknownElements( false ), m_bPeriodicitySet( false ), m_pZBLEngine( NULL ) {
		m_iPeriodic[ 0 ] = 0;
		m_iPeriodic[ 1 ] = 0;
		m_iPeriodic[ 2 ] = 0;
	}


	~CPKSystem();


	// Avoid copies: Delete copy constructor and assignment operator
	CPKSystem( const CPKSystem & ) = delete;
	CPKSystem & operator = ( const CPKSystem & ) = delete;


	void SetAtomCount( int i ) {
		m_iAtomCount = i;
		m_iaAtomState.assign( i, 0 );
		m_faIsolatedAtomEnergy.clear();
	}


	int GetAtomCount() const {
		return m_iAtomCount;
	}


	void SetAtomLabels( std::vector<std::string> salabels ) {
		m_saLabels.assign( salabels.begin(), salabels.end() );
	}


	void BuildAtomTypes();


	void PrintTypeInfo() const;


	void SetPeriodicity( bool px, bool py, bool pz ) {
		m_iPeriodic[ 0 ] = px ? 1 : 0;
		m_iPeriodic[ 1 ] = py ? 1 : 0;
		m_iPeriodic[ 2 ] = pz ? 1 : 0;
	}


	void SetPeriodicity( bool p ) {
		m_iPeriodic[ 0 ] = p ? 1 : 0;
		m_iPeriodic[ 1 ] = p ? 1 : 0;
		m_iPeriodic[ 2 ] = p ? 1 : 0;
	}


	bool IsPeriodic() const {
		if ((m_iPeriodic[ 0 ] != 0) || (m_iPeriodic[ 1 ] != 0) || (m_iPeriodic[ 2 ] != 0))
			return true;
		else
			return false;
	}


	bool IsAtomFrozen( int idx ) const {
		return ((m_iaAtomState[ idx ] & 1) != 0);
	}


	int SetFrozenAtomList( std::vector<int> idx_frozen );


	int SetIsolatedAtomEnergies( const std::vector<double> & ener );


	bool CheckLabelsMatch( const std::vector<std::string> & labels ) const;

	int FindSpecies( std::string species ) const;


	/********************************************************************/


	CPKInstance & m_IN;

	int m_iAtomCount;

	std::vector<std::string> m_saLabels; // Label for each individual atom
	std::vector<int> m_iaType; // Species for each individual atom
	std::vector<std::string> m_saTypes; // Label for each species
	std::vector<int> m_iaTypeOrd; // Ordinal number for each species
	std::vector<int> m_iaAtomOrd; // Ordinal number for each individual atom
	std::vector<int> m_iaTypeCount; // Atom count per species
	std::vector<unsigned int> m_iaAtomState; // Bit field per atom. 1 = Frozen, 2 = ...
	std::vector<double> m_faIsolatedAtomEnergy; // In kJ mol^-1, for each individual atom. Empty if not set
	int m_iNSpecies; // Number of species
	bool m_bUnknownElements;

	int m_iPeriodic[ 3 ];
	bool m_bPeriodicitySet;

	CPKZBLPotential *m_pZBLEngine;
};





/***************************************************************************************
****                                                                                ****
****    Code to efficiently compute the Ziegler-Biersack-Littmark (ZBL)             ****
****    nuclear repulsion potential in both periodic and non-periodic               ****
****    boundary conditions, with a slow reference implementation for comparison    ****
****                                                                                ****
***************************************************************************************/




struct CPKZBLResult {

	double totalEnergy;          // Total ZBL energy [kJ mol^-1]
	double maxPairEnergy;        // Highest single-pair energy among evaluated pairs [kJ mol^-1]
	int    maxPairAtomI;         // First atom index of highest-energy pair (-1 if none)
	int    maxPairAtomJ;         // Second atom index of highest-energy pair (-1 if none)
	double maxPairDist;          // Distance of highest-energy pair [Angstrom]
	long long numEvaluatedPairs; // Number of active pairs inside cutoff
	int    numSkippedPairs;      // Number of pairs capped because r < rMin (energy > upper limit)
	double minSkippedDist;       // Shortest distance among capped pairs [Angstrom]
	int    minSkippedAtomI;      // First atom index of shortest capped pair (-1 if none)
	int    minSkippedAtomJ;      // Second atom index of shortest capped pair (-1 if none)
	bool   hasWarning;           // True if at least one pair was capped
	double minCutoffRatio;       // Smallest r / rCut among evaluated pairs (1 if none)
	int    minRatioAtomI;        // First atom index of that pair (-1 if none)
	int    minRatioAtomJ;        // Second atom index of that pair (-1 if none)
	double minRatioDist;         // Distance of that pair [Angstrom]

	CPKZBLResult()
		: totalEnergy( 0.0 ),
		  maxPairEnergy( 0.0 ),
		  maxPairAtomI( -1 ),
		  maxPairAtomJ( -1 ),
		  maxPairDist( 0.0 ),
		  numEvaluatedPairs( 0 ),
		  numSkippedPairs( 0 ),
		  minSkippedDist( 0.0 ),
		  minSkippedAtomI( -1 ),
		  minSkippedAtomJ( -1 ),
		  hasWarning( false ),
		  minCutoffRatio( 1.0 ),
		  minRatioAtomI( -1 ),
		  minRatioAtomJ( -1 ),
		  minRatioDist( 0.0 )
	{
	}
};





class CPKZBLPotential  {

public:


	enum ECutoffMode {
		CutoffByEnergy,
		CutoffByCovalentRadius
	};


	// --- Energy-threshold cutoff mode: V_bare(r_cut) = energyThreshold ---
	// energyThreshold : pair cutoff criterion [kJ mol^-1]
	// maxPairEnergy   : upper-energy safeguard V_smooth(r_min) = maxPairEnergy [kJ mol^-1]
	//                   (set <= 0.0 to disable the energy cap; a 1e-10 A distance floor still applies)
	// polyOrder       : MACE smooth polynomial envelope order p >= 1 (default 5)
	explicit CPKZBLPotential(
		CPKInstance & inst,
		double energyThreshold = 1.0,
		double maxPairEnergy = 1.0e6,
		int polyOrder = 5 );


	CPKZBLPotential(
		CPKInstance & inst,
		const std::vector<int> & atom_species,
		const std::vector<int> & species_ord,
		double energyThreshold = 1.0,
		double maxPairEnergy = 1.0e6,
		int polyOrder = 5 );


	CPKZBLPotential(
		CPKInstance & inst,
		const CPKLAMatrixD & bondlenmatrix,
		 double maxPairEnergy = 1.0e6,
		int polyOrder = 5 );


	CPKZBLPotential(
		CPKInstance & inst,
		const std::vector<int> & atom_species,
		const std::vector<int> & species_ord,
		const CPKLAMatrixD & bondlenmatrix,
		double maxPairEnergy = 1.0e6,
		int polyOrder = 5 );


	// Switch cutoff mode or update parameters (automatically rebuilds cached pair table if species are set).
	void SetEnergyCutoffMode( double energyThreshold = 1.0 );


	void SetBondLenMatrix( const CPKLAMatrixD & bondlenmatrix );


	// Precomputes compact species indices and the symmetric (typeA, typeB) pair parameter cache.
	// Atomic number Z = 0 is treated as a non-interacting dummy atom; Z < 0 throws.
	void SetAtomSpecies( const std::vector<int> & atom_species, const std::vector<int> & species_ord );


	// Fast OpenMP cell-list evaluator for 3D periodic cells (handles unwrapped coords and
	// arbitrarily small or skewed triclinic cells via exact multi-image subcell shifts).
	// Overwrites forces and virial (FLARE C++/LAMMPS sign: W_ab = +sum r_ij,a * F_ij,b).
	CPKZBLResult EvaluatePeriodic(
		const std::vector<CPKVector3> & coords,
		const CPKMatrix3 & cell,
		const CPKMatrix3 & invCell,
		std::vector<CPKVector3> & forces,
		CPKMatrix3 & virial ) const;


	// Simple double-loop reference evaluator for 3D periodic cells (for verification).
	CPKZBLResult EvaluatePeriodicReference(
		const std::vector<CPKVector3> & coords,
		const CPKMatrix3 & cell,
		const CPKMatrix3 & invCell,
		std::vector<CPKVector3> & forces,
		CPKMatrix3 & virial ) const;


	// Fast OpenMP cell-list evaluator for non-periodic systems.
	CPKZBLResult EvaluateNonPeriodic(
		const std::vector<CPKVector3> & coords,
		std::vector<CPKVector3> & forces,
		CPKMatrix3 & virial) const;


	// Simple double-loop reference evaluator for non-periodic systems (for verification).
	CPKZBLResult EvaluateNonPeriodicReference(
		const std::vector<CPKVector3> & coords,
		std::vector<CPKVector3> & forces,
		CPKMatrix3 & virial ) const;


	std::vector<std::pair<double,double>> ExportPotentialGrid(
		int spc1, int spc2, double rmin, double rmax, int npoints ) const;


	// Inspection helpers

	ECutoffMode GetCutoffMode() const {
		return m_CutoffMode;
	}


	double GetMaxCutoff() const {
		return m_MaxRCut;
	}


	double GetEnergyThreshold() const {
		return m_EnergyThreshold;
	}


	double GetMaxPairEnergy() const {
		return m_MaxPairEnergy;
	}


	int GetPolyOrder() const {
		return m_PolyOrder;
	}


	int GetNumAtoms() const {
		return (int)m_AtomTypes.size();
	}


	int GetNumSpecies() const {
		return m_NumSpecies;
	}


	// Returns cached rCut or rMin for a pair of atomic numbers present in the system (0.0 if absent/Z=0).
	double GetPairCutoff( int zA, int zB ) const;


	double GetPairMinDistance( int zA, int zB ) const;


private:

	struct SPairParams {

		double kCoulomb; // k_e * Z_A * Z_B [kJ mol^-1 Angstrom]
		double invA;     // 1.0 / a_AB      [Angstrom^-1]
		double rCut;     // cutoff radius   [Angstrom]
		double rCutSq;   // rCut^2          [Angstrom^2]
		double invRCut;  // 1.0 / rCut      [Angstrom^-1]
		double rMin;     // safeguard min r [Angstrom]
		double rMinSq;   // rMin^2          [Angstrom^2]
		double eMin;     // V(rMin)         [kJ mol^-1]
		double dVdrMin;  // dV/dr at rMin   [kJ mol^-1 Angstrom^-1], continued linearly below rMin
		bool   active;   // false if Z_A == 0 or Z_B == 0 or the bond length is 0

		SPairParams()
			: kCoulomb( 0.0 ), invA( 0.0 ), rCut( 0.0 ), rCutSq( 0.0 ),
			  invRCut( 0.0 ), rMin( 0.0 ), rMinSq( 0.0 ), eMin( 0.0 ), dVdrMin( 0.0 ), active( false )
		{
		}
	};


	void InitPolyCoeffs();


	void RebuildPairTable();


	SPairParams BuildPairParams( int spcA, int spcB, int zA, int zB ) const;


	static double IntPow( double base, int exp );


	static double EvaluateBareEnergy( double kCoulomb, double invA, double r );


	double EvaluateSmoothEnergy( double kCoulomb, double invA, double rCut, double r ) const;


	double SolveCutoffRadius( double kCoulomb, double invA ) const;


	double SolveMinDistance( double kCoulomb, double invA, double rCut ) const;


	// Evaluates smoothed ZBL energy and forceScalar = -(dV/dr)/r for r < rCut (linear below rMin).
	void EvaluatePairKernel(
		const SPairParams & params,
		double r,
		double & pairEnergy,
		double & forceScalar ) const;


	/**********************************************************************************************/


	CPKInstance & m_IN;

	ECutoffMode   m_CutoffMode;
	double        m_EnergyThreshold;
	CPKLAMatrixD  m_mBondLenMatrix;
	double        m_MaxPairEnergy;
	int           m_PolyOrder;

	// Precomputed MACE polynomial envelope constants for order p
	double m_PolyC0;         // (p + 1)(p + 2) / 2
	double m_PolyC1;         // p(p + 2)
	double m_PolyC2;         // p(p + 1) / 2
	double m_PolyDerivCoeff; // p(p + 1)(p + 2) / 2

	int m_NumSpecies;
	double m_MaxRCut;
	std::map<int, int>       m_SpeciesToType; // atomic number Z -> compact type index
	std::vector<int>         m_TypeToZ;       // compact type index -> atomic number Z
	std::vector<int>         m_AtomTypes;     // atom index -> compact type index
	std::vector<SPairParams> m_PairTable;     // flattened [typeA * m_NumSpecies + typeB]

};







// Copied to tests/xflare/test_zbl_random.cpp
#if 0

bool RunZBLRandomTest(
	CPKInstance & inst,
	int numTrials = 20,
	unsigned int seed = 42,
	int maxFDAtoms = 5,
	bool verbose = true
);

#endif




/***************************************************************************************
****                                                                                ****
****    Short self-contained code to find the closest distance for each             ****
****    pair of species in a snapshot, both in the periodic and non-periodic        ****
****    case. Can be e.g. used to tune the ZBL or Agnesi matrix elements.           ****
****                                                                                ****
***************************************************************************************/


// Non-periodic case: returns n_species x n_species symmetric distance matrix.
// Entries with no distinct atom pair (empty species or single-atom self-pair) are -1.0.
std::vector<std::vector<double>> computeClosestSpeciesDistancesNonPeriodic(
	const std::vector<CPKVector3> & coords, const std::vector<int> & species, int n_species );


// 3D periodic case (general triclinic cell; columns of 'cell' are A, B, C).
// Input coordinates are Cartesian and may be unwrapped outside the primary cell.
// Entries with no distinct atom pair (empty species or single-atom self-pair) are -1.0.
std::vector<std::vector<double>> computeClosestSpeciesDistancesPeriodic(
	const std::vector<CPKVector3> & coords, const std::vector<int> & species,
	int n_species, const CPKMatrix3 & cell, const CPKMatrix3 & inv_cell );





#endif



