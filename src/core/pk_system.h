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


#ifndef INC__PK_SYSTEM_H
#define INC__PK_SYSTEM_H

// This file must always be the first include
#include "../pk_config.h"

#include "pk_math.h"
#include "pk_instance.h"

#include <vector>




class CPKSystem;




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


	void SetCellVectors( CPKVector3 a, CPKVector3 b, CPKVector3 c );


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

	
	// Unused
	//int GetHighErrorAtomIndices( std::vector<int> & indices, double threshold ) const;


	/***************************************************************/


	CPKInstance & m_IN;
	CPKSystem & m_SYS;

	int m_iID;

	std::vector<CPKVector3> m_vaPositions;         // In Angstrom
	std::vector<CPKVector3> m_vaReferenceForces;   // In kJ mol^-1 Angstrom^-1
	std::vector<CPKVector3> m_vaPredictedForces;   // In kJ mol^-1 Angstrom^-1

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


private:
	// Constructor is private: Only CPKModel-derived classes may construct Snapshots
	explicit CPKSnapshot( CPKSystem & sys );
};




class CPKSystem {
public:

	explicit CPKSystem( CPKInstance & inst ) : m_IN( inst ), m_iAtomCount( 0 ), m_iNSpecies( 0 ),
			m_bPeriodicitySet( false ) {
		m_iPeriodic[ 0 ] = 0;
		m_iPeriodic[ 1 ] = 0;
		m_iPeriodic[ 2 ] = 0;
	}

	
	~CPKSystem() {
	}


	// Avoid copies: Delete copy constructor and assignment operator
	CPKSystem( const CPKSystem & ) = delete;
	CPKSystem & operator = ( const CPKSystem & ) = delete;


	void SetAtomCount( int i ) {
		m_iAtomCount = i;
		m_iaAtomState.assign( i, 0 );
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


	bool CheckLabelsMatch( const std::vector<std::string> & labels ) const;


	/********************************************************************/


	CPKInstance & m_IN;

	int m_iAtomCount;

	std::vector<std::string> m_saLabels;
	std::vector<int> m_iaType;
	std::vector<std::string> m_saTypes;
	std::vector<int> m_iaTypeOrd;
	std::vector<int> m_iaTypeCount;
	std::vector<unsigned int> m_iaAtomState; // Bitfield per atom. 1 = Frozen, 2 = ...
	int m_iNSpecies;

	int m_iPeriodic[ 3 ];
	bool m_bPeriodicitySet;
};




#endif



