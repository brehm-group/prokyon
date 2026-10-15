/*######################################################################
######               _____   _       ___    _____   _____         ######
######              |  ___| | |     / _ \  | ___ \ |  ___|        ######
######       __  __ | |_    | |    / /_\ \ | |_/ / | |__          ######
######       \ \/ / |  _|   | |    |  _  | |    /  |  __|         ######
######        >  <  | |     | |__  | | | | | |\ \  | |___         ######
######       /_/\_\ \_|     \____| \_| |_/ \_| \_| \____/         ######
######                                                            ######
######         Machine Learning for Atomistic Simulation          ######
######              using Sparse Gaussian Processes               ######
######                                                            ######
######    (c) Hossam Elgabarty, Omid Shayestehpour,               ######
######        Robert Schade, Martin Brehm                         ######
######        2024 - 2026                                         ######
######        Paderborn University, Germany                       ######
######                                                            ######
######    https://prokyon-lib.org/                                ######
######                                                            ######
######    Free software under MIT license                         ######
######                                                            ######
######    This code is based on the original FLARE library        ######
######    from J. Vandermause and B. Kozinsky, see                ######
######                                                            ######
######      https://mir-group.github.io/flare/                    ######
######      Nat. Commun. 2022, 13.1, 5183                         ######
######                                                            ######
######################################################################*/


//>>>HEADER


#ifndef INC__STRUCTURE_H
#define INC__STRUCTURE_H


// This file must always be the first include
#include "../core/pk_global.h"


#include "descriptors/descriptor.h"

#include "../core/pk_instance.h"
#include "../core/pk_linalg.h"
#include "../core/pk_math.h"

#include <vector>



class Structure {
public:

	/**
	Default structure constructor.
	*/
	Structure( CPKInstance & inst );

	/**
	Basic structure constructor. Holds the cell, species, and positions of a
	periodic structure of atoms.

	@param cell 3x3 array whose rows are the Bravais lattice vectors of the
	periodic cell.
	@param species List of integers denoting the chemical species of each
	atom. Must lie between 0 and s-1 (inclusive), where s is the number of
	species in the system.
	@param positions Nx3 array of atomic coordinates.
	*/
	Structure( CPKInstance & inst, const CPKMatrix3 & cell, const std::vector<int> & species, const std::vector<CPKVector3> & positions );

	Structure( CPKInstance & inst, const CPKMatrix3 & cell, const std::vector<int> & species, const std::vector<CPKVector3> & positions, double cutoff, std::vector<Descriptor*> descriptor_calculators );

	Structure( CPKInstance & inst, const std::vector<int> & species, const std::vector<CPKVector3> & positions );

	Structure( CPKInstance & inst, const std::vector<int> & species, const std::vector<CPKVector3> & positions, double cutoff, std::vector<Descriptor*> descriptor_calculators );


	std::vector<CPKVector3> wrap_positions() const;

	double get_single_sweep_cutoff() const;

	void compute_neighbors();

	void compute_descriptors();


	/********************************************************************/


	CPKInstance & m_IN;
	CPKLinAlg & m_LA;


	/** @name Neighbor attributes
	*/
	///@{
	/** Neighbor count for each atom.
	*/
	std::vector<int> neighbor_count;

	/** Cumulative neighbor count. The vector has length N+1, where N is the
	*  number of atoms in the structure, with first entry 0.
	*/
	std::vector<int> cumulative_neighbor_count;

	/** Species of each neighbor. The vector has length equal to the total
	* number of neighbors in the structure.
	*/
	std::vector<int> neighbor_species;

	/** ID of each neighbor, where the ID is determined by the initial order
	* of atoms used when the structure was constructed.
	*/
	std::vector<int> structure_indices;
	///@}

	/** @name The periodic box
	*/
	///@{
	CPKMatrix3 cell, cell_inverse;
	///@}

	/** @name Atom coordinates */
	///@{
	std::vector<CPKVector3> positions, wrapped_positions;
	CPKMatrixD relative_positions;
	///@}

	double cutoff, single_sweep_cutoff, volume;
	int sweep, n_neighbors;

	bool m_bPeriodic;

	/**
	* Species of each atom.
	*/
	std::vector<int> species;

	/**
	* Number of atoms in the structure.
	*/
	int noa;

	/** @name Descriptors */
	///@{
	std::vector<Descriptor*> descriptor_calculators;
	std::vector<DescriptorValues> descriptors;
	///@}

	/** @name Structure labels */
	///@{
	CPKVectorD energy, forces, stresses;
	///@}

	/** @name Mean and variance predictions */
	///@{
	CPKVectorD mean_efs, variance_efs;
	std::vector<CPKVectorD> /*mean_contributions,*/ local_uncertainties;
	///@}

	#ifdef PK_STORE_CLUSTERS
		// Added by MB. Indexing: Var[ Kernel ][ ClusterNo ][ AtomIDs ]
		std::vector<std::vector<std::vector<int> > > m_iaaaClusters;
	#endif

};



#endif


