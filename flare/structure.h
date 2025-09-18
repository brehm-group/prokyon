#ifndef STRUCTURE_H
#define STRUCTURE_H

#include "descriptors/descriptor.h"
#include <vector>
#include "../pk_linalg.h"
#include "../pk_math.h"



class Structure {
public:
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
	//CPKMatrixD cell, cell_transpose, cell_transpose_inverse, cell_dot, cell_dot_inverse;
	CPKMatrix3 cell, cell_inverse; //cell_transpose, cell_transpose_inverse, cell_dot, cell_dot_inverse;
	///@}

	/** @name Atom coordinates */
	///@{
	//CPKMatrixD positions, wrapped_positions, relative_positions;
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
		// Added by MB. Indexing: Var[ Kernel ][ ClusterNo ]< CentralAtomID, Arr[AtomIDs] >
		std::vector<std::vector<std::vector<int> > > m_iaaaClusters;
	#endif

	/**
	Default structure constructor.
	*/
	Structure();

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
	//Structure( const CPKMatrixD & cell, const std::vector<int> & species, const CPKMatrixD & positions );
	Structure( const CPKMatrix3 & cell, const std::vector<int> & species, const std::vector<CPKVector3> & positions );

	//Structure( const CPKMatrixD & cell, const std::vector<int> & species, const CPKMatrixD & positions, double cutoff, std::vector<Descriptor*> descriptor_calculators );
	Structure( const CPKMatrix3 & cell, const std::vector<int> & species, const std::vector<CPKVector3> & positions, double cutoff, std::vector<Descriptor*> descriptor_calculators );
	
	Structure( const std::vector<int> & species, const std::vector<CPKVector3> & positions );

	Structure( const std::vector<int> & species, const std::vector<CPKVector3> & positions, double cutoff, std::vector<Descriptor*> descriptor_calculators );

	std::vector<CPKVector3> wrap_positions();

	double get_single_sweep_cutoff();

	void compute_neighbors();

	void compute_descriptors();


	double ReportMem( int depth=0 );

};

#endif
