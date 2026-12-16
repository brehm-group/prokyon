/*######################################################################
######               _____   _       ___    _____   _____         ######
######              |  ___| | |     / _ \  | ___ \ |  ___|        ######
######       __  __ | |_    | |    / /_\ \ | |_/ / | |__          ######
######       \ \/ / |  _|   | |    |  _  | |    /  |  __|         ######
######        >  <  | |     | |__  | | | | | |\ \  | |___         ######
######       /_/\_\ \_|     \____| \_| |_/ \_| \_| \____/         ######
######                                                            ######
######         Machine Learning for Atomistic Simulation          ######
######         using Sparse Gaussian Process Regression           ######
######                                                            ######
######    (c) Omid Shayestehpour, Hossam Elgabarty,               ######
######        Robert Schade, Christian Dressler, Martin Brehm     ######
######        2024 - 2026                                         ######
######        Paderborn University, Germany                       ######
######                                                            ######
######    https://prokyon-lib.org/xflare                          ######
######                                                            ######
######    Free software under MIT license                         ######
######                                                            ######
######    This code is based on the original FLARE library        ######
######    from J. Vandermause and B. Kozinsky, see                ######
######                                                            ######
######      https://mir-group.github.io/flare/                    ######
######      Nat. Commun. 2022, 13(1), 5183.                       ######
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



class CXF_Structure {
public:

	/**
	Default structure constructor.
	*/
	explicit CXF_Structure( CPKInstance & inst );

	/**
	Basic structure constructor. Holds the cell, species, and positions of a
	periodic structure of atoms.

	@param cell 3x3 array whose columns are the Bravais lattice vectors of the
	periodic cell.
	@param species List of integers denoting the chemical species of each
	atom. Must lie between 0 and s-1 (inclusive), where s is the number of
	species in the system.
	@param positions Nx3 array of atomic coordinates.
	*/
	CXF_Structure( CPKInstance & inst, const CPKMatrix3 & cell, const std::vector<int> & species,
		const std::vector<CPKVector3> & positions );

	CXF_Structure( CPKInstance & inst, const CPKMatrix3 & cell, const std::vector<int> & species,
		const std::vector<CPKVector3> & positions, double cutoff, std::vector<CXF_Descriptor*> descriptor_calculators,
		const bool store_clusters = false );

	CXF_Structure( CPKInstance & inst, const std::vector<int> & species, const std::vector<CPKVector3> & positions );

	CXF_Structure( CPKInstance & inst, const std::vector<int> & species, const std::vector<CPKVector3> & positions,
		double cutoff, std::vector<CXF_Descriptor*> descriptor_calculators, const bool store_clusters = false );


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
	std::vector<int> m_neighbor_count;

	/** Cumulative neighbor count. The vector has length N+1, where N is the
	*  number of atoms in the structure, with first entry 0.
	*/
	std::vector<int> m_cumulative_neighbor_count;

	/** Species of each neighbor. The vector has length equal to the total
	* number of neighbors in the structure.
	*/
	std::vector<int> m_neighbor_species;

	/** ID of each neighbor, where the ID is determined by the initial order
	* of atoms used when the structure was constructed.
	*/
	std::vector<int> m_structure_indices;
	///@}

	/** @name The periodic box
	*/
	///@{
	CPKMatrix3 m_cell, m_cell_inverse;
	///@}

	/** @name Atom coordinates */
	///@{
	std::vector<CPKVector3> m_positions, m_wrapped_positions;
	CPKLAMatrixD m_relative_positions;
	///@}

	double m_cutoff, m_single_sweep_cutoff, m_volume;
	int m_sweep, m_n_neighbors;

	bool m_bPeriodic;

	/**
	* Species of each atom.
	*/
	std::vector<int> m_species;

	/**
	* Number of atoms in the structure.
	*/
	int m_noa;

	/** @name Descriptors */
	///@{
	std::vector<CXF_Descriptor*> m_descriptor_calculators;
	std::vector<CXF_DescriptorValues> m_descriptors;
	///@}

	/** @name Structure labels */
	///@{
	CPKLAVectorD m_energy, m_forces, m_stresses;
	///@}

	/** @name Mean and variance predictions */
	///@{
	CPKLAVectorD m_mean_efs, m_variance_efs;
	std::vector<CPKLAVectorD> /*mean_contributions,*/ m_local_uncertainties;
	///@}

	/** @name Kept kernel of the sparse set vs this structure (CXF_SparseGP::keep_kernel_mat()) */
	///@{
	// envs_struc of every kernel, stacked as the rows of Kuu
	CPKLAMatrixD m_kernel_mat;
	// The sparse set and hyperparameters it was computed with: cluster count and kernel hyperparameters per kernel
	std::vector<int> m_kernel_mat_n_sparse;
	std::vector<std::vector<double> > m_kernel_mat_hyps;
	///@}


	// Added by MB. Indexing: Var[ Kernel ][ ClusterNo ][ AtomIDs ]
	std::vector<std::vector<std::vector<int> > > m_iaaaClusters;

	// Fill m_iaaaClusters while computing the descriptors (write_clusters)
	bool m_bStoreClusters;

};



#endif


