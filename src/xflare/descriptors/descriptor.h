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
######    (c) Hossam Elgabarty, Omid Shayestehpour,               ######
######        Robert Schade, Martin Brehm                         ######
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
######      Nat. Commun. 2022, 13.1, 5183                         ######
######                                                            ######
######################################################################*/


//>>>HEADER


#ifndef INC__DESCRIPTOR_H
#define INC__DESCRIPTOR_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "../../core/pk_linalg.h"

#include <vector>


class Structure;
class DescriptorValues;



// Largest entry of a cutoff matrix. Returns 0 for an empty matrix.
double max_cutoff( const CPKMatrixD & cutoffs );



// Abort unless "cutoffs" is a valid per-type-pair cutoff matrix for n_species
// species: square, of the expected size, and with every entry finite and > 0.
void validate_cutoff_matrix( const CPKMatrixD & cutoffs, int n_species, const char *desc_name );



#if defined(PK_XFLARE_LOWMEM) && defined(LOWMEM_MATRIX)
	extern int g_iLowMemMaxLocal;
#endif




class Descriptor {
public:

	explicit Descriptor( CPKInstance & inst );

	virtual ~Descriptor() = default;

	std::string descriptor_name;

	std::vector<double> radial_hyps;

	virtual DescriptorValues compute_struc( Structure & structure ) = 0;

	virtual double max_cutoff() const = 0;

	virtual void write_to_file( std::ofstream & coeff_file, int coeff_size );

#ifdef PK_XFLARE_LOWMEM
	virtual CPKMatrixD compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) = 0;

	virtual CPKMatrixD compute_force_dervs(
		const DescriptorValues & desc, const int species
	) = 0;
#endif


	/**************************************************/


	CPKInstance & m_IN;
	CPKLinAlg & m_LA;

};




// DescriptorValues holds the descriptor values for a single structure (i.e. MD frame).
class DescriptorValues {
public:

	DescriptorValues( CPKInstance & inst, Descriptor *desc );


	/*************************************************************/


	CPKInstance & m_IN;

	Descriptor *m_pDescriptor;

	// Descriptor attributes.
	int n_descriptors, n_types, n_atoms;
	int n_neighbor_total;
	double volume;

	std::vector<CPKMatrixD> descriptors, neighbor_coordinates;

	std::vector<CPKVectorD> descriptor_norms, descriptor_force_dots, cutoff_values, cutoff_dervs;

	// For normalizing descriptors (B2_Norm), the divisor ||B|| used to normalize each stored descriptor.
	// This exists so that the on-demand force derivatives (compute_force_dervs / compute_force_dot)
	// reuse the norm made once in compute_struc, instead of recomputing it.
	std::vector<CPKVectorD> unnormalized_norms;

#ifdef PK_XFLARE_LOWMEM
	CPKMatrixD single_bond_vals;
	CPKMatrixD single_bond_force_dervs;
	CPKMatrixC complex_single_bond_vals;
	CPKMatrixC complex_single_bond_force_dervs;
	std::vector<int> descriptor_settings;
#endif

	std::vector<CPKMatrixD> descriptor_force_dervs;

	// neighbor_counts: a vector on integers for each chemical species
	std::vector<std::vector<int> > neighbor_counts, cumulative_neighbor_counts, atom_indices, neighbor_indices;

	int n_clusters = 0;
	std::vector<int> n_clusters_by_type, cumulative_type_count, n_neighbors_by_type;
};




// ClusterDescriptor holds the descriptor values for a collection of clusters
// (excluding partial force derivatives).
class ClusterDescriptor {
public:

	explicit ClusterDescriptor( CPKInstance & inst );

	ClusterDescriptor( CPKInstance & inst, const DescriptorValues & structure );

	// Specify clusters of each type.
	ClusterDescriptor( CPKInstance & inst, const DescriptorValues & structure, const std::vector<std::vector<int> > & clusters );

	// Specify clusters of any type.
	ClusterDescriptor( CPKInstance & inst, const DescriptorValues & structure, const std::vector<int> & clusters );

	void initialize_cluster( int n_types, int n_descriptors );

	void add_clusters_by_type( const DescriptorValues & structure, const std::vector<std::vector<int> > & clusters );

	void add_clusters( const DescriptorValues & structure, const std::vector<int> & clusters );

	void add_all_clusters( const DescriptorValues & structure );


	/**************************************************/

	CPKInstance & m_IN;

	std::vector<CPKMatrixD> descriptors;
	std::vector<CPKVectorD> descriptor_norms, cutoff_values;
	std::vector<int> n_clusters_by_type, cumulative_type_count;
	int n_descriptors, n_types;
	int n_clusters = 0;

};




#endif
