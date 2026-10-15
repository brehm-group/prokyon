#ifndef DESCRIPTOR_H
#define DESCRIPTOR_H

#include <vector>
#include "../../core/pk_linalg.h"


class Structure;
class DescriptorValues;



// Largest entry of a cutoff matrix. Returns 0 for an empty matrix.
double max_cutoff( const CPKMatrixD & cutoffs );



// Abort unless "cutoffs" is a valid per-type-pair cutoff matrix for n_species
// species: square, of the expected size, and with every entry finite and > 0.
void validate_cutoff_matrix( const CPKMatrixD & cutoffs, int n_species, const char *desc_name );



#if defined(PK_FLARE_LOWMEM) && defined(LOWMEM_MATRIX)
	extern int g_iLowMemMaxLocal;
#endif



class Descriptor {
public:

	Descriptor();

	std::string descriptor_name;

	std::vector<double> radial_hyps;

	virtual DescriptorValues compute_struc( Structure & structure ) = 0;

	virtual double max_cutoff() const = 0;

	virtual ~Descriptor() = default;

	virtual void write_to_file( std::ofstream & coeff_file, int coeff_size );

#ifdef PK_FLARE_LOWMEM
	virtual CPKMatrixD compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	) = 0;
	virtual CPKMatrixD compute_force_dervs(
		const DescriptorValues & desc, const int species
	) = 0;
#endif
};



// DescriptorValues holds the descriptor values for a single structure (i.e. MD frame).
class DescriptorValues {
public:

	DescriptorValues( Descriptor *desc );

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

#ifdef PK_FLARE_LOWMEM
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

	Descriptor *m_pDescriptor;
};




// ClusterDescriptor holds the descriptor values for a collection of clusters
// (excluding partial force derivatives).
class ClusterDescriptor {
public:

	ClusterDescriptor();

	ClusterDescriptor( const DescriptorValues & structure );

	// Specify clusters of each type.
	ClusterDescriptor( const DescriptorValues & structure, const std::vector<std::vector<int> > & clusters );

	// Specify clusters of any type.
	ClusterDescriptor( const DescriptorValues & structure, const std::vector<int> & clusters );

	std::vector<CPKMatrixD> descriptors;
	std::vector<CPKVectorD> descriptor_norms, cutoff_values;
	std::vector<int> n_clusters_by_type, cumulative_type_count;
	int n_descriptors, n_types;
	int n_clusters = 0;

	void initialize_cluster( int n_types, int n_descriptors );

	void add_clusters_by_type( const DescriptorValues & structure, const std::vector<std::vector<int> > & clusters );

	void add_clusters( const DescriptorValues & structure, const std::vector<int> & clusters );

	void add_all_clusters( const DescriptorValues & structure );
};



#endif
