#ifndef DESCRIPTOR_H
#define DESCRIPTOR_H

//#include "../../contrib/Eigen/Dense"
#include <vector>
#include "../../pk_linalg.h"


class Structure;
class DescriptorValues;



class Descriptor {
public:

	Descriptor();

	std::string descriptor_name;

	virtual DescriptorValues compute_struc( Structure & structure ) = 0;

	virtual ~Descriptor() = default;

	virtual void write_to_file( std::ofstream & coeff_file, int coeff_size );
};



// DescriptorValues holds the descriptor values for a single structure.
class DescriptorValues {
public:

	DescriptorValues();

	// Descriptor attributes.
	int n_descriptors, n_types, n_atoms;
	double volume;

	std::vector<CPKMatrixD> descriptors, neighbor_coordinates;

	std::vector<CPKVectorD> descriptor_norms, descriptor_force_dots, cutoff_values, cutoff_dervs;

#ifdef PK_FLARE_LOWMEM  
	CPKMatrixD single_bond_vals;
	CPKMatrixD single_bond_force_dervs;
	std::vector<int> descriptor_settings;
#else
	std::vector<CPKMatrixD> descriptor_force_dervs;
#endif
  
	//neighbor_counts: a vector on integers for each chemical species
	//std::vector<Eigen::VectorXi> neighbor_counts, cumulative_neighbor_counts, atom_indices, neighbor_indices;
	std::vector<std::vector<int> > neighbor_counts, cumulative_neighbor_counts, atom_indices, neighbor_indices;

	int n_clusters = 0;
	std::vector<int> n_clusters_by_type, cumulative_type_count, n_neighbors_by_type;

	double ReportMem( int depth=0 );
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

	double ReportMem( int depth=0 );
};



#endif
