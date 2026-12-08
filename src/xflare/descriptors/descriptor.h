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
######      Nat. Commun. 2022, 13(1), 5183.                       ######
######                                                            ######
######################################################################*/


//>>>HEADER


#ifndef INC__DESCRIPTOR_H
#define INC__DESCRIPTOR_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "../../core/pk_linalg.h"
#include "../../core/pk_model_xflare.h"

#include <vector>



// Default of m_bFastBranch in CXF_B1/B2/B3, the default of the "branch" key, for descriptors built directly (e.g. the unit tests)
#ifdef PK_NDP_FAST_BRANCH
	constexpr bool fast_branch_default = true;
#else
	constexpr bool fast_branch_default = false;
#endif



class CXF_Structure;
class CXF_DescriptorValues;



// Largest entry of a cutoff matrix. Returns 0 for an empty matrix.
double max_cutoff( const CPKLAMatrixD & cutoffs );



// Abort unless "cutoffs" is a valid per-type-pair cutoff matrix for n_species
// species: square, of the expected size, and with every entry finite and > 0.
void validate_cutoff_matrix( const CPKLAMatrixD & cutoffs, int n_species, const char *desc_name );



// Abort unless "nbas_rad" holds one radial basis size >= 1 for each of the n_species species.
void validate_nbas_rad( const std::vector<int> & nbas_rad, int n_species, const char *desc_name );






class CXF_Descriptor {
public:

	explicit CXF_Descriptor( CPKInstance & inst );

	virtual ~CXF_Descriptor() = default;

	virtual CXF_DescriptorValues compute_struc( CXF_Structure & structure ) = 0;

	virtual double max_cutoff() const = 0;

	virtual void write_to_file( std::ofstream & coeff_file, int coeff_size );


	#ifdef PK_XFLARE_LOWMEM

		virtual CPKLAMatrixD compute_force_dot(
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
			#else
				const CPKLAMatrixD & env_descriptors,
			#endif
			const CXF_DescriptorValues & desc, const int species
		) = 0;

		virtual CPKLAMatrixD compute_force_dervs(
			const CXF_DescriptorValues & desc, const int species
		) = 0;

	#endif


	/**************************************************/


	CPKInstance & m_IN;
	CPKLinAlg & m_LA;

	std::string m_descriptor_name;

	std::vector<double> m_radial_hyps;

};




// DescriptorValues holds the descriptor values for a single structure (i.e. MD frame).
class CXF_DescriptorValues {
public:

	CXF_DescriptorValues( CPKInstance & inst, CXF_Descriptor *desc );


	#if defined(PK_XFLARE_LOWPREC_DESC_VALS) || defined(PK_XFLARE_LOWPREC_FORCE_DERVS)
		// Abort if a 16 bit matrix holds Inf or NaN, i.e. a value beyond its range
		void CheckLowPrecRange( int kernel ) const;
	#endif

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		// Set the norms to those of the stored (rounded) rows; the normalized kernels assume k(a,a) = sigma^2
		void SetNormsFromStoredValues();
	#endif


	/*************************************************************/


	CPKInstance & m_IN;

	CXF_Descriptor *m_pDescriptor;

	// Descriptor attributes.
	int m_n_descriptors, m_n_types, m_n_atoms;
	int m_n_neighbor_total;
	double m_volume;

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		std::vector<CPKLAMatrixCustom<CPKCustomFloat_DescVals>> m_descriptors;
	#else
		std::vector<CPKLAMatrixD> m_descriptors;
	#endif

	std::vector<CPKLAMatrixD> m_neighbor_coordinates;

	std::vector<CPKLAVectorD> m_descriptor_norms, m_descriptor_force_dots, m_cutoff_values, m_cutoff_dervs;

	// For normalizing descriptors (B2_Norm), the divisor ||B|| used to normalize each stored descriptor.
	// This exists so that the on-demand force derivatives (compute_force_dervs / compute_force_dot)
	// reuse the norm made once in compute_struc, instead of recomputing it.
	std::vector<CPKLAVectorD> m_unnormalized_norms;


	#ifdef PK_XFLARE_LOWMEM

		CPKLAMatrixD m_single_bond_vals;
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			CPKLAMatrixCustom<CPKCustomFloat_ForceDervs> m_single_bond_force_dervs;
			CPKLAMatrixComplexCustom<CPKCustomFloat_ForceDervs> m_complex_single_bond_force_dervs;
		#else
			CPKLAMatrixD m_single_bond_force_dervs;
			CPKLAMatrixC m_complex_single_bond_force_dervs;
		#endif
		CPKLAMatrixC m_complex_single_bond_vals;

	#endif


	std::vector<int> m_descriptor_settings;

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
		std::vector<CPKLAMatrixCustom<CPKCustomFloat_ForceDervs>> m_descriptor_force_dervs;
	#else
		std::vector<CPKLAMatrixD> m_descriptor_force_dervs;
	#endif

	// neighbor_counts: a vector on integers for each chemical species
	std::vector<std::vector<int> > m_neighbor_counts, m_cumulative_neighbor_counts, m_atom_indices, m_neighbor_indices;

	int m_n_clusters;
	std::vector<int> m_n_clusters_by_type, m_cumulative_type_count, m_n_neighbors_by_type;
};




// ClusterDescriptor holds the descriptor values for a collection of clusters
// (excluding partial force derivatives).
class CXF_ClusterDescriptor {
public:

	explicit CXF_ClusterDescriptor( CPKInstance & inst );

	CXF_ClusterDescriptor( CPKInstance & inst, const CXF_DescriptorValues & structure );

	// Specify clusters of each type.
	CXF_ClusterDescriptor( CPKInstance & inst, const CXF_DescriptorValues & structure, const std::vector<std::vector<int> > & clusters );

	// Specify clusters of any type.
	CXF_ClusterDescriptor( CPKInstance & inst, const CXF_DescriptorValues & structure, const std::vector<int> & clusters );

	void initialize_cluster( int n_types, int n_descriptors );

	void add_clusters_by_type( const CXF_DescriptorValues & structure, const std::vector<std::vector<int> > & clusters );

	void add_clusters( const CXF_DescriptorValues & structure, const std::vector<int> & clusters );

	void add_all_clusters( const CXF_DescriptorValues & structure );


	/**************************************************/


	CPKInstance & m_IN;

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		std::vector<CPKLAMatrixCustom<CPKCustomFloat_DescVals>> m_descriptors;
	#else
		std::vector<CPKLAMatrixD> m_descriptors;
	#endif

	std::vector<CPKLAVectorD> m_descriptor_norms, m_cutoff_values;
	std::vector<int> m_n_clusters_by_type, m_cumulative_type_count;
	int m_n_descriptors, m_n_types;
	int m_n_clusters;

};




#endif
