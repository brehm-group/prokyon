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


// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_XFLARE
#define PK_COMPILATION_LANG_CPP
#include "../../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE


#include "descriptor.h"
#include "../cutoffs.h"
#include "../radial.h"
#include "../structure.h"
#include "b2.h"

#include <cmath>
#include <iostream>




#ifdef LOWMEM_MATRIX
	int g_iLowMemMaxLocal = 0;
#endif




Descriptor::Descriptor( CPKInstance & inst ) : m_IN( inst ), m_LA( inst.m_LA ) {
}




double max_cutoff( const CPKMatrixD & cutoffs ) {

	double max = 0;

	for (int i = 0; i < cutoffs.GetRows(); i++)
		for (int j = 0; j < cutoffs.GetCols(); j++)
			if (cutoffs( i, j ) > max)
				max = cutoffs( i, j );

	return max;
}




void validate_cutoff_matrix( const CPKMatrixD & cutoffs, int n_species, const char *desc_name ) {

	if ((cutoffs.GetRows() != n_species) || (cutoffs.GetCols() != n_species)) {
		pkprintf_err( "\nvalidate_cutoff_matrix(): Error: %s expects a %d x %d cutoff matrix, but a %d x %d one was given.\n\n",
			desc_name, n_species, n_species, cutoffs.GetRows(), cutoffs.GetCols() );
		PKABORT;
	}

	for (int i = 0; i < n_species; i++) {
		for (int j = 0; j < n_species; j++) {
			const double c = cutoffs( i, j );
			if (!std::isfinite( c ) || (c <= 0)) {
				pkprintf_err( "\nvalidate_cutoff_matrix(): Error: %s cutoff matrix element (%d, %d) is %f; every cutoff must be finite and positive.\n\n",
					desc_name, i, j, c );
				PKABORT;
			}
		}
	}
}




void Descriptor::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	UNUSED(coeff_file); UNUSED(coeff_size);

	m_IN.pkiprintf_err( "\nDescriptor::write_to_file(): Error: Mapping this descriptor is not implemented yet.\n\n" );
	PKABORT;
}




DescriptorValues::DescriptorValues( CPKInstance & inst, Descriptor *desc ) : m_IN( inst ), m_pDescriptor( desc )
	#ifdef PK_XFLARE_LOWMEM
		, single_bond_vals( inst, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_single_bond_vals ),
		single_bond_force_dervs( inst, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_single_bond_frc_dervs ),
		// B3 stores complex single bond arrays
		complex_single_bond_vals( inst, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_single_bond_vals ),
		complex_single_bond_force_dervs( inst, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_single_bond_frc_dervs )
	#endif
	{
}




ClusterDescriptor::ClusterDescriptor( CPKInstance & inst ) : m_IN( inst ) {
}




ClusterDescriptor::ClusterDescriptor( CPKInstance & inst, const DescriptorValues & structure ) : m_IN( inst ) {

	add_all_clusters( structure );
}




ClusterDescriptor::ClusterDescriptor( CPKInstance & inst, const DescriptorValues & structure,
		const std::vector<std::vector<int> > & clusters ) : m_IN( inst ) {

	add_clusters_by_type( structure, clusters );
}




ClusterDescriptor::ClusterDescriptor( CPKInstance & inst, const DescriptorValues & structure,
		const std::vector<int> & clusters ) : m_IN( inst ) {

	add_clusters( structure, clusters );
}




void ClusterDescriptor::initialize_cluster( int n_types, int n_descriptors ) {

	if (descriptors.size() > 0)
		return;

	this->n_types = n_types;
	this->n_descriptors = n_descriptors;

	for (int s = 0; s < n_types; s++) {
		descriptors.push_back( CPKMatrixD( m_IN, (CPKMemLogID)PK_MEMLOG_MAT_CLDESC_descriptors ) );
		descriptor_norms.push_back( CPKVectorD( m_IN ) );
		cutoff_values.push_back( CPKVectorD( m_IN ) );
		n_clusters_by_type.push_back( 0 );
		cumulative_type_count.push_back( 0 );
	}
}




void ClusterDescriptor::add_clusters( const DescriptorValues & structure, const std::vector<int> & clusters ) {

	// Determine the type of each cluster.
	std::vector<std::vector<int> > clusters_by_type( structure.n_types );

	for (int i = 0; i < (int)clusters.size(); i++) {
		int cluster_val = clusters[ i ];
		int type, val;
		for (int j = 0; j < structure.n_types; j++) {
			int ccount = structure.cumulative_type_count[ j ];
			int ccount_p1 = structure.cumulative_type_count[ j + 1 ];
			if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
				type = j;
				val = cluster_val - ccount;
				goto _found;
			}
		}
		m_IN.pkiprintf_err( "\nClusterDescriptor::add_clusters(): Error: Type not found.\n\n" );
		PKABORT;
_found:
		clusters_by_type[ type ].push_back( val );
	}

	// Add clusters.
	add_clusters_by_type( structure, clusters_by_type );
}




void ClusterDescriptor::add_clusters_by_type( const DescriptorValues & structure, const std::vector<std::vector<int> > & clusters ) {

	initialize_cluster( structure.n_types, structure.n_descriptors );

	// Resize descriptor matrices.
	for (int s = 0; s < n_types; s++) {
		descriptors     [ s ].ConservativeResize( n_clusters_by_type[ s ] + (int)clusters[ s ].size(), n_descriptors );
		descriptor_norms[ s ].ConservativeResize( n_clusters_by_type[ s ] + (int)clusters[ s ].size() );
		cutoff_values   [ s ].ConservativeResize( n_clusters_by_type[ s ] + (int)clusters[ s ].size() );
	}

	// Update descriptors.
	for (int s = 0; s < n_types; s++) {
		for (int i = 0; i < (int)clusters[ s ].size(); i++) {
			descriptors[ s ].AssignRow( structure.descriptors[ s ], clusters[ s ][ i ], n_clusters_by_type[ s ] + i );
			descriptor_norms[ s ]( n_clusters_by_type[ s ] + i ) = structure.descriptor_norms[ s ]( clusters[ s ][ i ] );
			cutoff_values   [ s ]( n_clusters_by_type[ s ] + i ) = structure.cutoff_values   [ s ]( clusters[ s ][ i ] );
		}
	}

	// Update type counts.
	for (int s = 0; s < n_types; s++) {
		n_clusters_by_type[ s ] += (int)clusters[ s ].size();
		n_clusters              += (int)clusters[ s ].size();
		if (s > 0)
			cumulative_type_count[ s ] = cumulative_type_count[ s - 1 ] + n_clusters_by_type[ s - 1 ];
	}
}




void ClusterDescriptor::add_all_clusters( const DescriptorValues & structure ) {

	initialize_cluster( structure.n_types, structure.n_descriptors );

	// Resize descriptor matrices.
	for (int s = 0; s < n_types; s++) {
		descriptors     [ s ].ConservativeResize( n_clusters_by_type[ s ] + structure.n_clusters_by_type[ s ], n_descriptors );
		descriptor_norms[ s ].ConservativeResize( n_clusters_by_type[ s ] + structure.n_clusters_by_type[ s ] );
		cutoff_values   [ s ].ConservativeResize( n_clusters_by_type[ s ] + structure.n_clusters_by_type[ s ] );
	}

	// Update descriptors.
	for (int s = 0; s < n_types; s++) {
		for (int i = 0; i < structure.n_clusters_by_type[ s ]; i++) {
			descriptors[ s ].AssignRow( structure.descriptors[ s ], i, n_clusters_by_type[ s ] + i );
			descriptor_norms[ s ]( n_clusters_by_type[ s ] + i ) = structure.descriptor_norms[ s ]( i );
			cutoff_values   [ s ]( n_clusters_by_type[ s ] + i ) = structure.cutoff_values   [ s ]( i );
		}
	}

	// Update type counts.
	for (int s = 0; s < n_types; s++) {
		n_clusters_by_type[ s ] += structure.n_clusters_by_type[ s ];
		n_clusters += structure.n_clusters_by_type[ s ];
		if (s > 0)
			cumulative_type_count[ s ] = cumulative_type_count[ s - 1 ] + n_clusters_by_type[ s - 1 ];
	}
}




// END  #ifdef PK_BUILD_xxx
#endif


