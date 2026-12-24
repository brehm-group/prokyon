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





CXF_Descriptor::CXF_Descriptor( CPKInstance & inst ) : m_IN( inst ), m_LA( inst.m_LA ) {
}




double max_cutoff( const CPKLAMatrixD & cutoffs ) {

	double max = 0;

	for (int i = 0; i < cutoffs.GetRows(); i++)
		for (int j = 0; j < cutoffs.GetCols(); j++)
			if (cutoffs( i, j ) > max)
				max = cutoffs( i, j );

	return max;
}




void validate_cutoff_matrix( const CPKLAMatrixD & cutoffs, int n_species, const char *desc_name ) {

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




void validate_nbas_rad( const std::vector<int> & nbas_rad, int n_species, const char *desc_name ) {

	if ((int)nbas_rad.size() != n_species) {
		pkprintf_err( "\nvalidate_nbas_rad(): Error: %s expects %d radial basis sizes, but %d were given.\n\n",
			desc_name, n_species, (int)nbas_rad.size() );
		PKABORT;
	}

	for (int i = 0; i < n_species; i++) {
		if (nbas_rad[ i ] < 1) {
			pkprintf_err( "\nvalidate_nbas_rad(): Error: %s radial basis size of species %d is %d; it must be at least 1.\n\n",
				desc_name, i, nbas_rad[ i ] );
			PKABORT;
		}
	}
}




void CXF_Descriptor::write_to_file( std::ofstream & coeff_file, int coeff_size ) {

	UNUSED(coeff_file); UNUSED(coeff_size);

	m_IN.pkiprintf_err( "\nCXF_Descriptor::write_to_file(): Error: Mapping this descriptor is not implemented yet.\n\n" );
	PKABORT;
}




CXF_DescriptorValues::CXF_DescriptorValues( CPKInstance & inst, CXF_Descriptor *desc ) : m_IN( inst ), m_pDescriptor( desc ),
	#ifdef PK_XFLARE_LOWMEM
		m_single_bond_vals( inst, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_single_bond_vals ),
		#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS // Store force_dervs in lower precision?
			m_single_bond_force_dervs( inst, (CPKMemLogID)PK_MEMLOG_LPMAT_DESCVALS_single_bond_frc_dervs ),
			m_complex_single_bond_force_dervs( inst, (CPKMemLogID)PK_MEMLOG_LPMAT_DESCVALS_single_bond_frc_dervs ),
		#else
			m_single_bond_force_dervs( inst, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_single_bond_frc_dervs ),
			m_complex_single_bond_force_dervs( inst, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_single_bond_frc_dervs ),
		#endif
		// B3 stores complex single bond arrays
		m_complex_single_bond_vals( inst, (CPKMemLogID)PK_MEMLOG_MAT_DESCVALS_single_bond_vals ),
	#endif
		m_n_clusters( 0 )
	{
}




#if defined(PK_XFLARE_LOWPREC_DESC_VALS) || defined(PK_XFLARE_LOWPREC_FORCE_DERVS)


void CXF_DescriptorValues::CheckLowPrecRange( int kernel ) const {

	PK_TIMER_START_2( XFLARE_DESCVALS_CheckLowPrecRange );

	#ifdef PK_XFLARE_LOWPREC_DESC_VALS
		if constexpr (CPKCustomFloat_DescVals::_p1 == 16) {
			for (int s = 0; s < (int)m_descriptors.size(); s++) {
				if (m_descriptors[ s ].HasNonFinite()) {
					m_IN.pkiprintf_err( "\nCXF_DescriptorValues::CheckLowPrecRange(): Error: Descriptor values of kernel %d, species %d exceed the 16 bit range (max %g); use 32 for PK_XFLARE_LOWPREC_DESC_VALS.\n\n",
						kernel, s, CPKCustomFloat_DescVals::max_value() );
					PKABORT;
				}
			}
		}
	#endif

	#ifdef PK_XFLARE_LOWPREC_FORCE_DERVS
		if constexpr (CPKCustomFloat_ForceDervs::_p1 == 16) {
			if (m_single_bond_force_dervs.HasNonFinite() || m_complex_single_bond_force_dervs.HasNonFinite()) {
				m_IN.pkiprintf_err( "\nCXF_DescriptorValues::CheckLowPrecRange(): Error: Single bond force derivatives of kernel %d exceed the 16 bit range (max %g); use 32 for PK_XFLARE_LOWPREC_FORCE_DERVS.\n\n",
					kernel, CPKCustomFloat_ForceDervs::max_value() );
				PKABORT;
			}
			for (int s = 0; s < (int)m_descriptor_force_dervs.size(); s++) {
				if (m_descriptor_force_dervs[ s ].HasNonFinite()) {
					m_IN.pkiprintf_err( "\nCXF_DescriptorValues::CheckLowPrecRange(): Error: Descriptor force derivatives of kernel %d, species %d exceed the 16 bit range (max %g); use 32 for PK_XFLARE_LOWPREC_FORCE_DERVS.\n\n",
						kernel, s, CPKCustomFloat_ForceDervs::max_value() );
					PKABORT;
				}
			}
		}
	#endif

	PK_TIMER_STOP_2( XFLARE_DESCVALS_CheckLowPrecRange );
}


#endif




#ifdef PK_XFLARE_LOWPREC_DESC_VALS


//void CXF_DescriptorValues::SetNormsFromStoredValues() {
//
//	PK_TIMER_START_2( XFLARE_DESCVALS_SetNormsFromVals );
//
//	// At 64 bits the stored rows are the computed ones, so the norms already match
//	if constexpr (CPKCustomFloat_DescVals::_p1 < 64) {
//		for (int s = 0; s < (int)m_descriptors.size(); s++) {
//
//			const int rows = m_descriptors[ s ].GetRows();
//			const int cols = m_descriptors[ s ].GetCols();
//
//			if ((s >= (int)m_descriptor_norms.size()) || (m_descriptor_norms[ s ].GetDim() != rows)) {
//				m_IN.pkiprintf_err( "\nCXF_DescriptorValues::SetNormsFromStoredValues(): Error: The norms of species %d do not match its %d descriptor rows. This signals a bug!\n\n",
//					s, rows );
//				PKABORT;
//			}
//
//			std::vector<double> norm_sq( rows, 0.0 );
//			const CPKCustomFloat_DescVals *p = m_descriptors[ s ].GetRawPointer_CM_Const();
//			for (int c = 0; c < cols; c++)
//				for (int r = 0; r < rows; r++) {
//					const double v = (double)p[ (size_t)c * rows + r ];
//					norm_sq[ r ] += v * v;
//				}
//
//			for (int r = 0; r < rows; r++)
//				m_descriptor_norms[ s ]( r ) = sqrt( norm_sq[ r ] );
//		}
//	}
//
//	PK_TIMER_STOP_2( XFLARE_DESCVALS_SetNormsFromVals );
//}


void CXF_DescriptorValues::SetNormsFromStoredValues() {

	PK_TIMER_START_2( XFLARE_DESCVALS_SetNormsFromVals );

	// At 64 bits the stored rows are the computed ones, so the norms already match
	if constexpr (CPKCustomFloat_DescVals::_p1 < 64) {

		const int n_species = (int)m_descriptors.size();
		size_t total_elems  = 0;
		int max_rows        = 0;

		for (int s = 0; s < n_species; s++) {

			const int rows = m_descriptors[ s ].GetRows();
			const int cols = m_descriptors[ s ].GetCols();

			if ((s >= (int)m_descriptor_norms.size()) || (m_descriptor_norms[ s ].GetDim() != rows)) {
				m_IN.pkiprintf_err( "\nCXF_DescriptorValues::SetNormsFromStoredValues(): Error: The norms of species %d do not match its %d descriptor rows. This signals a bug!\n\n",
					s, rows );
				PKABORT;
			}

			total_elems += (size_t)rows * (size_t)cols;
			if (rows > max_rows)
				max_rows = rows;
		}

		if (max_rows > 0) {

			#if defined(PK_USE_OMP) && defined(_OPENMP)
				const bool use_omp    = (!omp_in_parallel()) && (total_elems >= 32768);
				const int max_threads = use_omp ? omp_get_max_threads() : 1;
			#else
				constexpr int max_threads = 1;
			#endif

			std::vector<double *> thr_ptrs( (size_t)max_threads, nullptr );

			PK_PRAGMA_OMP( "omp parallel if(use_omp)" )
			{
				#if defined(PK_USE_OMP) && defined(_OPENMP)
					const int tid       = omp_get_thread_num();
					const int n_threads = omp_get_num_threads();
				#else
					constexpr int tid       = 0;
					constexpr int n_threads = 1;
				#endif

				std::vector<double> local_sq( (size_t)max_rows );
				double * __restrict sq  = local_sq.data();
				thr_ptrs[ (size_t)tid ] = sq;

				for (int s = 0; s < n_species; s++) {

					const int rows = m_descriptors[ s ].GetRows();
					const int cols = m_descriptors[ s ].GetCols();

					if (rows == 0)
						continue;

					if (cols == 0) {
						PK_PRAGMA_OMP( "omp for schedule(static)" )
						for (int r = 0; r < rows; r++)
							m_descriptor_norms[ s ]( r ) = 0.0;
						continue;
					}

					for (int r = 0; r < rows; r++)
						sq[ r ] = 0.0;

					const CPKCustomFloat_DescVals * __restrict p = m_descriptors[ s ].GetRawPointer_CM_Const();

					PK_PRAGMA_OMP( "omp for schedule(static)" )
					for (int c = 0; c < cols; c++) {
						const CPKCustomFloat_DescVals * __restrict col = p + (size_t)c * (size_t)rows;
						for (int r = 0; r < rows; r++) {
							const double v = (double)col[ r ];
							sq[ r ] += v * v;
						}
					} // implicit barrier: all threads have written thr_ptrs[t] and local_sq

					PK_PRAGMA_OMP( "omp for schedule(static)" )
					for (int r = 0; r < rows; r++) {
						double sum = 0.0;
						for (int t = 0; t < n_threads; t++)
							sum += thr_ptrs[ (size_t)t ][ r ];
						m_descriptor_norms[ s ]( r ) = sqrt( sum );
					} // implicit barrier before next species reuses local_sq
				}
			}
		}
	}

	PK_TIMER_STOP_2( XFLARE_DESCVALS_SetNormsFromVals );
}


#endif




CXF_ClusterDescriptor::CXF_ClusterDescriptor( CPKInstance & inst ) : m_IN( inst ), m_n_clusters( 0 ) {
}




CXF_ClusterDescriptor::CXF_ClusterDescriptor( CPKInstance & inst, const CXF_DescriptorValues & structure ) : m_IN( inst ), m_n_clusters( 0 ) {

	add_all_clusters( structure );
}




CXF_ClusterDescriptor::CXF_ClusterDescriptor( CPKInstance & inst, const CXF_DescriptorValues & structure,
		const std::vector<std::vector<int> > & clusters ) : m_IN( inst ), m_n_clusters( 0 ) {

	add_clusters_by_type( structure, clusters );
}




CXF_ClusterDescriptor::CXF_ClusterDescriptor( CPKInstance & inst, const CXF_DescriptorValues & structure,
		const std::vector<int> & clusters ) : m_IN( inst ), m_n_clusters( 0 ) {

	add_clusters( structure, clusters );
}




void CXF_ClusterDescriptor::initialize_cluster( int n_types, int n_descriptors ) {

	if (m_descriptors.size() > 0)
		return;

	m_n_types = n_types;
	m_n_descriptors = n_descriptors;

	for (int s = 0; s < n_types; s++) {
		#ifdef PK_XFLARE_LOWPREC_DESC_VALS
			m_descriptors.push_back( CPKLAMatrixCustom<CPKCustomFloat_DescVals>( m_IN, (CPKMemLogID)PK_MEMLOG_LPMAT_CLDESC_descriptors ) );
		#else
			m_descriptors.push_back( CPKLAMatrixD( m_IN, (CPKMemLogID)PK_MEMLOG_MAT_CLDESC_descriptors ) );
		#endif
		m_descriptor_norms.push_back( CPKLAVectorD( m_IN ) );
		m_cutoff_values.push_back( CPKLAVectorD( m_IN ) );
		m_n_clusters_by_type.push_back( 0 );
		m_cumulative_type_count.push_back( 0 );
	}
}




void CXF_ClusterDescriptor::add_clusters( const CXF_DescriptorValues & structure, const std::vector<int> & clusters ) {

	PK_TIMER_START_3( XFLARE_CLDESC_AddClusters );

	// Determine the type of each cluster.
	std::vector<std::vector<int> > clusters_by_type( structure.m_n_types );

	for (int i = 0; i < (int)clusters.size(); i++) {
		int cluster_val = clusters[ i ];
		int type, val;
		for (int j = 0; j < structure.m_n_types; j++) {
			int ccount = structure.m_cumulative_type_count[ j ];
			int ccount_p1 = structure.m_cumulative_type_count[ j + 1 ];
			if ((cluster_val >= ccount) && (cluster_val < ccount_p1)) {
				type = j;
				val = cluster_val - ccount;
				goto _found;
			}
		}
		m_IN.pkiprintf_err( "\nCXF_ClusterDescriptor::add_clusters(): Error: Type not found.\n\n" );
		PKABORT;
_found:
		clusters_by_type[ type ].push_back( val );
	}

	// Add clusters.
	add_clusters_by_type( structure, clusters_by_type );

	PK_TIMER_STOP_3( XFLARE_CLDESC_AddClusters );
}




void CXF_ClusterDescriptor::add_clusters_by_type( const CXF_DescriptorValues & structure,
	const std::vector<std::vector<int> > & clusters ) {

	PK_TIMER_START_3( XFLARE_CLDESC_AddClustersByType );

	initialize_cluster( structure.m_n_types, structure.m_n_descriptors );

	#ifdef PK_NDP_FAST_BRANCH

		// The original code became a major hidden bottleneck in the B3 case...

		// Resize and append descriptors in one column-parallel pass per species.
		for (int s = 0; s < m_n_types; s++) {

			const int old_n = m_n_clusters_by_type[ s ];
			const int add_n = (int)clusters[ s ].size();

			if (add_n > 0)
				m_descriptors[ s ].AppendRows( structure.m_descriptors[ s ], clusters[ s ].data(), add_n );
			else
				m_descriptors[ s ].ConservativeResize( old_n, m_n_descriptors );

			m_IN.pkiprintf( "## CLDESC_descriptors s=%d now %d x %d\n", s+1, m_descriptors[ s ].GetRows(), m_descriptors[ s ].GetCols() );

			m_descriptor_norms[ s ].ConservativeResize( old_n + add_n );
			m_cutoff_values   [ s ].ConservativeResize( old_n + add_n );

			for (int i = 0; i < add_n; i++) {
				m_descriptor_norms[ s ]( old_n + i ) = structure.m_descriptor_norms[ s ]( clusters[ s ][ i ] );
				m_cutoff_values   [ s ]( old_n + i ) = structure.m_cutoff_values   [ s ]( clusters[ s ][ i ] );
			}
		}

	#else // Original Flare code

		// Resize descriptor matrices.
		for (int s = 0; s < m_n_types; s++) {
			m_descriptors     [ s ].ConservativeResize( m_n_clusters_by_type[ s ] + (int)clusters[ s ].size(), m_n_descriptors );
			m_descriptor_norms[ s ].ConservativeResize( m_n_clusters_by_type[ s ] + (int)clusters[ s ].size() );
			m_cutoff_values   [ s ].ConservativeResize( m_n_clusters_by_type[ s ] + (int)clusters[ s ].size() );
		}

		// Update descriptors.
		for (int s = 0; s < m_n_types; s++) {
			for (int i = 0; i < (int)clusters[ s ].size(); i++) {
				m_descriptors[ s ].AssignRow( structure.m_descriptors[ s ], clusters[ s ][ i ], m_n_clusters_by_type[ s ] + i );
				m_descriptor_norms[ s ]( m_n_clusters_by_type[ s ] + i ) = structure.m_descriptor_norms[ s ]( clusters[ s ][ i ] );
				m_cutoff_values   [ s ]( m_n_clusters_by_type[ s ] + i ) = structure.m_cutoff_values   [ s ]( clusters[ s ][ i ] );
			}
		}

	#endif

	// Update type counts.
	for (int s = 0; s < m_n_types; s++) {
		m_n_clusters_by_type[ s ] += (int)clusters[ s ].size();
		m_n_clusters              += (int)clusters[ s ].size();
		if (s > 0)
			m_cumulative_type_count[ s ] = m_cumulative_type_count[ s - 1 ] + m_n_clusters_by_type[ s - 1 ];
	}

	PK_TIMER_STOP_3( XFLARE_CLDESC_AddClustersByType );
}




void CXF_ClusterDescriptor::add_all_clusters( const CXF_DescriptorValues & structure ) {

	PK_TIMER_START_3( XFLARE_CLDESC_AddAllClusters );

	initialize_cluster( structure.m_n_types, structure.m_n_descriptors );

	#ifdef PK_NDP_FAST_BRANCH

		// The original code became a major hidden bottleneck in the B3 case...

		// Resize and append descriptors in one column-parallel pass per species.
		for (int s = 0; s < m_n_types; s++) {

			const int old_n = m_n_clusters_by_type[ s ];
			const int add_n = structure.m_n_clusters_by_type[ s ];

			if (add_n > 0)
				m_descriptors[ s ].AppendRows( structure.m_descriptors[ s ], nullptr, add_n );
			else
				m_descriptors[ s ].ConservativeResize( old_n, m_n_descriptors );

			m_descriptor_norms[ s ].ConservativeResize( old_n + add_n );
			m_cutoff_values   [ s ].ConservativeResize( old_n + add_n );

			for (int i = 0; i < add_n; i++) {
				m_descriptor_norms[ s ]( old_n + i ) = structure.m_descriptor_norms[ s ]( i );
				m_cutoff_values   [ s ]( old_n + i ) = structure.m_cutoff_values   [ s ]( i );
			}
		}

	#else // Original Flare code

		// Resize descriptor matrices.
		for (int s = 0; s < m_n_types; s++) {
			m_descriptors     [ s ].ConservativeResize( m_n_clusters_by_type[ s ] + structure.m_n_clusters_by_type[ s ], m_n_descriptors );
			m_descriptor_norms[ s ].ConservativeResize( m_n_clusters_by_type[ s ] + structure.m_n_clusters_by_type[ s ] );
			m_cutoff_values   [ s ].ConservativeResize( m_n_clusters_by_type[ s ] + structure.m_n_clusters_by_type[ s ] );
		}

		// Update descriptors.
		for (int s = 0; s < m_n_types; s++) {
			for (int i = 0; i < structure.m_n_clusters_by_type[ s ]; i++) {
				m_descriptors[ s ].AssignRow( structure.m_descriptors[ s ], i, m_n_clusters_by_type[ s ] + i );
				m_descriptor_norms[ s ]( m_n_clusters_by_type[ s ] + i ) = structure.m_descriptor_norms[ s ]( i );
				m_cutoff_values   [ s ]( m_n_clusters_by_type[ s ] + i ) = structure.m_cutoff_values   [ s ]( i );
			}
		}

	#endif

	// Update type counts.
	for (int s = 0; s < m_n_types; s++) {
		m_n_clusters_by_type[ s ] += structure.m_n_clusters_by_type[ s ];
		m_n_clusters += structure.m_n_clusters_by_type[ s ];
		if (s > 0)
			m_cumulative_type_count[ s ] = m_cumulative_type_count[ s - 1 ] + m_n_clusters_by_type[ s - 1 ];
	}

	PK_TIMER_STOP_3( XFLARE_CLDESC_AddAllClusters );
}




// END  #ifdef PK_BUILD_xxx
#endif


