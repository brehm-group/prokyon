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


// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_XFLARE
#define PK_COMPILATION_LANG_CPP
#include "../../core/pk_global.h"

// Build this module?
#ifdef PK_MODEL_XFLARE


#include "kernel.h"

#include "../cutoffs.h"
#include "normalized_dot_product.h"

#include "../../core/pk_linalg.h"
#include "../../core/pk_tools.h"

#include <cmath>
#include <iostream>




CXF_Kernel::CXF_Kernel( CPKInstance & inst ) : m_IN( inst ), m_LA( inst.m_LA ) {
}




CXF_Kernel::CXF_Kernel( CPKInstance & inst, std::vector<double> kernel_hyperparameters )
	: m_IN( inst ), m_LA( inst.m_LA ) {

	m_kernel_hyperparameters = kernel_hyperparameters;
}




std::vector<CPKLAMatrixD> CXF_Kernel::Kuu_grad( const CXF_ClusterDescriptor & envs,
	const CPKLAMatrixD & Kuu, const std::vector<double> & hyps ) {

	UNUSED(Kuu);

	std::vector<CPKLAMatrixD> Kuu_grad = envs_envs_grad( envs, envs, hyps );

	return Kuu_grad;
}




std::vector<CPKLAMatrixD> CXF_Kernel::Kuf_grad(
		const CXF_ClusterDescriptor & envs, const std::vector<const CXF_Structure*> & strucs,
		int kernel_index, const CPKLAMatrixD & Kuf, const std::vector<double> & hyps
	) {

	UNUSED(Kuf);

	int n_sparse = envs.m_n_clusters;
	int n_hyps = (int)hyps.size();

	// Count labels.
	int n_strucs = (int)strucs.size();
	std::vector<int> label_count( n_strucs + 1, 0  );

	int n_labels = 0;

	for (int i = 0; i < n_strucs; i++) {

		int current_count = 0;
		if (strucs[ i ]->m_energy.GetDim() != 0)
			current_count += 1;

		if (strucs[ i ]->m_forces.GetDim() != 0)
			current_count += strucs[ i ]->m_forces.GetDim();

		if (strucs[ i ]->m_stresses.GetDim() != 0)
			current_count += strucs[ i ]->m_stresses.GetDim();

		label_count[ i + 1 ] = label_count[ i ] + current_count;
		n_labels += current_count;
	}

	// Initialize gradient matrices.
	std::vector<CPKLAMatrixD> Kuf_grad;
	for (int i = 0; i < n_hyps + 1; i++)
		Kuf_grad.push_back( CPKLAMatrixD::Zero( m_IN, n_sparse, n_labels ) );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < (int)strucs.size(); i++) {

		std::vector<CPKLAMatrixD> envs_struc = envs_struc_grad( envs, strucs[ i ]->m_descriptors[ kernel_index ], hyps );
		int n_atoms = strucs[ i ]->m_noa;

		for (int j = 0; j < n_hyps + 1; j++) {

			int current_count = 0;

			if (strucs[ i ]->m_energy.GetDim() != 0) {
				Kuf_grad[ j ].AssignBlock( envs_struc[ j ], n_sparse, 1, 0, 0, 0, label_count[ i ] );
				current_count++;
			}

			if (strucs[ i ]->m_forces.GetDim() != 0) {
				Kuf_grad[ j ].AssignBlock( envs_struc[ j ], n_sparse, n_atoms * 3, 0, 1, 0, label_count[ i ] + current_count );
				current_count += n_atoms * 3;
			}

			if (strucs[ i ]->m_stresses.GetDim() != 0)
				Kuf_grad[ j ].AssignBlock( envs_struc[ j ], n_sparse, 6, 0, 1 + n_atoms * 3, 0, label_count[ i ] + current_count );
		}
	}

	return Kuf_grad;
}




#ifdef PK_XFLARE_FAST_PREDICT


	// Dummy abort routine, will be overloaded by each kernel

	CPKLAVectorD CXF_Kernel::envs_struc_alpha( const CXF_ClusterDescriptor & envs, const CXF_DescriptorValues & struc,
			const CPKLAVectorD & alpha, const std::vector<double> & hyps ) {

		UNUSED( envs ); UNUSED( struc ); UNUSED( alpha ); UNUSED( hyps );

		m_IN.pkiprintf_err( "\nCPKLAVectorD CXF_Kernel::envs_struc_alpha(): Error: Not yet implemented for this kernel.\n\n" );

		PKABORT;
	}


#endif




// END  #ifdef PK_BUILD_xxx
#endif


