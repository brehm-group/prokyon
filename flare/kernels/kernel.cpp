

// This file always needs to be the first include file
// for "contrib" compilation units (.cpp/.c)
#define PK_COMPILATION_UNIT_FLARE
#define PK_COMPILATION_LANG_CPP
#include "../../pk_global.h"

// Build this module?
#ifdef PK_MODEL_FLARE


#include "kernel.h"
#include "../cutoffs.h"
#include <cmath>
#include <iostream>
#include "normalized_dot_product.h"
//#include "norm_dot_icm.h"
//#include "squared_exponential.h"
//#include "dot_product.h"
#include "../../pk_linalg.h"
#include "../../pk_tools.h"



Kernel::Kernel() {
}



Kernel::Kernel( std::vector<double> kernel_hyperparameters ) {

	this->kernel_hyperparameters = kernel_hyperparameters;
}



std::vector<CPKMatrixD> Kernel::Kuu_grad( const ClusterDescriptor & envs, const CPKMatrixD & Kuu, const std::vector<double> & hyps ) {

	UNUSED(Kuu);

	std::vector<CPKMatrixD> Kuu_grad = envs_envs_grad( envs, envs, hyps );

	return Kuu_grad;
}



std::vector<CPKMatrixD> Kernel::Kuf_grad(
		const ClusterDescriptor & envs, const std::vector<Structure> & strucs,
		int kernel_index, const CPKMatrixD & Kuf, const std::vector<double> & hyps
	) {

	UNUSED(Kuf);

	int n_sparse = envs.n_clusters;
	int n_hyps = (int)hyps.size();

	// Count labels.
	int n_strucs = (int)strucs.size();

	//CPKVectorD label_count = CPKVectorD::Zero(n_strucs + 1);
	//Eigen::VectorXi label_count = Eigen::VectorXi::Zero( n_strucs + 1 ); // Fix MB 11.09.2025
	std::vector<int> label_count( n_strucs + 1, 0  );

	int n_labels = 0;

	for (int i = 0; i < n_strucs; i++) {

		int current_count = 0;
		if (strucs[i].energy.GetDim() != 0)
			current_count += 1;

		if (strucs[i].forces.GetDim() != 0)
			current_count += (int)strucs[i].forces.GetDim();

		if (strucs[i].stresses.GetDim() != 0)
			current_count += (int)strucs[i].stresses.GetDim();

		label_count[i + 1] = label_count[i] + current_count;
		n_labels += current_count;
	}

	// Initialize gradient matrices.
	std::vector<CPKMatrixD> Kuf_grad;
	for (int i = 0; i < n_hyps + 1; i++)
		Kuf_grad.push_back( CPKMatrixD::Zero( n_sparse, n_labels ) );

PK_PRAGMA_OMP( "omp parallel for" )
	for (int i = 0; i < (int)strucs.size(); i++) {

		std::vector<CPKMatrixD> envs_struc = envs_struc_grad( envs, strucs[i].descriptors[kernel_index], hyps, strucs[i] );
		int n_atoms = strucs[i].noa;

		for (int j = 0; j < n_hyps + 1; j++) {

			int current_count = 0;

			if (strucs[i].energy.GetDim() != 0) {
				//Kuf_grad[j].Block(0, label_count(i), n_sparse, 1) = envs_struc[j].Block(0, 0, n_sparse, 1);
				Kuf_grad[j].AssignBlock( envs_struc[j], n_sparse, 1, 0, 0, 0, label_count[i] );
				current_count += 1;
			}

			if (strucs[i].forces.GetDim() != 0) {
				//Kuf_grad[j].Block(0, label_count(i) + current_count, n_sparse, n_atoms * 3) = envs_struc[j].Block(0, 1, n_sparse, n_atoms * 3);
				Kuf_grad[j].AssignBlock( envs_struc[j], n_sparse, n_atoms * 3, 0, 1, 0, label_count[i] + current_count );
				current_count += n_atoms * 3;
			}

			if (strucs[i].stresses.GetDim() != 0) {
				//Kuf_grad[j].Block(0, label_count(i) + current_count, n_sparse, 6) = envs_struc[j].Block(0, 1 + n_atoms * 3, n_sparse, 6);
				Kuf_grad[j].AssignBlock( envs_struc[j], n_sparse, 6, 0, 1 + n_atoms * 3, 0, label_count[i] + current_count );
			}
		}
	}

	return Kuf_grad;
}



// END  #ifdef PK_BUILD_xxx
#endif


