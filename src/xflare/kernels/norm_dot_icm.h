/*######################################################################
######               _____   _       ___    _____   _____         ######
######              |  ___| | |     / _ \  | ___ \ |  ___|        ######
######       __  __ | |_    | |    / /_\ \ | |_/ / | |__          ######
######       \ \/ / |  _|   | |    |  _  | |    /  |  __|         ######
######        >  <  | |     | |__  | | | | | |\ \  | |___         ######
######       /_/\_\ \_|     \____| \_| |_/ \_| \_| \____/         ######
######                                                            ######
######         Machine Learning for Atomistic Simulation          ######
######              using Sparse Gaussian Processes               ######
######                                                            ######
######    (c) Hossam Elgabarty, Omid Shayestehpour,               ######
######        Robert Schade, Martin Brehm                         ######
######        2024 - 2026                                         ######
######        Paderborn University, Germany                       ######
######                                                            ######
######    https://prokyon-lib.org/                                ######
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


#ifndef INC__NORM_DOT_ICM_H
#define INC__NORM_DOT_ICM_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "kernel.h"

#include "../../core/pk_linalg.h"

#include <vector>



class DescriptorValues;
class ClusterDescriptor;



class NormalizedDotProduct_ICM : public Kernel {
public:

	NormalizedDotProduct_ICM( CPKInstance & inst );

	NormalizedDotProduct_ICM( CPKInstance & inst, double sigma, double power, CPKMatrixD icm_coeffs );

	CPKMatrixD envs_envs( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps );

	std::vector<CPKMatrixD> envs_envs_grad( const ClusterDescriptor & envs1, const ClusterDescriptor & envs2, const std::vector<double> & hyps );

	CPKMatrixD envs_struc( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps );

	std::vector<CPKMatrixD> envs_struc_grad( const ClusterDescriptor & envs, const DescriptorValues & struc, const std::vector<double> & hyps );

	CPKVectorD self_kernel_struc( const DescriptorValues & struc, const std::vector<double> & hyps );

	CPKMatrixD struc_struc( const DescriptorValues & struc1, const DescriptorValues & struc2, const std::vector<double> & hyps );

	void set_hyperparameters( std::vector<double> new_hyps );

	bool couples_types() const;

	CPKMatrixD compute_mapping_coefficients( const SparseGP & gp_model, int kernel_index );

	CPKMatrixD compute_varmap_coefficients( const SparseGP & gp_model, int kernel_index );

	void write_info( std::ofstream & coeff_file );


	/*******************************************************/


	double sigma, sig2, power;
	int no_types, n_icm_coeffs;
	CPKMatrixD icm_coeffs;
};



int get_icm_index( int s1, int s2, int n_types );




#endif
