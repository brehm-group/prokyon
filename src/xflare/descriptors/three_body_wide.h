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


#ifndef INC__THREE_BODY_WIDE_H
#define INC__THREE_BODY_WIDE_H


// This file must always be the first include
#include "../../core/pk_global.h"


#include "descriptor.h"
#include "../structure.h"

#include "../../core/pk_linalg.h"

#include <string>
#include <vector>
#include <functional>




class CXF_ThreeBodyWide : public CXF_Descriptor {
public:

	explicit CXF_ThreeBodyWide( CPKInstance & inst );

	CXF_ThreeBodyWide( CPKInstance & inst, double cutoff, int n_species, const std::string & cutoff_name,
		const std::vector<double> & cutoff_hyps );

	CXF_DescriptorValues compute_struc( CXF_Structure & structure ) override;


	double max_cutoff() const override {
		return m_cutoff;
	}


	#ifdef PK_XFLARE_LOWMEM

		CPKLAMatrixD compute_force_dot(
			#ifdef PK_XFLARE_LOWPREC_DESC_VALS
				const CPKLAMatrixCustom<CPKCustomFloat_DescVals> & env_descriptors,
			#else
				const CPKLAMatrixD & env_descriptors,
			#endif
			const CXF_DescriptorValues & desc, const int species
		) override;

		CPKLAMatrixD compute_force_dervs(
			const CXF_DescriptorValues & desc, const int species
		) override;

	#endif


	/******************************************************/


	double m_cutoff;
	int m_n_species;

	std::function<void( std::vector<double> &, double, double, const std::vector<double> & )> m_cutoff_function;
	std::string m_cutoff_name;
	std::vector<double> m_cutoff_hyps;

};




#endif
