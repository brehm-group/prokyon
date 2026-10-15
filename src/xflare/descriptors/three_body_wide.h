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



class ThreeBodyWide : public Descriptor {
public:

	double cutoff;
	int n_species;

	std::function<void( std::vector<double> &, double, double, std::vector<double> )> cutoff_function;
	std::string cutoff_name;
	std::vector<double> cutoff_hyps;

	ThreeBodyWide( CPKInstance & inst );

	ThreeBodyWide( CPKInstance & inst, double cutoff, int n_species, const std::string & cutoff_name, const std::vector<double> & cutoff_hyps );

	DescriptorValues compute_struc( Structure & structure );

	double max_cutoff() const { return cutoff; }

#ifdef PK_XFLARE_LOWMEM
	CPKMatrixD compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	);

	CPKMatrixD compute_force_dervs(
		const DescriptorValues & desc, const int species
	);
#endif
};



#endif
