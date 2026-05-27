#ifndef THREE_BODY_WIDE_H
#define THREE_BODY_WIDE_H

#include "descriptor.h"
#include "../structure.h"
#include <string>
#include <vector>
#include <functional>
#include "../../pk_linalg.h"



class ThreeBodyWide : public Descriptor {
public:

	double cutoff;
	int n_species;

	std::function<void( std::vector<double> &, double, double, std::vector<double> )> cutoff_function;
	std::string cutoff_name;
	std::vector<double> cutoff_hyps;

	std::string descriptor_name = "ThreeBodyWide";

	ThreeBodyWide();

	ThreeBodyWide( double cutoff, int n_species, const std::string & cutoff_name, const std::vector<double> & cutoff_hyps );

	DescriptorValues compute_struc( Structure & structure );

#ifdef PK_FLARE_LOWMEM  
	CPKMatrixD compute_force_dot(
		const CPKMatrixD & env_descriptors, const DescriptorValues & desc, const int species
	);
	CPKMatrixD compute_force_dervs(
		const DescriptorValues & desc, const int species
	);
#endif
};



#endif
