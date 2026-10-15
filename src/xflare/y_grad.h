#ifndef Y_GRAD_H
#define Y_GRAD_H


#include "../core/pk_linalg.h"
#include <vector>



// Spherical harmonics.
void get_Y(
	std::vector<double> & Y, std::vector<double> & Yx,
	std::vector<double> & Yy, std::vector<double> & Yz, const double x,
	const double y, const double z, const int l
);



void get_complex_Y(
	CPKVectorC & Y, CPKVectorC & Yx,
	CPKVectorC & Yy, CPKVectorC & Yz, const double x,
	const double y, const double z, const int l
);



#endif