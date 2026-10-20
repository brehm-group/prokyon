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


#ifndef INC__Y_GRAD_H
#define INC__Y_GRAD_H


// This file must always be the first include
#include "../core/pk_global.h"


#include "../core/pk_linalg.h"

#include <vector>




// Spherical harmonics.
void get_Y(
	CPKInstance & inst,
	std::vector<double> & Y, std::vector<double> & Yx,
	std::vector<double> & Yy, std::vector<double> & Yz, const double x,
	const double y, const double z, const int l
);




void get_complex_Y(
	CPKInstance & inst,
	CPKLAVectorC & Y, CPKLAVectorC & Yx,
	CPKLAVectorC & Yy, CPKLAVectorC & Yz, const double x,
	const double y, const double z, const int l
);




#endif