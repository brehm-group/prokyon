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


#ifndef INC__CUTOFFS_H
#define INC__CUTOFFS_H


// This file must always be the first include
#include "../core/pk_global.h"


#include "../core/pk_linalg.h"

#include <vector>
#include <string>
#include <functional>




enum class CutoffType {
	None,        // f_c(r) = 1 for r <= r_cut
	Quadratic,	 // FLARE default: f_c(r) = (r_cut - r)^2
	Polynomial,	 // Klicpera/DimeNet: C2-smooth polynomial with exponent cutoff_p
	RationalHermite
};




// Radial cutoff functions.
void polynomial_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps );

void power_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps );

void quadratic_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps );

void cos_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps );

void hard_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps );

void rational_hermite_cutoff( std::vector<double> & rcut_vals, double r, double rcut, const std::vector<double> & cutoff_hyps );

void set_cutoff(
		const std::string & cutoff_function,
		std::function<void(std::vector<double> &, double, double, const std::vector<double> & )> & cutoff_pointer
);



#endif