/*########################################################################
######       ______               _                                 ######
######       | ___ \             | |                                ######
######       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ######
######       |  __/ | '__| / _ \ | |/ /| | | | / _ \ | '_ \         ######
######       | |    | |   | (_) ||   < | |_| || (_) || | | |        ######
######       |_|    |_|    \___/ |_|\_\ \__, | \___/ |_| |_|        ######
######                                   __/ |                      ######
######    On-the-fly Machine Learning   |___/                       ######
######        Force Field Library                                   ######
######                                                              ######
######    https://prokyon-lib.org/                                  ######
######                                                              ######
######    (c) Omid Shayestehpour, Hossam Elgabarty,                 ######
######        Robert Schade, Christian Dressler, Martin Brehm       ######
######        2024 - 2026                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software under MIT license                           ######
######                                                              ######
########################################################################*/


//>>>HEADER


// This file must always be the first include
#include "../pk_config.h"



#ifdef PK_MODEL_XFLARE



const char *GetRevisionInfo_pk_model_xflare_optimize( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pk_model_xflare_optimize() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "pk_model_xflare.h"

#include "pk_tools.h"

#include "../xflare/kernels/norm_dot_icm.h"
#include "../xflare/sparse_gp.h"


#define PK_MODEL_XFLARE_IMPLEMENTATION // Second time to include the PIMPL class declaration
#include "pk_model_xflare.h"


#include "../../contrib/l-bfgs-b-c/lbfgsbc.h"

#include <vector>
#include <string>
#include <cmath>
#include <limits>






// The optimizer works on log( hyperparameter ), which keeps every hyperparameter positive

static void Opt_To_LocalHyps( std::vector<double> & local_hyps, const double *x_opt, const std::vector<int> & hypidx ) {

	for (int z=0;z<(int)hypidx.size();z++)
		local_hyps[ hypidx[ z ] ] = exp( x_opt[ z ] );
}



static void LocalHyps_To_Opt( const std::vector<double> & local_hyps, double *x_opt, const std::vector<int> & hypidx ) {

	for (int z=0;z<(int)hypidx.size();z++)
		x_opt[ z ] = log( local_hyps[ hypidx[ z ] ] );
}




/**
 * @brief Maximizes the log marginal likelihood of the sparse GP over the hyperparameters (L-BFGS, in log space).
 *
 * The model is left at the best hyperparameters found, with its matrices updated.
 *
 * @param nsteps        Maximum number of L-BFGS iterations.
 * @param thresh        Stop when the norm of the log-space gradient per label falls below this value.
 * @param trust_radius  Maximum change of each log( hyperparameter ) per L-BFGS-B run (box restarted at its edge), < 0 = off.
 */
int CPKModel_XFlare::Optimize_Hyperparameters_LBFGS( int nsteps, double thresh, double trust_radius ) {

	double f;
	long int m, n;
	long int task;
	double factr;
	long int csave;
	double dsave[29];
	long int isave[44];
	long int lsave[4];
	double pgtol;
	long int iprint;
	double tf;
	bool fin;

	int z, z2, i, steps, ret;
	std::vector<int> flags, hypidx;
	std::vector<std::string> salabels;
	std::vector<std::string> saunitstrings;
	std::vector<double> hypunit; // Divisor that converts each hyperparameter to input units
	std::vector<int> no_energy_unit; // 1 for kernel hyperparameters other than sigma
	bool aborted;
	char buf[256];

	int ntry;
	int iter_total;      // L-BFGS iterations over all restarts, limited by nsteps
	int iter_at_restart; // iter_total at the last new trust-radius box
	bool new_box;


	CXF_SparseGP *gp = m_pImpl->m_pSGPModel;

	PK_TIMER_START_1( XFLARE_ML_OptimizeHyps );

	m_IN.pkiprintf( PK_COL_WHITE, "\n>>>>>> Hyperparameter Optimization >>>>>>\n\n" );

	m = 5;
	ntry = 0;
	iter_total = 0;
	iter_at_restart = -1;
	new_box = false;
	steps = 0;

	m_IN.pkiprintf( "    nsteps  = %d\n", nsteps );
	m_IN.pkiprintf( "    thresh  = %g (per label, %d labels)\n", thresh, gp->m_n_labels );
	m_IN.pkiprintf( "    history = %ld\n", m );
	m_IN.pkiprintf( "\n" );

	std::vector<double> local_hyps = gp->m_hyperparameters;


	for (z=0;z<gp->m_n_kernels;z++) {

		const CXF_Kernel *kern = gp->m_kernels[ z ];
		const int n_kernel_hyps = (int)kern->m_kernel_hyperparameters.size();

		for (z2=0;z2<n_kernel_hyps;z2++) {
			const char *p_unit_string;
			salabels.push_back( "" );
			if (gp->m_n_kernels > 1) {
				sprintf( buf, "K%d_", z+1 );
				salabels.back() += (const char*)buf;
			}
			if (z2 == 0) {
				strcpy( buf, "Sigma" );
				p_unit_string = "kJ mol^-1";
			} else {
				sprintf( buf, "P%d", z2+1 );
				p_unit_string = "";
			}
			salabels.back() += (const char*)buf;
			saunitstrings.push_back( p_unit_string );

			// Sigma carries the energy unit, the other kernel hyperparameters do not
			hypunit.push_back( (z2 == 0) ? m_fUnitFactor : 1.0 );
			no_energy_unit.push_back( (z2 == 0) ? 0 : 1 );
		}

		const int hyp_base = (int)flags.size();
		flags.resize( hyp_base + n_kernel_hyps, 1 );

		const CXF_NormalizedDotProduct_ICM *icm = dynamic_cast<const CXF_NormalizedDotProduct_ICM*>( kern );

		if (icm != NULL) {

			// Only the off-diagonal ICM coefficients, which carry the cross-species coupling, stay free
			int icm_counter = 0;
			for (int ti = 0; ti < icm->m_no_types; ti++) {
				for (int j = ti; j < icm->m_no_types; j++) {
					if (ti == j)
						flags[ hyp_base + 1 + icm_counter ] = 0;
					icm_counter++;
				}
			}
		}
	}

	salabels.push_back( "N(E)" );
	saunitstrings.push_back( "kJ mol^-1" );

	salabels.push_back( "N(F)" );
	saunitstrings.push_back( "kJ mol^-1 Angstrom^-1" );

	salabels.push_back( "N(S)" );
	saunitstrings.push_back( "kJ mol^-1 Angstrom^-3" );

	// The GP holds the energy noise of the whole frame, it is printed per atom
	hypunit.push_back( m_fUnitFactor * GetAtomCount() );
	hypunit.push_back( m_fUnitFactor );
	hypunit.push_back( m_fUnitFactor );
	no_energy_unit.resize( no_energy_unit.size() + 3, 0 );

	// A noise is only free if there are labels of its kind
	flags.push_back( (gp->m_n_energy_labels > 0) ? 1 : 0 );
	flags.push_back( (gp->m_n_force_labels  > 0) ? 1 : 0 );
	flags.push_back( (gp->m_n_stress_labels > 0) ? 1 : 0 );

	if (flags.size() != gp->m_hyperparameters.size()) {
		m_IN.pkiprintf_err( "\nCPKModel_XFlare::Optimize_Hyperparameters_LBFGS(): Error: Built " PK_PF_ST " flags for " PK_PF_ST " hyperparameters.\n\n",
			flags.size(), gp->m_hyperparameters.size() );
		PK_TIMER_STOP_1( XFLARE_ML_OptimizeHyps );
		return PK_ERR_INTERNAL;
	}


	n = 0;
	for (z=0;z<(int)flags.size();z++)
		if (flags[z] != 0)
			n++;

	if (n == 0) {
		m_IN.pkiprintf_warn( "\nCPKModel_XFlare::Optimize_Hyperparameters_LBFGS(): Warning: No free hyperparameters, skipping the optimization.\n\n" );
		PK_TIMER_STOP_1( XFLARE_ML_OptimizeHyps );
		return PK_SUCCESS;
	}

	hypidx.resize( n );

	m_IN.pkiprintf( "This is a %d-dimensional optimization problem.\n\n", (int)n );
	//m_IN.pkiprintf( "Values in input units: Sigma in kJ/mol, N(E) in kJ/mol per atom, N(F) in kJ/mol/A, N(S) in kJ/mol/A^3.\n\n" );

	m_IN.pkiprintf( "Current values:\n" );
	i = 0;
	for (z=0;z<(int)local_hyps.size();z++) {
		if (flags[z] != 0) {
			hypidx[ i ] = z;
			m_IN.pkiprintf( "%3d: %10s  %12s %s\n", i+1, salabels[ z ].c_str(),
				FormatReal_Crop_TrailingSpace( local_hyps[ z ] / hypunit[ z ], 12, 6 ).c_str(), saunitstrings[ z ].c_str() );
			i++;
		}
	}


	// The Cholesky_M solver keeps the cache up to date between the optimizations
	// The gradient no longer reads the KnK cache
	//if (!gp->KnK_cache_usable())
	//	gp->precompute_KnK();


	// max C_kk at the start point. The model has factorized that C already, so the guard below lets trial points reach it
	double c_max_start = 0.0;
	if ((m_iSolverMethod == XFLARE_SOLVER_CHOLESKY_C) && gp->C_mat_cache_usable())
		c_max_start = gp->C_mat_max_diagonal( local_hyps );


	tf = (double)(sizeof(double) * (4*n + (2*m + 5)*n + 12*m*m + 12*m) + sizeof(long int) * (4*n));

	m_IN.pkiprintf( "\nAllocating %s of memory for L-BFGS working space...\n", FormatBytes( tf ).c_str() );

	std::vector<double> l( n );   // Lower bounds of the variables
	std::vector<double> u( n );   // Upper bounds of the variables
	std::vector<double> x( n );   // Current position
	std::vector<double> g( n );   // Gradient at that position
	std::vector<long int> nbd( n ); // Type of bounds
	std::vector<double> wa( (2*m + 5)*n + 12*m*m + 12*m ); // Working array
	std::vector<long int> iwa( 3*n ); // Working array


	// The point evaluated last is not necessarily the best one (e.g. after a failed line search)
	std::vector<double> best_hyps, last_hyps;
	double best_lml = 0.0;
	double last_likelihood = 0.0;

	// f and g of last_hyps, reused when a restart asks for the same point again
	double last_f = 0.0;
	std::vector<double> last_g( n );
	bool edge;

	// f at the current L-BFGS-B iterate, where its line search starts. The C guard below reports points above that
	double f_iter = 0.0;
	bool f_iter_set = false;


	// We suppress the default output
	iprint = -1;

	// We suppress both code-supplied stopping tests because the
	// user is providing his own stopping criteria.
	factr = 0.0;
	pgtol = 0.0;


_retry:

	// Bounds:  0 - unbounded,  2 - lower and upper bound (only used for the trust radius)
	for (z=0;z<n;z++)
		nbd[ z ] = (trust_radius >= 0) ? 2 : 0;

	// A new box keeps x as it is, the point evaluated last, so its f and g can be reused
	if (!new_box) {

		LocalHyps_To_Opt( local_hyps, x.data(), hypidx );

		// log() cannot represent a start value <= 0, which only kernel hyperparameters
		// without an energy unit can legitimately have (e.g. an ICM coefficient of 0)
		for (z=0;z<n;z++)
			if ((no_energy_unit[ hypidx[ z ] ] != 0) && (local_hyps[ hypidx[ z ] ] <= 0))
				x[ z ] = log( 0.01 );
	}

	// The trust radius is a box in log space around the start point of this run. L-BFGS-B
	// requires fixed bounds during a run, so the box only moves by restarting (CONV_GRAD below).
	if (trust_radius >= 0) {
		for (z=0;z<n;z++) {
			l[ z ] = x[ z ] - trust_radius;
			u[ z ] = x[ z ] + trust_radius;
		}
	}

	if (new_box) {

		//m_IN.pkiprintf( "     - | New trust-radius box around the current point\n" );
		new_box = false;

	} else {

		m_IN.pkiprintf( "\n\n" );

		m_IN.pkiprintf( "  Step" );
		m_IN.pkiprintf( " |  Likelihood" );
		m_IN.pkiprintf( " |      Change" );
		for (z=0;z<n;z++)
			m_IN.pkiprintf( " | %10s", salabels[ hypidx[ z ] ].c_str() );
		m_IN.pkiprintf( " |  Grad. Norm" );
		m_IN.pkiprintf( "\n" );

		m_IN.pkiprintf( " ------|-------------|-------------" );
		for (z=0;z<n;z++)
			m_IN.pkiprintf( "|------------" );
		m_IN.pkiprintf( "|-------------------" );
		m_IN.pkiprintf( "\n" );

		steps = 0;
	}

	task = START;
	fin = false;
	aborted = false;
	f_iter_set = false;

	// ------- The beginning of the loop ----------
_next:


	// This is the call to the L-BFGS-B code.
	setulb( &n, &m, x.data(), l.data(), u.data(), nbd.data(), &f, g.data(), &factr, &pgtol, wa.data(), iwa.data(), &task,
		&iprint, &csave, lsave, isave, dsave, -1.0 );


	if ( IS_FG(task) ) {

		// The minimization routine has returned to request the
		// function f and gradient g values at the current x.

		// The kernels rescale their stored matrices by the change of sigma, so a zero
		// or infinite hyperparameter would destroy them: stop before evaluating there
		std::vector<double> trial_hyps = local_hyps;
		Opt_To_LocalHyps( trial_hyps, x.data(), hypidx );

		for (z=0;z<n;z++) {
			if (!std::isfinite( trial_hyps[ hypidx[ z ] ] ) || (trial_hyps[ hypidx[ z ] ] == 0)) {
				m_IN.pkiprintf_warn( "\n\nWarning: L-BFGS requested %s = %g, which cannot be evaluated.\n",
					salabels[ hypidx[ z ] ].c_str(), trial_hyps[ hypidx[ z ] ] / hypunit[ hypidx[ z ] ] );
				aborted = true;
			}
		}

		if (aborted)
			goto _done;

		if (trial_hyps == last_hyps) {
			f = last_f;
			for (z=0;z<n;z++)
				g[ z ] = last_g[ z ];
			if (!f_iter_set) {
				f_iter = f;
				f_iter_set = true;
			}
			goto _next;
		}

		// C >= I gives each pivot of its Cholesky a margin of 1, against a rounding error of about n eps C_kk.
		// The cache gives max C_kk at the trial point before it is set, so a C too large to factorize safely is never formed.
		// The labels make C grow at fixed noises, so a C no larger than at the start point, which the model factorized, still passes.
		// A barrier: such a point goes back to L-BFGS-B unevaluated, with f just above the start of the line search and the slope reversed.
		// Its cubic and quadratic fits then both put the next trial halfway, so each rejection halves the step
		if ((m_iSolverMethod == XFLARE_SOLVER_CHOLESKY_C) && gp->C_mat_cache_usable()) {
			const double c_max = gp->C_mat_max_diagonal( trial_hyps );
			// The tolerance absorbs the rounding of exp( log( h ) ) at the start point
			if ((gp->m_n_sparse * std::numeric_limits<double>::epsilon() * c_max > 1.0e-2) && (c_max > c_max_start * (1.0 + 1.0e-12))) {
				//m_IN.pkiprintf_warn( "\n\nWarning: L-BFGS requested hyperparameters at which C = I + B^T B would be too large to factorize safely (max C_kk %.1e, %.1e at the start), a noise far below sigma.\n",
				//	c_max, c_max_start );
				//aborted = true;
				//goto _done;
				const double c_limit = std::max( 1.0e-2 / (gp->m_n_sparse * std::numeric_limits<double>::epsilon()), c_max_start );
				m_IN.pkiprintf( "     - | C = I + B^T B too large to factorize safely (max C_kk %.3e, limit %.3e), shorter step\n", c_max, c_limit );
				const double f_ref = std::max( f_iter, last_f );
				f = f_ref + 1.0e-12 * (1.0 + fabs( f_ref ));
				for (z=0;z<n;z++)
					g[ z ] = -last_g[ z ];
				goto _next;
			}
		}

		steps++;

		local_hyps = trial_hyps;

		if ((ret = SetHyperparameters( local_hyps )) != PK_SUCCESS) {
			PK_TIMER_STOP_1( XFLARE_ML_OptimizeHyps );
			return ret;
		}

		last_hyps = local_hyps;

		gp->compute_likelihood_gradient_stable();

		// Per label: the first bounded L-BFGS-B step and the threshold do not depend on the number of labels
		const double n_labels = (double)gp->m_n_labels;

		f = -gp->m_log_marginal_likelihood / n_labels;

		tf = 0;
		for (z=0;z<n;z++) {
			// Chain rule for the coordinate transformation to log space
			g[ z ] = -local_hyps[ hypidx[ z ] ] * gp->m_likelihood_gradient( hypidx[ z ] ) / n_labels;
			tf += SQR( g [ z ] );
		}
		tf = sqrt( tf );

		if (!std::isfinite( f ) || !std::isfinite( tf )) {
			m_IN.pkiprintf_warn( "\n\nWarning: The likelihood or its gradient is not finite at step %d.\n", steps );
			aborted = true;
			goto _done;
		}

		last_f = f;
		for (z=0;z<n;z++)
			last_g[ z ] = g[ z ];

		if (!f_iter_set) {
			f_iter = f;
			f_iter_set = true;
		}

		if (best_hyps.empty() || (gp->m_log_marginal_likelihood > best_lml)) {
			best_hyps = local_hyps;
			best_lml = gp->m_log_marginal_likelihood;
		}

		m_IN.pkiprintf( "  %4d", steps );
		if (fabs( gp->m_log_marginal_likelihood ) < 99900.0)
			m_IN.pkiprintf( " | %11.4f", gp->m_log_marginal_likelihood );
		else
			m_IN.pkiprintf( " | %11.4E", gp->m_log_marginal_likelihood );
		if (steps != 1) {
			const double chg = gp->m_log_marginal_likelihood - last_likelihood;
			if ((chg > 999999.0) || (chg < -99999.0))
				m_IN.pkiprintf( " | %11.4E", chg );
			else
				m_IN.pkiprintf( " | %11.4f", chg );
		} else
			m_IN.pkiprintf( " | %11s", "" );
		for (z=0;z<n;z++)
			m_IN.pkiprintf( " | %10.5f", local_hyps[ hypidx[ z ] ] / hypunit[ hypidx[ z ] ] );
		if (fabs( tf ) < 9900.0)
			m_IN.pkiprintf( " | %11.5f", tf );
		else
			m_IN.pkiprintf( " | %11.4E", tf );
		m_IN.pkiprintf( "\n" );

		last_likelihood = gp->m_log_marginal_likelihood;

		if (tf < thresh) {
			m_IN.pkiprintf( "\n\nThe minimization has converged.\n\n" );
			task = STOP_GRAD;
			fin = true;
		}

		goto _next;
	}


	if (task == NEW_X) {

		// The minimization routine has returned with a new iterate.

		// A line search that ends in a dcsrch warning (step at STEPMIN, XTOL) accepts its last trial as it is, which may
		// be a barrier point that was never evaluated. Then restart from the best point, as after a failed line search
		std::vector<double> iter_hyps = local_hyps;
		Opt_To_LocalHyps( iter_hyps, x.data(), hypidx );

		if (iter_hyps != last_hyps) {
			m_IN.pkiprintf_warn( "\n\nWarning: The line search ended on a point beyond the C limit, which was not evaluated.\n" );
			if ((ntry < 5) && !best_hyps.empty()) {
				ntry++;
				m_IN.pkiprintf( "\nRestarting the optimization from the best point (try %d/5)...\n\n", ntry );
				local_hyps = best_hyps;
				goto _retry;
			}
			m_IN.pkiprintf_warn( "The minimization did not converge.\n\n" );
			goto _done;
		}

		// An evaluated point, f is its value
		f_iter = f;

		iter_total++;

		if (iter_total >= nsteps) {
			m_IN.pkiprintf_warn( "\n\nWarning: The minimization reached the maximum number of steps but did not converge.\n\n" );
			task = STOP_ITER;
			fin = true;
		}

		Opt_To_LocalHyps( local_hyps, x.data(), hypidx );

		// A coordinate on the edge of the box with the gradient pointing outward:
		// the optimum lies outside, so continue from here with a new box (g is the gradient at x)
		if ((trust_radius >= 0) && !fin) {
			edge = false;
			for (z=0;z<n;z++)
				if (((x[ z ] <= l[ z ]) && (g[ z ] > 0)) || ((x[ z ] >= u[ z ]) && (g[ z ] < 0)))
					edge = true;
			if (edge) {
				iter_at_restart = iter_total;
				new_box = true;
				goto _retry;
			}
		}

		goto _next;
	}

	if (task == CONV_GRAD) {
		// With pgtol = 0 this means: the best point of the box lies on its edge
		if ((trust_radius >= 0) && (iter_total > iter_at_restart)) {
			iter_at_restart = iter_total;
			new_box = true;
			goto _retry;
		}
		if (trust_radius >= 0)
			m_IN.pkiprintf_warn( "\n\nWarning: A new trust-radius box brought no progress.\n" );
		else
			m_IN.pkiprintf( "\n\nThe minimization has converged (projected gradient is zero).\n\n" );
		fin = (trust_radius < 0);
	}

	if ( LBFGS_IS_ERROR( task ) ) {
		m_IN.pkiprintf_warn( "\n\nWarning: L-BFGS returned an error (%ld).\n", task );
		m_IN.pkiprintf_warn( "The minimization did not converge.\n\n" );
		fin = true;
	}

	if (task == ABNORMAL) {
		m_IN.pkiprintf_warn( "\n\nWarning: The line search failed (curvature along search direction is zero).\n" );
		if (ntry < 5) {
			ntry++;
			m_IN.pkiprintf( "\nRestarting the optimization (try %d/5)...\n\n", ntry );
			// local_hyps holds the last trial of the failed line search, usually worse than the iterate
			if (!best_hyps.empty())
				local_hyps = best_hyps;
			goto _retry;
		}
		m_IN.pkiprintf_warn( "The minimization did not converge.\n\n" );
		fin = true;
	}

	if (task == CONV_F) {
		m_IN.pkiprintf_warn( "\n\nWarning: The change in likelihood became too small.\n" );
		if (ntry < 5) {
			ntry++;
			m_IN.pkiprintf( "\nRestarting the optimization (try %d/5)...\n\n", ntry );
			goto _retry;
		}
		m_IN.pkiprintf_warn( "The minimization did not converge.\n\n" );
		fin = true;
	}

	if (!fin) {
		m_IN.pkiprintf_warn( "\n\nWarning: The minimization did not converge.\n" );
		m_IN.pkiprintf_warn( "L-BFGS return code: %ld\n\n", task );
	}

	// ---------- The end of the loop -------------

_done:

	if (aborted)
		m_IN.pkiprintf_warn( "The minimization was stopped.\n\n" );

	if (!best_hyps.empty() && (best_hyps != last_hyps)) {
		m_IN.pkiprintf( "Going back to the best hyperparameters found (likelihood %f).\n\n", best_lml );
		if ((ret = SetHyperparameters( best_hyps )) != PK_SUCCESS) {
			PK_TIMER_STOP_1( XFLARE_ML_OptimizeHyps );
			return ret;
		}
	}

	m_IN.pkiprintf( "Final values:\n" );
	for (z=0;z<n;z++)
		m_IN.pkiprintf( "%3d: %10s  %12.6f %s\n", z+1, salabels[ hypidx[ z ] ].c_str(),
			gp->m_hyperparameters[ hypidx[ z ] ] / hypunit[ hypidx[ z ] ], saunitstrings[ hypidx[ z ] ].c_str() );

	// Free the KnK cache, the add/remove functions would keep updating it for nothing
	// The Cholesky_M solver keeps it up to date and uses it
	// Not built above anymore
	//if (m_iSolverMethod != XFLARE_SOLVER_CHOLESKY_M)
	//	gp->KnK_cache_clear();

	m_IN.pkiprintf( PK_COL_WHITE, "\n<<<<<< Hyperparameter Optimization <<<<<<\n\n" );

	PK_TIMER_STOP_1( XFLARE_ML_OptimizeHyps );

	return PK_SUCCESS;
}



#endif


