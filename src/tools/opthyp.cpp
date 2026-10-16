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
######    (c) Hossam Elgabarty, Omid Shayestehpour,                 ######
######        Robert Schade, Martin Brehm                           ######
######        2024 - 2026                                           ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software under MIT license                           ######
######                                                              ######
########################################################################*/


//>>>HEADER


// This file must always be the first include
#include "../pk_config.h"



#ifdef PK_BUILD_OLD_PKTOOL



const char *GetRevisionInfo_opthyp( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_opthyp() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "ml.h"
#include "../xflare/sparse_gp.h"
#include "../xflare/kernels/norm_dot_icm.h"
#include <vector>




void CMLModel::Optimize_Hyperparameters( int nsteps, double thresh, double trust_radius,
		const std::vector<double> *lower_bounds, const std::vector<double> *upper_bounds ) {

	pkprintf( PK_COL_WHITE, "\n>>>>>> Hyperparameter Optimization >>>>>>\n\n" );

	Optimize_Hyperparameters_LBFGS( nsteps, thresh, trust_radius, lower_bounds, upper_bounds );

	//Optimize_Hyperparameters_CG( nsteps, thresh, trust_radius, lower_bounds, upper_bounds );

	pkprintf( PK_COL_WHITE, "\n<<<<<< Hyperparameter Optimization <<<<<<\n\n\n" );
}



void Opt_To_LocalHyps( std::vector<double> & local_hyps, const double *x_opt, const std::vector<int> & hypidx ) {

	for (int z=0;z<(int)hypidx.size();z++)
		local_hyps[ hypidx[ z ] ] = exp( x_opt[ z ] );
		//local_hyps[ hypidx[ z ] ] = x_opt[ z ];
}



void LocalHyps_To_Opt( const std::vector<double> & local_hyps, double *x_opt, const std::vector<int> & hypidx ) {

	for (int z=0;z<(int)hypidx.size();z++)
		x_opt[ z ] = log( local_hyps[ hypidx[ z ] ] );
		//x_opt[ z ] = local_hyps[ hypidx[ z ] ];
}




#if 0

#include "../contrib/lmfit/lmmin.h"


struct lmmin_data {
	CMLModel *pmodel;
	std::vector<int> *hypidx;
	int steps;
};



void evaluate_lm( const double *p, int n, const void *data, double *f, int *info ) {

	int z;
	double tf;

	lmmin_data *dat = (lmmin_data*)data;
	CMLModel *pmodel = dat->pmodel;
	std::vector<double> local_hyps = pmodel->m_pSGPModel->hyperparameters;

	dat->steps++;

	for (z=0;z<n;z++)
		local_hyps[ (*dat->hypidx)[ z ] ] = p[ z ];

	pmodel->SetHyperparameters( local_hyps );

	pmodel->m_pSGPModel->compute_likelihood_gradient_stable( true );

	f[ 0 ] = -pmodel->m_pSGPModel->log_marginal_likelihood;

	tf = 0;
	for (z=0;z<n;z++) {
		//f[ z ] = pmodel->m_pSGPModel->likelihood_gradient( (*dat->hypidx)[ z ] );
		tf += SQR( f[ z ] );
	}
	tf = sqrt( tf );

	pkprintf( "  %4d", dat->steps );
	if (fabs( pmodel->m_pSGPModel->log_marginal_likelihood ) < 9900.0)
		pkprintf( " | %10.4f", pmodel->m_pSGPModel->log_marginal_likelihood );
	else
		pkprintf( " | %10.3E", pmodel->m_pSGPModel->log_marginal_likelihood );
	for (z=0;z<n;z++)
		pkprintf( " | %10.5f", local_hyps[ (*dat->hypidx)[ z ] ] );
	if (fabs( tf ) < 9900.0)
		pkprintf( " | %11.5f", tf );
	else
		pkprintf( " | %11.4E", tf );
	pkprintf( "\n" );
}



void CMLModel::Optimize_Hyperparameters() {

	int z, z2, i, n;
	std::vector<int> flags, hypidx;
	std::vector<std::string> salabels;
	char buf[256];
	double *p;



	pkprintf( PK_COL_WHITE, "\n>>>>>> Hyperparameter Optimization >>>>>>\n\n" );

	//m_pSGPModel->m_fEnergyUnitFactor = 5.5 * m_fUnitFactor * 100.0; // Work with eV internally
	m_pSGPModel->m_fEnergyUnitFactor = m_fUnitFactor * 100.0; // Work with eV internally

	//std::vector<double> local_hyps = m_pSGPModel->hyperparameters;

	for (z=0;z<m_pSGPModel->n_kernels;z++) {
		for (z2=0;z2<m_pSGPModel->kernels[ z ]->kernel_hyperparameters.size();z2++) {
			salabels.push_back( "" );
			if (m_pSGPModel->n_kernels > 1) {
				sprintf( buf, "K%d_", z+1 );
				salabels.back() += (const char*)buf;
			}
			if (z2 == 0)
				strcpy( buf, "Sigma" );
			else
				sprintf( buf, "P%d", z2+1 );
			salabels.back() += (const char*)buf;
		}
	}
	salabels.push_back( "N(E)" );
	salabels.push_back( "N(F)" );
	salabels.push_back( "N(S)" );


	flags = std::vector<int>( m_pSGPModel->hyperparameters.size(), 1 );

	if (!m_bEnergy)
		flags[ flags.size()-3 ] = 0; // No energies: exclude energy noise

	#ifndef PK_XFLARE_STRESS
		flags[ flags.size()-1 ] = 0; // No stress training: exclude stress noise
	#endif

	n = 0;
	for (z=0;z<(int)flags.size();z++)
		if (flags[z] != 0)
			n++;

	hypidx.resize( n );

	pkprintf( "This is a %d-dimensional optimization problem.\n\n", n );

	pkprintf( "Current values:\n" );
	i = 0;
	for (z=0;z<(int)m_pSGPModel->hyperparameters.size();z++) {
		if (flags[z] != 0) {
			hypidx[ i ] = z;
			pkprintf( "%3d: %10s  %f\n", i+1, salabels[ z ].c_str(), m_pSGPModel->hyperparameters[ z ] );
			i++;
		}
	}

	p = new double[ n ];

	for (z=0;z<n;z++)
		p[ z ] = m_pSGPModel->hyperparameters[ hypidx[ z ] ];


	m_pSGPModel->precompute_KnK();

	lmmin_data data;

	data.pmodel = this;
	data.steps = 0;
	data.hypidx = &hypidx;


	lm_control_struct control = lm_control_double;
	lm_status_struct  status;
	control.verbosity  = 31;

	lmmin( n, p, 1, NULL, &data, evaluate_lm, &control, &status );

	pkprintf( "\n" );
	pkprintf( "lmmin status after %d function evaluations:\n  %s\n", status.nfev, lm_infmsg[status.outcome] );


	delete[] p;

	pkprintf( PK_COL_WHITE, "\n<<<<<< Hyperparameter Optimization <<<<<<\n\n\n" );
}

#endif





#if 1


#include "../../contrib/l-bfgs-b-c/lbfgsbc.h"



void CMLModel::Optimize_Hyperparameters_LBFGS( int nsteps, double thresh, double trust_radius,
		const std::vector<double> *lower_bounds, const std::vector<double> *upper_bounds ) {

	double f;
	long int m, n;
	long int taskValue;
	long int *task = &taskValue;
	double factr;
	long int csaveValue;
	long int *csave = &csaveValue;
	double dsave[29];
	long int isave[44];
	long int lsave[4];
	double pgtol;
	long int iprint;

	double *l; // Lower Bound of Variables
	double *u; // Lower Bound of Variables
	double *x; // Current Position
	double *g; // Gradient on that Position
	long int *nbd; // Type of bounds
	double *wa; // Working array, size = (2*m + 5)*n + 12*m^2 + 12*m
	long int *iwa; // Working array, size = 3*n
	double tf;
	bool fin;
	//int remainingstepcount;

	int z, z2, i, steps;
	std::vector<int> flags, hypidx;
	std::vector<std::string> salabels;
	char buf[256];

	std::vector<double> local_lower_bounds, local_upper_bounds;

	int ntry;



	//m = m_iHistory;
	m = 5;
	ntry = 0;

	pkprintf( "    nsteps  = %d\n", nsteps );
	pkprintf( "    thresh  = %f\n", thresh );
	pkprintf( "    history = %ld\n", m );
	pkprintf( "\n" );

	//m_pSGPModel->m_fEnergyUnitFactor = 5.5 * m_fUnitFactor * 100.0; // Work with eV internally
	m_pSGPModel->m_fEnergyUnitFactor = m_fUnitFactor * 100.0; // Work with eV internally

	std::vector<double> local_hyps = m_pSGPModel->m_hyperparameters;

	// Marks which hyperparameters take part in the optimization, in the same order as salabels.
	std::vector<int> hyp_free;

	for (z=0;z<m_pSGPModel->m_n_kernels;z++) {

		const CXF_Kernel *kern = m_pSGPModel->m_kernels[ z ];
		const int n_kernel_hyps = (int)kern->m_kernel_hyperparameters.size();

		for (z2=0;z2<n_kernel_hyps;z2++) {
			salabels.push_back( "" );
			if (m_pSGPModel->m_n_kernels > 1) {
				sprintf( buf, "K%d_", z+1 );
				salabels.back() += (const char*)buf;
			}
			if (z2 == 0)
				strcpy( buf, "Sigma" );
			else
				sprintf( buf, "P%d", z2+1 );
			salabels.back() += (const char*)buf;
		}

		const int hyp_base = (int)hyp_free.size();
		hyp_free.resize( hyp_base + n_kernel_hyps, 1 );

		const CXF_NormalizedDotProduct_ICM *icm = dynamic_cast<const CXF_NormalizedDotProduct_ICM*>( kern );

		if (icm != NULL) {

			// Only the off-diagonal ICM coefficients, which carry the cross-species coupling, stay free.
			int icm_counter = 0;
			for (int ti = 0; ti < icm->m_no_types; ti++) {
				for (int j = ti; j < icm->m_no_types; j++) {
					if (ti == j)
						hyp_free[ hyp_base + 1 + icm_counter ] = 0;
					icm_counter++;
				}
			}
		}
	}
	salabels.push_back( "N(E)" );
	salabels.push_back( "N(F)" );
	salabels.push_back( "N(S)" );

	hyp_free.resize( hyp_free.size() + 3, 1 ); // Energy, force and stress noise

	if (hyp_free.size() != m_pSGPModel->m_hyperparameters.size()) {
		pkprintf_err( "\nCMLModel::Optimize_Hyperparameters(): Error: Built " PK_PF_ST " flags for " PK_PF_ST " hyperparameters.\n\n",
			hyp_free.size(), m_pSGPModel->m_hyperparameters.size() );
		PKABORT;
	}


	flags = hyp_free;

	if (!m_bEnergy)
		flags[ flags.size()-3 ] = 0; // No energies: exclude energy noise

	#ifndef PK_XFLARE_STRESS
		flags[ flags.size()-1 ] = 0; // No stress training: exclude stress noise
	#endif

	n = 0;
	for (z=0;z<(int)flags.size();z++)
		if (flags[z] != 0)
			n++;

	hypidx.resize( n );

	pkprintf( "This is a %d-dimensional optimization problem.\n\n", (int)n );

	pkprintf( "Current values:\n" );
	i = 0;
	for (z=0;z<(int)local_hyps.size();z++) {
		if (flags[z] != 0) {
			hypidx[ i ] = z;
			pkprintf( "%3d: %10s  %f\n", i+1, salabels[ z ].c_str(), local_hyps[ z ] );
			i++;
		}
	}


	if (lower_bounds != NULL) { // User specified hard limits
		if ((int)lower_bounds->size() != n) {
			pkprintf_err( "\nCMLModel::Optimize_Hyperparameters(): Error: The supplied lower_bounds array has the wrong size (" PK_PF_ST " != %ld).\n\n",
				lower_bounds->size(), n );
			PKABORT;
		}
		local_lower_bounds.assign( lower_bounds->begin(), lower_bounds->end() );
	} else { // Default hard limits
		// Every slot needs a valid range
		local_lower_bounds = std::vector<double>( n, 0.01 );
	}


	if (upper_bounds != NULL) {// User specified hard limits
		if ((int)upper_bounds->size() != n) {
			pkprintf_err( "\nCMLModel::Optimize_Hyperparameters(): Error: The supplied upper_bounds array has the wrong size (" PK_PF_ST " != %ld).\n\n",
				upper_bounds->size(), n );
			PKABORT;
		}
		local_upper_bounds.assign( upper_bounds->begin(), upper_bounds->end() );
	} else { // Default hard limits
		local_upper_bounds = std::vector<double>( n, 1000.0 );
		local_upper_bounds[ 0 ] = 5.0; // Upper Limit Kernel Sigma
	}

	for (z=0;z<n;z++) {
		if (local_lower_bounds[ z ] >= local_upper_bounds[ z ]) {
			pkprintf_err( "\nCMLModel::Optimize_Hyperparameters(): Error: Hyperparameter %d lower bound %f >= upper bound %f.\n\n",
				z+1, local_lower_bounds[ z ], local_upper_bounds[ z ] );
			PKABORT;
		}
	}


	m_pSGPModel->precompute_KnK();



	tf = (double)(sizeof(double) * (4*n + (2*m + 5)*n + 12*m*m + 12*m) + sizeof(long int) * (4*n));

	pkprintf( "\nAllocating %s of memory for L-BFGS working space...\n", FormatBytes( tf ).c_str() );

	//l = new double[ n ];
	//u = new double[ n ];
	//x = new double[ n ];
	//g = new double[ n ];
	//nbd = new long int[ n ];
	//wa = new double[ (2*m + 5)*n + 12*m*m + 12*m ];
	//iwa = new long int[ 3*n ];
	PK_NEW_ARRAY( l, double, n );
	PK_NEW_ARRAY( u, double, n );
	PK_NEW_ARRAY( x, double, n );
	PK_NEW_ARRAY( g, double, n );
	PK_NEW_ARRAY( nbd, long int, n );
	PK_NEW_ARRAY( wa, double, (2*m + 5)*n + 12*m*m + 12*m );
	PK_NEW_ARRAY( iwa, long int, 3*n );



	// We suppress the default output.
	iprint = -1;

	// We suppress both code-supplied stopping tests because the
	// user is providing his own stopping criteria.
	factr = 0.0;
	pgtol = 0.0;


_retry:

	for (z=0;z<n;z++) {

		//x[ z ] = local_hyps[ hypidx[ z ] ];

		// Bounds:  0 - unbounded,  1 - only lower bound,  2 - lower and upper bound,  3 - only upper bound

		// Currently no bounds. Setting nbd to 2 enables the hard parameter limits, which the trust
		// radius then narrows further whenever that is enabled too.
		nbd[ z ] = 0;
		l[ z ]   = log( local_lower_bounds[ z ] );
		u[ z ]   = log( local_upper_bounds[ z ] );
	}

	LocalHyps_To_Opt( local_hyps, x, hypidx );

	// log() of a hyperparameter that is legitimately zero gives -inf
	for (z=0;z<n;z++)
		if (x[ z ] < l[ z ])
			x[ z ] = l[ z ];

	pkprintf( "\n\n" );

	pkprintf( "  Step" );
	pkprintf( " | Likelihood" );
	for (z=0;z<n;z++)
		pkprintf( " | %10s", salabels[ hypidx[ z ] ].c_str() );
	pkprintf( " |  Grad. Norm" );
	pkprintf( "\n" );

	pkprintf( " ------|------------" );
	for (z=0;z<n;z++)
		pkprintf( "|------------" );
	pkprintf( "|-------------------" );
	pkprintf( "\n" );

	*task = START;
	fin = false;
	steps = 0;

	// ------- The beginning of the loop ----------
_next:


	// Handle trust radius and hard parameter limits. Both are inert while nbd is 0 above, since
	// setulb() then ignores l and u; set nbd to 2 to put them into effect.
	//
	// Both are expressed in the space the optimizer works in, which is log( hyperparameter ),
	// so the limits have to go through log().
	for (z=0;z<n;z++) {
		l[ z ] = log( local_lower_bounds[ z ] );
		u[ z ] = log( local_upper_bounds[ z ] );
		if (trust_radius >= 0) {
			if (x[ z ] - trust_radius > l[ z ])
				l[ z ] = x[ z ] - trust_radius;
			if (x[ z ] + trust_radius < u[ z ])
				u[ z ] = x[ z ] + trust_radius;
		}
	}


	// This is the call to the L-BFGS-B code.
	setulb( &n, &m, x, l, u, nbd, &f, g, &factr, &pgtol, wa, iwa, task,
		&iprint, csave, lsave, isave, dsave, -1.0 /*m_fMaxStepLen / m_fTotScale*/ );


	if ( IS_FG(*task) ) {

		// The minimization routine has returned to request the
		// function f and gradient g values at the current x.
		// Compute function value f for the sample problem.

		steps++;

		//for (z=0;z<n;z++)
		//	local_hyps[ hypidx[ z ] ] = x[ z ];

		Opt_To_LocalHyps( local_hyps, x, hypidx );

		SetHyperparameters( local_hyps );

		m_pSGPModel->compute_likelihood_gradient_stable( true );

		f = -m_pSGPModel->m_log_marginal_likelihood;

		tf = 0;
		for (z=0;z<n;z++) {
			//g[ z ] = -m_pSGPModel->likelihood_gradient( hypidx[ z ] );
			// Apply the chain rule to the gradient if using coordinate transformation
			g[ z ] = -local_hyps[ hypidx[ z ] ] * m_pSGPModel->m_likelihood_gradient( hypidx[ z ] );
			//pkprintf( "@ %d:%f\n", z+1, g[z] );
			tf += SQR( g [ z ] );
		}
		tf = sqrt( tf );

		pkprintf( "  %4d", steps );
		if (fabs( m_pSGPModel->m_log_marginal_likelihood ) < 9900.0)
			pkprintf( " | %10.4f", m_pSGPModel->m_log_marginal_likelihood );
		else
			pkprintf( " | %10.3E", m_pSGPModel->m_log_marginal_likelihood );
		for (z=0;z<n;z++)
			pkprintf( " | %10.5f", local_hyps[ hypidx[ z ] ] );
		if (fabs( tf ) < 9900.0)
			pkprintf( " | %11.5f", tf );
		else
			pkprintf( " | %11.4E", tf );
		pkprintf( "\n" );

		if (tf < thresh) {
			pkprintf( "\n\nThe minimization has converged.\n\n" );
			*task = STOP_GRAD;
			fin = true;
		}

		goto _next;
	}


	if (*task == NEW_X) {

		// The minimization routine has returned with a new iterate.
		// At this point have the opportunity of stopping the iteration
		// or observing the values of certain parameters.

		if (isave[33] >= nsteps) {
			pkprintf( PK_COL_PINK, "\n\nWarning: The minimization reached the maximum number of steps but did not converge.\n\n" );
			*task = STOP_ITER;
			fin = true;
		}

		//for (z=0;z<n;z++)
		//	local_hyps[ hypidx[ z ] ] = x[ z ];

		Opt_To_LocalHyps( local_hyps, x, hypidx );

		goto _next;
	}

	if ( LBFGS_IS_ERROR( *task ) ) {
		pkprintf( PK_COL_PINK, "\n\nWarning: L-BFGS returned an error (%ld).\n", *task );
		pkprintf( PK_COL_PINK, "The minimization did not converge.\n\n" );
		fin = true;
	}

	if (*task == ABNORMAL) {
		pkprintf( PK_COL_PINK, "\n\nWarning: The line search failed (curvature along search direction is zero).\n" );
		if (ntry < 5) {
			ntry++;
			pkprintf( "\nRestarting the optimization (try %d/5)...\n\n", ntry );
			goto _retry;
		}
		pkprintf( PK_COL_PINK, "The minimization did not converge.\n\n" );
		fin = true;
	}

	if (*task == CONV_F) {
		pkprintf( PK_COL_PINK, "\n\nWarning: The change in likelihood became too small.\n" );
		if (ntry < 5) {
			ntry++;
			pkprintf( "\nRestarting the optimization (try %d/5)...\n\n", ntry );
			goto _retry;
		}
		pkprintf( PK_COL_PINK, "The minimization did not converge.\n\n" );
		fin = true;
	}

	if (!fin) {
		pkprintf( PK_COL_PINK, "\n\nWarning: The minimization did not converge.\n" );
		pkprintf( PK_COL_PINK, "L-BFGS return code: %ld\n\n", *task );
	}

	// ---------- The end of the loop -------------
	// If task is neither FG nor NEW_X we terminate execution.


	delete[] l;
	delete[] u;
	delete[] x;
	delete[] g;
	delete[] nbd;
	delete[] wa;
	delete[] iwa;
}



#endif





#if 1


extern "C" {
	#include "../../contrib/cg/cg.h"
}



std::vector<double> local_hyps;
std::vector<int> hypidx;
std::vector<std::string> salabels;
int steps;



double CG_Callback( int n, const double *x, double *dx, void *p, double ls_step ) {

	int z;
	double f, tf;


	CMLModel *pmod = (CMLModel*)p;

	steps++;

	for (z=0;z<n;z++)
		local_hyps[ hypidx[ z ] ] = x[ z ];

	pmod->SetHyperparameters( local_hyps );

	pmod->m_pSGPModel->compute_likelihood_gradient_stable( true );

	f = -pmod->m_pSGPModel->m_log_marginal_likelihood;

	tf = 0;
	for (z=0;z<n;z++) {
		dx[ z ] = -pmod->m_pSGPModel->m_likelihood_gradient( hypidx[ z ] );
		tf += SQR( dx[ z ] );
	}
	tf = sqrt( tf );

	pkprintf( "  %4d", steps );
	if (ls_step != 0)
		pkprintf( " | LS %6.4f", ls_step );
	else
		pkprintf( " | CG %6s", "" );
	if (fabs( pmod->m_pSGPModel->m_log_marginal_likelihood ) < 9900.0)
		pkprintf( " | %10.4f", pmod->m_pSGPModel->m_log_marginal_likelihood );
	else
		pkprintf( " | %10.3E", pmod->m_pSGPModel->m_log_marginal_likelihood );
	for (z=0;z<n;z++)
		pkprintf( " | %10.5f", local_hyps[ hypidx[ z ] ] );
	if (fabs( tf ) < 9900.0)
		pkprintf( " | %11.5f", tf );
	else
		pkprintf( " | %11.4E", tf );
	pkprintf( "\n" );

	return f;
}



void CMLModel::Optimize_Hyperparameters_CG( int nsteps, double thresh, double trust_radius,
		const std::vector<double> *lower_bounds, const std::vector<double> *upper_bounds ) {

	UNUSED(trust_radius);
	UNUSED(upper_bounds);
	UNUSED(lower_bounds);
	
	double f;
	long int /*m,*/ n;

	double *x; // Current Position
	//double tf;
	//bool fin;

	int z, z2, i;
	std::vector<int> flags;
	char buf[256];

	//std::vector<double> local_lower_bounds, local_upper_bounds;

	//int ntry;



	//m = m_iHistory;
	//m = 5;
	//ntry = 0;

	pkprintf( "    nsteps  = %d\n", nsteps );
	pkprintf( "    thresh  = %f\n", thresh );
	//pkprintf( "    history = %d\n", m );
	pkprintf( "\n" );

	//m_pSGPModel->m_fEnergyUnitFactor = 5.5 * m_fUnitFactor * 100.0; // Work with eV internally
	m_pSGPModel->m_fEnergyUnitFactor = m_fUnitFactor * 100.0; // Work with eV internally

	local_hyps = m_pSGPModel->m_hyperparameters;

	for (z=0;z<m_pSGPModel->m_n_kernels;z++) {
		for (z2=0;z2<(int)m_pSGPModel->m_kernels[ z ]->m_kernel_hyperparameters.size();z2++) {
			salabels.push_back( "" );
			if (m_pSGPModel->m_n_kernels > 1) {
				sprintf( buf, "K%d_", z+1 );
				salabels.back() += (const char*)buf;
			}
			if (z2 == 0)
				strcpy( buf, "Sigma" );
			else
				sprintf( buf, "P%d", z2+1 );
			salabels.back() += (const char*)buf;
		}
	}
	salabels.push_back( "N(E)" );
	salabels.push_back( "N(F)" );
	salabels.push_back( "N(S)" );


	flags = std::vector<int>( m_pSGPModel->m_hyperparameters.size(), 1 );

	if (!m_bEnergy)
		flags[ flags.size()-3 ] = 0; // No energies: exclude energy noise

	#ifndef PK_XFLARE_STRESS
		flags[ flags.size()-1 ] = 0; // No stress training: exclude stress noise
	#endif

	n = 0;
	for (z=0;z<(int)flags.size();z++)
		if (flags[z] != 0)
			n++;

	hypidx.resize( n );

	pkprintf( "This is a %d-dimensional optimization problem.\n\n", (int)n );

	pkprintf( "Current values:\n" );
	i = 0;
	for (z=0;z<(int)local_hyps.size();z++) {
		if (flags[z] != 0) {
			hypidx[ i ] = z;
			pkprintf( "%3d: %10s  %f\n", i+1, salabels[ z ].c_str(), local_hyps[ z ] );
			i++;
		}
	}


/*	if (lower_bounds != NULL) { // User specified hard limits
		if ((int)lower_bounds->size() != n) {
			pkprintf_err( "\nCMLModel::Optimize_Hyperparameters(): Error: The supplied lower_bounds array has the wrong size (" PK_PF_ST " != %d).\n\n",
				lower_bounds->size(), n );
			PKABORT;
		}
		local_lower_bounds.assign( lower_bounds->begin(), lower_bounds->end() );
	} else { // Default hard limits
		local_lower_bounds = std::vector<double>( n, 0.0 );
		local_lower_bounds[ 0 ] = 0.01; // Lower Limit Kernel Sigma
		if (m_bEnergy)
			local_lower_bounds[ local_lower_bounds.size()-2 ] = 0.01; // Lower Limit Energy Noise
		local_lower_bounds[ local_lower_bounds.size()-1 ] = 0.01; // Lower Limit Force Noise
	}


	if (upper_bounds != NULL) { // User specified hard limits 
		if ((int)upper_bounds->size() != n) {
			pkprintf_err( "\nCMLModel::Optimize_Hyperparameters(): Error: The supplied upper_bounds array has the wrong size (" PK_PF_ST " != %d).\n\n",
				upper_bounds->size(), n );
			PKABORT;
		}
		local_upper_bounds.assign( upper_bounds->begin(), upper_bounds->end() );
	} else { // Default hard limits
		local_upper_bounds = std::vector<double>( n, 0.0 );
		local_upper_bounds[ 0 ] = 5.0; // Upper Limit Kernel Sigma
		if (m_bEnergy)
			local_upper_bounds[ local_upper_bounds.size()-2 ] = 1000.0; // Upper Limit Energy Noise
		local_upper_bounds[ local_upper_bounds.size()-1 ] = 1000.0; // Upper Limit Force Noise
	}

	for (z=0;z<n;z++) {
		if (local_lower_bounds[ z ] >= local_upper_bounds[ z ]) {
			pkprintf_err( "\nCMLModel::Optimize_Hyperparameters(): Error: Hyperparameter %d lower bound %f >= upper bound %f.\n\n",
				z+1, local_lower_bounds[ z ], local_upper_bounds[ z ] );
			PKABORT;
		}
	}*/


	m_pSGPModel->precompute_KnK();


	PK_NEW_ARRAY( x, double, n );

	for (z=0;z<n;z++)
		x[ z ] = local_hyps[ hypidx[ z ] ];


	pkprintf( "\n\n" );

	pkprintf( "  Step" );
	pkprintf( " | Mode     " );
	pkprintf( " | Likelihood" );
	for (z=0;z<n;z++)
		pkprintf( " | %10s", salabels[ hypidx[ z ] ].c_str() );
	pkprintf( " |  Grad. Norm" );
	pkprintf( "\n" );

	pkprintf( " ------|-----------|------------" );
	for (z=0;z<n;z++)
		pkprintf( "|------------" );
	pkprintf( "|-------------------" );
	pkprintf( "\n" );


	nlcg_ws g;

	g = nlcg_malloc( n );

	nlcg_set_sys( (objective_fn) &CG_Callback, n, (void*)this, g );
	nlcg_set_tol( 0., 0., 1.e-3, 0, g );

	steps = 0;

	f = nlcg_optimize( x, g );

	// CG_Callback minimizes the negative log marginal likelihood, so f is its converged value.
	pkprintf( "\n    Final objective = %f\n\n", f );

	delete[] x;
}



#endif




#endif



