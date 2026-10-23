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



// -postrj Test/first_1k-pos_resampled.xyz -frctrj Test/first_1k-frc_resampled.xyz -cell 15.64 -nsteps 10 -mode 3
// -postrj Test/si64-pos.xyz -frctrj Test/si64-frc.xyz -cell 10.86 -nsteps 1 -mode 3 -kernel ndp -descriptor b1 -cutoff 7.0 -nbas_rad 64


#ifdef PK_BUILD_OLD_PKTOOL



const char *GetRevisionInfo_old_pktool( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_old_pktool() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include "ml.h"
#include "../xflare/sparse_gp.h"
#include "../xflare/kernels/normalized_dot_product.h"
#include "../core/pk_misc.h"
#include "../core/pk_timing.h"
#include "../core/pk_database.h"
#include "../core/pk_model.h"

#include <iostream>
#include <string>
#include <stdio.h>

#ifdef _MSC_VER
	#include <windows.h>
#endif


#if defined(__linux__) || defined(__APPLE__)
	#include <sys/time.h>
#endif



double g_fLastTime = 0;



double GetTime() {

	#ifdef _MSC_VER
		g_fLastTime = timeGetTime() / 1000.0;
	#else
		struct timeval tv;
		gettimeofday( &tv, NULL );
		g_fLastTime = ((double)tv.tv_sec + tv.tv_usec / 1.0e6);
	#endif

	return g_fLastTime;
}



double GetRelTime() {

	double t;

	t = g_fLastTime;

	#ifdef _MSC_VER
		g_fLastTime = timeGetTime() / 1000.0;
	#else
		struct timeval tv;
		gettimeofday( &tv, NULL );
		g_fLastTime = ((double)tv.tv_sec + tv.tv_usec / 1.0e6);
	#endif

	return g_fLastTime - t;
}



/** True for the B-family descriptors, which carry a radial basis, an L_max, a
* per-descriptor uncertainty threshold, and a per-type-pair cutoff matrix. The
* n-body descriptors carry only a single scalar cutoff.
*/
static bool IsBFamilyDescriptor( int id ) {

	return (id == XFLARE_DESCRIPTOR_B1) || (id == XFLARE_DESCRIPTOR_B2) ||
		(id == XFLARE_DESCRIPTOR_B2_SIMPLE) || (id == XFLARE_DESCRIPTOR_B2_NORM) ||
		(id == XFLARE_DESCRIPTOR_B3);
}



/** Name of a cutoff mode, for printing and error messages. */
static const char *CutoffModeName( int mode ) {

	switch( mode ) {
		case XFLARE_CUTOFF_MODE_UNIFORM:           return "uniform";
		case XFLARE_CUTOFF_MODE_PER_PAIR:          return "per-pair";
		case XFLARE_CUTOFF_MODE_PER_CENTRAL_TYPE:  return "per-central-type";
		case XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE: return "per-neighbor-type";
	}
	return "unknown";
}



void PrintCmdLineHelp() {

	pkprintf( "Command line options:\n\n" );

	pkprintf( "  -postrj <string>        Specify the file name of the position XYZ trajectory\n" );
	pkprintf( "  -frctrj <string>        Specify the file name of the force XYZ trajectory\n" );
	pkprintf( "  -cell <real>            Specify the cubic cell vector in Angstrom (not given for non-periodic systems)\n" );
	pkprintf( "  -nsteps <integer>       How many frames to use from the input trajectory (default: -1 = all)\n" );
	pkprintf( "  -nstride <integer>      Use every n-th frame from the input trajectory (default: 1 = all)\n" );
	pkprintf( "  -test <integer>         How many frames to use for validation (default: 10)\n" );
	pkprintf( "  -opthyp <integer>       Optimize hyperparameters after n DFT steps (default: 0 = off)\n" );
	pkprintf( "  -shuffle <integer>      Randomly shuffle the input frames (1 or 0, default: 0 = no)\n" );
	pkprintf( "  -energy <integer>       Train and predict also total energy (1 or 0, default: 1 = yes)\n" );
	pkprintf( "  -mode <integer>         Operating mode (1=old, 2=testotf, 3=rehearsal, 4=testunc; default is 1)\n" );
	pkprintf( "  -restart <string>       Reads the specified restart file of reference structures and environments\n" );
	pkprintf( "  -noise_e <real>         Specify the energy noise in kJ mol^-1 atom^-1 (default: 0.5)\n" );
	pkprintf( "  -noise_f <real>         Specify the force noise in kJ mol^-1 Angstrom^-1 (default: 0.5)\n" );
	pkprintf( "  -newqr <integer>        Use Cholesky QR decomposition approach (1 or 0, default: 0 = no)\n" );
#if defined(PK_USE_OMP) && defined(_OPENMP)
	pkprintf( "  -threads <integer>      Sets the number of OpenMP threads to use, overrides OMP_NUM_THREAD\n" );
#endif

	pkprintf( "\n" );

	pkprintf( "  -kernel <string>        Add a new kernel. Available: { ndp, ndp_icm, se } (default/recommended: ndp)\n" );
	pkprintf( "  -kernel_sig <real>      Specify the kernel Sigma value (default: 2.0)\n" );
	pkprintf( "  -kernel_pow <integer>   Specify the kernel exponent (1 or 2, default: 2), not used by \"se\"\n" );
	pkprintf( "  -kernel_ls <real>       Specify the length scale (default: 1.0), only used by \"se\"\n" );
	pkprintf( "  -kernel_icm <reals> --  ICM off-diagonal coefficients, e.g. \"c_12 c_13 c_23\" for 3 species\n" );
	pkprintf( "                          (default: identity, i.e. no cross-species coupling)\n" );

	pkprintf( "\n" );

	pkprintf( "  -descriptor <string>    Add a new descriptor set. Available: { b1, b2, b2_simple, b2_norm, b3, 2body, 3body, 3body_w, 4body }\n" );
	pkprintf( "  -nbas_rad <integer>     Number of radial basis functions to use (default: 12)\n" );
	pkprintf( "  -nbas_ang <integer>     Specify the L_max for the angular basis (default: 3)\n" );
	pkprintf( "  -cutoff <real>          Specify the cutoff radius in Angstrom (default: 3.7)\n" );
	pkprintf( "  -cutoff <reals> --      Specify one cutoff per entry of the cutoff matrix, as required by \"-cutoff_mode\".\n" );
	pkprintf( "  -cutoff_mode <integer>  How the cutoff matrix is built from those values:\n" );
	pkprintf( "                            1 = uniform (default), a single value for all pairs\n" );
	pkprintf( "                            2 = per-pair, n*(n+1)/2 values, upper triangle incl. diagonal, e.g. \"c_11 c_12 c_13 c_22 c_23 c_33\" for 3 species\n" );
	pkprintf( "                            3 = per-central-type, n values, the cutoff of each species as the central atom\n" );
	pkprintf( "                            4 = per-neighbor-type, n values, the cutoff of each species as a neighbor\n" );
	pkprintf( "                          Species are ordered by first appearance in the trajectory, as listed at startup.\n" );
	pkprintf( "                          Only the B-family descriptors support the non-uniform modes.\n" );
	pkprintf( "                          The \"ndp_icm\" kernel supports only modes 1 and 4, the ones that leave every\n" );
	pkprintf( "                          central species on the same radial basis per neighbor species.\n" );

	pkprintf( "\n" );

	pkprintf( "  -custom_cutoff ... --   Specify name of custom cutoff function, followed by hyperparameters, then \"--\".\n" );
	pkprintf( "                            (available: quadratic, hard, cosine, polynomial, power)\n" );
	pkprintf( "  -custom_radial ... --   Specify name of custom radial basis, followed by hyperparameters, then \"--\".\n" );
	pkprintf( "                            (available: chebyshev, weighted_chebyshev, equispaced_gaussians, weighted_positive_chebyshev,\n" );
	pkprintf( "                                        positive_chebyshev, bessel, fourier_quarter, fourier_half, fourier)\n" );

	pkprintf( "\n" );

	pkprintf( "  -threshold <real>       Threshold for uncertain environments (default: 0 = all)\n" );
	pkprintf( "  -nenvs <integer>        Add only the up to n most uncertain environments per frame (default: 0 = all)\n" );
	pkprintf( "  -stage2 <integer>       Start using threshold only after n full frames (default: 0 = off)\n" );

	pkprintf( "\n" );

	pkprintf( "  -thresh_dft <real>      Uncertainty threshold for triggering a DFT step (defaults: Local: 0.005, SoR: 15.0)\n" );
	pkprintf( "  -thresh_env <real>      Uncertainty threshold for selecting uncertain environments (defaults: Local: 0.001, SoR: 5.0)\n" );
	pkprintf( "  -n_high_err <integer>   Number of atomic environments with highest force error to be added to the sparse set (default: 0)\n" );
	pkprintf( "  -err_thresh <real>      Error threshold for selecting high-error atomic environments in kJ mol^-1 Angstrom^-1 (default: 20.0)\n" );

	pkprintf( "\n" );

	pkprintf( "  -cur <integer>          CUR sparsification by ridge-leverage scores: 0 = off, 1 = Kuu-based (default), 2 = Kuf-based (KnK), 3 = Kuu/Kuf-based (Kuu+KnK)\n" );
	pkprintf( "  -cur_seq_scores <int>   Update the scores after each removed environment, greedy sequential scoring (1 or 0, default: 1 = yes\n" );
	pkprintf( "  -cur_buffer <integer>   Minimum number of newly collected sparse environments per kernel before performing CUR sparsification (default: 400)\n" );
	pkprintf( "  -avg_nenvs <integer>    Reference number of sparse environments; to set composition-weighted per-type caps (default: 2000, 0 = flat cap at min_nenvs)\n" );
	pkprintf( "  -min_nenvs <integer>    Lower bound for the per-type cap (default: 500)\n" );

	pkprintf( "\n" );
}



int main( int argc, char *argv[] ) {

	CMLModel *ml;
	CSystem *sys;
	int z, z2, z3;
	std::vector<CSnapshot*> training, validation;
	int stage2 = 0;
	int nenvs = 0;
	double threshold = 0.0;
	int TEST = 10;
	double cell = 0;
	int nsteps = -1;
	int nstride = 1;
	int nbas_rad = 12, nbas_ang = 3;
	double kernel_sig = 2.0, cutoff = 3.7;
	double kernel_ls = 1.0;
	int kernel_pow = 2;
	double noise_e = 0.5, noise_f = 0.5;
	//double t0;
	int mode = 1;
	int iopthyp = 0;
	bool shuffle = false;
	bool energy = true;
	bool newqr = false;
	double thresh_dft = 0.005, thresh_env = 0.001;
	int n_high_err = 0;
	double err_thresh = 20.0;
	int cur_method = 1;
	int cur_seq_scores = 1;
	int cur_buffer = 400;
	int avg_nenvs = 2000;
	int min_nenvs = 500;
	std::string restart;
	std::string postrj, frctrj;
	std::string custom_cutoff, custom_radial;
	std::vector<double> custom_cutoff_hyps, custom_radial_hyps;
	std::vector<double> kernel_icm;
	std::vector<std::pair<int,std::vector<double> > > descriptorlist;
	std::vector<std::pair<int,std::vector<double> > > kernellist;
	std::vector<std::pair<int,std::vector<double> > > cutoffmodelist;
	int cutoff_mode = 1;
	std::vector<double> cutoff_list;

	#if defined(PK_USE_OMP) && defined(_OPENMP)
		int threads = -1;
	#endif


	//t0 = PKGetTime();

	//InitProkyon_Legacy( argc, argv );

	CPKInstance m_IN;

	m_IN.SetHostSoftware( PK_HOST_STANDALONE );

	m_IN.SetInputFileName( "input.inp" );

	m_IN.InitializeInstance( true, argv[ 0 ] );


	///////////////////////////////////////////////////////////////////////

	#if 0

		m_IN.SelectModel( "xFlare" );

		m_IN.Model()->InitializeModel();

		m_IN.DestroyInstance();

		return 0;

	#endif


	#if 0

		CPKDatabase db;

		db.ReadFile( "input.inp", 0 );

		db.PrintTree();

		m_IN.DestroyInstance();

		return 0;

	#endif

	///////////////////////////////////////////////////////////////////////


	//PK_TIMER_START_1( ALL );

	pkprintf( "\n" );
	pkprintf( "\n" );
	pkprintf( PK_COL_WHITE, "  ###############################################################################\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    Flare++ LowMem Testing Program                                         ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    (c) Hossam Elgabarty, Omid Shayestehpour,                              ##\n" );
	pkprintf( PK_COL_WHITE, "  ##        Robert Schade, Martin Brehm  2024 - 2026                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ###############################################################################\n" );
	pkprintf( "\n" );
	pkprintf( "\n" );


	// Parse the command line arguments

	z = 1;

	while (z < argc) {

		if (strcmp( argv[z], "-postrj" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			postrj = (const char*)argv[z+1];
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-frctrj" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			frctrj = (const char*)argv[z+1];
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-restart" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			restart = (const char*)argv[z+1];
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-cell" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			cell = atof( argv[z+1] );
			if (cell <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nsteps" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			nsteps = atoi( argv[z+1] );
			if ((nsteps < -1) || (nsteps == 0)) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-opthyp" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			iopthyp = atoi( argv[z+1] );
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nstride" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			nstride = atoi( argv[z+1] );
			if (nstride < 1) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nbas_rad" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			int nbas_rad_val = atoi( argv[z+1] );
			if (nbas_rad_val < 1) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			// Applies to the descriptor it follows; given before the first one it sets the default
			if (descriptorlist.size() != 0) {
				// Only the B-family descriptors have a radial-basis param
				if (!IsBFamilyDescriptor( descriptorlist.back().first )) {
					pkprintf_err( "Error: This descriptor has no radial basis setting.\n\n" );
					return -1;
				}
				descriptorlist.back().second[1] = nbas_rad_val;
			} else
				nbas_rad = nbas_rad_val;
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nbas_ang" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			int nbas_ang_val = atoi( argv[z+1] );
			if (nbas_ang_val < 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			// Applies to the descriptor it follows; given before the first one it sets the default
			if (descriptorlist.size() != 0) {
				// Only the B-family descriptors have an L_max param (B1 carries a dummy L_max=0)
				if (!IsBFamilyDescriptor( descriptorlist.back().first )) {
					pkprintf_err( "Error: This descriptor has no L_max setting.\n\n" );
					return -1;
				}
				descriptorlist.back().second[2] = nbas_ang_val;
			} else
				nbas_ang = nbas_ang_val;
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-test" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			TEST = atoi( argv[z+1] );
			if (TEST < 1) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-kernel_sig" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			double kernel_sig_val = atof( argv[z+1] );
			if (kernel_sig_val <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			// Applies to the kernel it follows; given before the first one it sets the default
			if (kernellist.size() != 0)
				kernellist.back().second[0] = kernel_sig_val;
			else
				kernel_sig = kernel_sig_val;
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-kernel_pow" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			int kernel_pow_val = atoi( argv[z+1] );
			if ((kernel_pow_val != 1) && (kernel_pow_val != 2)) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			// Applies to the kernel it follows; given before the first one it sets the default.
			// The second slot holds the length scale for "se", so this option does not apply there.
			if (kernellist.size() != 0) {
				if (kernellist.back().first == XFLARE_KERNEL_SQUARED_EXPONENTIAL) {
					pkprintf_err( "Error: The \"se\" kernel has no exponent, did you mean \"-kernel_ls\" instead.\n\n" );
					return -1;
				}
				kernellist.back().second[1] = kernel_pow_val;
			} else
				kernel_pow = kernel_pow_val;
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-kernel_ls" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			double kernel_ls_val = atof( argv[z+1] );
			if (kernel_ls_val <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			// Applies to the kernel it follows; given before the first one it sets the default.
			// Only "se" keeps a length scale in the second slot, the DP kernels keep the exponent there.
			if (kernellist.size() != 0) {
				if (kernellist.back().first != XFLARE_KERNEL_SQUARED_EXPONENTIAL) {
					pkprintf_err( "Error: Only the \"se\" kernel has a length scale, did you mean \"-kernel_pow\" instead.\n\n" );
					return -1;
				}
				kernellist.back().second[1] = kernel_ls_val;
			} else
				kernel_ls = kernel_ls_val;
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-noise_e" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			noise_e = atof( argv[z+1] );
			if (noise_e <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-noise_f" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			noise_f = atof( argv[z+1] );
			if (noise_f <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-threshold" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			threshold = atof( argv[z+1] );
			if (threshold <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nenvs" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			nenvs = atoi( argv[z+1] );
			if (nenvs <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-stage2" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			stage2 = atoi( argv[z+1] );
			if (stage2 <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-custom_cutoff" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			custom_cutoff = (const char*)argv[z+1];
			z += 2;
			while ((z < argc) && (strcmp( argv[z], "--" ) != 0)) {
				custom_cutoff_hyps.push_back( atof( argv[z] ) );
				z++;
			}
			if (z >= argc) {
				pkprintf_err( "Error: Unclosed \"-custom_cutoff\" block, missing \"--\" at the end.\n\n" );
				return -1;
			}
			z++;
			continue;
		}

		if (strcmp( argv[z], "-custom_radial" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			custom_radial = (const char*)argv[z+1];
			z += 2;
			while ((z < argc) && (strcmp( argv[z], "--" ) != 0)) {
				custom_radial_hyps.push_back( atof( argv[z] ) );
				z++;
			}
			if (z >= argc) {
				pkprintf_err( "Error: Unclosed \"-custom_radial\" block, missing \"--\" at the end.\n\n" );
				return -1;
			}
			z++;
			continue;
		}

		if (strcmp( argv[z], "-mode" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			mode = atoi( argv[z+1] );
			if ((mode < 1) || (mode > 4)) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-shuffle" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			shuffle = (atoi( argv[z+1] ) != 0);
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-newqr" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			newqr = (atoi( argv[z+1] ) != 0);
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-energy" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			energy = (atoi( argv[z+1] ) != 0);
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-thresh_dft" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			thresh_dft = atof( argv[z+1] );
			if (thresh_dft <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-thresh_env" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			double thresh_env_val = atof( argv[z+1] );
			if (thresh_env_val <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			// Applies to the descriptor it follows; given before the first one it sets the default
			if (descriptorlist.size() != 0) {
				// Only the B-family descriptors have a threshold param
				if (!IsBFamilyDescriptor( descriptorlist.back().first )) {
					pkprintf_err( "Error: This descriptor has no threshold setting.\n\n" );
					return -1;
				}
				descriptorlist.back().second[ 3 ] = thresh_env_val;
			} else
				thresh_env = thresh_env_val;
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-n_high_err" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			n_high_err = atoi( argv[z+1] );
			if (n_high_err <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-err_thresh" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			err_thresh = atof( argv[z+1] );
			if (err_thresh <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-cur" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			cur_method = atoi( argv[z+1] );
			if ((cur_method < 0) || (cur_method > 3)) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-cur_seq_scores" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			cur_seq_scores = atoi( argv[z+1] );
			if ((cur_seq_scores < 0) || (cur_seq_scores > 1)) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-avg_nenvs" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			avg_nenvs = atoi( argv[z+1] );
			if (avg_nenvs < 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-min_nenvs" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			min_nenvs = atoi( argv[z+1] );
			if (min_nenvs < 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-cur_buffer" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			cur_buffer = atoi( argv[z+1] );
			if (cur_buffer <= 0) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-cutoff" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}

			const bool list_form = (z+2 < argc) &&
				(IsValidFloat( argv[z+2] ) || (strcmp( argv[z+2], "--" ) == 0));

			std::vector<double> cutoff_val;

			if (list_form) {
				z++;
				while ((z < argc) && (strcmp( argv[z], "--" ) != 0)) {
					cutoff_val.push_back( atof( argv[z] ) );
					z++;
				}
				if (z >= argc) {
					pkprintf_err( "Error: Unclosed \"-cutoff\" block, missing \"--\" at the end.\n\n" );
					return -1;
				}
				z++;
			} else {
				cutoff_val.push_back( atof( argv[z+1] ) );
				z += 2;
			}

			for (z2 = 0; z2 < (int)cutoff_val.size(); z2++) {
				if (cutoff_val[ z2 ] <= 0) {
					pkprintf_err( "Error: Invalid cutoff value \"%f\"; every cutoff must be positive.\n\n", cutoff_val[ z2 ] );
					return -1;
				}
			}

			// The matrix entries are the given values, so the largest one is the descriptor's overall cutoff.
			double cutoff_max = cutoff_val[ 0 ];
			for (z2 = 1; z2 < (int)cutoff_val.size(); z2++)
				if (cutoff_val[ z2 ] > cutoff_max)
					cutoff_max = cutoff_val[ z2 ];

			// Applies to the descriptor it follows; given before the first one it sets the default
			if (descriptorlist.size() != 0) {
				descriptorlist.back().second[0] = cutoff_max;
				cutoffmodelist.back().second = cutoff_val;
			} else {
				cutoff = cutoff_max;
				cutoff_list = cutoff_val;
			}
			continue;
		}

		if (strcmp( argv[z], "-cutoff_mode" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			int cutoff_mode_val = atoi( argv[z+1] );
			if ((cutoff_mode_val < XFLARE_CUTOFF_MODE_UNIFORM) || (cutoff_mode_val > XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE)) {
				pkprintf_err( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			// Applies to the descriptor it follows; given before the first one it sets the default
			if (descriptorlist.size() != 0) {
				if ((cutoff_mode_val != XFLARE_CUTOFF_MODE_UNIFORM) && !IsBFamilyDescriptor( descriptorlist.back().first )) {
					pkprintf_err( "Error: This descriptor only supports the \"uniform\" cutoff mode.\n\n" );
					return -1;
				}
				cutoffmodelist.back().first = cutoff_mode_val;
			} else
				cutoff_mode = cutoff_mode_val;
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-threads" ) == 0) {
			#if defined(PK_USE_OMP) && defined(_OPENMP)
				if (z+1 >= argc) {
					pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
					return -1;
				}
				threads = atoi( argv[z+1] );
				z += 2;
				continue;
			#else
				pkprintf_err( "Error: Cannot specify \"-threads\", OpenMP is not active.\n\n" );
				return -1;
			#endif
		}

		if (strcmp( argv[z], "-descriptor" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			descriptorlist.push_back( std::pair<int,std::vector<double> >() );
			if (strcmp_nocase( argv[z+1], "B1" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_B1;
				descriptorlist.back().second.push_back( cutoff );
				descriptorlist.back().second.push_back( nbas_rad );
				descriptorlist.back().second.push_back( 0 );
				descriptorlist.back().second.push_back( thresh_env );
			} else if (strcmp_nocase( argv[z+1], "B2" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_B2;
				descriptorlist.back().second.push_back( cutoff );
				descriptorlist.back().second.push_back( nbas_rad );
				descriptorlist.back().second.push_back( nbas_ang );
				descriptorlist.back().second.push_back( thresh_env );
			} else if (strcmp_nocase( argv[z+1], "B2_SIMPLE" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_B2_SIMPLE;
				descriptorlist.back().second.push_back( cutoff );
				descriptorlist.back().second.push_back( nbas_rad );
				descriptorlist.back().second.push_back( nbas_ang );
				descriptorlist.back().second.push_back( thresh_env );
			} else if (strcmp_nocase( argv[z+1], "B2_NORM" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_B2_NORM;
				descriptorlist.back().second.push_back( cutoff );
				descriptorlist.back().second.push_back( nbas_rad );
				descriptorlist.back().second.push_back( nbas_ang );
				descriptorlist.back().second.push_back( thresh_env );
			} else if (strcmp_nocase( argv[z+1], "B3" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_B3;
				descriptorlist.back().second.push_back( cutoff );
				descriptorlist.back().second.push_back( nbas_rad );
				descriptorlist.back().second.push_back( nbas_ang );
				descriptorlist.back().second.push_back( thresh_env );
			} else if (strcmp_nocase( argv[z+1], "2BODY" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_TWOBODY;
				descriptorlist.back().second.push_back( cutoff );
			} else if (strcmp_nocase( argv[z+1], "3BODY" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_THREEBODY;
				descriptorlist.back().second.push_back( cutoff );
			} else if (strcmp_nocase( argv[z+1], "3BODY_W" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_THREEBODY_WIDE;
				descriptorlist.back().second.push_back( cutoff );
			} else if (strcmp_nocase( argv[z+1], "4BODY" ) == 0) {
				descriptorlist.back().first = XFLARE_DESCRIPTOR_FOURBODY;
				descriptorlist.back().second.push_back( cutoff );
			} else {
				pkprintf_err( "Error: Invalid descriptor name \"%s\".\n\n", argv[z+1] );
				return -1;
			}

			// Seed the cutoff scheme from the defaults, in lockstep with descriptorlist.
			if ((cutoff_mode != XFLARE_CUTOFF_MODE_UNIFORM) && !IsBFamilyDescriptor( descriptorlist.back().first )) {
				pkprintf_err( "Error: Descriptor \"%s\" only supports the \"uniform\" cutoff mode, "
					"but \"%s\" is the default.\n\n", argv[z+1], CutoffModeName( cutoff_mode ) );
				return -1;
			}
			cutoffmodelist.push_back( std::pair<int,std::vector<double> >( cutoff_mode, cutoff_list ) );
			if (cutoffmodelist.back().second.size() == 0)
				cutoffmodelist.back().second.push_back( cutoff );

			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-kernel_icm" ) == 0) {
			z++;
			std::vector<double> kernel_icm_val;
			while ((z < argc) && (strcmp( argv[z], "--" ) != 0)) {
				kernel_icm_val.push_back( atof( argv[z] ) );
				z++;
			}
			if (z >= argc) {
				pkprintf_err( "Error: Unclosed \"-kernel_icm\" block, missing \"--\" at the end.\n\n" );
				return -1;
			}
			// Applies to the kernel it follows; given before the first one it sets the default.
			// The coefficients follow Sigma and the exponent in the entry's hyperparameter list.
			if (kernellist.size() != 0) {
				if (kernellist.back().first != XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM) {
					pkprintf_err( "Error: Only the \"ndp_icm\" kernel takes ICM coefficients.\n\n" );
					return -1;
				}
				kernellist.back().second.resize( 2 );
				for (int y = 0; y < (int)kernel_icm_val.size(); y++)
					kernellist.back().second.push_back( kernel_icm_val[ y ] );
			} else
				kernel_icm = kernel_icm_val;
			z++;
			continue;
		}

		if (strcmp( argv[z], "-kernel" ) == 0) {
			if (z+1 >= argc) {
				pkprintf_err( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			kernellist.push_back( std::pair<int,std::vector<double> >() );
			if ((strcmp_nocase( argv[z+1], "NORMALIZED_DOT_PRODUCT" ) == 0) ||
				(strcmp_nocase( argv[z+1], "ndp" ) == 0)) {
				kernellist.back().first = XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT;
				kernellist.back().second.push_back( kernel_sig );
				kernellist.back().second.push_back( kernel_pow );
			} else if ((strcmp_nocase( argv[z+1], "NORMALIZED_DOT_PRODUCT_ICM" ) == 0) ||
				(strcmp_nocase( argv[z+1], "ndp_icm" ) == 0)) {
				kernellist.back().first = XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM;
				kernellist.back().second.push_back( kernel_sig );
				kernellist.back().second.push_back( kernel_pow );
				for (int y = 0; y < (int)kernel_icm.size(); y++)
					kernellist.back().second.push_back( kernel_icm[ y ] );
			} else if ((strcmp_nocase( argv[z+1], "SQUARED_EXPONENTIAL" ) == 0) ||
				(strcmp_nocase( argv[z+1], "se" ) == 0)) {
				kernellist.back().first = XFLARE_KERNEL_SQUARED_EXPONENTIAL;
				kernellist.back().second.push_back( kernel_sig );
				kernellist.back().second.push_back( kernel_ls );
			} else {
				pkprintf_err( "Error: Invalid kernel name \"%s\".\n\n", argv[ z+1 ] );
				return -1;
			}
			z += 2;
			continue;
		}

		pkprintf_err( "Error: Unrecognized option \"%s\".\n\n", argv[ z ] );
		PrintCmdLineHelp();

		m_IN.DestroyInstance();

		return -1;
	}


	if (argc < 2) {
		pkprintf_err( "No command line arguments specified.\n\n" );
		PrintCmdLineHelp();
		m_IN.DestroyInstance();
		return -1;
	}

	if (postrj.length() == 0) {
		pkprintf_err( "Error: You did not specify the position trajectory name.\n\n" );
		PrintCmdLineHelp();
		m_IN.DestroyInstance();
		return -1;
	}

	if (frctrj.length() == 0) {
		pkprintf_err( "Error: You did not specify the force trajectory name.\n\n" );
		PrintCmdLineHelp();
		m_IN.DestroyInstance();
		return -1;
	}

	if (cell <= 0)
		pkprintf_err( PK_COL_PINK, "Warning: You did not specify a cell vector, assuming non-periodic system.\n\n" );

	//if (!energy)
	//	noise_e = 0;


	pkprintf( PK_COL_WHITE, "  ---------------------------------------------------\n" );
	pkprintf( PK_COL_WHITE, "  Parameter overview:\n" );
	pkprintf( PK_COL_WHITE, "  ---------------------------------------------------\n\n" );

	pkprintf( "  Pos Trj Name:           %s\n", postrj.c_str() );
	pkprintf( "  Frc Trj Name:           %s\n", frctrj.c_str() );
	if (cell != 0)
		pkprintf( "  Cell vector:            %f Angstrom\n", cell );
	else
		pkprintf( "  Cell vector:            non-periodic\n" );
	pkprintf( "  Steps:                  %d\n", nsteps );
	pkprintf( "  Stride:                 %d\n", nstride );
	pkprintf( "  Validation frames:      %d\n", TEST );
	pkprintf( "  Random shuffle:         %d\n", shuffle?1:0 );
	pkprintf( "  Train energy:           %d\n", energy?1:0 );
	pkprintf( "  Optimize hyperparms:    " );
	if (iopthyp > 0)
		pkprintf( "after %d steps.\n", iopthyp );
	else
		pkprintf( "OFF\n" );
	pkprintf( "  Mode:                   %d\n", mode );
	pkprintf( "  Restart:                %s\n", (restart.length()!=0)?restart.c_str():"OFF" );

	pkprintf( "  Threads:                " );
	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (threads <= 0)
			pkprintf( PK_COL_GREEN, "%d (auto)\n", threads );
		else
			pkprintf( PK_COL_GREEN, "%d\n", threads );
	#else
		pkprintf( PK_COL_RED, "disabled" );
	#endif
	pkprintf( "\n" );

	pkprintf( "  Energy noise:           %f kJ mol^-1 atom^-1\n", noise_e );
	pkprintf( "  Force noise:            %f kJ mol^-1 Angstrom^-1\n", noise_f );

	pkprintf( "  LowMem status:          " );
	#ifdef PK_XFLARE_LOWMEM
		pkprintf( PK_COL_GREEN, "ON" );
		#ifdef LOWMEM_MATRIX
			pkprintf( " (Matrix)" );
		#else
			pkprintf( " (Vector)" );
		#endif
	#else
		pkprintf( PK_COL_RED, "OFF" );
	#endif
	pkprintf( "\n" );

	pkprintf( "  QR decomp. approach:    " );
	if (newqr)
		pkprintf( "Cholesky" );
	else
		pkprintf( "Householder" );
	pkprintf( "\n" );

	pkprintf( "  Robert's optimizations: " );
	#ifdef PK_OPT_RS
		pkprintf( PK_COL_GREEN, "ON" );
	#else
		pkprintf( PK_COL_RED, "OFF" );
	#endif
	pkprintf( "\n" );

	pkprintf( "\n" );

	if ((kernellist.size() != 0) || (descriptorlist.size() != 0)) {

		if (kernellist.size() != descriptorlist.size()) {
			pkprintf_err( "\nError: Number of kernel entries (" PK_PF_ST ") and descriptor entries (" PK_PF_ST ") does not match.\n\n",
				kernellist.size(), descriptorlist.size() );
			return -1;
		}

		for (z=0;z<(int)kernellist.size();z++) {

			pkprintf( "  Kernel %d/" PK_PF_ST ":\n", z+1, kernellist.size() );

			pkprintf( "    Kernel:               " );
			if (kernellist[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT)
				pkprintf( "NORMALIZED_DOT_PRODUCT" );
			else if (kernellist[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM)
				pkprintf( "NORMALIZED_DOT_PRODUCT_ICM" );
			else if (kernellist[ z ].first == XFLARE_KERNEL_SQUARED_EXPONENTIAL)
				pkprintf( "SQUARED_EXPONENTIAL" );
			pkprintf( "\n" );

			if (kernellist[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM) {
				pkprintf( "    ICM coefficients:     " );
				if (kernellist[ z ].second.size() <= 2)
					pkprintf( "Identity (no cross-species coupling)" );
				else
					for (int y = 2; y < (int)kernellist[ z ].second.size(); y++)
						pkprintf( "%.2f ", kernellist[ z ].second[ y ] );
				pkprintf( "\n" );
			}

			pkprintf( "    Kernel Sigma:         %f\n", kernellist[ z ].second[ 0 ] );
			if (kernellist[ z ].first == XFLARE_KERNEL_SQUARED_EXPONENTIAL)
				pkprintf( "    Kernel length scale:  %f\n", kernellist[ z ].second[ 1 ] );
			else
				pkprintf( "    Kernel exponent:      %f\n", kernellist[ z ].second[ 1 ] );

			pkprintf( "    Descriptor set:       " );
			if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_B1)
				pkprintf( "B1" );
			else if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_B2)
				pkprintf( "B2" );
			else if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_B2_SIMPLE)
				pkprintf( "B2_SIMPLE" );
			else if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_B2_NORM)
				pkprintf( "B2_NORM" );
			else if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_B3)
				pkprintf( "B3" );
			else if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_TWOBODY)
				pkprintf( "2BODY" );
			else if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_THREEBODY)
				pkprintf( "3BODY" );
			else if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_THREEBODY_WIDE)
				pkprintf( "3BODY_W" );
			else if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_FOURBODY)
				pkprintf( "4BODY" );
			pkprintf( "\n" );

			pkprintf( "    Max cutoff radius:    %f Angstrom\n", descriptorlist[ z ].second[ 0 ] );

			// The resolved matrix is printed later, once the species are known.
			if (cutoffmodelist[ z ].first != XFLARE_CUTOFF_MODE_UNIFORM) {
				pkprintf( "    Cutoff mode:          %s\n", CutoffModeName( cutoffmodelist[ z ].first ) );
				pkprintf( "    Cutoff values:        " );
				for (z2 = 0; z2 < (int)cutoffmodelist[ z ].second.size(); z2++)
					pkprintf( "%.2f ", cutoffmodelist[ z ].second[ z2 ] );
				pkprintf( "\n" );
			}

			// Only the B-family carry radial/angular/threshold params
			if (descriptorlist[ z ].second.size() >= 4) {
				pkprintf( "    Radial basis fncts:   %.0f\n", descriptorlist[ z ].second[ 1 ] );
				pkprintf( "    Angular L_max:        %.0f\n", descriptorlist[ z ].second[ 2 ] );
				pkprintf( "    OTF threshold env:    %f\n",   descriptorlist[ z ].second[ 3 ] );
			}
			pkprintf( "\n" );
		}

	} else {

		pkprintf( "  Kernel:                 NORMALIZED_DOT_PRODUCT\n" );
		pkprintf( "  Kernel Sigma:           %f\n", kernel_sig );
		pkprintf( "  Kernel exponent:        %d\n", kernel_pow );
		pkprintf( "  Descriptor set:         B2\n" );
		pkprintf( "  Cutoff radius:          %f Angstrom\n", cutoff );
		pkprintf( "  Radial basis functions: %d\n", nbas_rad );
		pkprintf( "  Angular L_max:          %d\n", nbas_ang );
		pkprintf( "\n" );
	}


	pkprintf( "  Nenvs max:              %d\n", nenvs );
	pkprintf( "  Threshold:              %f\n", threshold );
	pkprintf( "  Stage2:                 %d\n", stage2 );

	if (custom_cutoff.length() != 0) {
		pkprintf( "\n" );
		pkprintf( "  Custom cutoff:          %s", custom_cutoff.c_str() );
		for (z=0;z<(int)custom_cutoff_hyps.size();z++)
			pkprintf( " %f", custom_cutoff_hyps[ z ] );
		pkprintf( "\n" );
	}

	if (custom_radial.length() != 0) {
		pkprintf( "\n" );
		pkprintf( "  Custom radial:          %s", custom_radial.c_str() );
		for (z=0;z<(int)custom_radial_hyps.size();z++)
			pkprintf( " %f", custom_radial_hyps[ z ] );
		pkprintf( "\n" );
	}

	pkprintf( "\n" );
	pkprintf( "  OTF threshold DFT:      %f\n", thresh_dft );
	pkprintf( "  OTF threshold env:      %f\n", thresh_env );
	pkprintf( "  N high error envs:      %d\n", n_high_err );
	pkprintf( "  Error threshold:        %f kJ mol^-1 Angstrom^-1\n", err_thresh );

	pkprintf( "\n" );
	pkprintf( "  CUR sparsification:     " );
	if (cur_method != 0) {
		pkprintf( PK_COL_GREEN, "ON\n" );
		pkprintf( "  CUR scoring matrix:     %s\n", (cur_method == 3) ? "Kuu+KnK" : (cur_method == 2) ? "KnK" : "Kuu" );
		pkprintf( "  CUR scoring method:     %s\n", (cur_seq_scores != 0) ? "Sequential" : "One-shot" );
		pkprintf( "  CUR buffer:             %d\n", cur_buffer );
		if (avg_nenvs > 0)
			pkprintf( "  CUR envs per type:      %d × per-type weight, floor %d\n", avg_nenvs, min_nenvs );
		else
			pkprintf( "  CUR envs per type:      %d\n", min_nenvs );
	} else {
		pkprintf( PK_COL_RED, "OFF\n" );
	}

	pkprintf( "\n" );

	pkprintf( "---------------------------------------------------\n\n" );


	#if defined(PK_USE_OMP) && defined(_OPENMP)
		if (threads > 0) {
			pkprintf( "Setting the number of OpenMP threads to use to %d.\n\n", threads );
			omp_set_num_threads( threads );
		}
	#endif


	sys = new CSystem( m_IN );

	// CP2k: Hartree Bohr^-1  -->  kJ mol^-1 Angstrom^-1
	sys->m_fForceUnit = ENER_HARTREE2KJMOL / (LEN_AU2PM / 100.0);

	if (cell != 0)
		sys->SetCell_Cubic( cell );

	sys->ReadTrajectory(
		postrj.c_str(),
		frctrj.c_str(),
		energy,   // Energy
		0,        // Start
		nsteps,   // Steps
		nstride   // Stride
	);

	pkprintf( "Read " PK_PF_ST " frames from input trajectory.\n\n", sys->m_oaSnapshots.size() );

	if (shuffle) {
		pkprintf( "Randomly shuffling the frames...\n\n" );
		sys->ShuffleFrames();
	}

	for (z=0;z<(int)sys->m_oaSnapshots.size();z++)
		sys->m_oaSnapshots[ z ]->m_iID = z;

	if ((mode == 1) || (mode == 2) || (mode == 4)) {

		if ((int)sys->m_oaSnapshots.size() <= TEST) {
			pkprintf_err( "\nError: Number of sampled trajectory frames must be larger than %d.\n\n", TEST );
			PKABORT;
		}

		for (z=0;z<(int)sys->m_oaSnapshots.size()-TEST;z++)
			training.push_back( sys->m_oaSnapshots[ z ] );

		for (;z<(int)sys->m_oaSnapshots.size();z++)
			validation.push_back( sys->m_oaSnapshots[ z ] );

	} else {

		for (z=0;z<(int)sys->m_oaSnapshots.size();z++)
			training.push_back( sys->m_oaSnapshots[ z ] );
	}

	pkprintf( "\n" );


	ml = new CMLModel( m_IN, sys );

	ml->m_bEnergy = energy;

	ml->m_bNewQR = newqr;

	//ml->m_fUnitFactor = 1.0;
	ml->m_fUnitFactor = 0.01;

	// The model works in units of m_fUnitFactor * kJ/mol, so the noises are converted to them
	ml->SetNoise(
		noise_e * sys->m_iNOA * ml->m_fUnitFactor, // Energy noise of the frame
		noise_f * ml->m_fUnitFactor,               // Force noise
		0.059                                      // Stress noise (in kJ/A^3, so about 0.1 GPa)
	);

	if ((avg_nenvs > 0) && (min_nenvs > avg_nenvs)) {
		pkprintf_err( "Error: -min_nenvs (%d) must not exceed -avg_nenvs (%d).\n\n", min_nenvs, avg_nenvs );
		return -1;
	}

	ml->m_bCUR = (cur_method != 0);
	ml->m_iCURMethod = cur_method;
	ml->m_bCURSeqScores = (cur_seq_scores != 0);
	ml->m_iCURBuffer = cur_buffer;
	ml->m_iAvgEnvPerType = avg_nenvs;
	ml->m_iMinEnvPerType = min_nenvs;

	if ((kernellist.size() != 0) || (descriptorlist.size() != 0)) {

		if (kernellist.size() != descriptorlist.size()) {
			pkprintf_err( "\nError: Number of kernel entries (" PK_PF_ST ") and descriptor entries (" PK_PF_ST ") does not match.\n\n",
				kernellist.size(), descriptorlist.size() );
			return -1;
		}

		for (z=0;z<(int)kernellist.size();z++) {

			const std::vector<double> & kernel_hyps = kernellist[ z ].second;

			// The ICM kernel couples clusters of different central species. Cutoff modes 2
			// and 3 make the cutoff depend on the central species, so those clusters end up
			// on different radial basis and the coupling would compare unlike quantities.
			if ((kernellist[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM) &&
				(cutoffmodelist[ z ].first != XFLARE_CUTOFF_MODE_UNIFORM) &&
				(cutoffmodelist[ z ].first != XFLARE_CUTOFF_MODE_PER_NEIGHBOR_TYPE)) {
				pkprintf_err( "\nError: Kernel %d of " PK_PF_ST ": The \"ndp_icm\" kernel only supports cutoff modes 1 (uniform) "
					"and 4 (per_neighbor_type), but mode %d (%s) was given.\n\n",
					z+1, kernellist.size(), cutoffmodelist[ z ].first, CutoffModeName( cutoffmodelist[ z ].first ) );
				return -1;
			}

			if (kernellist[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT)
				ml->AddKernel( XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT, kernel_hyps[ 0 ], kernel_hyps[ 1 ] );
			else if (kernellist[ z ].first == XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM)
				ml->AddKernel( XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT_ICM, kernel_hyps[ 0 ], kernel_hyps[ 1 ],
					std::vector<double>( kernel_hyps.begin() + 2, kernel_hyps.end() ) );
			else if (kernellist[ z ].first == XFLARE_KERNEL_SQUARED_EXPONENTIAL)
				ml->AddKernel( XFLARE_KERNEL_SQUARED_EXPONENTIAL, kernel_hyps[ 0 ], kernel_hyps[ 1 ] );
			else
				PKABORT;

			// A non-uniform cutoff mode resolves into a matrix here, where the
			// species (and hence the expected number of values) are known.
			const bool matrix_cutoffs = (cutoffmodelist[ z ].first != XFLARE_CUTOFF_MODE_UNIFORM);
			CPKLAMatrixD desc_cutoffs( m_IN );

			if (!matrix_cutoffs && (cutoffmodelist[ z ].second.size() != 1)) {
				pkprintf_err( "\nError: Descriptor %d of " PK_PF_ST ": Cutoff mode \"uniform\" needs exactly 1 value, but " PK_PF_ST " were given.\n\n",
					z+1, descriptorlist.size(), cutoffmodelist[ z ].second.size() );
				return -1;
			}

			if (matrix_cutoffs) {
				std::string err;
				if (!ml->BuildCutoffMatrix( cutoffmodelist[ z ].first, cutoffmodelist[ z ].second, desc_cutoffs, err )) {
					pkprintf_err( "\nError: Descriptor %d of " PK_PF_ST ": %s\n\n", z+1, descriptorlist.size(), err.c_str() );
					return -1;
				}
				pkprintf( "  Descriptor %d of " PK_PF_ST ", cutoff mode \"%s\":\n", z+1, descriptorlist.size(),
					CutoffModeName( cutoffmodelist[ z ].first ) );
				ml->PrintCutoffMatrix( desc_cutoffs );
			}

			if (descriptorlist[ z ].first == XFLARE_DESCRIPTOR_B1) {
				if (matrix_cutoffs)
					ml->AddDescriptor_B1( desc_cutoffs, (int)descriptorlist[ z ].second[ 1 ] );
				else
					ml->AddDescriptor_B1( descriptorlist[ z ].second[ 0 ], (int)descriptorlist[ z ].second[ 1 ] );
			} else if (descriptorlist[z].first == XFLARE_DESCRIPTOR_B2) {
				if (matrix_cutoffs)
					ml->AddDescriptor_B2( desc_cutoffs, (int)descriptorlist[ z ].second[ 1 ], (int)descriptorlist[ z ].second[ 2 ] );
				else
					ml->AddDescriptor_B2( descriptorlist[ z ].second[ 0 ], (int)descriptorlist[ z ].second[ 1 ], (int)descriptorlist[ z ].second[ 2 ] );
			} else if (descriptorlist[z].first == XFLARE_DESCRIPTOR_B2_SIMPLE) {
				if (matrix_cutoffs)
					ml->AddDescriptor_B2_Simple( desc_cutoffs, (int)descriptorlist[z].second[ 1 ], (int)descriptorlist[ z ].second[2] );
				else
					ml->AddDescriptor_B2_Simple( descriptorlist[ z ].second[ 0 ], (int)descriptorlist[z].second[ 1 ], (int)descriptorlist[ z ].second[2] );
			} else if (descriptorlist[z].first == XFLARE_DESCRIPTOR_B2_NORM) {
				if (matrix_cutoffs)
					ml->AddDescriptor_B2_Norm( desc_cutoffs, (int)descriptorlist[z].second[ 1 ], (int)descriptorlist[ z ].second[2] );
				else
					ml->AddDescriptor_B2_Norm( descriptorlist[ z ].second[ 0 ], (int)descriptorlist[z].second[ 1 ], (int)descriptorlist[ z ].second[2] );
			} else if (descriptorlist[z].first == XFLARE_DESCRIPTOR_B3) {
				if (matrix_cutoffs)
					ml->AddDescriptor_B3( desc_cutoffs, (int)descriptorlist[ z ].second[ 1 ], (int)descriptorlist[ z ].second[ 2 ] );
				else
					ml->AddDescriptor_B3( descriptorlist[ z ].second[ 0 ], (int)descriptorlist[ z ].second[ 1 ], (int)descriptorlist[ z ].second[ 2 ] );
			}
			else if (descriptorlist[z].first == XFLARE_DESCRIPTOR_TWOBODY)
				ml->AddDescriptor_TwoBody( descriptorlist[ z ].second[ 0 ] );
			else if (descriptorlist[z].first == XFLARE_DESCRIPTOR_THREEBODY)
				ml->AddDescriptor_ThreeBody( descriptorlist[ z ].second[ 0 ] );
			else if (descriptorlist[z].first == XFLARE_DESCRIPTOR_THREEBODY_WIDE)
				ml->AddDescriptor_ThreeBody_Wide( descriptorlist[ z ].second[ 0 ] );
			else if (descriptorlist[z].first == XFLARE_DESCRIPTOR_FOURBODY)
				ml->AddDescriptor_FourBody( descriptorlist[ z ].second[ 0 ] );
			else
				PKABORT;
		}

		pkprintf( "Added " PK_PF_ST " kernel(s) as specified in the command line.\n\n\n", kernellist.size() );
		
	} else {

		ml->AddKernel( XFLARE_KERNEL_NORMALIZED_DOT_PRODUCT, kernel_sig, kernel_pow );

		if ((custom_cutoff.length() != 0) || (custom_radial.length() != 0)) {
			// A custom radial basis brings its own hyperparameters, which the
			// cutoff matrix would have to stay consistent with.
			if (cutoff_mode != XFLARE_CUTOFF_MODE_UNIFORM) {
				pkprintf_err( "\nError: \"-cutoff_mode %s\" cannot be combined with \"-custom_cutoff\" or \"-custom_radial\".\n\n",
					CutoffModeName( cutoff_mode ) );
				return -1;
			}
			ml->AddDescriptor_B2_Custom( cutoff, nbas_rad, nbas_ang, custom_cutoff, custom_cutoff_hyps, custom_radial, custom_radial_hyps );
		} else if (cutoff_mode != XFLARE_CUTOFF_MODE_UNIFORM) {
			CPKLAMatrixD desc_cutoffs( m_IN );
			std::string err;
			if (!ml->BuildCutoffMatrix( cutoff_mode, cutoff_list, desc_cutoffs, err )) {
				pkprintf_err( "\nError: %s\n\n", err.c_str() );
				return -1;
			}
			pkprintf( "Cutoff mode \"%s\":\n", CutoffModeName( cutoff_mode ) );
			ml->PrintCutoffMatrix( desc_cutoffs );
			ml->AddDescriptor_B2( desc_cutoffs, nbas_rad, nbas_ang );
		} else if (cutoff_list.size() > 1) {
			pkprintf_err( "\nError: Cutoff mode \"uniform\" needs exactly 1 value, but " PK_PF_ST " were given.\n\n",
				cutoff_list.size() );
			return -1;
		} else
			ml->AddDescriptor_B2( cutoff, nbas_rad, nbas_ang );

		pkprintf( "Added one kernel (default NDP/B2).\n\n\n" );
	}

	// Per-descriptor uncertainty thresholds (one per kernel)
	std::vector<double> otf_thresholds;
	if (descriptorlist.size() != 0) {
		for (z=0;z<(int)descriptorlist.size();z++) {
			if (IsBFamilyDescriptor( descriptorlist[ z ].first ))
				otf_thresholds.push_back( descriptorlist[ z ].second[ 3 ] );
			else
				otf_thresholds.push_back( thresh_env );
		}
	} else
		otf_thresholds.push_back( thresh_env );

	ml->Initialize();

	// Report the per-type sparse environment caps for CUR
	if (cur_method != 0) {

		std::vector<int> caps = ml->m_pSGPModel->CUR_type_caps( 0 );

		int cap_total = 0;
		for (z=0;z<(int)caps.size();z++)
			cap_total  += caps[ z ];

		pkprintf( "Maximum number of retained sparse environments per type%s:\n",
			(ml->m_pSGPModel->m_n_kernels > 1) ? " for each kernel" : "" );
		for (z=0;z<(int)caps.size();z++)
			pkprintf( "    Type %2d:  %-8s  (%6d envs)\n",
				z+1,
				sys->m_saTypes[ z ].c_str(),
				caps[ z ]
			);
		pkprintf( "    ---------------------------------\n" );
		pkprintf( "    Total:    %-8s  (%6d envs)\n", "", cap_total );
		pkprintf( "\n\n" );
	}

	if (restart.length() != 0)
		ml->ReadRestartFile( restart.c_str() );


	/**************************************************************************************************************************/
	if (mode == 1) {
	/**************************************************************************************************************************/

		double t_train, n_train, t_mat;

		t_train = 0;
		n_train = 0;

		pkprintf( "    Structures   Environments           MAE           MSE    Max. Error    t_train       t_QR     t_pred\n" );
		pkprintf( "    ------------------------------------------------------------------------------------------------------------\n" );

		for (z=0;z<(int)training.size();z++) {

			GetRelTime();

			if (z < stage2 || restart.length()==0 )
				ml->AddTrainingStructure( sys->m_oaSnapshots[z], 0, { 0.0 } );
			else
				ml->AddTrainingStructure( sys->m_oaSnapshots[z], nenvs, { threshold } );

			if ((iopthyp > 0) && (z == iopthyp)) {
				pkprintf( "\nPerforming hyperparameter optimization...\n\n" );
				ml->Optimize_Hyperparameters( 25 /*max_steps*/, 10.0 /*thresh*/, -1.0 /*trust_radius, disabled*/ );

				pkprintf( "    Structures   Environments           MAE           MSE    Max. Error    t_train       t_QR     t_pred\n" );
				pkprintf( "    ------------------------------------------------------------------------------------------------------------\n" );
			}

			t_train += GetRelTime();
			n_train += 1.0;

			if (((z+1) % 1 == 0) || (z+1 == (int)training.size())) {

				GetRelTime();

				ml->UpdateModel();

				t_mat = GetRelTime();

				double mae, rmse, max, tmae, trmse, tmax;

				mae = 0;
				rmse = 0;
				max = 0;

				FILE *cor_frc;

				//cor_frc = fopen( "corr_force.csv", "wb" );
				cor_frc = OpenFileWrite( "corr_force.csv" );

				for (z2=0;z2<(int)validation.size();z2++) {

					ml->PredictStructure( sys->m_oaSnapshots[z2+sys->m_oaSnapshots.size()-TEST], true, false, false, false );

					//fpkprintf( cor_frc, "%3d, %3zu\n",z2,z2+sys->m_oaSnapshots.size()-TEST);

					for (z3=0;z3<3*sys->m_iNOA;z3++) {
						fprintf(
							cor_frc, "%f; %f\n",
							sys->m_oaSnapshots[z2+sys->m_oaSnapshots.size()-TEST]->m_vaDFTForces[z3/3][z3%3],
							sys->m_oaSnapshots[z2+sys->m_oaSnapshots.size()-TEST]->m_vaMLForces[z3/3][z3%3]
						);
					}

					sys->m_oaSnapshots[z2+sys->m_oaSnapshots.size()-TEST]->CalcForceDeviation( tmae, trmse, tmax );

					mae += tmae;
					rmse += pow( trmse, 2 );
					if (tmax > max) {
						max = tmax;
					}
				}

				fclose( cor_frc );

				mae /= (double)validation.size();
				rmse = sqrt( rmse / (double)validation.size() );

				pkprintf( "    %10.0f  %13d  %12.6f  %12.6f  %12.6f  %9.2f  %9.2f  %9.2f",
					n_train,
					ml->GetNumEnvironments(),
					mae,
					rmse,
					max,
					t_train/n_train*1000.0,
					t_mat*1000.0,
					GetRelTime()/(double)validation.size()*1000.0
				);

				//pkprintf( "  %f", validation[0]->m_fMLEnergy - validation[0]->m_fDFTEnergy );

				pkprintf( "\n" );
				

			//ml->m_pSGPModel->cur_Kuu(200, 1.0e-06);

/*
			if ((z+1) % 10 == 0) {

				p kp*rintf( "Checking momentum conservation...\n" );

				for (z2=0;z2<(int)validation.size();z2++) {

					ml->PredictStructure( sys->m_oaSnapshots[z2+sys->m_oaSnapshots.size()-TEST], true, false, false, false );
					CPKVector3 tv;
					tv = CPKVector3(0,0,0);
					for (z3=0;z3<sys->m_iNOA;z3++)
						tv += sys->m_oaSnapshots[z2+sys->m_oaSnapshots.size()-TEST]->m_vaMLForces[z3];

					pkprintf( "    %3d: %20.14f  %20.14f  %20.14f\n", z2+1, tv[0], tv[1], tv[2] );
				}

				pkprintf( "Done.\n" );
			}
*/
			}
		}

	/**************************************************************************************************************************/
	} else if (mode == 2) {
	/**************************************************************************************************************************/

		double mae, rmse, max, maxsor, maxdtc, maxloc, t;

		for (z=0;z<(int)training.size();z++) {

			ml->AddTrainingStructure( training[z], 0, { 0.0 } );

			ml->UpdateModel();

			pkprintf( "*** After training %d structures:\n\n", z+1 );

			pkprintf( "  Frm        MAE        MSE  Max. Err.  MaxLoc  MaxSOR  MaxDTC  t(Pred)       E(DFT)      E(ML)     Err(E)\n" );
			pkprintf( " -----------------------------------------------------------------------------------------------------------\n" );

			for (z2=0;z2<(int)sys->m_oaSnapshots.size();z2++) {

				t = PKGetTime();

				ml->PredictStructure( sys->m_oaSnapshots[z2], true, true, true, true );

				t = PKGetTime() - t;

				sys->m_oaSnapshots[z2]->CalcForceDeviation( mae, rmse, max );

				maxsor = 0;
				maxdtc = 0;
				maxloc = 0;
				for (z3=0;z3<sys->m_iNOA;z3++) {
					if (sys->m_oaSnapshots[z2]->m_faSOR[z3] > maxsor)
						maxsor = sys->m_oaSnapshots[z2]->m_faSOR[z3];
					if (sys->m_oaSnapshots[z2]->m_faDTC[z3] > maxdtc)
						maxdtc = sys->m_oaSnapshots[z2]->m_faDTC[z3];
					if (sys->m_oaSnapshots[z2]->m_faLoc[z3] > maxloc)
						maxloc = sys->m_oaSnapshots[z2]->m_faLoc[z3];
				}

				pkprintf( "  %3d  %9.3f  %9.3f  %9.3f  %6.4f  %6.4f  %6.3f", z2+1, mae, rmse, max, maxloc, maxsor, maxdtc );

				pkprintf( "  %7.2f", t );

				pkprintf( "  %9.1f  %9.1f  %9.1f",
					sys->m_oaSnapshots[z2]->m_fDFTEnergy,
					sys->m_oaSnapshots[z2]->m_fMLEnergy,
					fabs( sys->m_oaSnapshots[z2]->m_fMLEnergy - sys->m_oaSnapshots[z2]->m_fDFTEnergy ) );

				pkprintf( "\n" );
			}

			pkprintf( "\n" );
		}

	/**************************************************************************************************************************/
	} else if (mode == 3) {
	/**************************************************************************************************************************/

		int added = 0;
		double maxloc, mae=0.0, rmse=0.0, max=0.0, t_pred, t_train, t;
		bool dft;
		std::vector<int> iaenvs;
		std::vector<double> amaxloc;


		pkprintf( "Computing descriptors of first structure...\n\n" );

		ml->PrepareStructure( training[ 0 ] );

		if (ml->m_oaKernels.size() > 1) {
			pkprintf( "Descriptor count:\n" );
			for (z=0;z<(int)ml->m_oaKernels.size();z++)
				pkprintf( "  Kernel %d: %5d descriptors / cluster, %6d descriptors / (cluster*kind)\n",
					z+1, training[ 0 ]->GetDescriptorCount( z ),
					training[ 0 ]->GetDescriptorCount( z ) / sys->m_iNSpecies );
		} else
			pkprintf( "Descriptor count: %5d descriptors / cluster, %5d / (cluster*kind)\n",
				training[ 0 ]->GetDescriptorCount( 0 ),
				training[ 0 ]->GetDescriptorCount( 0 ) / sys->m_iNSpecies );

		pkprintf( "\n" );

		pkprintf( "Global cutoff %.3f Angstrom, total neighbors found: %6d (%8.3f per atom)\n",
			((CXF_Structure*)training[ 0 ]->m_pStructure)->m_cutoff,
			((CXF_Structure*)training[ 0 ]->m_pStructure)->m_n_neighbors,
			(double)((CXF_Structure*)training[ 0 ]->m_pStructure)->m_n_neighbors / ml->m_pSystem->m_iNOA );

		if (ml->m_oaKernels.size() > 1)
			for (z=0;z<(int)ml->m_oaKernels.size();z++)
				pkprintf( "  Kernel %d: Max cutoff %.3f Angstrom, total neighbors found: %6d (%8.3f per atom)\n",
					z+1, ((CXF_Structure*)training[ 0 ]->m_pStructure)->m_descriptor_calculators[ z ]->m_radial_hyps[ 1 ],
					((CXF_Structure*)training[ 0 ]->m_pStructure)->m_descriptors[ z ].m_n_neighbor_total,
					(double)((CXF_Structure*)training[ 0 ]->m_pStructure)->m_descriptors[z].m_n_neighbor_total / ml->m_pSystem->m_iNOA );

/*
#ifdef PK_XFLARE_LOWMEM

		pkprintf( "\n" );

		pkprintf( "Size of the LOWMEM additional matrices *per structure*:\n" );
		for (z=0;z<(int)ml->m_oaKernels.size();z++)
			pkprintf( "  Kernel %d: single_bond_vals = %12s, single_bond_force_dervs = %12s\n",
				z+1,
				FormatBytes( ((Structure*)training[0]->m_pStructure)->descriptors[z].single_bond_vals.GetRows() * ((Structure*)training[0]->m_pStructure)->descriptors[z].single_bond_vals.GetCols() * 8.0 ).c_str(),
				FormatBytes( ((Structure*)training[0]->m_pStructure)->descriptors[z].single_bond_force_dervs.GetRows() * ((Structure*)training[0]->m_pStructure)->descriptors[z].single_bond_force_dervs.GetCols() * 8.0 ).c_str()
			);

#endif
*/

		pkprintf( "\n\n" );

		pkprintf( "   Step  Mode  t_Pred   t_Trn" );
		if (ml->m_oaKernels.size() > 1) {
			for (z=0;z<(int)ml->m_oaKernels.size();z++)
				pkprintf( "  Local%d", z+1 );
		} else
			pkprintf( "   Local" );

		pkprintf( "        MAE       RMSE        Max" );
		#ifdef PK_MEMLOG
			pkprintf( "       Memory" );
		#endif
		if (ml->m_oaKernels.size() > 1)
			pkprintf( "    Environments per kernel\n" );
		else
			pkprintf( "    Environments\n" );

		pkprintf( " ------------------------------------------------------------------------------------------------------" );
		for (z=1;z<(int)ml->m_oaKernels.size();z++)
			pkprintf( "--------" );
		pkprintf( "\n" );


		amaxloc.resize( ml->m_oaKernels.size() );

		//for (z=0;z<(int)training.size()-1;z++) {
		for (z=0;z<(int)training.size();z++) {

			if ((added > 0) || (restart.length() != 0)) {

				t = PKGetTime();

				ml->PredictStructure( training[ z ], true, true, false, false );

				t_pred = PKGetTime() - t;

				training[ z ]->CalcForceDeviation( mae, rmse, max );

				maxloc = 0;
				for (z2=0;z2<sys->m_iNOA;z2++)
					if (training[ z ]->m_faLoc[ z2 ] > maxloc)
						maxloc = training[ z ]->m_faLoc[ z2 ];

				for (z2=0;z2<(int)ml->m_oaKernels.size();z2++)
					amaxloc[ z2 ] = 0;
				for (z2=0;z2<(int)ml->m_oaKernels.size();z2++)
					for (z3=0;z3<sys->m_iNOA;z3++)
						if (training[ z ]->m_faaLoc[ z2 ][ z3 ] > amaxloc[ z2 ])
							amaxloc[ z2 ] = training[ z ]->m_faaLoc[z2][ z3 ];

				if ((maxloc >= thresh_dft) || ((added < 1) && (restart.length() == 0))) // First n frames are always DFT
					dft = true;
				else
					dft = false;

				//if (z >= 3)
				//	dft = false;

			} else {

				maxloc = 0;
				t_pred = 0;
				dft = true;
			}

			// #ifndef PK_OPT_RS
			// 	training[ z ]->WritePDB( "local_unc.pdb" );
			// #endif
			training[ z ]->WritePDB( "local_unc.pdb" );

			if (dft) {

				t = PKGetTime();

				if ((added > 0) || (restart.length() != 0))
					ml->AddTrainingStructure( training[ z ], 0, otf_thresholds, n_high_err, err_thresh );
				else
					ml->AddTrainingStructure( training[ z ], 0, { 0.0 } );

				ml->UpdateModel();

				t_train = PKGetTime() - t;

				pkprintf( "  %5d  %-4s", z+1, "DFT" );

				if (t_pred != 0)
					pkprintf( "  %6.2f", t_pred );
				else
					pkprintf( "  %6s", "" );

				pkprintf( "  %6.2f", t_train );

				for (z2=0;z2<(int)ml->m_oaKernels.size();z2++) {
					if (t_pred != 0)
						pkprintf( "  %6.4f", amaxloc[ z2 ] );
					else
						pkprintf( "  %6s", "" );
				}

				if (t_pred != 0)
					pkprintf( "  %9.3f  %9.3f  %9.3f",
						mae,
						rmse,
						max
					);
				else
					pkprintf( "  %9s  %9s  %9s", "", "", "" );

				#ifdef PK_MEMLOG
					pkprintf( "  %11s", FormatBytes( (double)m_IN.m_MemLog.GetTotalMax() ).c_str() );
				#endif

				/*******************************************************/

				pkprintf( "    " );

				for (z2=0;z2<(int)ml->m_oaKernels.size();z2++) {

					ml->GetNumEnvironmentsBySpecies( iaenvs, z2 );

					if (z2 > 0)
						pkprintf( "  /  " );

					for (z3=0;z3<ml->m_pSystem->m_iNSpecies;z3++) {
						if (z3 != 0)
							pkprintf( ", " );
						pkprintf( "%s%5d", ml->m_pSystem->m_saTypes[ z3 ].c_str(), iaenvs[ z3 ] );
					}
				}

				added++;

			} else { // Not DFT

				pkprintf( "  %5d  %-4s  %6.2f  %6s",
					z+1,
					"ML",
					t_pred,
					""
				);

				for (z2=0;z2<(int)ml->m_oaKernels.size();z2++)
					pkprintf( "  %6.4f", amaxloc[ z2 ] );

				pkprintf( "  %9.3f  %9.3f  %9.3f",
					mae,
					rmse,
					max
				);

				#ifdef PK_MEMLOG
					pkprintf( "  %11s", FormatBytes( (double)m_IN.m_MemLog.GetTotalMax() ).c_str() );
				#endif

				training[ z ]->FreeData();
			}

			pkprintf( "\n" );

			if ((iopthyp > 0) && (added == iopthyp) && dft) {

				pkprintf( "\nPerforming hyperparameter optimization...\n\n" );

				ml->Optimize_Hyperparameters( 25 /*max_steps*/, 10.0 /*thresh*/, -1.0 /*trust_radius, disabled*/ );

				pkprintf( "\n\n" );

				pkprintf( "   Step  Mode  t_Pred   t_Trn" );
				if (ml->m_oaKernels.size() > 1) {
					for (z2=0;z2<(int)ml->m_oaKernels.size();z2++)
						pkprintf( "  Local%d", z2+1 );
				} else
					pkprintf( "   Local" );

				pkprintf( "        MAE       RMSE        Max" );
				#ifdef PK_MEMLOG
					pkprintf( "       Memory" );
				#endif
				if (ml->m_oaKernels.size() > 1)
					pkprintf( "    Environments per kernel\n" );
				else
					pkprintf( "    Environments\n" );

				pkprintf( " ------------------------------------------------------------------------------------------------------" );
				for (z2=1;z2<(int)ml->m_oaKernels.size();z2++)
					pkprintf( "--------" );
				pkprintf( "\n" );
			}
		}

	/**************************************************************************************************************************/
	} else if (mode == 4) {
	/**************************************************************************************************************************/

		//int added = 0;
		double t_train, t;
		std::vector<int> iaenvs;


		pkprintf( PK_COL_WHITE, "##############################################################\n" );
		pkprintf( PK_COL_WHITE, "####                                                      ####\n" );
		pkprintf( PK_COL_WHITE, "####    Mode 4: Uncertainty Test                          ####\n" );
		pkprintf( PK_COL_WHITE, "####    Using %4lu training and %4lu validation frames    ####\n", training.size(), validation.size() );
		pkprintf( PK_COL_WHITE, "####                                                      ####\n" );
		pkprintf( PK_COL_WHITE, "##############################################################\n\n" );

		pkprintf( "Training on %lu frames...\n", training.size() );

		pkprintf( "\n\n" );

		pkprintf( "   Step  Mode  t_Pred   t_Trn" );
		if (ml->m_oaKernels.size() > 1) {
			for (z=0;z<(int)ml->m_oaKernels.size();z++)
				pkprintf( "  Local%d", z+1 );
		} else
			pkprintf( "   Local" );

		pkprintf( "        MAE       RMSE        Max" );
		#ifdef PK_MEMLOG
			pkprintf( "       Memory" );
		#endif
		if (ml->m_oaKernels.size() > 1)
			pkprintf( "    Environments per kernel\n" );
		else
			pkprintf( "    Environments\n" );

		pkprintf( " ------------------------------------------------------------------------------------------------------" );
		for (z=1;z<(int)ml->m_oaKernels.size();z++)
			pkprintf( "--------" );
		pkprintf( "\n" );


		for (z=0;z<(int)training.size();z++) {

			t = PKGetTime();

			if ((z > 0) || (restart.length() != 0))
				ml->AddTrainingStructure( training[ z ], 0, otf_thresholds );
			else
				ml->AddTrainingStructure( training[ z ], 0, { 0.0 } );

			ml->UpdateModel();

			t_train = PKGetTime() - t;

			pkprintf( "  %5d  %-4s", z+1, "DFT" );

			pkprintf( "  %6s", "" );

			pkprintf( "  %6.2f", t_train );

			for (z2=0;z2<(int)ml->m_oaKernels.size();z2++)
				pkprintf( "  %6s", "" );

			pkprintf( "  %9s  %9s  %9s", "", "", "" );

			#ifdef PK_MEMLOG
				pkprintf( "  %11s", FormatBytes( (double)m_IN.m_MemLog.GetTotalMax() ).c_str() );
			#endif

			/*******************************************************/

			pkprintf( "    " );

			for (z2=0;z2<(int)ml->m_oaKernels.size();z2++) {

				ml->GetNumEnvironmentsBySpecies( iaenvs, z2 );

				if (z2 > 0)
					pkprintf( "  /  " );

				for (z3=0;z3<ml->m_pSystem->m_iNSpecies;z3++) {
					if (z3 != 0)
						pkprintf( ", " );
					pkprintf( "%s%5d", ml->m_pSystem->m_saTypes[ z3 ].c_str(), iaenvs[ z3 ] );
				}
			}

			//added++;

			pkprintf( "\n" );
		}



		pkprintf( "\nPerforming hyperparameter optimization...\n\n" );

		ml->Optimize_Hyperparameters( 25 /*max_steps*/, 10.0 /*thresh*/, -1.0 /*trust_radius, disabled*/ );


		std::vector<CSnapshot*> tval;

		for (z2=0;z2<(int)training.size();z2++)
			tval.push_back( training[ z2 ] );
		for (z2=0;z2<(int)validation.size();z2++)
			tval.push_back( validation[ z2 ] );



		pkprintf( "\nPredicting %lu + %lu = %lu frames...\n\n", training.size(), validation.size(), tval.size() );

		pkprintf( "Writing real errors and predicted uncertainties per frame to file \"corr.csv\".\n" );

		pkprintf( "Predicting the following uncertainties: Local (spilling factor), SOR, DTC\n\n" );

		double tmae, trmse, tmax;
		std::vector<double> atom_errors;

		FILE *corr;
		FILE *corr_atom;

		//corr = fopen( "corr.csv", "wb" );
		corr = OpenFileWrite( "corr.csv" );
		//corr_atom = fopen( "corr-atom.csv", "wb" );
		corr_atom = OpenFileWrite( "corr-atom.csv" );

		fprintf( corr, "Frame;  MAE(Err);  RMSE(Err);  MAX(Err);  MAE(Spill);  RMSE(Spill);  MAX(Spill);  MAE(SOR);  RMSE(SOR);  MAX(SOR);  MAE(DTC);  RMSE(DTC);  MAX(DTC)" );
		fprintf( corr_atom, "Atom;  Error;  Local;  SOR;  DTC" );
		fprintf( corr, "\n" );
		fprintf( corr_atom, "\n" );

		pkprintf( "    Frame    -------  Real Error  -------    -----  Spilling Factor  ----    ----------  SOR  -----------    ----------  DTC  -----------" );
		pkprintf( "\n" );
		pkprintf( "                  MAE      RMSE       MAX         MAE      RMSE       MAX         MAE      RMSE       MAX         MAE      RMSE       MAX" );
		pkprintf( "\n" );
		pkprintf( "    -------------------------------------------------------------------------------------------------------------------------------------" );
		pkprintf( "\n" );


		for (z2=0;z2<(int)tval.size();z2++) {

			ml->PredictStructure( tval[ z2 ], true, true, true, true );

			tval[ z2 ]->CalcForceDeviation( tmae, trmse, tmax );
			tval[ z2 ]->CalcAtomForceDeviation( atom_errors );

			pkprintf( "    %5d", z2+1 );
			fprintf( corr, "%d", z2+1 );

			pkprintf( "    %8.3f  %8.3f  %8.3f", tmae, trmse, tmax );
			fprintf( corr, ";  %f;  %f;  %f", tmae, trmse, tmax );


			tmae = 0;
			trmse = 0;
			tmax = 0;
			for (z3=0;z3<sys->m_iNOA;z3++) {
				tmae += tval[ z2 ]->m_faLoc[ z3 ];
				trmse += SQR( tval[ z2 ]->m_faLoc[ z3 ] );
				if (fabs( tval[ z2 ]->m_faLoc[ z3 ] ) > tmax)
					tmax = fabs( tval[ z2 ]->m_faLoc[ z3 ] );
			}
			trmse = sqrt( trmse/(double)sys->m_iNOA );
			tmae /= (double)sys->m_iNOA;

			pkprintf( "    %8.5f  %8.5f  %8.5f", tmae, trmse, tmax );
			fprintf( corr, ";  %f;  %f;  %f", tmae, trmse, tmax );


			tmae = 0;
			trmse = 0;
			tmax = 0;
			for (z3=0;z3<sys->m_iNOA;z3++) {
				tmae += tval[ z2 ]->m_faSOR[ z3 ];
				trmse += SQR( tval[ z2 ]->m_faSOR[ z3 ] );
				if (fabs( tval[ z2 ]->m_faSOR[ z3 ] ) > tmax)
					tmax = fabs( tval[ z2 ]->m_faSOR[ z3 ] );
			}
			trmse = sqrt( trmse/(double)sys->m_iNOA );
			tmae /= (double)sys->m_iNOA;

			pkprintf( "    %8.3f  %8.3f  %8.3f", tmae, trmse, tmax );
			fprintf( corr, ";  %f;  %f;  %f", tmae, trmse, tmax );


			tmae = 0;
			trmse = 0;
			tmax = 0;
			for (z3=0;z3<sys->m_iNOA;z3++) {
				tmae += tval[ z2 ]->m_faDTC[ z3 ];
				trmse += SQR( tval[ z2 ]->m_faDTC[ z3 ] );
				if (fabs( tval[ z2 ]->m_faDTC[ z3 ] ) > tmax)
					tmax = fabs( tval[ z2 ]->m_faDTC[ z3 ] );
			}
			trmse = sqrt( trmse/(double)sys->m_iNOA );
			tmae /= (double)sys->m_iNOA;

			pkprintf( "    %8.3f  %8.3f  %8.3f", tmae, trmse, tmax );
			fprintf( corr, ";  %f;  %f;  %f", tmae, trmse, tmax );


			// Write per-atom prediction error and uncertainties
			for (z3=0;z3<sys->m_iNOA;z3++) {
				fprintf( corr_atom, "%d; %.10f", (int)z3+1, atom_errors[ z3 ] );
				fprintf( corr_atom, "; %.10f", tval[ z2 ]->m_faLoc[ z3 ] );
				fprintf( corr_atom, "; %.10f", tval[ z2 ]->m_faSOR[ z3 ] );
				fprintf( corr_atom, "; %.10f", tval[ z2 ]->m_faDTC[ z3 ] );
				fprintf( corr_atom, "\n" );
			}

			pkprintf( "\n" );
			fprintf( corr, "\n" );

			if (z2+1 == (int)training.size())
				pkprintf( "\n" );
		}

		fclose( corr );
		fclose( corr_atom );


	/**************************************************************************************************************************/
	} else {
	/**************************************************************************************************************************/

		pkprintf_err( "\nError: Unknown mode %d.\n\n", mode );
		PKABORT;
	}

	#ifdef PK_MEMLOG
		m_IN.m_MemLog.Report();
	#endif

	#if defined(PK_XFLARE_LOWMEM) && defined(LOWMEM_MATRIX)
		pkprintf( "\nLargest LOWMEM_MATRIX local storage was %s.\n\n",
			FormatBytes( (double)m_IN.m_iLowMemMaxLocal*sizeof(double) ).c_str() );
	#endif

	delete ml;
	delete sys;

	//PK_TIMER_STOP_1( ALL );

	//m_IN.m_Timer.Report();

	//pkprintf( "\nProgram was running for %.3f seconds.\n\n", PKGetTime() - t0 );

	//pkprintf( "\n---------------------------------------------------------------------------------\n\n" );

	// This is now all included in DestroyInstance() ...

	m_IN.DestroyInstance();

	return 0;
}




#endif



