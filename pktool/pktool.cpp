/*########################################################################
######       ______               _                                 ######
######       | ___ \             | |                                ######
######       | |_/ / _ __   ___  | | __ _   _   ___   _ __          ######
######       |  __/ | '__| / _ \ | |/ /| | | | / _ \ | '_ \         ######
######       | |    | |   | (_) ||   < | |_| || (_) || | | |        ######
######       |_|    |_|    \___/ |_|\_\ \__, | \___/ |_| |_|        ######
######                                   __/ |                      ######
######    On-the-fly machine learning   |___/                       ######
######        force field library                                   ######
######                                                              ######
######    https://prokyon-lib.org/                                  ######
######                                                              ######
######    (c) Hossam Elgabarty, Omid Shayestehpour, Martin Brehm    ######
######        2024-2025                                             ######
######        Paderborn University, Germany                         ######
######                                                              ######
######    Free software, licensed under GNU L-GPL v3                ######
######                                                              ######
########################################################################*/


//>>>HEADER


// This file must always be the first include
#include "../pk_config.h"



// -postrj Test/first_1k-pos_resampled.xyz -frctrj Test/first_1k-frc_resampled.xyz -cell 15.64 -nsteps 20


#ifdef PK_BUILD_PKTOOL



const char *GetRevisionInfo_pktool( unsigned int len ) {
	static char buf[256];
	GET_REVISION_INFO( buf, len );
	return buf;
}


const char *GetSourceVersion_pktool() {
	static char buf[256];
	GET_SOURCE_VERSION( buf );
	return buf;
}



#include <stdio.h>
#include "ml.h"
#include "../flare/sparse_gp.h"
#include <iostream>
#include <string>

#include "../pk_misc.h"
#include "../pk_timing.h"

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



void PrintCmdLineHelp() {

	pkprintf( "Command line options:\n\n" );

	pkprintf( "  -postrj <string>      Specify the file name of the position XYZ trajectory\n" );
	pkprintf( "  -frctrj <string>      Specify the file name of the force XYZ trajectory\n" );
	pkprintf( "  -cell <real>          Specify the cubic cell vector in Angstrom\n" );
	pkprintf( "  -nsteps <integer>     How many frames to use from the input trajectory (default: -1 = all)\n" );
	pkprintf( "  -nstride <integer>    Use every n-th frame from the input trajectory (default: 1 = all)\n" );
	pkprintf( "  -test <integer>       How many frames to use for validation (default: 10)\n" );
	pkprintf( "  -shuffle <integer>    Randomly shuffle the input frames (1 or 0, default: 1 = yes)\n" );
	pkprintf( "  -mode <integer>       Operating mode (1=old, 2=testotf, 3=rehearsal)\n" );

	pkprintf( "\n" );

	pkprintf( "  -nbas_rad <integer>   Number of radial basis functions to use (default: 12)\n" );
	pkprintf( "  -nbas_ang <integer>   Specify the L_max for the angular basis (default: 3)\n" );
	pkprintf( "  -kernel_sig <real>    Specify the kernel Sigma value (default: 2.0)\n" );
	pkprintf( "  -kernel_pow <integer> Specify the kernel exponent (1 or 2, default: 2)\n" );
	pkprintf( "  -cutoff <real>        Specify the cutoff radius in Angstrom (default: 3.7)\n" );
	pkprintf( "  -noise_e <real>       Specify the energy noise in kJ mol^-1 atom^-1 (default: 0.5)\n" );
	pkprintf( "  -noise_f <real>       Specify the force noise in kJ mol^-1 angstrom^-1 (default: 0.5)\n" );

	pkprintf( "\n" );

	pkprintf( "  -custom_cutoff ...    Specify name of custom cutoff function, followed by hyperparameters, then \"--\".\n" );
	pkprintf( "                          (available: quadratic, hard, cosine, polynomial, power)\n" );
	pkprintf( "  -custom_radial ...    Specify name of custom radial basis, followed by hyperparameters, then \"--\".\n" );
	pkprintf( "                          (available: chebyshev, weighted_chebyshev, equispaced_gaussians, weighted_positive_chebyshev,\n" );
	pkprintf( "                                      positive_chebyshev, bessel, fourier_quarter, fourier_half, fourier)\n" );

	pkprintf( "\n" );

	pkprintf( "  -threshold <real>     Threshold for uncertain environments (default: 0 = all)\n" );
	pkprintf( "  -nenvs <integer>      Add only the up to n most uncertain environments per frame (default: 0 = all)\n" );
	pkprintf( "  -stage2 <integer>     Start using threshold only after n full frames (default: 0 = off)\n" );


	pkprintf( "\n" );
	pkprintf( "  -otf_thresh1 <real>   Threshold 1 (DFT?) for on-the-fly\n" );
	pkprintf( "  -otf_thresh2 <real>   Threshold 2 (Envs?) for on-the-fly\n" );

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
	int kernel_pow = 2;
	double noise_e = 0.5, noise_f = 0.5;
	double t0;
	int mode = 1;
	bool shuffle = true;
	double otf_thresh1 = 0.1, otf_thresh2 = 0.025;

	std::string postrj, frctrj;

	std::string custom_cutoff, custom_radial;
	std::vector<double> custom_cutoff_hyps, custom_radial_hyps;


	t0 = PKGetTime();

	InitProkyon( argc, argv );

	PK_TIMER_START_1( ALL );

	pkprintf( "\n" );
	pkprintf( "\n" );
	pkprintf( PK_COL_WHITE, "  ###############################################################################\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    Flare++ LowMem Testing Program                                         ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    (c) Hossam Elgabarty, Omid Shayestehpour, Martin Brehm  2024 - 2025    ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ###############################################################################\n" );
	pkprintf( "\n" );
	pkprintf( "\n" );


	// Parse the command line arguments

	z = 1;

	while (z < argc) {

		if (strcmp( argv[z], "-postrj" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			postrj = (const char*)argv[z+1];
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-frctrj" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			frctrj = (const char*)argv[z+1];
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-cell" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			cell = atof( argv[z+1] );
			if (cell <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nsteps" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			nsteps = atoi( argv[z+1] );
			if ((nsteps < -1) || (nsteps == 0)) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nstride" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			nstride = atoi( argv[z+1] );
			if (nstride < 1) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nbas_rad" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			nbas_rad = atoi( argv[z+1] );
			if (nbas_rad < 1) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nbas_ang" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			nbas_ang = atoi( argv[z+1] );
			if (nbas_ang < 1) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-test" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			TEST = atoi( argv[z+1] );
			if (TEST < 1) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-kernel_sig" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			kernel_sig = atof( argv[z+1] );
			if (kernel_sig <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-kernel_pow" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			kernel_pow = atoi( argv[z+1] );
			if ((kernel_pow != 1) && (kernel_pow != 2)) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-noise_e" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			noise_e = atof( argv[z+1] );
			if (noise_e <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-noise_f" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			noise_f = atof( argv[z+1] );
			if (noise_f <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-threshold" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			threshold = atof( argv[z+1] );
			if (threshold <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-nenvs" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			nenvs = atoi( argv[z+1] );
			if (nenvs <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-stage2" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			stage2 = atoi( argv[z+1] );
			if (stage2 <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-custom_cutoff" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			custom_cutoff = (const char*)argv[z+1];
			z += 2;
			while ((z < argc) && (strcmp( argv[z], "--" ) != 0)) {
				custom_cutoff_hyps.push_back( atof( argv[z] ) );
				z++;
			}
			if (z >= argc) {
				pkprintf( "Error: Unclosed \"-custom_cutoff\" block, missing \"--\" at the end.\n\n" );
				return -1;
			}
			z++;
			continue;
		}

		if (strcmp( argv[z], "-custom_radial" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			custom_radial = (const char*)argv[z+1];
			z += 2;
			while ((z < argc) && (strcmp( argv[z], "--" ) != 0)) {
				custom_radial_hyps.push_back( atof( argv[z] ) );
				z++;
			}
			if (z >= argc) {
				pkprintf( "Error: Unclosed \"-custom_radial\" block, missing \"--\" at the end.\n\n" );
				return -1;
			}
			z++;
			continue;
		}

		if (strcmp( argv[z], "-mode" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			mode = atoi( argv[z+1] );
			if ((mode < 1) || (mode > 3)) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-shuffle" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			shuffle = (atoi( argv[z+1] ) != 0);
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-otf_thresh1" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			otf_thresh1 = atof( argv[z+1] );
			if (otf_thresh1 <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-otf_thresh2" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			otf_thresh2 = atof( argv[z+1] );
			if (otf_thresh2 <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		if (strcmp( argv[z], "-cutoff" ) == 0) {
			if (z+1 >= argc) {
				pkprintf( "Error: Missing value after \"%s\".\n\n", argv[z] );
				return -1;
			}
			cutoff = atof( argv[z+1] );
			if (cutoff <= 0) {
				pkprintf( "Error: Invalid value \"%s\" after \"%s\".\n\n", argv[z+1], argv[z] );
				return -1;
			}
			z += 2;
			continue;
		}

		pkprintf( "Error: Unrecognized option \"%s\".\n\n", argv[z] );
		PrintCmdLineHelp();
		return -1;
	}


	if (argc < 2) {
		pkprintf( "No command line arguments specified.\n\n" );
		PrintCmdLineHelp();
		return -1;
	}

	if (cell <= 0) {
		pkprintf( "Error: You did not specify the cell vector.\n\n" );
		PrintCmdLineHelp();
		return -1;
	}

	if (postrj.length() == 0) {
		pkprintf( "Error: You did not specify the position trajectory name.\n\n" );
		PrintCmdLineHelp();
		return -1;
	}

	if (frctrj.length() == 0) {
		pkprintf( "Error: You did not specify the force trajectory name.\n\n" );
		PrintCmdLineHelp();
		return -1;
	}


	pkprintf( PK_COL_WHITE, "  ---------------------------------------------------\n" );
	pkprintf( PK_COL_WHITE, "  Parameter overview:\n" );
	pkprintf( PK_COL_WHITE, "  ---------------------------------------------------\n\n" );

	pkprintf( "  Pos Trj Name:           %s\n", postrj.c_str() );
	pkprintf( "  Frc Trj Name:           %s\n", frctrj.c_str() );
	pkprintf( "  Cell vector:            %f Angstrom\n", cell );
	pkprintf( "  Steps:                  %d\n", nsteps );
	pkprintf( "  Stride:                 %d\n", nstride );
	pkprintf( "  Validation frames:      %d\n", TEST );
	pkprintf( "  Random shuffle:         %d\n", shuffle?1:0 );
	pkprintf( "  Mode:                   %d\n", mode );

	pkprintf( "\n" );

	pkprintf( "  Kernel Sigma:           %f\n", kernel_sig );
	pkprintf( "  Kernel exponent:        %d\n", kernel_pow );
	pkprintf( "  Cutoff radius:          %f Angstrom\n", cutoff );
	pkprintf( "  Radial basis functions: %d\n", nbas_rad );
	pkprintf( "  Angular L_max:          %d\n", nbas_ang );
	pkprintf( "  Energy noise:           %f kJ mol^-1 atom^-1\n", noise_e );
	pkprintf( "  Force noise:            %f kJ mol^-1 Angstrom^-1\n", noise_f );
	#ifdef PK_FLARE_LOWMEM
		pkprintf( "  LowMem status:          ON\n" );
	#else
		pkprintf( "  LowMem status:          OFF\n" );
	#endif

	pkprintf( "\n" );

	pkprintf( "  Nenvs max:              %d\n", nenvs );
	pkprintf( "  Threshold:              %f\n", threshold );
	pkprintf( "  Stage2:                 %d\n", stage2 );

	if (custom_cutoff.length() != 0) {
		pkprintf( "\n" );
		pkprintf( "  Custom cutoff:          %s", custom_cutoff.c_str() );
		for (z=0;z<(int)custom_cutoff_hyps.size();z++)
			pkprintf( " %f", custom_cutoff_hyps[z] );
		pkprintf( "\n" );
	}

	if (custom_radial.length() != 0) {
		pkprintf( "\n" );
		pkprintf( "  Custom radial:          %s", custom_radial.c_str() );
		for (z=0;z<(int)custom_radial_hyps.size();z++)
			pkprintf( " %f", custom_radial_hyps[z] );
		pkprintf( "\n" );
	}

	pkprintf( "\n" );
	pkprintf( "  OTF Threshold 1:        %f\n", otf_thresh1 );
	pkprintf( "  OTF Threshold 2:        %f\n", otf_thresh2 );


	pkprintf( "\n" );

	pkprintf( "---------------------------------------------------\n\n" );


	sys = new CSystem();

	// CP2k: Hartree bohr^-1  -->  kJ mol^-1 Angstrom^-1
	sys->m_fForceUnit = ENER_HARTREE2KJMOL / (LEN_AU2PM / 100.0);

	sys->SetCell_Cubic( cell );

	sys->ReadTrajectory(
		postrj.c_str(),
		frctrj.c_str(),
		true,    // Energy
		0,        // Start
		nsteps,   // Steps
		nstride   // Stride
	);

	pkprintf( "Read " PK_PF_ST " frames from input trajectory.\n\n", sys->m_oaSnapshots.size() );

	if (shuffle) {
		pkprintf( "Randomly shuffling the frames...\n\n" );
		sys->ShuffleFrames();
	}

	if ((mode == 1) || (mode == 2)) {

		if ((int)sys->m_oaSnapshots.size() <= TEST) {
			pkprintf_err( "\nError: Number of sampled trajectory frames must be larger than %d.\n\n", TEST );
			PKABORT;
		}

		for (z=0;z<(int)sys->m_oaSnapshots.size()-TEST;z++)
			training.push_back( sys->m_oaSnapshots[z] );

		for (;z<(int)sys->m_oaSnapshots.size();z++)
			validation.push_back( sys->m_oaSnapshots[z] );

	} else {

		for (z=0;z<(int)sys->m_oaSnapshots.size();z++)
			training.push_back( sys->m_oaSnapshots[z] );
	}



#if 0 // Old Code

	if (argc > 5) {

		//testflare 1:<cell> 2:<postrj> 3:<frctrj> 4:<nframes> 5:<nstride>
		//          6:[nframe_uncertain] 7:[n_uncertain] 8:[uncertain_threshold]

		const double cell = atof( argv[1] );
		const int nsteps = atoi( argv[4] );
		const int nstride = atoi( argv[5] );
		

		if (argc > 7){
			stage2 = atoi(argv[6]);
			nenvs = atoi(argv[7]);
		}

		//Must use all envs at least in first frame
		if (stage2 < 2) {
			stage2 = 2;
		}
		
		if (argc > 8){
			threshold = atof(argv[8]);
		}
		
		if (argc > 9){
			std::string error_string = "You have used too many arguments; ";
			error_string += "Call the program without any arguments to check the argument list";
			std::cerr << error_string << std::endl;
			return (0);
		}
		

		pkprintf( "Cell: %f Angstrom\n", cell );
		pkprintf( "Pos: %s\n", argv[2] );
		pkprintf( "Frc: %s\n", argv[3] );
		pkprintf( "Steps: %d\n", nsteps );
		pkprintf( "Stride: %d\n", nstride );
		if (argc > 7){
			pkprintf( "Selectively adding uncertain environments starting from frame: %d\n", stage2);
			if (nenvs == 0)
				pkprintf( "Maximum number of uncertain environments to add per MD frame: All\n");
			else
				pkprintf( "Maximum number of uncertain environments to add per MD frame: %d\n", nenvs);
			pkprintf( "Minimum uncertainty of newly added environments after frame %d: %E\n", stage2, threshold);
		}
		
		sys = new CSystem();

		// CP2k: Hartree bohr^-1  -->  kJ mol^-1 Angstrom^-1
		sys->m_fForceUnit = ENER_HARTREE2KJMOL / (LEN_AU2PM / 100.0);

		sys->SetCell_Cubic( cell );

		sys->ReadTrajectory(
			argv[2],
			argv[3],
			false,    // Energy
			0,        // Start
			nsteps,   // Steps
			nstride   // Stride
		);

		if (sys->m_oaSnapshots.size() <= TEST) {
			std::string error_string = "Number of sampled trajectory frames must be more than " + std::to_string(TEST);
			throw std::runtime_error(error_string);
		}

		sys->ShuffleFrames();

		for (z=0;z<(int)sys->m_oaSnapshots.size()-TEST;z++) {
			training.push_back( sys->m_oaSnapshots[z] );
		}

		for (;z<(int)sys->m_oaSnapshots.size();z++) {
			validation.push_back( sys->m_oaSnapshots[z] );
		}

	}

	else {
		pkprintf( "\nUsage: testflare <cell> <postrj> <frctrj> <nframes> <nstride> " );
		pkprintf( "[nframe_uncertain] [n_uncertain] [uncertain_threshold]\n\n" );
		return 0;

	/*  sys->SetCell_Cubic( 20.0 );

		sys->ReadTrajectory(
			"C:\\Dump\\EtFu-pos-1.xyz",
			"C:\\Dump\\EtFu-frc-1.xyz",
			false,  // Energy
			0,      // Start
			4000,   // Steps
			15      // Stride
		);

		sys->SetCell_Cubic( 30.0 );

		sys->ReadTrajectory(
			"C:\\Dump\\Oxy-pos-1.xyz",
			"C:\\Dump\\Oxy-frc-1.xyz",
			false,  // Energy
			0,      // Start
			600,    // Steps
			6       // Stride
		);

		//sys->ShuffleFrames();

		for (z=0;z<90;z++) {
			training.push_back( sys->m_oaSnapshots[z] );
		}

		for (;z<95;z++) {
			validation.push_back( sys->m_oaSnapshots[z] );
		}  */

	}

#endif

	ml = new CMLModel( sys );

	ml->SetKernel( kernel_pow, kernel_sig );

	ml->SetNoise(
		noise_e * sys->m_iNOA, // Energy noise (in kJ/mol, so about 5 meV/atom)
		noise_f,               // Force noise (in kJ/mol/A, so about 5 meV/A)
		0.059                  // Stress noise (in kJ/A^3, so about 0.1 GPa)
	);


	if ((custom_cutoff.length() != 0) || (custom_radial.length() != 0))
		ml->AddDescriptor_B2_Custom( cutoff, nbas_rad, nbas_ang, custom_cutoff, custom_cutoff_hyps, custom_radial, custom_radial_hyps );
	else
		ml->AddDescriptor_B2( cutoff, nbas_rad, nbas_ang );

	ml->Initialize();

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

			if (z < stage2)
				ml->AddTrainingStructure( sys->m_oaSnapshots[z], 0, 0.0 );
			else
				ml->AddTrainingStructure( sys->m_oaSnapshots[z], nenvs, threshold );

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

				cor_frc = fopen( "corr_force.csv", "wb" );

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

			/*	if ((z+1) % 10 == 0) {

					pkprintf( "Checking momentum conservation...\n" );

					for (z2=0;z2<(int)validation.size();z2++) {

						ml->PredictStructure( sys->m_oaSnapshots[z2+sys->m_oaSnapshots.size()-TEST], true, false, false, false );
						CPKVector3 tv;
						tv = CPKVector3(0,0,0);
						for (z3=0;z3<sys->m_iNOA;z3++)
							tv += sys->m_oaSnapshots[z2+sys->m_oaSnapshots.size()-TEST]->m_vaMLForces[z3];

						pkprintf( "    %3d: %20.14f  %20.14f  %20.14f\n", z2+1, tv[0], tv[1], tv[2] );

					}

					pkprintf( "Done.\n" );
				}*/

				//ml->m_pSGPModel->ReportMem();
			}
		}

	/**************************************************************************************************************************/
	} else if (mode == 2) {
	/**************************************************************************************************************************/

		double mae, rmse, max, maxsor, maxdtc, maxloc, t;

		for (z=0;z<(int)training.size();z++) {

			ml->AddTrainingStructure( training[z], 0, 0.0 );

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
		double maxloc, mae, rmse, max, t_pred, t_train, t;
		bool dft;
		std::vector<int> iaenvs;

		pkprintf( "   Step  Mode  t_Pred   t_Trn   Local        MAE       RMSE        Max    Environments\n" );
		pkprintf( " ----------------------------------------------------------------------------------------------\n" );

		for (z=0;z<(int)training.size();z++) {

			if (added > 0) {

				t = PKGetTime();

				ml->PredictStructure( training[z], true, true, false, false );

				t_pred = PKGetTime() - t;

				maxloc = 0;
				for (z2=0;z2<sys->m_iNOA;z2++)
					if (training[z]->m_faLoc[z2] > maxloc)
						maxloc = training[z]->m_faLoc[z2];

				if ((maxloc >= otf_thresh1) || (added < 3)) // First n frames are always DFT
					dft = true;
				else
					dft = false;

			} else {

				maxloc = 0;
				t_pred = 0;
				dft = true;
			}

			if (dft) {

				t = PKGetTime();

				if (added > 0)
					ml->AddTrainingStructure( training[z], 0, otf_thresh2 );
				else
					ml->AddTrainingStructure( training[z], 0, 0 );

				ml->UpdateModel();

				t_train = PKGetTime() - t;

				pkprintf( "  %5d  %-4s", z+1, "DFT" );

				if (t_pred != 0)
					pkprintf( "  %6.2f", t_pred );
				else
					pkprintf( "  %6s", "" );

				pkprintf( "  %6.2f", t_train );

				if (t_pred != 0)
					pkprintf( "  %6.4f", maxloc );
				else
					pkprintf( "  %6s", "" );

				pkprintf( "  %9s  %9s  %9s", "", "", "" );

				/*******************************************************/

				ml->GetNumEnvironmentsBySpecies( iaenvs );

				pkprintf( "    " );

				for (z2=0;z2<ml->m_pSystem->m_iNSpecies;z2++) {
					if (z2 != 0)
						pkprintf( ", " );
					pkprintf( "%s%5d", ml->m_pSystem->m_saTypes[z2].c_str(), iaenvs[z2] );
				}

				added++;

			} else {

				training[z]->CalcForceDeviation( mae, rmse, max );

				pkprintf( "  %5d  %-4s  %6.2f  %6s  %6.4f  %9.3f  %9.3f  %9.3f",
					z+1,
					"ML",
					t_pred,
					"",
					maxloc,
					mae,
					rmse,
					max
				);

				training[z]->FreeData();
			}

			pkprintf( "\n" );
		}

	/**************************************************************************************************************************/
	} else {
	/**************************************************************************************************************************/

		pkprintf_err( "\nError: Unknown mode %d.\n\n", mode );
		PKABORT;
	}

	delete ml;
	delete sys;

	PK_TIMER_STOP_1( ALL );

	PK_Timer_Report();

	pkprintf( "\nProgram was running for %.3f seconds.\n\n", PKGetTime() - t0 );

	pkprintf( "\n---------------------------------------------------------------------------------\n\n" );

	return 0;
}




#endif



