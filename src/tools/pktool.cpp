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




#include "../core/pk_instance.h"
#include "../core/pk_model.h"
#include "../core/pk_model_xflare.h"
#include "../core/pk_tools.h"
#include "../core/pk_database.h"

#include <vector>




std::vector<CPKSnapshot_XFlare*> g_oaSnapshots;




bool ReadTrajectory(
		CPKInstance & inst,
		const char *postrj,
		const char *frctrj,
		int nstart,
		int nsteps,
		int nstride
	) {

	UNUSED(nstart); UNUSED(nsteps); UNUSED(nstride);

	FILE *fpos, *ffrc;

	fpos = fopen( postrj, "rb" );

	if (fpos == NULL) {
		return false;
	}

	ffrc = fopen( frctrj, "rb" );

	if (ffrc == NULL) {
		return false;
	}


	while (true) {

		CPKSnapshot_XFlare *psnap = ((CPKModel_XFlare*)inst.Model())->CreateSnapshot();

		if (!psnap->ReadXYZ( fpos, false, false )) {
		}

		if (!psnap->ReadXYZ( ffrc, true, false )) {
		}

		g_oaSnapshots.push_back( psnap );

		if (feof( fpos ) || feof( ffrc ))
			break;
	}


	fclose( ffrc );
	fclose (fpos );

	return true;
}




int main( int argc, char *argv[] ) {

	UNUSED(argc);

	double t0;
	int z;



	t0 = PKGetTime();

	CPKInstance m_IN;

	m_IN.SetHostSoftware( PK_HOST_STANDALONE );

	m_IN.SetInputFileName( "input.inp" );

	m_IN.InitializeInstance( true, argv[ 0 ] );





	PK_TIMER_START_1( ALL );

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



	// Get the PKTool input file section

	CPKDatabaseSection *pdb_pktool;
	int li;


	if ((pdb_pktool = m_IN.DBRoot()->GetNextSubsectionByName( "PKTool" )) == NULL) {
		m_IN.pkiprintf_err( "\nError: Missing \"PKTool\" section in input file.\n\n" );
		PKABORT;
	}

	pdb_pktool->ResetTouched();
	pdb_pktool->Touch();



	// Check for (invalid) duplicates in the input file

	std::vector<std::string> sa_dupli;

	pdb_pktool->CheckDuplicates( sa_dupli );

	if (sa_dupli.size() != 0) {
		m_IN.pkiprintf_err( "\nError: The following input file elements appear multiple times:\n" );
		for (z=0;z<(int)sa_dupli.size();z++)
			m_IN.pkiprintf_err( "    \"%s\"\n", sa_dupli[ z ].c_str() );
		m_IN.pkiprintf_err( "\n" );
		PKABORT;
	}



	// Parse the PKTool settings

	std::string mode, postrj, frctrj;
	double cell_ortho;
	int nsteps, nstride;

	if (!pdb_pktool->GetFlag( mode, "Mode", "PKTool", &li ))
		PKABORT;

	if (!pdb_pktool->GetString( postrj, "postrj", "PKTool", &li ))
		PKABORT;

	if (!pdb_pktool->GetString( frctrj, "frctrj", "PKTool", &li ))
		PKABORT;

	if (!pdb_pktool->GetInteger_Silent( nsteps, "nsteps", "PKTool", &li ))
		nsteps = -1; // Optional

	if (!pdb_pktool->GetInteger_Silent( nstride, "nstride", "PKTool", &li ))
		nstride = 1; // Optional

	if (!pdb_pktool->GetReal_Silent( cell_ortho, "cell_ortho", "PKTool", &li ))
		cell_ortho = -1.0; // Optional




	// Check for unknown (and therefore untouched) entries in PKTool section

	std::vector<std::string> sa_untouched;

	pdb_pktool->CheckUntouched( sa_untouched );

	if (sa_untouched.size() != 0) {
		m_IN.pkiprintf_err( "\nError: The following input file elements are unknown:\n" );
		for (z=0;z<(int)sa_untouched.size();z++)
			m_IN.pkiprintf_err( "    %s\n", sa_untouched[ z ].c_str() );
		m_IN.pkiprintf_err( "\n" );
		PKABORT;
	}



	// At this point, we need to setup the system (atom count, atom labels, ...)

/*	m_IN.pkiprintf( "\nReading trajectory...\n\n" );

	if (!ReadTrajectory(
		m_IN,
		postrj.c_str(),
		frctrj.c_str(),
		0,        // Start
		nsteps,   // Steps
		nstride   // Stride
	)) {
		m_IN.pkiprintf_err( "\nError: Could not read trajectory.\n\n" );
		PKABORT;
	}*/



	// Select and initialize model

	m_IN.pkiprintf( "\nModel setup...\n\n" );

	m_IN.SelectModel( "xFlare" );

	if (m_IN.Model()->InitializeModel() != PK_SUCCESS) {
		pkprintf_err( "\nCould not initialize model.\n\n" );
		PKABORT;
	}




	m_IN.pkiprintf( "\nInitialization done. Starting run.\n\n" );



	/**************************************************************************************************************************/
	if (Match( mode, "rehearsal" )) {
	/**************************************************************************************************************************/


	} else {

		m_IN.pkiprintf_err( "\nError: Unknown mode \"%s\".\n\n", mode.c_str() );
		PKABORT;
	}






	PK_TIMER_STOP_1( ALL );


	#ifdef PK_MEMLOG
		m_IN.m_MemLog.Report();
	#endif

	m_IN.m_Timer.Report();

	#if defined(PK_XFLARE_LOWMEM) && defined(LOWMEM_MATRIX)
		pkprintf( "\nLargest LOWMEM_MATRIX local storage was %s.\n\n", FormatBytes( g_iLowMemMaxLocal*8.0 ).c_str() );
	#endif

	pkprintf( "\nProgram was running for %.3f seconds.\n\n", PKGetTime() - t0 );

	pkprintf( "\n---------------------------------------------------------------------------------\n\n" );

	m_IN.DestroyInstance();

	return 0;
}




#endif




