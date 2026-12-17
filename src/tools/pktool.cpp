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
#include "../xflare/radial.h"

#ifdef PK_FASTPRED_STANDALONE
	#include "../xflare/fastpred_standalone.h"
	#include "../xflare/sparse_gp.h"
#endif

#include <vector>
#include <algorithm>
#include <numeric>
#include <filesystem>
#include <system_error>






class CPK_PKTool_Snapshot {
public:


	void CalcForceDeviation( double & mae, double & rmse, double & max ) {

		int z;
		double tf;

		mae  = 0.0;
		rmse = 0.0;
		max  = 0.0;

		for (z=0;z<(int)m_vaPositions.size()*3;z++) {
			tf = m_vaPredictedForces[ z/3 ][ z%3 ] - m_vaReferenceForces[ z/3 ][ z%3 ];
			mae += fabs( tf );
			rmse += tf * tf;
			if (fabs( tf ) > max)
				max = fabs( tf );
		}

		mae /= (double)(m_vaPositions.size()*3);
		rmse = sqrt( rmse / (double)(m_vaPositions.size()*3) );

		m_faAtomForceErrors.resize( m_vaPositions.size() );

		// Per-component RMS, as CPKSnapshot::CalcAtomForceDeviation() (the unit of high_err_thresh)
		for (z=0;z<(int)m_vaPositions.size();z++)
			m_faAtomForceErrors[ z ] = sqrt( (m_vaPredictedForces[ z ] - m_vaReferenceForces[ z ]).GetLengthSqr() / 3.0 );
	}


	/******************************************************************************************************/


	std::vector<CPKVector3> m_vaPositions;        // In Angstrom
	std::vector<CPKVector3> m_vaReferenceForces;  // In KJ mol^-1 Angstrom^-1
	std::vector<CPKVector3> m_vaPredictedForces;  // In KJ mol^-1 Angstrom^-1
	std::vector<double> m_faAtomForceErrors;
	std::vector<std::string> m_saLabels;
	std::string m_sComment;
	double m_fReferenceEnergy;                    // In KJ mol^-1
	double m_fPredictedEnergy;                    // In KJ mol^-1
	bool m_bHaveEnergy;
};





std::vector<CPK_PKTool_Snapshot*> g_oaSnapshots;




bool ExtractEnergyFromComment( const char *s, double & ener ) {

	const char *p, *q;
	char buf[ 64 ];

	p = strstr( s, "E = " );

	if (p == NULL)
		return false;

	p += 4;

	while ((*p == ' ') || (*p == '\t'))
		p++;

	q = p;

	while ((*q != ' ') && (*q != '\t') && (*q != '\r') && (*q != '\n') && (*q != 0))
		q++;

	memcpy( buf, p, q-p );
	buf[ q-p ] = 0;

	if (!IsValidFloat( buf ))
		return false;

	ener = atof( buf );

	return true;
}




bool ReadTrajectory(
		CPKInstance & inst,
		const char *postrj,
		const char *frctrj,
		int nstart,
		int nsteps,
		int nstride
	) {

	FILE *fpos, *ffrc;
	int z, ret;
	std::vector<CPKVector3> coord;
	std::vector<std::vector<double> > additional_columns;
	std::vector<std::string> labels, labels2;
	std::string comment;


	inst.pkiprintf( "Reading position and force trajectories (nstart=%d, nstride=%d, nsteps=%d)...\n",
		nstart, nstride, nsteps );


	fpos = fopen( postrj, "rb" );

	if (fpos == NULL) {
		inst.pkiprintf_err( "\nReadTrajectory(): Error: Could not open position trajectory \"%s\" for reading.\n\n",
			postrj );
		return false;
	}

	ffrc = fopen( frctrj, "rb" );

	if (ffrc == NULL) {
		inst.pkiprintf_err( "\nReadTrajectory(): Error: Could not open force trajectory \"%s\" for reading.\n\n",
			frctrj );
		fclose( fpos );
		return false;
	}


	// Fast-forward to starting position
	if (nstart != 0) {
		inst.pkiprintf( "Fast-forwarding to frame %d...\n", nstart+1 );
		for (z=0;z<nstart;z++) {
			ret = inst.SkipXYZ( fpos );
			if (ret != PK_SUCCESS) {
				if (ret == PK_ERR_END_OF_FILE)
					inst.pkiprintf_err( "\nReadTrajectory(): Error: Position trajectory ended while fast-forwarding.\n\n" );
				else
					inst.pkiprintf_err( "\nReadTrajectory(): Error: Could not skip frame from position trajectory.\n\n" );
				fclose( ffrc );
				fclose( fpos );
				return false;
			}
			ret = inst.SkipXYZ( ffrc );
			if (ret != PK_SUCCESS) {
				if (ret == PK_ERR_END_OF_FILE)
					inst.pkiprintf_err( "\nReadTrajectory(): Error: Force trajectory ended while fast-forwarding.\n\n" );
				else
					inst.pkiprintf_err( "\nReadTrajectory(): Error: Could not skip frame from force trajectory.\n\n" );
				fclose( ffrc );
				fclose( fpos );
				return false;
			}
		}
	}


	inst.pkiprintf( "Reading" );

	while (true) {

		CPK_PKTool_Snapshot *psnap = new CPK_PKTool_Snapshot();

		ret = inst.ReadXYZ( fpos, coord, &labels, &comment, &additional_columns );

		if (ret != PK_SUCCESS) {
			delete psnap;
			if (ret == PK_ERR_END_OF_FILE)
				goto _end; // No error, just end of file
			inst.pkiprintf_err( "\nReadTrajectory(): Error: Could not read frame from position trajectory.\n\n" );
			fclose( ffrc );
			fclose( fpos );
			return false;
		}

		if (additional_columns[ 0 ].size() != 0) {
			inst.pkiprintf_err( "\nReadTrajectory(): Error: The position trajectory contains unexpected additional columns.\n\n" );
			delete psnap;
			fclose( ffrc );
			fclose( fpos );
			return false;
		}

		psnap->m_vaPositions.assign( coord.begin(), coord.end() );
		psnap->m_saLabels.assign( labels.begin(), labels.end() );
		psnap->m_sComment = comment;

		if (ExtractEnergyFromComment( comment.c_str(), psnap->m_fReferenceEnergy )) {
			psnap->m_bHaveEnergy = true;
			psnap->m_fReferenceEnergy *= ENER_HARTREE2KJMOL;
		} else {
			psnap->m_bHaveEnergy = false;
			psnap->m_fReferenceEnergy = 0.0;
		}

		ret = inst.ReadXYZ( ffrc, coord, &labels2, NULL, &additional_columns );

		if (ret != PK_SUCCESS) {
			if (ret == PK_ERR_END_OF_FILE)
				inst.pkiprintf_err( "\nReadTrajectory(): Error: The force trajectory ended before the position trajectory.\n\n" );
			else
				inst.pkiprintf_err( "\nReadTrajectory(): Error: Could not read frame from force trajectory.\n\n" );
			delete psnap;
			fclose( ffrc );
			fclose( fpos );
			return false;
		}

		if (additional_columns[ 0 ].size() != 0) {
			inst.pkiprintf_err( "\nReadTrajectory(): Error: The force trajectory contains unexpected additional columns.\n\n" );
			delete psnap;
			fclose( ffrc );
			fclose( fpos );
			return false;
		}

		if (psnap->m_vaPositions.size() != coord.size()) {
			inst.pkiprintf_err( "\nReadTrajectory(): Error: Position and force trajectory have different atom counts (" PK_PF_ST " != " PK_PF_ST ").\n\n",
				psnap->m_vaPositions.size(), coord.size() );
			delete psnap;
			fclose( ffrc );
			fclose( fpos );
			return false;
		}

		for (z=0;z<(int)coord.size();z++) {
			if (strcmp_nocase( psnap->m_saLabels[ z ].c_str(), labels2[ z ].c_str() ) != 0) {
				inst.pkiprintf_err( "\nReadTrajectory(): Error: Atom %d/" PK_PF_ST " has different labels in position and force trajectory (\"%s\" != \"%s\").\n\n",
					z+1, coord.size(), psnap->m_saLabels[ z ].c_str(), labels2[ z ].c_str() );
				delete psnap;
				fclose( ffrc );
				fclose( fpos );
				return false;
			}
		}

		psnap->m_vaReferenceForces.assign( coord.begin(), coord.end() );

		// Convert CP2k force unit (Hartree Bohr^-1) to Prokyon's unit (KJ mol^-1 Angstrom^-1)
		for (z=0;z<(int)psnap->m_vaReferenceForces.size();z++)
			psnap->m_vaReferenceForces[ z ] *= ENER_HARTREE2KJMOL / (LEN_AU2PM / 100.0);

		g_oaSnapshots.push_back( psnap );

		inst.pkiprintf( "." );
		if ((g_oaSnapshots.size() % 90) == 0)
			inst.pkiprintf( "\n       " );

		if ((nsteps > 0) && ((int)g_oaSnapshots.size() >= nsteps))
			break;

		if (nstride != 1) {
			for (z=1;z<nstride;z++) {
				ret = inst.SkipXYZ( fpos );
				if (ret != PK_SUCCESS) {
					if (ret == PK_ERR_END_OF_FILE)
						goto _end;
					inst.pkiprintf_err( "\nReadTrajectory(): Error: Could not skip frame from position trajectory.\n\n" );
					fclose( ffrc );
					fclose( fpos );
					return false;
				}
				ret = inst.SkipXYZ( ffrc );
				if (ret != PK_SUCCESS) {
					if (ret == PK_ERR_END_OF_FILE)
						inst.pkiprintf_err( "\nReadTrajectory(): Error: Force trajectory ended while skipping frame.\n\n" );
					else
						inst.pkiprintf_err( "\nReadTrajectory(): Error: Could not skip frame from force trajectory.\n\n" );
					fclose( ffrc );
					fclose( fpos );
					return false;
				}
			}
		}
	}

_end:
	if (feof( fpos ))
		inst.pkiprintf( "\nEnd of position trajectory reached.\n" );
	else
		inst.pkiprintf( "\nRequested frame number reached.\n" );

	inst.pkiprintf( "Done. Read " PK_PF_ST " frames.\n\n", g_oaSnapshots.size() );

	fclose( ffrc );
	fclose (fpos );

	return true;
}




void PrintStepTableHeader( CPKInstance & inst, CPKModel_XFlare *model ) {

	int z;

	inst.pkiprintf( "   Step  Mode     t_Load  t_Pred  t_Train" );
	if (model->KernelCount() > 1) {
		for (z=0;z<model->KernelCount();z++)
			inst.pkiprintf( "  Local%d", z+1 );
	} else
		inst.pkiprintf( "   Local" );

	inst.pkiprintf( "        MAE       RMSE        MAX    Delta_E" );

	if (model->IsZBLActive())
		inst.pkiprintf( "   Max. ZBL" );

	#ifdef PK_XFLARE_COMPUTE_SOR
		inst.pkiprintf( "   RMS(SOR)   MAX(SOR)" ); // SOR columns
	#endif

	#ifdef PK_XFLARE_COMPUTE_DTC
		inst.pkiprintf( "   RMS(DTC)   MAX(DTC)" ); // DTC columns
	#endif

	#ifdef PK_MEMLOG
		inst.pkiprintf( "        Memory" );
	#endif
	inst.pkiprintf( "  Structs" );
	if (model->KernelCount() > 1)
		inst.pkiprintf( "    Environments per kernel" );
	else
		inst.pkiprintf( "    Environments" );
	inst.pkiprintf( "\n" );
}




void PrintStepTableLine( CPKInstance & inst, CPKModel_XFlare *model ) {

	int z;

	inst.pkiprintf( " ------------------------------------------------------------------------------------------------------------------------------" );

	if (model->IsZBLActive())
		inst.pkiprintf( "--------------" );

	#ifdef PK_XFLARE_COMPUTE_SOR
		inst.pkiprintf( "----------------------" ); // SOR columns
	#endif

	#ifdef PK_XFLARE_COMPUTE_DTC
		inst.pkiprintf( "----------------------" ); // DTC columns
	#endif

	// Structs
	inst.pkiprintf( "----------" );

	for (z=1;z<model->KernelCount();z++)
		inst.pkiprintf( "--------" );
	inst.pkiprintf( "\n" );
}





int main( int argc, char *argv[] ) {

	UNUSED(argc);

	int ret, z, z2, stepidx, stepoffset;
	bool predict_energy;



	CPKInstance m_IN;

	m_IN.SetHostSoftware( PK_HOST_STANDALONE );

	m_IN.SetInputFileName( "input.inp" );

	if (m_IN.InitializeInstance( true, argv[ 0 ] ) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nError: Could not initialize the Prokyon instance.\n\n" );
		PKABORT;
	}




	pkprintf( "\n" );
	pkprintf( "\n" );
	pkprintf( PK_COL_WHITE, "  ###############################################################################\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    xFlare Testing Program                                                 ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##    (c) Hossam Elgabarty, Omid Shayestehpour,                              ##\n" );
	pkprintf( PK_COL_WHITE, "  ##        Robert Schade, Martin Brehm  2024 - 2026                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ##                                                                           ##\n" );
	pkprintf( PK_COL_WHITE, "  ###############################################################################\n" );
	pkprintf( "\n" );
	pkprintf( "\n" );



	// Plot radial basis sets (code in radial.cpp)
	//PlotAllRadBases();
	//return 0;


	// Test the ZBL code
	//RunZBLRandomTest( m_IN );
	//return 0;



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
	bool periodic;
	CPKVector3 cell_a, cell_b, cell_c;
	int nstart, nsteps, nstride;

	if (!pdb_pktool->GetFlag( mode, "Mode", "PKTool", &li ))
		PKABORT;

	// Checked here already, so that a wrong mode fails before the trajectory is read
	if (!Match( mode, "rehearsal" )) {
		m_IN.pkiprintf_err( "\nError: Unknown mode \"%s\" in input line %d.\n\n", mode.c_str(), li );
		PKABORT;
	}

	if (!pdb_pktool->GetString( postrj, "traj_pos", "PKTool", &li ))
		PKABORT;

	if (!pdb_pktool->GetString( frctrj, "traj_frc", "PKTool", &li ))
		PKABORT;

	// Also through other paths or links; a missing file gives false and is reported when it is read
	std::error_code ec;
	if (std::filesystem::equivalent( postrj, frctrj, ec )) {
		m_IN.pkiprintf_err( "\nError: \"traj_pos\" (\"%s\") and \"traj_frc\" (\"%s\") are the same file.\n\n",
			postrj.c_str(), frctrj.c_str() );
		PKABORT;
	}

	// The optional entries are only checked when present (a present entry of wrong type is an error)

	if (pdb_pktool->KeyExists( "nstart" )) {
		if (!pdb_pktool->GetInteger( nstart, "nstart", "PKTool", &li ))
			PKABORT;
		if (nstart < 0) {
			m_IN.pkiprintf_err( "\nError: \"nstart\" must not be negative, but %d was given in input line %d.\n\n", nstart, li );
			PKABORT;
		}
	} else
		nstart = 0;

	if (pdb_pktool->KeyExists( "nsteps" )) {
		if (!pdb_pktool->GetInteger( nsteps, "nsteps", "PKTool", &li ))
			PKABORT;
		if (nsteps < 1) {
			m_IN.pkiprintf_err( "\nError: \"nsteps\" must be at least 1, but %d was given in input line %d.\n\n", nsteps, li );
			PKABORT;
		}
	} else
		nsteps = -1; // All frames

	if (pdb_pktool->KeyExists( "nstride" )) {
		if (!pdb_pktool->GetInteger( nstride, "nstride", "PKTool", &li ))
			PKABORT;
		if (nstride < 1) {
			m_IN.pkiprintf_err( "\nError: \"nstride\" must be at least 1, but %d was given in input line %d.\n\n", nstride, li );
			PKABORT;
		}
	} else
		nstride = 1;

	// One value: cubic, {a, b, c}: orthorhombic, { {ax, ay, az}, {bx, by, bz}, {cx, cy, cz} }: cell vectors
	if (pdb_pktool->KeyExists( "cell" )) {
		periodic = true;
		CPKDatabaseEntry *pe = pdb_pktool->GetNextEntryByKey( "cell" );
		if ((pe->GetType() == PK_DATABASE_TYPE_LIST) && (pe->GetListSize() > 0) &&
				(pe->GetListEntry( 0 )->GetType() == PK_DATABASE_TYPE_LIST)) {
			std::vector<std::vector<double>> temp_faa;
			if (!pdb_pktool->GetRealMatrix( temp_faa, "cell", "PKTool", &li ))
				PKABORT;
			if ((temp_faa.size() != 3) || (temp_faa[ 0 ].size() != 3)) {
				m_IN.pkiprintf_err( "\nError: \"cell\" as a list of lists needs 3 cell vectors with 3 components each, but %d x %d were given in input line %d.\n\n",
					(int)temp_faa.size(), (int)temp_faa[ 0 ].size(), li );
				PKABORT;
			}
			cell_a = CPKVector3( temp_faa[ 0 ][ 0 ], temp_faa[ 0 ][ 1 ], temp_faa[ 0 ][ 2 ] );
			cell_b = CPKVector3( temp_faa[ 1 ][ 0 ], temp_faa[ 1 ][ 1 ], temp_faa[ 1 ][ 2 ] );
			cell_c = CPKVector3( temp_faa[ 2 ][ 0 ], temp_faa[ 2 ][ 1 ], temp_faa[ 2 ][ 2 ] );
			const double volume = fabs( DotP( cell_a, CrossP( cell_b, cell_c ) ) );
			if (volume < 1.0e-6) {
				m_IN.pkiprintf_err( "\nError: The \"cell\" vectors in input line %d span a volume of %g Angstrom^3, they must not lie in one plane.\n\n",
					li, volume );
				PKABORT;
			}
		} else {
			std::vector<double> temp_fa;
			if (!pdb_pktool->GetRealList( temp_fa, "cell", "PKTool", &li ))
				PKABORT;
			if ((temp_fa.size() != 1) && (temp_fa.size() != 3)) {
				m_IN.pkiprintf_err( "\nError: \"cell\" needs 1 value (cubic), 3 values (orthorhombic) or 3 cell vectors, but %d values were given in input line %d.\n\n",
					(int)temp_fa.size(), li );
				PKABORT;
			}
			for (z=0;z<(int)temp_fa.size();z++) {
				if (temp_fa[ z ] <= 0) {
					m_IN.pkiprintf_err( "\nError: All \"cell\" lengths must be positive, but %f was given in input line %d.\n\n", temp_fa[ z ], li );
					PKABORT;
				}
			}
			if (temp_fa.size() == 1)
				temp_fa.assign( 3, temp_fa[ 0 ] );
			cell_a = CPKVector3( temp_fa[ 0 ], 0, 0 );
			cell_b = CPKVector3( 0, temp_fa[ 1 ], 0 );
			cell_c = CPKVector3( 0, 0, temp_fa[ 2 ] );
		}
	} else
		periodic = false; // Non-periodic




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

	// Input file checking completed



	// Read input trajectories

	if (!ReadTrajectory(
		m_IN,
		postrj.c_str(),
		frctrj.c_str(),
		nstart,   // Start
		nsteps,   // Steps
		nstride   // Stride
	)) {
		m_IN.pkiprintf_err( "\nError: Could not read trajectory.\n\n" );
		PKABORT;
	}


	if (g_oaSnapshots.size() == 0) {
		m_IN.pkiprintf_err( "\nError: No snapshots read.\n\n" );
		PKABORT;
	}

	// Trajectory reading completed



	// At this point, we need to setup the system (atom count, atom labels, ...)

	CPK_PKTool_Snapshot *psnap;

	psnap = g_oaSnapshots[ 0 ];

	m_IN.GetSystem()->SetAtomCount( (int)psnap->m_vaPositions.size() );

	m_IN.GetSystem()->SetAtomLabels( psnap->m_saLabels );

	// Detects species from the labels
	m_IN.GetSystem()->BuildAtomTypes();

	// Prints species information
	m_IN.GetSystem()->PrintTypeInfo();

	// The cell vector now lives in each snapshot, not in the system
	m_IN.GetSystem()->SetPeriodicity( periodic );

	if (periodic) {
		m_IN.pkiprintf( "Cell vectors (Angstrom):\n\n" );
		m_IN.pkiprintf( "    a:  %12.6f  %12.6f  %12.6f\n", cell_a[ 0 ], cell_a[ 1 ], cell_a[ 2 ] );
		m_IN.pkiprintf( "    b:  %12.6f  %12.6f  %12.6f\n", cell_b[ 0 ], cell_b[ 1 ], cell_b[ 2 ] );
		m_IN.pkiprintf( "    c:  %12.6f  %12.6f  %12.6f\n", cell_c[ 0 ], cell_c[ 1 ], cell_c[ 2 ] );
		m_IN.pkiprintf( "\n" );
	} else
		m_IN.pkiprintf( "Non-periodic system.\n\n" );

	// Predict energies if the input snapshots have them
	predict_energy = psnap->m_bHaveEnergy;

	// System setup completed



	// Select and initialize model

	m_IN.pkiprintf( "\nModel setup...\n\n" );

	m_IN.SelectModel( "xFlare" );


	if (predict_energy) {

		m_IN.SetPredictEnergy( predict_energy );

		// Without energy_offset in the input, the model takes it from the first trained frame
	}


	// Already supply the model with one example snapshot before initializing it

	m_IN.PreviewSnapshot();

	if ((ret = m_IN.SetPositions( g_oaSnapshots[ 0 ]->m_vaPositions )) != PK_SUCCESS) {
		m_IN.pkiprintf_err( "\nError in SetPositions().\n\n" );
		PKABORT;
	}

	if (periodic) {
		if ((ret = m_IN.SetCellVectors( cell_a, cell_b, cell_c )) != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nError in SetCellVectors().\n\n" );
			PKABORT;
		}
	}



	CPKModel_XFlare *model = (CPKModel_XFlare*)m_IN.Model();

	if (model->InitializeModel() != PK_SUCCESS) {
		pkprintf_err( "\nCould not initialize model.\n\n" );
		PKABORT;
	}

	// The step table continues after nstart / nstride steps, the snapshot numbering after the last step of the run before
	if ((m_IN.GetRestart() != 0) && (m_IN.GetSnapshotCounter() != nstart / nstride))
		m_IN.pkiprintf_warn( "\nWarning: The restart continues after step %d (nstart / nstride), but the state is from step %d.\n\n",
			nstart / nstride, m_IN.GetSnapshotCounter() );


	m_IN.pkiprintf( "\n" );

	model->StartRestart();

	model->StartArchive();

	model->StartClustersFile();

	// Model setup completed



	m_IN.pkiprintf( "\nInitialization done. Starting run.\n\n" );



	/**************************************************************************************************************************/
	if (Match( mode, "rehearsal" )) {
	/**************************************************************************************************************************/

		double t_load, t_train, t_pred;
		int n_ml = 0, ml_succ = 0, n_proc_frames = 0;
		std::vector<int> temp_atom_idx;

		// Accumulate timings per category
		double total_load_time = 0.0;
		double total_pred_time = 0.0;
		double total_train_time = 0.0;


		double run_t0 = PKGetTime();



		FILE *stats = OpenFileWrite( "pktool-statistics.csv" );
		fprintf( stats, "# Step;  Type;  t_load;  t_pred;  t_train;  MAE;  RMSE;  Max;  Delta_E" );
		#ifdef PK_XFLARE_COMPUTE_SOR
			fprintf( stats, ";  RMS(SOR);  MAX(SOR)" );
		#endif
		#ifdef PK_XFLARE_COMPUTE_DTC
			fprintf( stats, ";  RMS(DTC);  MAX(DTC)" );
		#endif
		#ifdef PK_MEMLOG
			fprintf( stats, ";  Mem" );
		#endif
		fprintf( stats, ";  Structs" );
		for (z=0;z<model->KernelCount();z++)
			for (z2=0;z2<m_IN.GetSystem()->m_iNSpecies;z2++)
				fprintf( stats, ";  Kernel %d Envs %s", z+1, m_IN.GetSystem()->m_saTypes[ z2 ].c_str() );
		fprintf( stats, "\n" );


		// Print the 100 highest atom force errors
		FILE *percentile = OpenFileWrite( "pktool-error-percentile.csv" );
		fprintf( percentile, "# Step;  MAE;  RMSE;  ErrMax;  Label" );
		for (z=1;z<MIN( 100, m_IN.GetSystem()->GetAtomCount() );z++) {
			fprintf( percentile, ";  ErrMax-%d", z );
			if (z < 10)
				fprintf( percentile, ";  Label" ); // For the 10 highest errors, also print the atom label
		}
		fprintf( percentile, "\n" );


		// Load first snapshot before starting the main part of the run
		// to display detailed descriptor statistics

		m_IN.pkiprintf( "Loading first frame...\n" );

		t_load = PKGetTime();

		psnap = g_oaSnapshots[ 0 ];

		if ((ret = m_IN.NextSnapshot()) != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nError in NextSnapshot().\n\n" );
			PKABORT;
		}

		if ((ret = m_IN.SetPositions( psnap->m_vaPositions )) != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nError in SetPositions().\n\n" );
			PKABORT;
		}

		if (periodic) {
			if ((ret = m_IN.SetCellVectors( cell_a, cell_b, cell_c )) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nError in SetCellVectors().\n\n" );
				PKABORT;
			}
		}

		if ((ret = m_IN.LoadSnapshot()) != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nError in LoadSnapshot().\n\n" );
			PKABORT;
		}


		t_load = PKGetTime() - t_load;

		model->PrintDescriptorStatistics( (CPKSnapshot_XFlare*)m_IN.GetCurrentSnapshot() );

		// Finished loading first snapshot


		m_IN.pkiprintf( "\n" );

		PrintStepTableHeader( m_IN, model );
		PrintStepTableLine( m_IN, model );


		// A restart continues the step numbers of the run before, which stopped after nstart frames
		if (m_IN.GetRestart() != 0)
			stepoffset = nstart / nstride;
		else
			stepoffset = 0;

		for (stepidx=0;stepidx<(int)g_oaSnapshots.size();stepidx++) {

			t_train = 0.0;
			t_pred  = 0.0;

			psnap = g_oaSnapshots[ stepidx ];

			if (stepidx != 0) { // First snapshot has been loaded already before loop

				t_load = PKGetTime();

				if ((ret = m_IN.NextSnapshot()) != PK_SUCCESS) {
					m_IN.pkiprintf_err( "\nError in NextSnapshot().\n\n" );
					PKABORT;
				}

				if ((ret = m_IN.SetPositions( psnap->m_vaPositions )) != PK_SUCCESS) {
					m_IN.pkiprintf_err( "\nError in SetPositions().\n\n" );
					PKABORT;
				}

				if (periodic) {
					if ((ret = m_IN.SetCellVectors( cell_a, cell_b, cell_c )) != PK_SUCCESS) {
						m_IN.pkiprintf_err( "\nError in SetCellVectors().\n\n" );
						PKABORT;
					}
				}

				if ((ret = m_IN.LoadSnapshot()) != PK_SUCCESS) {
					m_IN.pkiprintf_err( "\nError in LoadSnapshot().\n\n" );
					PKABORT;
				}

				t_load = PKGetTime() - t_load;
			}


			CPKSnapshot_XFlare *psnap_xf = (CPKSnapshot_XFlare*)m_IN.GetCurrentSnapshot();


			total_load_time += t_load;


			std::vector<double> amaxloc;
			double mae = 0.0, rmse = 0.0, maxe = 0.0, delta_e = 0.0;
			int ipredict = 0;
			const bool nopredict = (stepidx == 0) && (m_IN.GetRestart() == 0);

			#ifdef PK_XFLARE_COMPUTE_SOR
				double sor_rms = 0.0, sor_max = 0.0;
			#endif

			#ifdef PK_XFLARE_COMPUTE_DTC
				double dtc_rms = 0.0, dtc_max = 0.0;
			#endif


			// Only a fresh run has no model to predict the first step with
			if (nopredict)
				goto _nopredict;


			t_pred = PKGetTime();

			if ((ret = m_IN.ReceiveCanPredict( ipredict )) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nError in ReceiveCanPredict().\n\n" );
				PKABORT;
			}

			// For XFlare, "ReceiveCanPredict()" computes only the uncertainties (Local, plus SOR / DTC in builds with their switches).
			// The statistics need the prediction on every step, also on reference steps.
			if ((ret = m_IN.Predict()) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nError in Predict().\n\n" );
				PKABORT;
			}

			if ((ret = m_IN.ReceivePredictedForces( psnap->m_vaPredictedForces )) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nError in ReceivePredictedForces().\n\n" );
				PKABORT;
			}

			if ((ret = m_IN.ReceivePredictedEnergy( psnap->m_fPredictedEnergy )) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nError in ReceivePredictedEnergy().\n\n" );
				PKABORT;
			}


			if (!model->IsForcedML()) {

				amaxloc.resize( model->KernelCount() );

				for (z=0;z<model->KernelCount();z++) {
					amaxloc[ z ] = 0;
					for (z2=0;z2<m_IN.GetSystem()->GetAtomCount();z2++)
						if (psnap_xf->m_faaLoc[ z ][ z2 ] > amaxloc[ z ])
							amaxloc[ z ] = psnap_xf->m_faaLoc[ z ][ z2 ];
				}
			}

			psnap->CalcForceDeviation( mae, rmse, maxe );

			delta_e = (psnap->m_fPredictedEnergy - psnap->m_fReferenceEnergy) / m_IN.GetSystem()->GetAtomCount();

			// With forced_ml, no uncertainties are computed, so SOR and DTC are empty as well

			#ifdef PK_XFLARE_COMPUTE_SOR
				// SOR is a per-component std, so its RMS over atoms predicts the force RMSE
				if (!model->IsForcedML()) {
					for (z=0;z<m_IN.GetSystem()->GetAtomCount();z++) {
						sor_rms += SQR( psnap_xf->m_faSOR[ z ] );
						if (psnap_xf->m_faSOR[ z ] > sor_max)
							sor_max = psnap_xf->m_faSOR[ z ];
					}
					sor_rms = sqrt( sor_rms / m_IN.GetSystem()->GetAtomCount() );
				}
			#endif

			#ifdef PK_XFLARE_COMPUTE_DTC
				// DTC is a per-component std as well
				if (!model->IsForcedML()) {
					for (z=0;z<m_IN.GetSystem()->GetAtomCount();z++) {
						dtc_rms += SQR( psnap_xf->m_faDTC[ z ] );
						if (psnap_xf->m_faDTC[ z ] > dtc_max)
							dtc_max = psnap_xf->m_faDTC[ z ];
					}
					dtc_rms = sqrt( dtc_rms / m_IN.GetSystem()->GetAtomCount() );
				}
			#endif


			t_pred = PKGetTime() - t_pred;

			total_pred_time += t_pred;



			fprintf( percentile, "%6d;  %12.6f;  %12.6f", stepidx+1, mae, rmse );
			temp_atom_idx.resize( m_IN.GetSystem()->GetAtomCount() );
			std::iota( temp_atom_idx.begin(), temp_atom_idx.end(), 0 );
			std::sort( temp_atom_idx.begin(), temp_atom_idx.end(), [ psnap ]( int a, int b ){
					return psnap->m_faAtomForceErrors[ a ] > psnap->m_faAtomForceErrors[ b ]; // Descending order
				} );
			for (z=0;z<MIN( 100, m_IN.GetSystem()->GetAtomCount() );z++) {
				fprintf( percentile, ";  %12.6f", psnap->m_faAtomForceErrors[ temp_atom_idx[ z ] ] );
				if (z < 10)
					fprintf( percentile, ";  %s%d", m_IN.GetSystem()->m_saLabels[ temp_atom_idx[ z ] ].c_str(), temp_atom_idx[ z ] + 1 );
			}
			fprintf( percentile, "\n" );
			fflush( percentile );



_nopredict:

			//////////////////////////////////////////////////////////
			if (ipredict != 0) { // "ML Step"
			//////////////////////////////////////////////////////////

				ml_succ++;

				m_IN.pkiprintf( "  %5d  %2s%4d  %7.4f %7.4f %8s", stepoffset+stepidx+1, "ML", ml_succ, t_load, t_pred, "" );

				for (z2=0;z2<model->KernelCount();z2++)
					if (model->IsForcedML())
						m_IN.pkiprintf( "  %6s", "" );
					else
						m_IN.pkiprintf( "  %6.4f", amaxloc[ z2 ] );

				m_IN.pkiprintf( "  %9.3f  %9.3f  %9.3f  %9.3f", mae, rmse, maxe, delta_e );

				if (model->IsZBLActive())
					m_IN.pkiprintf( "  %9.3f", psnap_xf->m_fHighestZBLEnergy );

				#ifdef PK_XFLARE_COMPUTE_SOR
					// SOR columns
					if (model->IsForcedML())
						m_IN.pkiprintf( "  %9s  %9s", "", "" );
					else
						m_IN.pkiprintf( "  %9.3f  %9.3f", sor_rms, sor_max );
				#endif

				#ifdef PK_XFLARE_COMPUTE_DTC
					// DTC columns
					if (model->IsForcedML())
						m_IN.pkiprintf( "  %9s  %9s", "", "" );
					else
						m_IN.pkiprintf( "  %9.3f  %9.3f", dtc_rms, dtc_max );
				#endif

				#ifdef PK_MEMLOG
					m_IN.pkiprintf( "  %12s", FormatBytes( (double)m_IN.m_MemLog.GetTotalCurrent() ).c_str() );
				#endif

				m_IN.pkiprintf( "\n" );


				fprintf( stats, "%6d;  %6s;  %12.6f;  %12.6f;  %12.6f;  %12.6f;  %12.6f;  %12.6f;  %12.6f",
					stepidx+1, "ML", t_load, t_pred, 0.0, mae, rmse, maxe, delta_e );
				#ifdef PK_XFLARE_COMPUTE_SOR
					if (model->IsForcedML())
						fprintf( stats, ";  %12s;  %12s", "", "" );
					else
						fprintf( stats, ";  %12.6f;  %12.6f", sor_rms, sor_max );
				#endif
				#ifdef PK_XFLARE_COMPUTE_DTC
					if (model->IsForcedML())
						fprintf( stats, ";  %12s;  %12s", "", "" );
					else
						fprintf( stats, ";  %12.6f;  %12.6f", dtc_rms, dtc_max );
				#endif
				#ifdef PK_MEMLOG
					fprintf( stats, ";  %12.6f", (double)m_IN.m_MemLog.GetTotalCurrent()/1024.0/1024.0 );
				#endif
				fprintf( stats, ";  %7d", model->GetNumRefStructs() );
				for (z=0;z<model->KernelCount();z++) {
					std::vector<int> iaenvs;
					model->GetNumEnvironmentsBySpecies( iaenvs, z );
					for (z2=0;z2<m_IN.GetSystem()->m_iNSpecies;z2++)
						fprintf( stats, ";  %6d", iaenvs[ z2 ] );
				}
				fprintf( stats, "\n" );
				fflush( stats );


				n_ml++;

			//////////////////////////////////////////////////////////
			} else { // "Reference Step"
			//////////////////////////////////////////////////////////

				ml_succ = 0;

				t_train = PKGetTime();

				if ((ret = m_IN.SetReferenceForces( psnap->m_vaReferenceForces )) != PK_SUCCESS) {
					m_IN.pkiprintf_err( "\nError in SetReferenceForces().\n\n" );
					PKABORT;
				}

				if (predict_energy) {
					if ((ret = m_IN.SetReferenceEnergy( psnap->m_fReferenceEnergy )) != PK_SUCCESS) {
						m_IN.pkiprintf_err( "\nError in SetReferenceEnergy().\n\n" );
						PKABORT;
					}
				}

				int nopt_before = 0, nopt_after = 0;

				if (model->QueryModelStatus_Int( "HypOptCount", 0, nopt_before ) != PK_SUCCESS)
					PKABORT;

				if ((ret = m_IN.TrainOnSnapshot()) != PK_SUCCESS) {
					m_IN.pkiprintf_err( "\nError in TrainOnSnapshot().\n\n" );
					PKABORT;
				}

				t_train = PKGetTime() - t_train;

				total_train_time += t_train;

				if (model->QueryModelStatus_Int( "HypOptCount", 0, nopt_after ) != PK_SUCCESS)
					PKABORT;

				// The optimization printed its own table, so show the column titles again
				if (nopt_after != nopt_before) {
					PrintStepTableHeader( m_IN, model );
					PrintStepTableLine( m_IN, model );
				}

				m_IN.pkiprintf( "  %5d  %-6s", stepoffset+stepidx+1, "--REF" );

				if (!nopredict)
					m_IN.pkiprintf( "  %7.4f %7.4f", t_load, t_pred );
				else
					m_IN.pkiprintf( "  %7.4f %7s", t_load, "" );

				m_IN.pkiprintf( " %8.3f", t_train );

				for (z=0;z<model->KernelCount();z++) {
					if (!nopredict && !model->IsForcedML())
						m_IN.pkiprintf( "  %6.4f", amaxloc[ z ] );
					else
						m_IN.pkiprintf( "  %6s", "" );
				}

				if (!nopredict)
					m_IN.pkiprintf( "  %9.3f  %9.3f  %9.3f  %9.3f", mae, rmse, maxe, delta_e );
				else
					m_IN.pkiprintf( "  %9s  %9s  %9s  %9s", "", "", "", "" );

				if (model->IsZBLActive())
					m_IN.pkiprintf( "  %9.3f", psnap_xf->m_fHighestZBLEnergy );

				#ifdef PK_XFLARE_COMPUTE_SOR
					// SOR columns
					if (!nopredict && !model->IsForcedML())
						m_IN.pkiprintf( "  %9.3f  %9.3f", sor_rms, sor_max );
					else
						m_IN.pkiprintf( "  %9s  %9s", "", "" );
				#endif

				#ifdef PK_XFLARE_COMPUTE_DTC
					// DTC columns
					if (!nopredict && !model->IsForcedML())
						m_IN.pkiprintf( "  %9.3f  %9.3f", dtc_rms, dtc_max );
					else
						m_IN.pkiprintf( "  %9s  %9s", "", "" );
				#endif

				#ifdef PK_MEMLOG
					m_IN.pkiprintf( "  %12s", FormatBytes( (double)m_IN.m_MemLog.GetTotalCurrent() ).c_str() );
				#endif

				m_IN.pkiprintf( "  %7d", model->GetNumRefStructs() );

				m_IN.pkiprintf( "    " );

				for (z=0;z<model->KernelCount();z++) {

					std::vector<int> iaenvs;

					model->GetNumEnvironmentsBySpecies( iaenvs, z );

					if (z > 0)
						m_IN.pkiprintf( "  /  " );

					for (z2=0;z2<m_IN.GetSystem()->m_iNSpecies;z2++) {
						if (z2 != 0)
							m_IN.pkiprintf( ", " );
						m_IN.pkiprintf( "%s%5d", m_IN.GetSystem()->m_saTypes[ z2 ].c_str(), iaenvs[ z2 ] );
					}
				}

				m_IN.pkiprintf( "\n" );


				if (!nopredict)
					fprintf( stats, "%6d;  %6s;  %12.6f;  %12.6f;  %12.6f;  %12.6f;  %12.6f;  %12.6f;  %12.6f",
						stepidx+1, "REF", t_load, t_pred, t_train, mae, rmse, maxe, delta_e );
				else
					fprintf( stats, "%6d;  %6s;  %12.6f;  %12s;  %12.6f;  %12s;  %12s;  %12s;  %12s",
						stepidx+1, "REF", t_load, "", t_train, "", "", "", "" );
				#ifdef PK_XFLARE_COMPUTE_SOR
					if (!nopredict && !model->IsForcedML())
						fprintf( stats, ";  %12.6f;  %12.6f", sor_rms, sor_max );
					else
						fprintf( stats, ";  %12s;  %12s", "", "" );
				#endif
				#ifdef PK_XFLARE_COMPUTE_DTC
					if (!nopredict && !model->IsForcedML())
						fprintf( stats, ";  %12.6f;  %12.6f", dtc_rms, dtc_max );
					else
						fprintf( stats, ";  %12s;  %12s", "", "" );
				#endif
				#ifdef PK_MEMLOG
					fprintf( stats, ";  %12.6f", (double)m_IN.m_MemLog.GetTotalCurrent()/1024.0/1024.0 );
				#endif
				fprintf( stats, ";  %7d", model->GetNumRefStructs() );
				for (z=0;z<model->KernelCount();z++) {
					std::vector<int> iaenvs;
					model->GetNumEnvironmentsBySpecies( iaenvs, z );
					for (z2=0;z2<m_IN.GetSystem()->m_iNSpecies;z2++)
						fprintf( stats, ";  %6d", iaenvs[ z2 ] );
				}
				fprintf( stats, "\n" );
				fflush( stats );


			//////////////////////////////////////////////////////////
			} // End IF Reference step
			//////////////////////////////////////////////////////////

			n_proc_frames++;

			// Each frame is only used in its own step
			delete psnap;
			g_oaSnapshots[ stepidx ] = NULL;

			// You can softly stop the PKTool via "touch EXIT" (as with CP2k).
			// This will still write memory and timing analysis.

			if (FileExists( "EXIT" )) {
				m_IN.pkiprintf( "\nFile \"EXIT\" found, leaving.\n\n" );
				remove( "EXIT" );
				break;
			}

		} // END FOR stepidx

		// The frames not reached after an EXIT file
		for (z=0;z<(int)g_oaSnapshots.size();z++)
			delete g_oaSnapshots[ z ];
		g_oaSnapshots.clear();



		PrintStepTableLine( m_IN, model );
		PrintStepTableHeader( m_IN, model );

		m_IN.pkiprintf( "\n\n" );


		m_IN.pkiprintf( "Average time per processed frame: %10.6f seconds\n\n",
			(PKGetTime() - run_t0) / n_proc_frames );

		m_IN.pkiprintf( "Average frame loading time:       %10.6f seconds\n",
			total_load_time / n_proc_frames );
		m_IN.pkiprintf( "Average prediction time:          %10.6f seconds\n",
			total_pred_time / n_proc_frames );
		// A run can predict every frame
		if (n_proc_frames > n_ml)
			m_IN.pkiprintf( "Average training time:            %10.6f seconds\n\n",
				total_train_time / (n_proc_frames - n_ml) );
		else
			m_IN.pkiprintf( "Average training time:            (no frame trained)\n\n" );

		m_IN.pkiprintf( "%d out of %d frames were predicted via ML (%.3f%%).\n\n",
			n_ml, n_proc_frames, (double)n_ml / n_proc_frames * 100.0 );

		fclose( percentile );

		fclose( stats );



		#ifdef PK_FASTPRED_STANDALONE

			// After the main loop is finished, build a fast model from the trained SGP model
			// and re-predict the first 10 frames again...

			const int n_atoms = model->GetAtomCount();
			const int n_steps = std::min( 10, model->GetTrainingStructureCount() );

			// Replicate the periodic cell for large system scaling tests
			const int replicate_x = 1;
			const int replicate_y = 1;
			const int replicate_z = 1;
			const int replicate_factor = replicate_x * replicate_y * replicate_z;
			const int n_atoms_eff = n_atoms * replicate_factor;

			if ((replicate_factor != 1) && !periodic) {
				m_IN.pkiprintf_err( "\nError: Replicating the cell requires periodic system.\n\n" );
				PKABORT;
			}

			CXF_SparseGP & sparsegp = *(CXF_SparseGP*)model->GetInternalPointer_SparseGP();


			// Have to re-predict all frames with the final state of the SparseGP model

			m_IN.pkiprintf( "Re-predicting %d frames with exact model...\n", n_steps );

			for (z=0;z<n_steps;z++) {
				CPKSnapshot_XFlare & snap = *model->GetTrainingStructure( z );
				CXF_Structure & str = *(CXF_Structure*)snap.m_pStructure;
				sparsegp.predict_mean( str, false );
				snap.m_vaPredictedForces.resize( model->AtomCount() );
				for (z2=0;z2<model->AtomCount();z2++) {
					snap.m_vaPredictedForces[ z2 ][ 0 ] = str.m_mean_efs( z2*3+1 ) /* / model->m_fUnitFactor */;
					snap.m_vaPredictedForces[ z2 ][ 1 ] = str.m_mean_efs( z2*3+2 ) /* / model->m_fUnitFactor */;
					snap.m_vaPredictedForces[ z2 ][ 2 ] = str.m_mean_efs( z2*3+3 ) /* / model->m_fUnitFactor */;
					if (model->IsZBLActive())
						snap.m_vaPredictedForces[ z2 ] += snap.m_vaZBLForces[ z2 ];
				}
				m_IN.pkiprintf( "." );
			}

			m_IN.pkiprintf( "Done.\n" );


			double cell[ 9 ];

			cell[ 0 ] = cell_a[ 0 ] * replicate_x;
			cell[ 1 ] = cell_a[ 1 ] * replicate_x;
			cell[ 2 ] = cell_a[ 2 ] * replicate_x;
			cell[ 3 ] = cell_b[ 0 ] * replicate_y;
			cell[ 4 ] = cell_b[ 1 ] * replicate_y;
			cell[ 5 ] = cell_b[ 2 ] * replicate_y;
			cell[ 6 ] = cell_c[ 0 ] * replicate_z;
			cell[ 7 ] = cell_c[ 1 ] * replicate_z;
			cell[ 8 ] = cell_c[ 2 ] * replicate_z;


			int *pspecies = new int[ n_atoms_eff ];

			if (replicate_factor != 1) {
				m_IN.pkiprintf( "Replicating periodic cell by %d x %d x %d ...\n", replicate_x, replicate_y, replicate_z );
				for (z=0;z<n_steps;z++) {
					CPKSnapshot_XFlare & snap = *model->GetTrainingStructure( z );
					snap.m_vaPositions.resize( n_atoms_eff );
					snap.m_vaPredictedForces.resize( n_atoms_eff );
					snap.m_vaReferenceForces.resize( n_atoms_eff );
					for (int zx=0;zx<replicate_x;zx++) {
						for (int zy=0;zy<replicate_y;zy++) {
							for (int zz=0;zz<replicate_z;zz++) {
								const int zi = zx*replicate_y*replicate_z + zy*replicate_z + zz;
								if (zi == 0)
									continue;
								for (z2=0;z2<n_atoms;z2++) {
									snap.m_vaPositions[ zi*n_atoms+z2 ] = snap.m_vaPositions[ z2 ] + cell_a * zx + cell_b * zy + cell_c * zz;
									snap.m_vaReferenceForces[ zi*n_atoms+z2 ] = snap.m_vaReferenceForces[ z2 ];
									snap.m_vaPredictedForces[ zi*n_atoms+z2 ] = snap.m_vaPredictedForces[ z2 ];
								}
							}
						}
					}
				}
				m_IN.pkiprintf( "Done.\n\n" );
			}


			for (int zx=0;zx<replicate_x;zx++) {
				for (int zy=0;zy<replicate_y;zy++) {
					for (int zz=0;zz<replicate_z;zz++) {
						const int zi = zx*replicate_y*replicate_z + zy*replicate_z + zz;
						for (z2=0;z2<n_atoms;z2++)
							pspecies[ zi*n_atoms+z2 ] = model->GetSystem()->m_iaType[ z2 ];
					}
				}
			}


			double *ppositions = new double[ n_atoms_eff*3 ];
			double *out_forces = new double[ n_atoms_eff*3 ];
			double out_ener;


			CXF_FastPotential fastpot( m_IN );

			const int n_tols = 4;

			for (int z0=0;z0<n_tols;z0++) {

				// Only do the force_tol == 0 run?
				//if (z0 == 1)
				//	break;

				m_IN.pkiprintf( "\n\n############ Run %d/%d ##########\n\n", z0+1, n_tols );

				FastPotBuildOptions opts;

				switch( z0 ) {
					case 0:
						opts.force_tol = 0.0;   // 0.0 = high-accuracy (<1e-3); e.g. 0.5 or 2.0 = rough mode
						break;
					case 1:
						opts.force_tol = 0.05;
						break;
					case 2:
						opts.force_tol = 0.5;
						break;
					case 3:
						opts.force_tol = 5.0;
						break;
					default:
						m_IN.pkiprintf_err( "\nError: Invalid tolerance loop value.\n\n" );
						PKABORT;
				}

				m_IN.pkiprintf( "Using force_tol = %.3f\n", opts.force_tol );

				m_IN.pkiprintf( "Constructing model...\n" );

				opts.verbose = true;

				FastPotBuildReport report = fastpot.build_from_sparse_gp(
					sparsegp,
					opts,
					(CXF_Structure*)model->GetTrainingStructure( 0 )->m_pStructure
				);

				if (model->IsZBLActive())
					fastpot.set_zbl(
						model->GetSystem()->m_iaTypeOrd,
						model->GetZBLBondLenMatrix()
					);

				m_IN.pkiprintf( "Done.\n" );

				//DiagnoseFastPotPowerSpectrum(
				//	m_IN,
				//	sparsegp,
				//	(CXF_Structure*)model->GetTrainingStructure( 0 )->m_pStructure
				//);
				//break;

				m_IN.pkiprintf( "Predicting %d frames with fast model and comparing...\n", n_steps );


				for (z=0;z<n_steps;z++) {

					m_IN.pkiprintf( "\n*** Step %3d / %d:\n", z+1, n_steps );

					CPKSnapshot_XFlare & snap = *model->GetTrainingStructure( z );

					for (z2=0;z2<n_atoms_eff;z2++) {
						ppositions[ z2*3   ] = snap.m_vaPositions[ z2 ][ 0 ];
						ppositions[ z2*3+1 ] = snap.m_vaPositions[ z2 ][ 1 ];
						ppositions[ z2*3+2 ] = snap.m_vaPositions[ z2 ][ 2 ];
					}

					fastpot.predict_from_positions(
						cell,
						periodic,
						n_atoms_eff,
						pspecies,
						ppositions,
						out_ener,
						out_forces,
						NULL /* out_stress */
					);


					// Compute all three force error kinds E-F, E-R, F-R
					// E - exact, F - fast, R - reference
					double frc_rmsd_EF = 0.0;
					double frc_max_EF  = 0.0;
					double frc_rmsd_ER = 0.0;
					double frc_max_ER  = 0.0;
					double frc_rmsd_FR = 0.0;
					double frc_max_FR  = 0.0;

					for (z2=0;z2<n_atoms_eff;z2++) {
						const double tdevisq_EF =
							pow( snap.m_vaPredictedForces[ z2 ][ 0 ] - out_forces[ z2*3   ], 2 ) +
							pow( snap.m_vaPredictedForces[ z2 ][ 1 ] - out_forces[ z2*3+1 ], 2 ) +
							pow( snap.m_vaPredictedForces[ z2 ][ 2 ] - out_forces[ z2*3+2 ], 2 );
						const double tdevisq_ER =
							pow( snap.m_vaPredictedForces[ z2 ][ 0 ] - snap.m_vaReferenceForces[ z2 ][ 0 ], 2 ) +
							pow( snap.m_vaPredictedForces[ z2 ][ 1 ] - snap.m_vaReferenceForces[ z2 ][ 1 ], 2 ) +
							pow( snap.m_vaPredictedForces[ z2 ][ 2 ] - snap.m_vaReferenceForces[ z2 ][ 2 ], 2 );
						const double tdevisq_FR =
							pow( out_forces[ z2*3   ] - snap.m_vaReferenceForces[ z2 ][ 0 ], 2 ) +
							pow( out_forces[ z2*3+1 ] - snap.m_vaReferenceForces[ z2 ][ 1 ], 2 ) +
							pow( out_forces[ z2*3+2 ] - snap.m_vaReferenceForces[ z2 ][ 2 ], 2 );
						frc_rmsd_EF += tdevisq_EF;
						if (sqrt( tdevisq_EF ) > frc_max_EF)
							frc_max_EF = sqrt( tdevisq_EF );
						frc_rmsd_ER += tdevisq_ER;
						if (sqrt( tdevisq_ER ) > frc_max_ER)
							frc_max_ER = sqrt( tdevisq_ER );
						frc_rmsd_FR += tdevisq_FR;
						if (sqrt( tdevisq_FR ) > frc_max_FR)
							frc_max_FR = sqrt( tdevisq_FR );
					}

					frc_rmsd_EF = sqrt( frc_rmsd_EF / (3.0 * n_atoms_eff) );
					frc_rmsd_ER = sqrt( frc_rmsd_ER / (3.0 * n_atoms_eff) );
					frc_rmsd_FR = sqrt( frc_rmsd_FR / (3.0 * n_atoms_eff) );

					m_IN.pkiprintf( "Force Difference Exact <--> Fast: RMSD %10.6f, Max %10.6f\n", frc_rmsd_EF, frc_max_EF );
					m_IN.pkiprintf( "Force Difference Exact <--> Ref:  RMSD %10.6f, Max %10.6f\n", frc_rmsd_ER, frc_max_ER );
					m_IN.pkiprintf( "Force Difference Fast  <--> Ref:  RMSD %10.6f, Max %10.6f\n", frc_rmsd_FR, frc_max_FR );
				}
			}


			//RunFastPotZBLTest( m_IN );

		#endif


	/**************************************************************************************************************************/
	} else {
	/**************************************************************************************************************************/

		// Already checked above, should not happen, but just to be safe...

		m_IN.pkiprintf_err( "\nInternal Error: Unknown mode \"%s\".\n\n", mode.c_str() );
		PKABORT;
	}


	m_IN.pkiprintf( "\nRun finished.\n\n" );




	#ifdef PK_MEMLOG
		m_IN.m_MemLog.Report();
	#endif


	// Stops the ALL timer and prints the timing report
	m_IN.DestroyInstance();


	// After DestroyInstance(), the logfile is already closed.
	// All output below will go to the screen, but not to the logfile.


	return 0;
}






#endif




