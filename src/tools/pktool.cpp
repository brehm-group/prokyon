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
#include <algorithm>
#include <numeric>




void PlotRadBasis();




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



	// Plot radial basis sets
	//PlotRadBasis();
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
	double cell_ortho;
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

	if (pdb_pktool->KeyExists( "cell_ortho" )) {
		if (!pdb_pktool->GetReal( cell_ortho, "cell_ortho", "PKTool", &li ))
			PKABORT;
		if (cell_ortho <= 0) {
			m_IN.pkiprintf_err( "\nError: \"cell_ortho\" must be positive, but %f was given in input line %d.\n\n", cell_ortho, li );
			PKABORT;
		}
	} else
		cell_ortho = -1.0; // Non-periodic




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
	if (cell_ortho > 0)
		m_IN.GetSystem()->SetPeriodicity( true );
	else
		m_IN.GetSystem()->SetPeriodicity( false );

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

	if (cell_ortho > 0) {
		if ((ret = m_IN.SetCellOrtho( cell_ortho, cell_ortho, cell_ortho )) != PK_SUCCESS) {
			m_IN.pkiprintf_err( "\nError in SetCellOrtho().\n\n" );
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

		if (cell_ortho > 0) {
			if ((ret = m_IN.SetCellOrtho( cell_ortho, cell_ortho, cell_ortho )) != PK_SUCCESS) {
				m_IN.pkiprintf_err( "\nError in SetCellOrtho().\n\n" );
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

				if (cell_ortho > 0) {
					if ((ret = m_IN.SetCellOrtho( cell_ortho, cell_ortho, cell_ortho )) != PK_SUCCESS) {
						m_IN.pkiprintf_err( "\nError in SetCellOrtho().\n\n" );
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






/*********************************************************************************
****                                                                          ****
****    Stand-alone code to plot different kinds of radial basis functions    ****
****                                                                          ****
*********************************************************************************/




#include <cmath>
#include <stdexcept>
#include <vector>




enum class CutoffType {
  None,       // f_c(r) = 1 for r <= r_cut
  Quadratic,  // FLARE default: f_c(r) = (r_cut - r)^2
  Polynomial  // Klicpera/DimeNet: C2-smooth polynomial with exponent cutoff_p
};




namespace {

inline double eval_cutoff_factor(double r, double r_cut, CutoffType cutoff_type,
                                 int cutoff_p) {
  if (cutoff_type == CutoffType::None) {
    return (r <= r_cut) ? 1.0 : 0.0;
  }
  if (r >= r_cut) {
    return 0.0;
  }

  if (cutoff_type == CutoffType::Quadratic) {
    double rdiff = r_cut - r;
    return rdiff * rdiff;
  }

  // CutoffType::Polynomial (Klicpera et al., arXiv:2003.03123)
  if (cutoff_p < 1) {
    throw std::invalid_argument("cutoff_p must be >= 1 (default: 5 or 6).");
  }
  double d = r / r_cut;
  double d_p = 1.0;
  double base = d;
  int exp = cutoff_p;
  while (exp > 0) {
    if (exp & 1) d_p *= base;
    base *= base;
    exp >>= 1;
  }

  double c1 = 0.5 * (cutoff_p + 1) * (cutoff_p + 2);
  double c2 = static_cast<double>(cutoff_p * (cutoff_p + 2));
  double c3 = 0.5 * cutoff_p * (cutoff_p + 1);
  return 1.0 - d_p * (c1 - d * (c2 - c3 * d));
}

inline std::vector<double> eval_scaled_chebyshev(double x, double fc, int N) {
  std::vector<double> vals(N, 0.0);
  if (N <= 0 || fc == 0.0) return vals;

  vals[0] = 1.0;
  if (N > 1) {
    vals[1] = x;
  }
  for (int n = 2; n < N; ++n) {
    vals[n] = 2.0 * x * vals[n - 1] - vals[n - 2];
  }
  if (fc != 1.0) {
    for (int n = 0; n < N; ++n) {
      vals[n] *= fc;
    }
  }
  return vals;
}

} // namespace




// 1. Agnesi-Chebyshev basis functions (selectable cutoff)
std::vector<double> eval_agnesi_chebyshev_basis(
    double r, int N, double r_cut, double r0,
    double agnesi_p = 2.0, double agnesi_q = 4.0,
    CutoffType cutoff_type = CutoffType::Quadratic,
    int cutoff_p = 6) {
  if (N <= 0) return {};
  if (r < 0.0) {
    throw std::invalid_argument("Atom distance r must be >= 0.");
  }
  if (r_cut <= 0.0 || r0 <= 0.0) {
    throw std::invalid_argument("r_cut and r0 must be strictly positive.");
  }
  if (agnesi_p <= 0.0 || agnesi_q <= agnesi_p || agnesi_q <= 1.0) {
    throw std::invalid_argument(
        "Agnesi exponents must fulfill q > p > 0 and q > 1.");
  }

  double fc = eval_cutoff_factor(r, r_cut, cutoff_type, cutoff_p);
  if (fc == 0.0) {
    return std::vector<double>(N, 0.0);
  }

  double a = 2.0 * (2.0 * agnesi_p * agnesi_q - agnesi_p - agnesi_q) /
             (agnesi_p * agnesi_p + agnesi_q * agnesi_q + agnesi_p + agnesi_q);

  double u_c = r_cut / r0;
  double g_c = std::pow(u_c, agnesi_q) / (1.0 + std::pow(u_c, agnesi_q - agnesi_p));
  double y_rc = 1.0 / (1.0 + a * g_c);

  double x = -1.0;
  if (r > 0.0) {
    double u = r / r0;
    double g_u = std::pow(u, agnesi_q) / (1.0 + std::pow(u, agnesi_q - agnesi_p));
    double y = 1.0 / (1.0 + a * g_u);
    x = 1.0 - 2.0 * (y - y_rc) / (1.0 - y_rc);
  }

  return eval_scaled_chebyshev(x, fc, N);
}




// 2. Standard Chebyshev basis functions on [r_min, r_cut] (selectable cutoff)
std::vector<double> eval_chebyshev_basis(
    double r, int N, double r_cut, double r_min = 0.0,
    CutoffType cutoff_type = CutoffType::Quadratic,
    int cutoff_p = 6) {
  if (N <= 0) return {};
  if (r < 0.0) {
    throw std::invalid_argument("Atom distance r must be >= 0.");
  }
  if (r_cut <= r_min || r_min < 0.0) {
    throw std::invalid_argument("0 <= r_min < r_cut must hold.");
  }

  double fc = eval_cutoff_factor(r, r_cut, cutoff_type, cutoff_p);
  if (fc == 0.0) {
    return std::vector<double>(N, 0.0);
  }

  double x = 2.0 * (r - r_min) / (r_cut - r_min) - 1.0;
  return eval_scaled_chebyshev(x, fc, N);
}




void PlotRadBasis() {

	FILE *a;
	int z, zr, zc;

	double r = 1.5, r_cut = 3.7, r0 = 1.52;
	int N = 12;
	std::vector<double> dat;
	const char *fname;

	const double r_min = 0.0, r_max = 4.0;
	const int steps = 200;


	for (z=0;z<6;z++) {

		switch( z ) {
			case 0: fname = "radbasis_chebyshev_none.csv"; break;
			case 1: fname = "radbasis_chebyshev_quadratic.csv"; break;
			case 2: fname = "radbasis_chebyshev_polynomial.csv"; break;
			case 3: fname = "radbasis_agnesi_none.csv"; break;
			case 4: fname = "radbasis_agnesi_quadratic.csv"; break;
			case 5: fname = "radbasis_agnesi_polynomial.csv"; break;
			default: fname = "bla.csv";
		}

		a = fopen( fname, "wb" );

		for (zr=0;zr<steps;zr++) {

			r = r_min + ((double)zr/(steps-1))*(r_max-r_min);

			switch( z ) {
				case 0: dat = eval_chebyshev_basis( r, N, r_cut, 0.0, CutoffType::None ); break;
				case 1: dat = eval_chebyshev_basis( r, N, r_cut, 0.0, CutoffType::Quadratic ); break;
				case 2: dat = eval_chebyshev_basis( r, N, r_cut, 0.0, CutoffType::Polynomial, 6 ); break;
				case 3: dat = eval_agnesi_chebyshev_basis( r, N, r_cut, r0, 2.0, 4.0, CutoffType::None ); break;
				case 4: dat = eval_agnesi_chebyshev_basis( r, N, r_cut, r0, 2.0, 4.0, CutoffType::Quadratic ); break;
				case 5: dat = eval_agnesi_chebyshev_basis( r, N, r_cut, r0, 2.0, 4.0, CutoffType::Polynomial, 6 ); break;
			}

			fprintf( a, "%f", r );

			for (zc=0;zc<(int)dat.size();zc++)
				fprintf( a, ";  %f", dat[ zc ] );

			fprintf( a, "\n" );
		}

		fclose( a );
	}

}




#endif




